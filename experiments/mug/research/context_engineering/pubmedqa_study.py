"""PubMedQA experiment: does a context-evaluator agent turn net-harmful RAG
into net-helpful context?

Uses the original PubMedQA labeled set (bundled gold abstract per question),
which gives real headroom (yes/no/maybe on a specific study finding is hard
closed-book). For each question we build a candidate pool of:
  - the GOLD abstract (answer-bearing), and
  - topically-relevant TEXTBOOK snippets retrieved for the question
    (realistic RAG noise: on-topic but not answer-decisive),
then compare answering conditions:

  closed_book       : no context (parametric only)
  gold_only         : just the gold abstract (oracle context, upper bound)
  naive_all         : gold + all distractors dumped in (naive top-k RAG)
  evaluator_mu      : evaluator agent (marginal-utility objective) filters pool
  evaluator_rel     : ablation - evaluator with a relevance objective

Success criterion: evaluator_mu >= closed_book AND > naive_all, approaching
gold_only, while using far fewer tokens than naive_all.

Run:
    set -a; . ./.env; set +a; export GITHUB_TOKEN=$(gh auth token)
    .venv/bin/python3 -m research.context_engineering.pubmedqa_study --n-questions 50
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

from providers.llm import get_llm

from .data import CorpusIndex
from . import evaluator as EV

DATA_DIR = Path(__file__).parent / "data"
RESULTS_DIR = Path(__file__).parent / "results"
PUBMEDQA_FILE = DATA_DIR / "pubmedqa_labeled.json"
LETTERS = {"A": "yes", "B": "no", "C": "maybe"}
OPTIONS = {"A": "yes", "B": "no", "C": "maybe"}


def load_pubmedqa(n: int, seed: int) -> list[dict]:
    data = json.loads(PUBMEDQA_FILE.read_text())
    items = []
    label_to_letter = {"yes": "A", "no": "B", "maybe": "C"}
    for pmid, q in data.items():
        dec = q["final_decision"]
        if dec not in label_to_letter:
            continue
        items.append(
            {
                "qid": f"pubmedqa:{pmid}",
                "question": q["QUESTION"],
                "gold_context": " ".join(q["CONTEXTS"]),
                "answer": label_to_letter[dec],
            }
        )
    rng = random.Random(seed)
    rng.shuffle(items)
    return items[:n]


def approx_tokens(text: str) -> int:
    return max(0, int(len(text) / 4))


def build_answer_prompt(question: str, context_snippets: list[dict]) -> str:
    if context_snippets:
        refs = "\n".join(f"[Doc {i+1}] {c['content'].strip()}" for i, c in enumerate(context_snippets))
        ctx = f"Relevant references:\n{refs}\n\n"
    else:
        ctx = ""
    return (
        f"{ctx}Based on the question, answer yes, no, or maybe. "
        f"Respond with ONLY the single letter of the best option.\n\n"
        f"Question: {question}\n\nOptions:\nA. yes\nB. no\nC. maybe\n\nAnswer:"
    )


def parse_letter(text: str) -> str | None:
    m = re.search(r"\b([ABC])\b", text.upper())
    if m:
        return m.group(1)
    for ch in text.upper():
        if ch in "ABC":
            return ch
    return None


def answer(llm, question: str, context_snippets: list[dict], retries: int = 5) -> str | None:
    prompt = build_answer_prompt(question, context_snippets)
    for attempt in range(retries + 1):
        try:
            resp = llm.invoke(prompt)
            content = resp.content if hasattr(resp, "content") else str(resp)
            letter = parse_letter(content)
            if letter:
                return letter
            raise ValueError("no parseable letter")
        except Exception as e:  # noqa: BLE001
            if attempt == retries:
                print(f"    answer error (giving up): {type(e).__name__}: {e}")
                return None
            time.sleep(min(30.0, 2.0 ** attempt))
    return None


def build_pool(question: str, gold_context: str, index: CorpusIndex, n_distract: int, seed: int) -> tuple[list[dict], set[int]]:
    """Candidate pool = gold abstract (1 snippet) + topically-retrieved textbook distractors.

    Returns (pool, gold_ids). Pool order is shuffled so position can't leak the gold.
    """
    gold = {"id": "GOLD", "title": "Study abstract", "content": gold_context, "is_gold": True}
    distractors = index.search(question, k=n_distract)
    for d in distractors:
        d["is_gold"] = False
    pool = [gold] + distractors
    rng = random.Random(seed)
    rng.shuffle(pool)
    gold_ids = {i for i, c in enumerate(pool) if c.get("is_gold")}
    return pool, gold_ids


def run(n_questions: int, n_distract: int, seed: int, model: str | None, provider: str | None,
        throttle: float, with_ablation: bool) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "pubmedqa.jsonl"

    print("[PMQA] loading corpus index ...")
    index = CorpusIndex().build()
    questions = load_pubmedqa(n_questions, seed)
    print(f"[PMQA] {len(questions)} questions; distractors/q={n_distract}; ablation={with_ablation}")

    ans_llm = get_llm(provider=provider, model=model, temperature=0.0, max_tokens=8)
    eval_llm = get_llm(provider=provider, model=model, temperature=0.0, max_tokens=400)

    n_rows = 0
    with open(out_path, "w") as out:
        for qi, q in enumerate(questions):
            pool, gold_ids = build_pool(q["question"], q["gold_context"], index, n_distract, seed + qi)
            gold_snips = [pool[i] for i in gold_ids]

            conditions: dict[str, dict] = {}

            # 1) closed book
            conditions["closed_book"] = {"snippets": []}
            # 2) gold only (oracle)
            conditions["gold_only"] = {"snippets": gold_snips}
            # 3) naive: everything dumped
            conditions["naive_all"] = {"snippets": pool}

            # 4) evaluator (marginal utility)
            ev_mu = EV.evaluate(eval_llm, q["question"], pool, objective="marginal_utility")
            if throttle:
                time.sleep(throttle)
            mu_snips = EV.apply_filter(pool, ev_mu, compress=True)
            conditions["evaluator_mu"] = {
                "snippets": mu_snips,
                "kept_gold": int(any(pool[i].get("is_gold") for i in ev_mu.keep_ids)),
                "n_kept": len(ev_mu.keep_ids),
                "gate": int(ev_mu.gate_needs_context),
                "kept_ids": ev_mu.keep_ids,
            }

            # 5) ablation: evaluator (relevance)
            if with_ablation:
                ev_rel = EV.evaluate(eval_llm, q["question"], pool, objective="relevance")
                if throttle:
                    time.sleep(throttle)
                rel_snips = EV.apply_filter(pool, ev_rel, compress=True)
                conditions["evaluator_rel"] = {
                    "snippets": rel_snips,
                    "kept_gold": int(any(pool[i].get("is_gold") for i in ev_rel.keep_ids)),
                    "n_kept": len(ev_rel.keep_ids),
                    "gate": int(ev_rel.gate_needs_context),
                    "kept_ids": ev_rel.keep_ids,
                }

            for cond, info in conditions.items():
                snips = info["snippets"]
                pred = answer(ans_llm, q["question"], snips)
                if throttle:
                    time.sleep(throttle)
                correct = int(pred == q["answer"]) if pred else 0
                tokens = sum(approx_tokens(c["content"]) for c in snips)
                row = {
                    "qid": q["qid"],
                    "condition": cond,
                    "pred": pred,
                    "answer": q["answer"],
                    "correct": correct,
                    "tokens": tokens,
                    "n_snippets": len(snips),
                    "pool_size": len(pool),
                    "kept_gold": info.get("kept_gold"),
                    "n_kept": info.get("n_kept"),
                    "gate": info.get("gate"),
                }
                out.write(json.dumps(row) + "\n")
                out.flush()
                n_rows += 1

            if (qi + 1) % 5 == 0:
                print(f"[PMQA] {qi+1}/{len(questions)} questions, {n_rows} rows")

    print(f"[PMQA] done: {n_rows} rows -> {out_path}")
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-questions", type=int, default=50)
    ap.add_argument("--n-distract", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=None)
    ap.add_argument("--provider", default=None)
    ap.add_argument("--throttle", type=float, default=0.4)
    ap.add_argument("--no-ablation", action="store_true")
    args = ap.parse_args()
    run(args.n_questions, args.n_distract, args.seed, args.model, args.provider,
        args.throttle, not args.no_ablation)


if __name__ == "__main__":
    main()
