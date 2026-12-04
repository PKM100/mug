"""C1 correlation study: does Q predict downstream QA accuracy?

For each question we retrieve a candidate pool from the corpus, then generate
many *assembled contexts* that vary along the axes context engineering cares
about (how much evidence, how relevant, what order, how compressed). For each
context we (a) compute Q and its sub-terms and (b) ask the LLM the multiple-
choice question and score correctness. Logging one row per (question, context)
lets analyze_c1.py measure the Q<->accuracy relationship.

Run:
    set -a; . ./.env; set +a; export GITHUB_TOKEN=$(gh auth token)
    .venv/bin/python3 -m research.context_engineering.c1_study --n-questions 60 --dataset medqa
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

import numpy as np

from providers.llm import get_llm

from .data import CorpusIndex, load_questions, embed
from .q_objective import Context, compute_terms, score_Q, approx_tokens

RESULTS_DIR = Path(__file__).parent / "results"
LETTERS = ["A", "B", "C", "D", "E", "F"]


# --- context-variant generation --------------------------------------------

def make_variants(pool: list[dict], distractors: list[dict], rng: random.Random) -> list[dict]:
    """Produce a lean but axis-complete set of assembled-context configs.

    Covers every axis context engineering cares about while keeping the LLM
    call budget modest (~9 configs/question):
      amount of evidence : top1 / top3 / top5 / top10
      ordering           : relevant-first vs relevant-middle vs shuffled (at k=5)
      relevance mix      : clean vs distractor-polluted vs distractor-only
      floor              : no-context (closed book)
    """
    pool = pool[:]  # ranked, most-relevant first

    def order_snips(snips, how):
        s = snips[:]
        if how == "relevant_first":
            return s
        if how == "relevant_middle":  # worst case per Lost-in-the-Middle
            if len(s) < 3:
                return s
            best = s[0]
            rest = s[1:]
            mid = len(rest) // 2
            return rest[:mid] + [best] + rest[mid:]
        if how == "shuffled":
            rng.shuffle(s)
            return s
        return s

    variants: list[dict] = []
    # amount of evidence (clean, relevant-first)
    for k in (1, 3, 5, 10):
        top = pool[:k]
        if top:
            variants.append({"snippets": order_snips(top, "relevant_first"), "order": "relevant_first", "kind": f"top{k}_clean"})
    # ordering ablations at k=5
    top5 = pool[:5]
    if len(top5) >= 3:
        variants.append({"snippets": order_snips(top5, "relevant_middle"), "order": "relevant_middle", "kind": "top5_mid"})
        variants.append({"snippets": order_snips(top5, "shuffled"), "order": "shuffled", "kind": "top5_shuf"})
    # relevance mix
    if len(top5) >= 2 and distractors:
        half = len(top5) // 2
        polluted = top5[: len(top5) - half] + rng.sample(distractors, min(half, len(distractors)))
        rng.shuffle(polluted)
        variants.append({"snippets": polluted, "order": "shuffled", "kind": "top5_polluted"})
    if distractors:
        variants.append({"snippets": rng.sample(distractors, min(5, len(distractors))), "order": "shuffled", "kind": "distractor_only"})
    # closed-book floor
    variants.append({"snippets": [], "order": "none", "kind": "no_context"})
    return variants


# --- LLM answering ----------------------------------------------------------

def build_prompt(question: str, options: dict, ctx_text: str) -> str:
    opts = "\n".join(f"{k}. {v}" for k, v in options.items())
    ctx_block = f"Relevant references:\n{ctx_text}\n\n" if ctx_text else ""
    return (
        f"{ctx_block}Answer the following multiple-choice medical question. "
        f"Respond with ONLY the single letter of the best option.\n\n"
        f"Question: {question}\n\nOptions:\n{opts}\n\nAnswer:"
    )


def parse_letter(text: str, valid: list[str]) -> str | None:
    m = re.search(r"\b([A-F])\b", text.upper())
    if m and m.group(1) in valid:
        return m.group(1)
    for ch in text.upper():
        if ch in valid:
            return ch
    return None


def ask(llm, question: str, options: dict, ctx_text: str, retries: int = 5) -> str | None:
    """Query the LLM with exponential backoff.

    The Copilot/OpenAI-compatible endpoint intermittently returns an empty
    `choices` list under rate pressure, which langchain surfaces as IndexError;
    we treat that like a transient rate-limit and back off.
    """
    valid = [k for k in options.keys()]
    prompt = build_prompt(question, options, ctx_text)
    for attempt in range(retries + 1):
        try:
            resp = llm.invoke(prompt)
            content = resp.content if hasattr(resp, "content") else str(resp)
            letter = parse_letter(content, valid)
            if letter is not None:
                return letter
            # empty/garbled completion -> retry
            raise ValueError("no parseable letter")
        except Exception as e:  # noqa: BLE001
            if attempt == retries:
                print(f"    LLM error (giving up): {type(e).__name__}: {e}")
                return None
            time.sleep(min(30.0, 2.0 ** attempt))  # 1,2,4,8,16,30s
    return None


# --- main study loop --------------------------------------------------------

def run(dataset: str, n_questions: int, pool_k: int, seed: int, model: str | None, provider: str | None, throttle: float = 0.3) -> Path:
    rng = random.Random(seed)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"c1_{dataset}.jsonl"

    print(f"[C1] building/loading corpus index ...")
    index = CorpusIndex().build()
    print(f"[C1] corpus: {len(index.ids)} snippets")

    questions = load_questions(dataset)
    rng.shuffle(questions)
    questions = questions[:n_questions]
    print(f"[C1] {len(questions)} questions from {dataset}")

    llm = get_llm(provider=provider, model=model, temperature=0.0, max_tokens=8)

    n_rows = 0
    with open(out_path, "w") as out:
        for qi, q in enumerate(questions):
            query = q["question"] + " " + " ".join(q["options"].values())
            pool = index.search(query, k=pool_k)
            distractors = index.random_snippets(20, seed=seed + qi)
            variants = make_variants(pool, distractors, rng)

            # precompute embeddings for all snippets we will score
            all_snips = {s["id"]: s for v in variants for s in v["snippets"]}
            ids = list(all_snips)
            if ids:
                embs = embed([all_snips[i]["content"] for i in ids])
                emb_by_id = {i: embs[j] for j, i in enumerate(ids)}
            else:
                emb_by_id = {}
            q_emb = embed([query])[0]

            for v in variants:
                ctx = Context(snippets=v["snippets"])
                budget = max(256, ctx.token_count())
                if v["snippets"]:
                    s_embs = np.stack([emb_by_id[s["id"]] for s in v["snippets"]])
                    terms = compute_terms(ctx, q_emb, s_embs, budget)
                else:
                    terms = {"sufficiency": 0.0, "efficiency": 0.0, "positional": 0.0, "consistency": 0.0}
                Q = score_Q(terms)

                pred = ask(llm, q["question"], q["options"], ctx.text())
                correct = int(pred == q["answer"]) if pred else 0
                if throttle:
                    time.sleep(throttle)

                row = {
                    "qid": q["qid"],
                    "dataset": dataset,
                    "kind": v["kind"],
                    "order": v["order"],
                    "n_snippets": len(v["snippets"]),
                    "tokens": ctx.token_count(),
                    "Q": Q,
                    **{f"term_{k}": val for k, val in terms.items()},
                    "pred": pred,
                    "answer": q["answer"],
                    "correct": correct,
                }
                out.write(json.dumps(row) + "\n")
                out.flush()
                n_rows += 1

            if (qi + 1) % 5 == 0:
                print(f"[C1] {qi + 1}/{len(questions)} questions, {n_rows} rows")

    print(f"[C1] done: {n_rows} rows -> {out_path}")
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="medqa", choices=["medqa", "medmcqa", "pubmedqa", "bioasq", "mmlu"])
    ap.add_argument("--n-questions", type=int, default=60)
    ap.add_argument("--pool-k", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=None)
    ap.add_argument("--provider", default=None)
    ap.add_argument("--throttle", type=float, default=0.3, help="seconds to sleep between LLM calls")
    args = ap.parse_args()
    run(args.dataset, args.n_questions, args.pool_k, args.seed, args.model, args.provider, args.throttle)


if __name__ == "__main__":
    main()
