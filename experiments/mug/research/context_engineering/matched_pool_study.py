"""Matched-pool control (roadmap #3).

Tests whether the regime sign of context value tracks *evidence quality* rather
than dataset identity, by swapping the pool composition between the two regimes:

  * pubmedqa_nogold : PubMedQA pool with the gold abstract REMOVED (retrieved
                      textbook distractors only, MedQA-like). Hypothesis: the
                      signed correlation r(movement, benefit) drops from strongly
                      positive toward zero/negative.
  * medqa_gold      : MedQA pool with a synthesized gold passage that supports the
                      correct option injected (PubMedQA-like). Hypothesis: r rises
                      from negative toward positive.

If the sign flips with pool composition (not with the dataset), the regime effect
is caused by evidence quality, not a fixed dataset artifact.

Logs one row per question: {qid, movement, cb_pred, na_pred, cb_correct,
na_correct, answer}. Reuses the logit-shift answerer (gpt-4o-mini logprobs).
Resumable. Run under caffeinate.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from providers.llm import get_llm
from research.context_engineering.data import CorpusIndex, load_questions
from research.context_engineering import logit_shift as LS
from research.context_engineering.pubmedqa_study import load_pubmedqa, OPTIONS as PMQA_OPTIONS  # type: ignore

RESULTS_DIR = Path(__file__).parent / "results"
SYNTH_GOLD_FILE = RESULTS_DIR / "synth_gold_medqa.json"


# ---------------------------------------------------------------------------
# synthetic gold for MedQA (cached by qid)
# ---------------------------------------------------------------------------
def _load_synth_cache() -> dict:
    if SYNTH_GOLD_FILE.exists():
        return json.loads(SYNTH_GOLD_FILE.read_text())
    return {}


def _save_synth_cache(cache: dict) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    SYNTH_GOLD_FILE.write_text(json.dumps(cache, indent=0))


def gen_synth_gold(gen_llm, qid: str, question: str, correct_text: str, cache: dict,
                   retries: int = 4) -> str:
    """A short reference-style passage that SUPPORTS the correct option without
    naming any letter or quoting the option verbatim (avoids trivial leakage)."""
    if qid in cache:
        return cache[qid]
    prompt = (
        "Write a short (2-3 sentence) neutral reference excerpt, in the style of a "
        "medical textbook passage, that provides factual supporting evidence for the "
        "clinical fact below. Do NOT mention that it is an answer, do NOT use any "
        "option letters (A/B/C/D), do NOT say 'correct', and do NOT quote the fact "
        "verbatim. Write it as a standalone excerpt a reader could cite.\n\n"
        f"Question context: {question}\n\n"
        f"Fact to support: {correct_text}\n\nExcerpt:"
    )
    for attempt in range(retries + 1):
        try:
            resp = gen_llm.invoke(prompt)
            text = (resp.content if hasattr(resp, "content") else str(resp)) or ""
            text = text.strip()
            if len(text) >= 20:
                cache[qid] = text
                return text
            raise ValueError("too short")
        except Exception as e:  # noqa: BLE001
            if attempt == retries:
                print(f"    synth-gold error (giving up) {qid}: {type(e).__name__}: {e}")
                fallback = f"Clinical reference: {correct_text}"
                cache[qid] = fallback
                return fallback
            time.sleep(min(20.0, 2.0 ** attempt))
    return correct_text


# ---------------------------------------------------------------------------
# variant pool construction
# ---------------------------------------------------------------------------
def build_items(variant: str, n_questions: int, n_distract: int, seed: int,
                index: CorpusIndex, gen_llm=None) -> list[dict]:
    items: list[dict] = []
    if variant == "medqa_gold":
        cache = _load_synth_cache()
        qs = load_questions("medqa")
        random.Random(seed).shuffle(qs)
        for qi, q in enumerate(qs[:n_questions]):
            query = q["question"] + " " + " ".join(q["options"].values())
            distractors = index.search(query, k=n_distract)  # one slot for gold
            for d in distractors:
                d["is_gold"] = False
            correct_text = q["options"].get(q["answer"], "")
            gold_content = gen_synth_gold(gen_llm, q["qid"], q["question"], correct_text, cache)
            gold = {"id": "GOLD", "title": "Reference excerpt",
                    "content": gold_content, "is_gold": True}
            pool = [gold] + distractors
            random.Random(seed + qi).shuffle(pool)
            items.append({"qid": q["qid"], "question": q["question"], "options": q["options"],
                          "answer": q["answer"], "pool": pool})
        _save_synth_cache(cache)
    elif variant == "pubmedqa_nogold":
        qs = load_pubmedqa(n_questions, seed)
        for qi, q in enumerate(qs):
            # retrieved distractors only, no gold abstract, matched pool size
            pool = index.search(q["question"], k=n_distract + 1)
            for d in pool:
                d["is_gold"] = False
            random.Random(seed + qi).shuffle(pool)
            items.append({"qid": q["qid"], "question": q["question"], "options": dict(PMQA_OPTIONS),
                          "answer": q["answer"], "pool": pool})
    else:
        raise ValueError(variant)
    return items


# ---------------------------------------------------------------------------
# runner
# ---------------------------------------------------------------------------
def run(variant: str, n_questions: int, n_distract: int, seed: int,
        throttle: float, tag: str) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"matched_{variant}{tag}_s{seed}.jsonl"
    if out_path.exists():
        n = sum(1 for _ in open(out_path))
        if n >= n_questions:
            print(f"[MP] {out_path.name} already has {n} rows >= {n_questions}; skip.")
            return out_path

    print("[MP] loading corpus index ...")
    index = CorpusIndex().build()
    gen_llm = get_llm(provider="copilot", model="gpt-4o-mini", temperature=0.0, max_tokens=220) \
        if variant == "medqa_gold" else None
    items = build_items(variant, n_questions, n_distract, seed, index, gen_llm)
    print(f"[MP] {variant}: {len(items)} questions; pool~{n_distract + 1}; seed={seed}")

    shift_llm = get_llm(provider="copilot", model="gpt-4o-mini", temperature=0.0,
                        max_tokens=3, logprobs=True, top_logprobs=10)

    n_rows = 0
    with open(out_path, "w") as out:
        for qi, it in enumerate(items):
            ans = it["answer"]
            cb_pred, p_cb = LS.answer_dist(shift_llm, it["question"], it["options"], [])
            if throttle:
                time.sleep(throttle)
            na_pred, p_na = LS.answer_dist(shift_llm, it["question"], it["options"], it["pool"])
            if throttle:
                time.sleep(throttle)
            if p_cb is not None and p_na is not None:
                movement = LS.total_variation(p_cb, p_na)
            else:
                movement = 0.0 if (na_pred is None or na_pred == cb_pred) else 1.0
            row = {
                "qid": it["qid"], "variant": variant, "seed": seed,
                "movement": movement,
                "cb_pred": cb_pred, "na_pred": na_pred, "answer": ans,
                "cb_correct": int(cb_pred == ans) if cb_pred else 0,
                "na_correct": int(na_pred == ans) if na_pred else 0,
            }
            out.write(json.dumps(row) + "\n")
            out.flush()
            n_rows += 1
            if (qi + 1) % 20 == 0:
                print(f"    {variant} s{seed}: {qi + 1}/{len(items)}")
    print(f"[MP] wrote {n_rows} rows -> {out_path}")
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["medqa_gold", "pubmedqa_nogold"])
    ap.add_argument("--n-questions", type=int, default=100)
    ap.add_argument("--n-distract", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--throttle", type=float, default=0.0)
    ap.add_argument("--tag", default="_4om")
    args = ap.parse_args()
    run(args.variant, args.n_questions, args.n_distract, args.seed, args.throttle, args.tag)


if __name__ == "__main__":
    main()
