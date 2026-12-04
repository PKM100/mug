"""Stronger adaptive baselines (roadmap #4).

Positions Marginal-Utility Gating against *practical* adaptive baselines, not just
weak intrinsic gates. For each question we log the closed-book and full-context
option distributions plus the pool's top retrieval score, then the analyzer derives:

  * CAD (context-aware decoding, Shi et al. 2023): unconditionally amplifies the
    context contrast. p_cad(y) ∝ p_ctx(y)^(1+alpha) / p_cb(y)^alpha. CAD assumes
    the context is trustworthy (reliability=1); hypothesis: it helps the
    evidence-hungry regime but HURTS the context-adverse regime because it
    amplifies distractors -- exactly the reliability assumption MUG relaxes.
  * Retrieval-score threshold: admit the pool iff the top cosine retrieval score
    >= tau, else stay closed-book. A relevance-based adaptive baseline; hypothesis:
    relevance does not track the SIGN of utility, so it cannot fix the adverse
    regime (a highly-relevant distractor still corrupts).

Reuses the native pools from adaptive_study.build_dataset so numbers are directly
comparable to the C2 table. gpt-4o-mini answerer, resumable, run under caffeinate.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from providers.llm import get_llm
from research.context_engineering.data import CorpusIndex
from research.context_engineering import logit_shift as LS
from research.context_engineering.adaptive_study import build_dataset

RESULTS_DIR = Path(__file__).parent / "results"


def pool_top_score(pool: list[dict]) -> float:
    scores = [c.get("score") for c in pool if isinstance(c.get("score"), (int, float))]
    return max(scores) if scores else 0.0


def run(dataset: str, n_questions: int, n_distract: int, seed: int,
        throttle: float, tag: str) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"baselines_{dataset}{tag}_s{seed}.jsonl"
    if out_path.exists():
        n = sum(1 for _ in open(out_path))
        if n >= n_questions:
            print(f"[BL] {out_path.name} already has {n} rows >= {n_questions}; skip.")
            return out_path

    print("[BL] loading corpus index ...")
    index = CorpusIndex().build()
    items = build_dataset(dataset, n_questions, n_distract, seed, index)
    print(f"[BL] {dataset}: {len(items)} questions; pool~{n_distract + 1}; seed={seed}")

    shift_llm = get_llm(provider="copilot", model="gpt-4o-mini", temperature=0.0,
                        max_tokens=3, logprobs=True, top_logprobs=10)

    n_rows = 0
    with open(out_path, "w") as out:
        for qi, it in enumerate(items):
            ans = it["answer"]
            pool = it["pool"]
            cb_pred, p_cb = LS.answer_dist(shift_llm, it["question"], it["options"], [])
            if throttle:
                time.sleep(throttle)
            na_pred, p_ctx = LS.answer_dist(shift_llm, it["question"], it["options"], pool)
            if throttle:
                time.sleep(throttle)
            row = {
                "qid": it["qid"], "dataset": dataset, "seed": seed, "answer": ans,
                "cb_pred": cb_pred, "na_pred": na_pred,
                "p_cb": p_cb, "p_ctx": p_ctx,
                "top_score": pool_top_score(pool),
                "cb_correct": int(cb_pred == ans) if cb_pred else 0,
                "na_correct": int(na_pred == ans) if na_pred else 0,
            }
            out.write(json.dumps(row) + "\n")
            out.flush()
            n_rows += 1
            if (qi + 1) % 20 == 0:
                print(f"    {dataset} s{seed}: {qi + 1}/{len(items)}")
    print(f"[BL] wrote {n_rows} rows -> {out_path}")
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["medqa", "pubmedqa"])
    ap.add_argument("--n-questions", type=int, default=100)
    ap.add_argument("--n-distract", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--throttle", type=float, default=0.0)
    ap.add_argument("--tag", default="_4om")
    args = ap.parse_args()
    run(args.dataset, args.n_questions, args.n_distract, args.seed, args.throttle, args.tag)


if __name__ == "__main__":
    main()
