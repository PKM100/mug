"""Learned signed-utility gate: per-question feature extraction (roadmap #5).

Turns the influence x reliability *hypothesis* into a *fitted* single-pass gate.
For each question (reproduced deterministically from build_dataset, same (seed,qid)
as the baselines logs) we assemble a feature vector and the signed target
delta = na_correct - cb_correct in {-1,0,+1}:

  influence   : movement (TV of closed vs context option dist), agree (cb==ctx pred)
  confidence  : closed/context max-prob and entropy
  relevance   : top retrieval cosine score
  reliability : groundedness g = P(context entails the context answer)  [self-judge]
                loo_stability, loo_robust = leave-one-out ablation stability  [non-self]

Movement/confidence/relevance/correctness are read from the existing
baselines_{ds}_4om_s{seed}.jsonl (same answerer). We add only the two reliability
features here (1 groundedness call/question; LOO ablations only on moved questions).
Resumable per (dataset, seed). Run under caffeinate.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from providers.llm import get_llm
from research.context_engineering.data import CorpusIndex
from research.context_engineering.adaptive_study import build_dataset
from research.context_engineering import logit_shift as LS
from research.context_engineering.grounded import groundedness
from research.context_engineering.loo_study import loo_analyze

RESULTS_DIR = Path(__file__).parent / "results"


def entropy(p: dict | None) -> float:
    if not p:
        return 0.0
    return -sum(v * math.log(v + 1e-12) for v in p.values() if v > 0)


def maxprob(p: dict | None) -> float:
    if not p:
        return 0.0
    return max(p.values())


def tv(p: dict | None, q: dict | None) -> float:
    if not p or not q:
        return 0.0
    keys = set(p) | set(q)
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in keys)


def load_baselines_index(dataset: str, seed: int) -> dict:
    p = RESULTS_DIR / f"baselines_{dataset}_4om_s{seed}.jsonl"
    out = {}
    if p.exists():
        for line in open(p):
            r = json.loads(line)
            out[r["qid"]] = r
    return out


def run(dataset: str, seed: int, n_questions: int, n_distract: int, throttle: float) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"features_{dataset}_4om_s{seed}.jsonl"
    if out_path.exists():
        n = sum(1 for _ in open(out_path))
        if n >= n_questions:
            print(f"[FE] {out_path.name} already has {n} rows; skip.")
            return out_path

    base = load_baselines_index(dataset, seed)
    if not base:
        raise SystemExit(f"missing baselines log for {dataset} s{seed}; run baselines_study first")

    print("[FE] loading corpus index ...")
    index = CorpusIndex().build()
    items = build_dataset(dataset, n_questions, n_distract, seed, index)
    lp_llm = get_llm(provider="copilot", model="gpt-4o-mini", temperature=0.0,
                     max_tokens=3, logprobs=True, top_logprobs=10)

    n_rows = 0
    with open(out_path, "w") as out:
        for qi, it in enumerate(items):
            b = base.get(it["qid"])
            if b is None:
                continue
            p_cb, p_ctx = b.get("p_cb"), b.get("p_ctx")
            cb_pred, na_pred = b.get("cb_pred"), b.get("na_pred")
            movement = tv(p_cb, p_ctx)
            moved = (cb_pred is not None and na_pred is not None and cb_pred != na_pred)

            # reliability 1: groundedness of the context answer
            g = groundedness(lp_llm, it["question"], it["options"],
                             na_pred or cb_pred or "A", it["pool"])
            if throttle:
                time.sleep(throttle)
            # reliability 2: LOO stability (only informative when the answer moved)
            if moved:
                loo = loo_analyze(lp_llm, it["question"], it["options"], it["pool"],
                                  cb_pred, na_pred, throttle)
                loo_stability = loo["stability"]
                loo_robust = loo["robust"]
            else:
                loo_stability = 1.0
                loo_robust = 1

            row = {
                "qid": it["qid"], "dataset": dataset, "seed": seed,
                "movement": movement,
                "agree": int(cb_pred == na_pred) if (cb_pred and na_pred) else 1,
                "cb_maxprob": maxprob(p_cb), "ctx_maxprob": maxprob(p_ctx),
                "cb_entropy": entropy(p_cb), "ctx_entropy": entropy(p_ctx),
                "top_score": b.get("top_score", 0.0),
                "g": g if g is not None else 0.5,
                "loo_stability": loo_stability if loo_stability is not None else 1.0,
                "loo_robust": loo_robust,
                "cb_correct": b.get("cb_correct", 0),
                "na_correct": b.get("na_correct", 0),
                "delta": b.get("na_correct", 0) - b.get("cb_correct", 0),
            }
            out.write(json.dumps(row) + "\n")
            out.flush()
            n_rows += 1
            if (qi + 1) % 20 == 0:
                print(f"    {dataset} s{seed}: {qi + 1}/{len(items)}")
    print(f"[FE] wrote {n_rows} rows -> {out_path}")
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["medqa", "pubmedqa"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n-questions", type=int, default=100)
    ap.add_argument("--n-distract", type=int, default=4)
    ap.add_argument("--throttle", type=float, default=0.0)
    args = ap.parse_args()
    run(args.dataset, args.seed, args.n_questions, args.n_distract, args.throttle)


if __name__ == "__main__":
    main()
