"""Leave-one-out (LOO) reliability estimator (round-3 roadmap #2).

Reviewer/advisor point: self-entailment groundedness is null in the adverse regime.
An estimator NOT computed by the model-under-attack's own judgment is a
leave-one-out stability probe:

  For a question whose answer MOVED when the full pool was admitted
  (ctx_pred != cb_pred), ablate each single passage and re-answer. If the moved
  answer survives removing *every* single passage, the movement is broadly
  supported (ROBUST). If some single ablation reverts the answer to the
  closed-book answer, the movement hinges on one passage (FRAGILE) -- the
  signature of a single distractor.

Hypothesis: FRAGILE flips are distractor-driven -> harmful; ROBUST flips are
evidence-driven -> beneficial. Crucially this signal is model-internal but NOT
self-judgment, so it may recover the sign on MedQA where groundedness gives r~0.

Reuses the exact seed-keyed subsamples/pools of adaptive_study (pool size 5), and
answer_dist / groundedness so LOO rows align with the grounded audit. Only moved
questions incur the |pool| extra calls. Resumable per (dataset, seed).

Run (seeds 1-3, both regimes) via run_loo.sh under caffeinate.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from providers.llm import get_llm

from .data import CorpusIndex
from .adaptive_study import build_dataset
from .logit_shift import answer_dist, total_variation
from . import grounded as GR

RESULTS_DIR = Path(__file__).parent / "results"


def loo_analyze(shift_llm, question, options, pool, cb_pred, ctx_pred, throttle):
    """Ablate each single passage; report how the moved answer behaves."""
    loo_preds = []
    for i in range(len(pool)):
        sub = pool[:i] + pool[i + 1:]
        a, _ = answer_dist(shift_llm, question, options, sub)
        loo_preds.append(a)
        if throttle:
            time.sleep(throttle)
    n = len(loo_preds)
    n_stay = sum(1 for a in loo_preds if a == ctx_pred)      # moved answer survives ablation
    n_flipback = sum(1 for a in loo_preds if a == cb_pred)   # reverts to closed-book
    robust = (n_stay == n)                                    # survives EVERY single ablation
    fragile = any(a == cb_pred for a in loo_preds)            # some single passage is decisive
    return {
        "loo_preds": loo_preds, "n_ablations": n,
        "n_stay": n_stay, "n_flipback": n_flipback,
        "stability": n_stay / n if n else None,
        "robust": int(robust), "fragile": int(fragile),
    }


def run(dataset: str, seed: int, n_questions: int, n_distract: int, model, provider,
        throttle: float, tau_m: float = 0.15) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tag = os.environ.get("ADP_OUT_TAG", "_loo")
    out_path = RESULTS_DIR / f"adaptive_{dataset}{tag}_s{seed}.jsonl"
    if out_path.exists() and sum(1 for _ in out_path.open()) >= n_questions:
        print(f"[LOO] skip existing {out_path.name}")
        return out_path

    if model is None:
        model = "gpt-4o-mini"
    print("[LOO] building corpus index ...")
    index = CorpusIndex().build()
    items = build_dataset(dataset, n_questions, n_distract, seed, index)
    print(f"[LOO] {dataset} seed{seed}: {len(items)} questions; pool~{n_distract+1}; model={model}")

    shift_llm = get_llm(provider=provider, model=model, temperature=0.0, max_tokens=3,
                        logprobs=True, top_logprobs=10)

    n_rows = n_moved = 0
    with open(out_path, "w") as out:
        for qi, it in enumerate(items):
            pool = it["pool"]
            q, opts, gold = it["question"], it["options"], it["answer"]

            cb_pred, p_cb = answer_dist(shift_llm, q, opts, [])
            if throttle:
                time.sleep(throttle)
            ctx_pred, p_ctx = answer_dist(shift_llm, q, opts, pool)
            if throttle:
                time.sleep(throttle)
            m = total_variation(p_cb, p_ctx) if (p_cb and p_ctx) else (
                0.0 if (ctx_pred is None or ctx_pred == cb_pred) else 1.0)

            moved = (cb_pred is not None and ctx_pred is not None and ctx_pred != cb_pred)
            row = {
                "qid": it["qid"], "dataset": dataset, "seed": seed,
                "cb_pred": cb_pred, "ctx_pred": ctx_pred, "answer": gold,
                "movement": m, "moved": int(moved), "pool_size": len(pool),
            }
            if moved:
                n_moved += 1
                g = GR.groundedness(shift_llm, q, opts, ctx_pred, pool)
                if throttle:
                    time.sleep(throttle)
                loo = loo_analyze(shift_llm, q, opts, pool, cb_pred, ctx_pred, throttle)
                benefit = int(ctx_pred == gold) - int(cb_pred == gold)
                row.update({"groundedness": g, "benefit": benefit, **loo})
            out.write(json.dumps(row) + "\n")
            out.flush()
            n_rows += 1
            if (qi + 1) % 10 == 0:
                print(f"[LOO] {qi+1}/{len(items)}  moved={n_moved}")

    print(f"[LOO] done: {n_rows} rows ({n_moved} moved) -> {out_path}")
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["medqa", "pubmedqa"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n-questions", type=int, default=100)
    ap.add_argument("--n-distract", type=int, default=4)
    ap.add_argument("--model", default=None)
    ap.add_argument("--provider", default=None)
    ap.add_argument("--throttle", type=float, default=0.2)
    args = ap.parse_args()
    run(args.dataset, args.seed, args.n_questions, args.n_distract, args.model,
        args.provider, args.throttle)


if __name__ == "__main__":
    main()
