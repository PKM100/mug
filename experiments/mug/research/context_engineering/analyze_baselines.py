"""Analyze stronger baselines (roadmap #4): CAD and retrieval-score threshold.

Derives, per regime (pooled over seeds):
  * closed-book, naive, best-fixed accuracy
  * CAD accuracy for alpha in {0.5, 1.0} (context-aware decoding on option letters)
  * retrieval-score-threshold gate: best achievable accuracy over a tau sweep
    (an OPTIMISTIC upper bound for that baseline, since tau is chosen on the test
    data), plus the accuracy at a fixed median-split tau.
  * flip gate (MUG) accuracy from the existing logit-shift logs, for comparison.

CAD:  p_cad(y) ∝ p_ctx(y)^(1+alpha) / p_cb(y)^alpha  (prob-space form; eps floor).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

RESULTS_DIR = Path(__file__).parent / "results"
EPS = 1e-6


def cad_pred(p_cb: dict, p_ctx: dict, alpha: float) -> str | None:
    if not p_cb or not p_ctx:
        return None
    keys = set(p_cb) | set(p_ctx)
    best, bestv = None, -1e18
    for k in keys:
        lp = (1 + alpha) * math.log(max(p_ctx.get(k, 0.0), EPS)) \
            - alpha * math.log(max(p_cb.get(k, 0.0), EPS))
        if lp > bestv:
            bestv, best = lp, k
    return best


def load_baselines(dataset: str, seeds) -> list[dict]:
    rows = []
    for s in seeds:
        p = RESULTS_DIR / f"baselines_{dataset}_4om_s{s}.jsonl"
        if not p.exists():
            continue
        for line in open(p):
            rows.append(json.loads(line))
    return rows


def flip_acc(dataset: str, seeds) -> tuple[float, int]:
    """Adaptive flip-gate accuracy from logit-shift logs (condition=='adaptive' is
    logit-shift; we instead read the FLIP logs if present)."""
    correct, n = 0, 0
    for s in seeds:
        p = RESULTS_DIR / f"adaptive_{dataset}_flip_4om_s{s}.jsonl"
        if not p.exists():
            continue
        for line in open(p):
            r = json.loads(line)
            if r.get("condition") == "adaptive" and r.get("pred") is not None:
                correct += int(r["correct"])
                n += 1
    return (correct / n if n else float("nan"), n)


def report(dataset: str, seeds):
    rows = load_baselines(dataset, seeds)
    if not rows:
        print(f"\n{dataset}: NO DATA")
        return
    cb = np.array([r["cb_correct"] for r in rows])
    na = np.array([r["na_correct"] for r in rows])
    ans = [r["answer"] for r in rows]
    print(f"\n=== {dataset}  (n={len(rows)}, seeds={seeds}) ===")
    print(f"  closed-book : {cb.mean():.3f}")
    print(f"  naive(all)  : {na.mean():.3f}")
    best_fixed = max(cb.mean(), na.mean())
    print(f"  best-fixed  : {best_fixed:.3f}")

    for alpha in (0.5, 1.0):
        preds = [cad_pred(r.get("p_cb"), r.get("p_ctx"), alpha) for r in rows]
        # fall back to na_pred if a distribution is missing
        acc = np.mean([int((pr or rows[i]["na_pred"]) == ans[i]) for i, pr in enumerate(preds)])
        print(f"  CAD(alpha={alpha}) : {acc:.3f}   ({acc - best_fixed:+.3f} vs best-fixed)")

    # retrieval-score threshold gate
    scores = np.array([r["top_score"] for r in rows])
    na_pred = [r["na_pred"] for r in rows]
    cb_pred = [r["cb_pred"] for r in rows]
    def gate_acc(tau):
        c = 0
        for i in range(len(rows)):
            pred = na_pred[i] if scores[i] >= tau else cb_pred[i]
            c += int(pred == ans[i])
        return c / len(rows)
    taus = sorted(set(scores.tolist()))
    best_tau, best_acc = None, -1
    for tau in taus:
        a = gate_acc(tau)
        if a > best_acc:
            best_acc, best_tau = a, tau
    med = float(np.median(scores))
    print(f"  retrieval-thresh (best tau={best_tau:.3f}, OPTIMISTIC) : {best_acc:.3f}   ({best_acc - best_fixed:+.3f} vs best-fixed)")
    print(f"  retrieval-thresh (median tau={med:.3f})               : {gate_acc(med):.3f}")

    # movement gate (logit-shift / MUG influence-only) on the SAME answerer:
    # admit context iff total-variation movement >= tau_m, else stay closed-book.
    def tv(p, q):
        if not p or not q:
            return 0.0
        keys = set(p) | set(q)
        return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in keys)
    tau_m = 0.15
    mc = 0
    for i, r in enumerate(rows):
        mv = tv(r.get("p_cb"), r.get("p_ctx"))
        pred = na_pred[i] if mv >= tau_m else cb_pred[i]
        mc += int(pred == ans[i])
    mov_acc = mc / len(rows)
    print(f"  movement gate (MUG, tau={tau_m}, same answerer) : {mov_acc:.3f}   ({mov_acc - best_fixed:+.3f} vs best-fixed)")

    fa, fn = flip_acc(dataset, seeds)
    print(f"  [x-ref] flip gate (filtered answerer, n={fn}) : {fa:.3f}")

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    args = ap.parse_args()
    print("=" * 66)
    print("STRONGER BASELINES: CAD & retrieval-threshold vs MUG (flip)")
    print("=" * 66)
    for ds in ("medqa", "pubmedqa"):
        report(ds, args.seeds)


if __name__ == "__main__":
    main()
