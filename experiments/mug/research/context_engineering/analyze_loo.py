"""Analyze the leave-one-out (LOO) reliability estimator.

Among MOVED questions (ctx_pred != cb_pred), evaluate whether LOO stability /
robustness predicts the benefit of trusting context, and compare it head-to-head
with the self-entailment groundedness g on the SAME questions. The key test is the
adverse regime (MedQA), where g is known to be uninformative.

Metrics per regime (pooled seeds, keyed by (seed,qid)):
  benefit = int(ctx==gold) - int(cb==gold)  in {-1,0,+1}
  - Pearson r(stability, benefit), r(robust, benefit), r(g>=.5, benefit)
  - mean benefit for ROBUST vs FRAGILE flips (+ McNemar on decisions)
  - gate accuracy on moved set for four policies:
        always-trust (ctx), never-trust (cb),
        trust-if-grounded (g>=0.5), trust-if-robust (LOO)
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

RES = Path(__file__).parent / "results"


def pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return float("nan"), n
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 0 or syy <= 0:
        return float("nan"), n
    return sxy / math.sqrt(sxx * syy), n


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))


def load_moved(dataset, seeds):
    rows = []
    for s in seeds:
        f = RES / f"adaptive_{dataset}_loo_s{s}.jsonl"
        if not f.exists():
            continue
        for line in f.open():
            r = json.loads(line)
            if r.get("moved") and r.get("robust") is not None and r.get("benefit") is not None:
                rows.append(r)
    return rows


def gate_acc(rows, choose_ctx):
    """Accuracy on moved set when 'choose_ctx(row)->bool' decides trust."""
    correct = 0
    for r in rows:
        pred = r["ctx_pred"] if choose_ctx(r) else r["cb_pred"]
        correct += int(pred == r["answer"])
    return correct / len(rows) if rows else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--datasets", nargs="+", default=["medqa", "pubmedqa"])
    args = ap.parse_args()

    for ds in args.datasets:
        rows = load_moved(ds, args.seeds)
        print("=" * 88)
        print(f"LOO RELIABILITY — {ds} (gpt-4o-mini, seeds {args.seeds}); moved n={len(rows)}")
        print("=" * 88)
        if not rows:
            print("  (no data yet)\n")
            continue
        benefit = [r["benefit"] for r in rows]
        stab = [r["stability"] for r in rows]
        robust = [r["robust"] for r in rows]
        gtrust = [1 if (r.get("groundedness") or 0) >= 0.5 else 0 for r in rows]

        r_s, _ = pearson(stab, benefit)
        r_r, _ = pearson([float(x) for x in robust], benefit)
        r_g, _ = pearson([float(x) for x in gtrust], benefit)
        print(f"  corr(benefit, LOO stability) = {r_s:+.3f}")
        print(f"  corr(benefit, LOO robust)    = {r_r:+.3f}")
        print(f"  corr(benefit, grounded>=.5)  = {r_g:+.3f}   <- self-entailment baseline")

        rob = [r for r in rows if r["robust"] == 1]
        frag = [r for r in rows if r["robust"] == 0]
        mb_rob = sum(r["benefit"] for r in rob) / len(rob) if rob else float("nan")
        mb_frag = sum(r["benefit"] for r in frag) / len(frag) if frag else float("nan")
        print(f"\n  ROBUST flips (survive every ablation): n={len(rob):3d}  mean benefit {mb_rob:+.3f}")
        print(f"  FRAGILE flips (some ablation reverts): n={len(frag):3d}  mean benefit {mb_frag:+.3f}")
        print(f"  separation (robust - fragile) = {mb_rob - mb_frag:+.3f}")

        # gate accuracy on the moved set
        acc_always = gate_acc(rows, lambda r: True)
        acc_never = gate_acc(rows, lambda r: False)
        acc_g = gate_acc(rows, lambda r: (r.get("groundedness") or 0) >= 0.5)
        acc_loo = gate_acc(rows, lambda r: r["robust"] == 1)
        print(f"\n  gate accuracy on moved set (n={len(rows)}):")
        print(f"    always-trust ctx : {acc_always:.3f}")
        print(f"    never-trust (cb) : {acc_never:.3f}")
        print(f"    trust-if-grounded: {acc_g:.3f}   (g>=0.5)")
        print(f"    trust-if-ROBUST  : {acc_loo:.3f}   (LOO)")

        # paired McNemar: LOO-gate vs grounded-gate decisions on moved set
        b = c = 0
        for r in rows:
            p_loo = r["ctx_pred"] if r["robust"] == 1 else r["cb_pred"]
            p_g = r["ctx_pred"] if (r.get("groundedness") or 0) >= 0.5 else r["cb_pred"]
            c_loo, c_g = int(p_loo == r["answer"]), int(p_g == r["answer"])
            if c_loo and not c_g:
                b += 1
            elif c_g and not c_loo:
                c += 1
        print(f"    LOO vs grounded (paired): b={b} (LOO-only right), c={c} (grounded-only right), "
              f"p={mcnemar(b, c):.3f}")
        print()


if __name__ == "__main__":
    main()
