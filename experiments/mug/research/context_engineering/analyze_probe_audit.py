"""Exact-probe reliability audit (reviewer request).

The original C2 reliability audit (analyze_c2.py) measured the benefit of trusting
context as (naive_all_correct - closed_book_correct) — i.e. two SEPARATE fixed calls,
not the exact probe answers the grounded gate actually used to compute movement m and
groundedness g. A reviewer noted this mismatch.

This audit uses the EXACT probe predictions logged inside the grounded gate:
  cb_pred  = closed-book letter-probe answer (the "keep parametric" choice)
  ctx_pred = with-context letter-probe answer (the "trust context" choice)
Both come from the same answer_dist calls whose distributions produced m and g. Among
questions where the answer MOVED (g is not None), we bin by g and report the benefit of
trusting the context probe over the parametric probe: int(ctx==ans) - int(cb==ans).

Reads the probe-logged grounded runs (tag _4omprb).

Run: .venv/bin/python3 -m research.context_engineering.analyze_probe_audit --seeds 1 2 3
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

RESULTS_DIR = Path(__file__).parent / "results"
DATASETS = ["medqa", "pubmedqa"]


def load_all(ds, seeds, tag):
    out = []
    for s in seeds:
        p = RESULTS_DIR / f"adaptive_{ds}_grounded{tag}_s{s}.jsonl"
        if not p.exists():
            continue
        for l in open(p):
            r = json.loads(l)
            r["_seed"] = s
            out.append(r)
    return out


def mcnemar(pairs):
    b = sum(1 for a, c in pairs if a == 1 and c == 0)
    c = sum(1 for a, c in pairs if a == 0 and c == 1)
    n = b + c
    if n == 0:
        return b, c, 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return b, c, min(1.0, 2 * tail)


def audit(seeds, tag):
    for ds in DATASETS:
        rows = load_all(ds, seeds, tag)
        if not rows:
            print(f"\n  {ds}: no data (tag {tag})"); continue
        adaptive = [r for r in rows if r["condition"] == "adaptive"]
        recs = []
        for r in adaptive:
            if r.get("groundedness") is None:   # only moved questions
                continue
            cb, ctx, ans = r.get("cb_pred"), r.get("ctx_pred"), r.get("answer")
            if cb is None or ctx is None:
                continue
            keep_par = int(cb == ans)
            trust_ctx = int(ctx == ans)
            recs.append((r["groundedness"], keep_par, trust_ctx))
        if not recs:
            print(f"\n  {ds}: no moved questions with both probes logged"); continue
        arr = np.array(recs)
        g, keep_c, trust_c = arr[:, 0], arr[:, 1], arr[:, 2]
        benefit = trust_c - keep_c
        corr = float(np.corrcoef(g, benefit)[0, 1]) if np.std(g) > 0 and np.std(benefit) > 0 else float("nan")
        print(f"\n  {ds}: moved n={len(arr)}  EXACT-PROBE corr(g, benefit_of_trusting_ctx)={corr:+.3f}")
        print(f"    {'g bin':12s} {'n':>4s} {'keep_par':>9s} {'trust_ctx':>10s} {'benefit':>8s} {'McNemar':>18s}")
        for lo, hi in [(0.0, 0.5), (0.5, 0.9), (0.9, 1.01)]:
            m = (g >= lo) & (g < hi)
            if m.sum() == 0:
                continue
            pairs = list(zip(trust_c[m].astype(int), keep_c[m].astype(int)))
            b, c, p = mcnemar(pairs)
            print(f"    [{lo:.1f},{hi:.2f}){'':3s} {int(m.sum()):>4d} "
                  f"{keep_c[m].mean():>9.3f} {trust_c[m].mean():>10.3f} "
                  f"{trust_c[m].mean()-keep_c[m].mean():>+8.3f}  b={b},c={c},p={p:.3g}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--tag", default="_4omprb")
    args = ap.parse_args()
    print("=" * 96)
    print(f"EXACT-PROBE RELIABILITY AUDIT (grounded gate, gpt-4o-mini, tag {args.tag}, seeds {args.seeds})")
    print("uses the same cb_pred/ctx_pred that produced m and g (not separate closed/naive calls)")
    print("=" * 96)
    audit(args.seeds, args.tag)


if __name__ == "__main__":
    main()
