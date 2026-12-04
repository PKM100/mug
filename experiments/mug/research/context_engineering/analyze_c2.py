"""Analyze C2: the grounded marginal-utility gate (influence x reliability).

Two questions:
 1. Does grounding FIX the sign problem? i.e., does the grounded gate match
    best-fixed on BOTH regimes, beating raw logit_shift on MedQA (where it lost
    by trusting distractor-induced movement)?  Pooled across available seeds,
    with paired McNemar vs each baseline.
 2. Is groundedness a valid reliability signal? Among questions where the answer
    MOVED (m >= tau_m), bin by groundedness g and show whether trusting the
    context answer helps (g high) or hurts (g low) — the reliability claim.

Run: .venv/bin/python3 -m research.context_engineering.analyze_c2 --seeds 1 2 3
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
GATES = [("grounded", "_grounded"), ("logit_shift", "_shift"), ("flip", "_flip")]


def load(ds, suf, seed):
    p = RESULTS_DIR / f"adaptive_{ds}{suf}_4om_s{seed}.jsonl"
    if not p.exists():
        return []
    rows = [json.loads(l) for l in open(p)]
    for r in rows:
        r["_seed"] = seed
    return rows


def load_all(ds, suf, seeds):
    out = []
    for s in seeds:
        out.extend(load(ds, suf, s))
    return out


def acc(rows, cond):
    rs = [r for r in rows if r["condition"] == cond and r.get("pred") is not None]
    return (sum(r["correct"] for r in rs) / len(rs), len(rs)) if rs else (None, 0)


def avg(rows, cond, key):
    rs = [r for r in rows if r["condition"] == cond and r.get("pred") is not None
          and r.get(key) is not None]
    return (sum(r[key] for r in rs) / len(rs)) if rs else None


def mcnemar(pairs):
    b = sum(1 for a, c in pairs if a == 1 and c == 0)
    c = sum(1 for a, c in pairs if a == 0 and c == 1)
    n = b + c
    if n == 0:
        return b, c, 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return b, c, min(1.0, 2 * tail)


def paired(rows, a, b):
    by = defaultdict(dict)
    for r in rows:
        by[(r.get("_seed"), r.get("qid"))][r["condition"]] = r
    out = []
    for _, conds in by.items():
        ra, rb = conds.get(a), conds.get(b)
        if ra and rb and ra.get("pred") is not None and rb.get("pred") is not None:
            out.append((ra["correct"], rb["correct"]))
    return out


def gate_comparison(seeds):
    print("=" * 96)
    print(f"C2 GATE COMPARISON on gpt-4o-mini (pooled seeds {seeds})")
    print("=" * 96)
    print(f"{'gate':12s} {'dataset':9s} | {'closed':7s} {'naive':7s} {'ADAPT':7s} n  | "
          f"{'tok':>5s} {'calls':>5s} | vs_best")
    print("-" * 96)
    for gate, suf in GATES:
        for ds in DATASETS:
            rows = load_all(ds, suf, seeds)
            if not rows:
                print(f"{gate:12s} {ds:9s} | (no data)")
                continue
            cb, _ = acc(rows, "closed_book")
            na, _ = acc(rows, "naive_all")
            ad, n = acc(rows, "adaptive")
            tok = avg(rows, "adaptive", "tokens")
            calls = avg(rows, "adaptive", "calls")
            best = max(v for v in [cb, na] if v is not None)
            best_name = "closed" if cb >= na else "naive"
            pairs = paired(rows, "adaptive", "closed_book" if best_name == "closed" else "naive_all")
            _, _, p = mcnemar(pairs)
            gap = ad - best
            verdict = "== best" if abs(gap) < 0.015 or p > 0.05 else ("> best" if gap > 0 else "< BEST")
            f = lambda x, nd=3: "  -  " if x is None else f"{x:.{nd}f}"
            print(f"{gate:12s} {ds:9s} | {f(cb)} {f(na)} {f(ad)} {n:>3d}| "
                  f"{f(tok,0):>5s} {f(calls,2):>5s} | {verdict} (vs {best_name}, p={p:.3f})")
        print("-" * 96)


def reliability_validation(seeds):
    print("\n" + "=" * 96)
    print("RELIABILITY VALIDATION: among MOVED questions, does groundedness g separate")
    print("helpful vs harmful movement?  (grounded run; compare closed-book vs with-context)")
    print("=" * 96)
    for ds in DATASETS:
        rows = load_all(ds, "_grounded", seeds)
        if not rows:
            continue
        by = defaultdict(dict)
        for r in rows:
            by[(r.get("_seed"), r.get("qid"))][r["condition"]] = r
        recs = []
        for _, conds in by.items():
            ad, cb, na = conds.get("adaptive"), conds.get("closed_book"), conds.get("naive_all")
            if not ad or ad.get("groundedness") is None:
                continue  # only questions where movement fired (g computed)
            if not cb or not na or cb.get("pred") is None or na.get("pred") is None:
                continue
            recs.append((ad["groundedness"], cb["correct"], na["correct"]))
        if not recs:
            print(f"\n  {ds}: no moved questions")
            continue
        arr = np.array(recs)
        g, cb_c, na_c = arr[:, 0], arr[:, 1], arr[:, 2]
        benefit = na_c - cb_c  # benefit of TRUSTING context over parametric
        corr = float(np.corrcoef(g, benefit)[0, 1]) if np.std(g) > 0 and np.std(benefit) > 0 else float("nan")
        print(f"\n  {ds}: moved n={len(arr)}  corr(groundedness, benefit_of_trusting_context)={corr:+.3f}")
        print(f"    {'g bin':12s} {'n':>4s} {'keep_par_acc':>13s} {'trust_ctx_acc':>14s} {'benefit':>8s}")
        for lo, hi in [(0.0, 0.5), (0.5, 0.9), (0.9, 1.01)]:
            m = (g >= lo) & (g < hi)
            if m.sum() == 0:
                continue
            print(f"    [{lo:.1f},{hi:.2f}){'':3s} {int(m.sum()):>4d} "
                  f"{cb_c[m].mean():>13.3f} {na_c[m].mean():>14.3f} {na_c[m].mean()-cb_c[m].mean():>+8.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    args = ap.parse_args()
    gate_comparison(args.seeds)
    reliability_validation(args.seeds)


if __name__ == "__main__":
    main()
