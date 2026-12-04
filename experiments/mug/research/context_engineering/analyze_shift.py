"""Analyze the logit-shift gate (continuous marginal-utility gating) on gpt-4o-mini.

Two things:
 1. Gate comparison: logit_shift vs flip vs fixed baselines (closed_book,
    naive_all) on both regimes — accuracy, tokens, calls/question.
 2. C1 objective validation: does the CONTINUOUS answer-movement signal predict
    the accuracy benefit of context? We bin questions by movement and, within
    each bin, compare closed-book vs with-context correctness. If movement is a
    valid marginal-utility signal, context should help most where movement is
    large and not at all where movement ~ 0.

Run: .venv/bin/python3 -m research.context_engineering.analyze_shift
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

RESULTS_DIR = Path(__file__).parent / "results"
DATASETS = ["medqa", "pubmedqa"]


def load(ds, suffix):
    p = RESULTS_DIR / f"adaptive_{ds}{suffix}_4om_s1.jsonl"
    return [json.loads(l) for l in open(p)] if p.exists() else []


def acc(rows, cond):
    rs = [r for r in rows if r["condition"] == cond and r.get("pred") is not None]
    return (sum(r["correct"] for r in rs) / len(rs), len(rs)) if rs else (None, 0)


def avg(rows, cond, key):
    rs = [r for r in rows if r["condition"] == cond and r.get("pred") is not None
          and r.get(key) is not None]
    return (sum(r[key] for r in rs) / len(rs)) if rs else None


def gate_table():
    print("=" * 92)
    print("LOGIT-SHIFT vs FLIP on gpt-4o-mini (seed1, n=100)")
    print("=" * 92)
    print(f"{'gate':12s} {'dataset':9s} | {'closed':7s} {'naive':7s} {'ADAPT':7s} | {'ctx_tok':8s} {'calls/q':7s}")
    print("-" * 92)
    for gate, suf in [("logit_shift", "_shift"), ("flip", "_flip")]:
        for ds in DATASETS:
            rows = load(ds, suf)
            if not rows:
                print(f"{gate:12s} {ds:9s} | (no data)")
                continue
            cb, _ = acc(rows, "closed_book")
            na, _ = acc(rows, "naive_all")
            ad, n = acc(rows, "adaptive")
            tok = avg(rows, "adaptive", "tokens")
            calls = avg(rows, "adaptive", "calls")
            f = lambda x, nd=3: "  -  " if x is None else f"{x:.{nd}f}"
            print(f"{gate:12s} {ds:9s} | {f(cb)} {f(na)} {f(ad)} | "
                  f"{f(tok,0):>8s} {f(calls,2):>7s}")
        print("-" * 92)


def c1_validation():
    print("\n" + "=" * 92)
    print("C1 OBJECTIVE VALIDATION: does answer-movement predict the benefit of context?")
    print("(within movement bins: closed-book acc vs with-context acc, using logit_shift run)")
    print("=" * 92)
    for ds in DATASETS:
        rows = load(ds, "_shift")
        if not rows:
            continue
        # pair adaptive (has movement) with closed_book and naive_all by qid
        by = defaultdict(dict)
        for r in rows:
            by[r.get("qid")][r["condition"]] = r
        rows_m = []
        for qid, conds in by.items():
            ad, cb, na = conds.get("adaptive"), conds.get("closed_book"), conds.get("naive_all")
            if not ad or ad.get("movement") is None:
                continue
            if not cb or not na or cb.get("pred") is None or na.get("pred") is None:
                continue
            rows_m.append((ad["movement"], cb["correct"], na["correct"]))
        if not rows_m:
            print(f"\n  {ds}: no paired data")
            continue
        arr = np.array(rows_m)
        mov, cb_c, na_c = arr[:, 0], arr[:, 1], arr[:, 2]
        # correlation of movement with the context benefit (naive - closed) per question
        benefit = na_c - cb_c
        if np.std(mov) > 0 and np.std(benefit) > 0:
            corr = float(np.corrcoef(mov, benefit)[0, 1])
        else:
            corr = float("nan")
        print(f"\n  {ds}: n={len(arr)}  corr(movement, context_benefit)={corr:+.3f}")
        # bins
        edges = [0.0, 0.05, 0.2, 0.5, 1.01]
        print(f"    {'movement bin':16s} {'n':>4s} {'closed_acc':>11s} {'ctx_acc':>9s} {'benefit':>8s}")
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (mov >= lo) & (mov < hi)
            if m.sum() == 0:
                continue
            print(f"    [{lo:.2f},{hi:.2f}){'':6s} {int(m.sum()):>4d} "
                  f"{cb_c[m].mean():>11.3f} {na_c[m].mean():>9.3f} {na_c[m].mean()-cb_c[m].mean():>+8.3f}")


def main():
    gate_table()
    c1_validation()


if __name__ == "__main__":
    main()
