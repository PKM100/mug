"""Analyze the adaptive-policy experiment for one dataset.

Key question: does `adaptive` track the BEST fixed heuristic on this regime,
i.e. adaptive >= max(closed_book, naive_all)?
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

RESULTS_DIR = Path(__file__).parent / "results"


def analyze(dataset: str) -> dict:
    path = RESULTS_DIR / f"adaptive_{dataset}.jsonl"
    df = pd.DataFrame(json.loads(l) for l in open(path))
    df = df[df["pred"].notna()].copy()
    print(f"\n=== adaptive experiment: {dataset} ===")
    print(f"rows={len(df)}  questions={df['qid'].nunique()}")

    g = df.groupby("condition")
    accs, toks = {}, {}
    for c in ["closed_book", "naive_all", "adaptive"]:
        if c in g.groups:
            sub = g.get_group(c)
            accs[c] = sub["correct"].mean()
            toks[c] = sub["tokens"].mean()
            print(f"  {c:12s} acc={accs[c]:.3f}  avg_tokens={toks[c]:6.0f}  n={len(sub)}")

    best_fixed = max(accs["closed_book"], accs["naive_all"])
    which = "closed_book" if accs["closed_book"] >= accs["naive_all"] else "naive_all"
    print(f"\n  best fixed heuristic here : {which} ({best_fixed:.3f})")
    print(f"  adaptive vs best fixed    : {accs['adaptive'] - best_fixed:+.3f}")
    print(f"  adaptive token vs naive   : {toks['adaptive']:.0f} vs {toks['naive_all']:.0f} "
          f"({100*toks['adaptive']/max(1,toks['naive_all']):.0f}%)")

    # adaptive mode breakdown
    adf = g.get_group("adaptive") if "adaptive" in g.groups else None
    if adf is not None and "mode" in adf.columns:
        print("\n  adaptive mode breakdown:")
        for mode, sub in adf.groupby("mode"):
            print(f"    {mode:16s} n={len(sub):3d}  acc={sub['correct'].mean():.3f}  "
                  f"avg_conf={sub['confidence'].mean():.0f}  avg_tokens={sub['tokens'].mean():.0f}")

    return {"dataset": dataset, "accs": accs, "toks": toks, "best_fixed": best_fixed}


def main() -> None:
    datasets = sys.argv[1:] or ["medqa", "pubmedqa"]
    summaries = []
    for ds in datasets:
        p = RESULTS_DIR / f"adaptive_{ds}.jsonl"
        if p.exists():
            summaries.append(analyze(ds))
    if len(summaries) >= 2:
        print("\n=== CROSS-REGIME SUMMARY ===")
        print(f"  {'dataset':10s} {'closed':>8s} {'naive':>8s} {'adaptive':>9s} {'best_fixed':>11s}")
        for s in summaries:
            a = s["accs"]
            print(f"  {s['dataset']:10s} {a['closed_book']:8.3f} {a['naive_all']:8.3f} "
                  f"{a['adaptive']:9.3f} {s['best_fixed']:11.3f}")
        wins = all(s["accs"]["adaptive"] >= s["best_fixed"] - 1e-9 for s in summaries)
        print(f"\n  adaptive >= best fixed on ALL regimes: {wins}")
        print("  (the claim no FIXED heuristic can make across opposite regimes)")


if __name__ == "__main__":
    main()
