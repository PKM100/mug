"""Significance analysis for the multi-seed flip-gate scale-up.

Loads results/adaptive_{dataset}_flip_s{seed}.jsonl for seeds, pools them, and
reports per-condition accuracy, per-seed variance, paired McNemar tests
(adaptive vs closed_book, adaptive vs naive_all), bootstrap 95% CIs on the
accuracy differences, and token savings.

Run:
    .venv/bin/python3 -m research.context_engineering.analyze_scale \
        --datasets medqa pubmedqa --seeds 1 2 3
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

RESULTS_DIR = Path(__file__).parent / "results"


def load_seed(dataset: str, seed: int) -> list[dict]:
    p = RESULTS_DIR / f"adaptive_{dataset}_flip_s{seed}.jsonl"
    if not p.exists():
        return []
    rows = [json.loads(l) for l in open(p)]
    for r in rows:
        r["_seed"] = seed
    return rows


def index_by_qid(rows: list[dict]) -> dict[tuple, dict[str, dict]]:
    """(seed, qid) -> {condition -> row}. Keying on seed too keeps pooled pairs
    from collapsing when the same qid recurs across seeds."""
    out: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for r in rows:
        key = (r.get("_seed"), str(r.get("qid", r.get("question", ""))))
        out[key][r["condition"]] = r
    return out


def paired(rowmap: dict, a: str, b: str) -> list[tuple[int, int]]:
    """Return list of (correct_a, correct_b) over questions where BOTH have a
    non-None prediction (so the comparison is truly paired)."""
    pairs = []
    for qid, conds in rowmap.items():
        ra, rb = conds.get(a), conds.get(b)
        if not ra or not rb:
            continue
        if ra.get("pred") is None or rb.get("pred") is None:
            continue
        pairs.append((int(ra["correct"]), int(rb["correct"])))
    return pairs


def mcnemar(pairs: list[tuple[int, int]]) -> tuple[int, int, float]:
    """Return (b, c, p) where b = a-correct & b-wrong, c = a-wrong & b-correct.
    Two-sided exact binomial p-value on the discordant pairs."""
    b = sum(1 for ca, cb in pairs if ca == 1 and cb == 0)
    c = sum(1 for ca, cb in pairs if ca == 0 and cb == 1)
    n = b + c
    if n == 0:
        return b, c, 1.0
    k = min(b, c)
    # two-sided exact binomial with p=0.5
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    p = min(1.0, 2 * tail)
    return b, c, p


def bootstrap_diff(pairs: list[tuple[int, int]], iters: int = 10000, seed: int = 0):
    """Bootstrap 95% CI on mean(correct_a) - mean(correct_b) over paired questions."""
    if not pairs:
        return (float("nan"), float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    arr = np.array(pairs)  # (N,2)
    n = len(arr)
    diffs = []
    for _ in range(iters):
        idx = rng.integers(0, n, n)
        s = arr[idx]
        diffs.append(s[:, 0].mean() - s[:, 1].mean())
    diffs = np.array(diffs)
    return (arr[:, 0].mean() - arr[:, 1].mean(),
            float(np.percentile(diffs, 2.5)),
            float(np.percentile(diffs, 97.5)))


def acc(rows: list[dict], cond: str) -> tuple[float, int]:
    rs = [r for r in rows if r["condition"] == cond and r.get("pred") is not None]
    if not rs:
        return float("nan"), 0
    return sum(r["correct"] for r in rs) / len(rs), len(rs)


def avg_tokens(rows: list[dict], cond: str) -> float:
    rs = [r for r in rows if r["condition"] == cond and r.get("pred") is not None]
    if not rs:
        return float("nan")
    return sum(r.get("tokens", 0) for r in rs) / len(rs)


def analyze_dataset(dataset: str, seeds: list[int]):
    print(f"\n{'='*70}\n{dataset.upper()}\n{'='*70}")
    all_rows: list[dict] = []
    per_seed_acc = defaultdict(list)  # cond -> [acc per seed]
    for s in seeds:
        rows = load_seed(dataset, s)
        if not rows:
            print(f"  [seed {s}] no data")
            continue
        all_rows.extend(rows)
        line = f"  seed {s}: "
        for cond in ["closed_book", "naive_all", "adaptive"]:
            a, n = acc(rows, cond)
            per_seed_acc[cond].append(a)
            line += f"{cond}={a:.3f}(n={n}) "
        print(line)

    if not all_rows:
        return

    print("\n  POOLED across seeds:")
    for cond in ["closed_book", "naive_all", "adaptive"]:
        a, n = acc(all_rows, cond)
        tok = avg_tokens(all_rows, cond)
        arr = per_seed_acc[cond]
        sd = float(np.std(arr)) if len(arr) > 1 else 0.0
        print(f"    {cond:12s} acc={a:.3f}  n={n:3d}  seed_sd={sd:.3f}  avg_tokens={tok:6.0f}")

    rowmap = index_by_qid(all_rows)
    for a, b in [("adaptive", "closed_book"), ("adaptive", "naive_all")]:
        pairs = paired(rowmap, a, b)
        bcnt, ccnt, p = mcnemar(pairs)
        d, lo, hi = bootstrap_diff(pairs)
        verdict = ("adaptive BETTER" if p < 0.05 and d > 0 else
                   "adaptive WORSE" if p < 0.05 and d < 0 else
                   "no sig. difference (equivalent)")
        print(f"\n  {a} vs {b}  (paired n={len(pairs)}):")
        print(f"    McNemar discordant b={bcnt} c={ccnt}  p={p:.4f}")
        print(f"    acc diff={d:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  -> {verdict}")

    # token savings vs naive
    tok_ad = avg_tokens(all_rows, "adaptive")
    tok_nv = avg_tokens(all_rows, "naive_all")
    if tok_nv and not math.isnan(tok_nv) and tok_nv > 0:
        print(f"\n  Token cost: adaptive {tok_ad:.0f} vs naive {tok_nv:.0f} "
              f"= {100*tok_ad/tok_nv:.1f}% of naive ({tok_nv/max(tok_ad,1):.1f}x cheaper)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["medqa", "pubmedqa"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    args = ap.parse_args()
    for ds in args.datasets:
        analyze_dataset(ds, args.seeds)


if __name__ == "__main__":
    main()
