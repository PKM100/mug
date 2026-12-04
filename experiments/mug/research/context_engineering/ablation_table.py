"""Unified gate ablation table: verbalized vs self-consistency vs answer-flip.

For each gate and dataset (seed 1, n=100) reports adaptive accuracy, the fixed
baselines (closed_book, naive_all), average context tokens, and LLM
calls/question (the cost axis). The headline column is whether the gate's
adaptive policy MATCHES the best fixed heuristic on BOTH regimes.

Files (all seed 1, n=100):
    verbalized      -> adaptive_{ds}_s1.jsonl
    consistency     -> adaptive_{ds}_sc_s1.jsonl
    flip            -> adaptive_{ds}_flip_s1.jsonl

Run:
    .venv/bin/python3 -m research.context_engineering.ablation_table
"""
from __future__ import annotations

import json
from pathlib import Path

RESULTS_DIR = Path(__file__).parent / "results"

GATES = [
    ("verbalized", ""),
    ("consistency", "_sc"),
    ("flip", "_flip"),
]
DATASETS = ["medqa", "pubmedqa"]

# Fallback calls/question by adaptive mode when the 'calls' field is absent
# (older runs). verbalized/flip: 1 closed-book probe (+1 full on some paths)
# + 1 evaluator + 1 re-answer. flip always does cb + full = 2, then +2 on flip.
FLIP_MODE_CALLS = {"closed_book": 2, "flip_filtered": 4, "flip_full": 4}


def load(ds: str, suffix: str) -> list[dict]:
    p = RESULTS_DIR / f"adaptive_{ds}{suffix}_s1.jsonl"
    if not p.exists():
        return []
    return [json.loads(l) for l in open(p)]


def acc(rows, cond):
    rs = [r for r in rows if r["condition"] == cond and r.get("pred") is not None]
    if not rs:
        return None, 0
    return sum(r["correct"] for r in rs) / len(rs), len(rs)


def avg(rows, cond, key, mode_fallback=None):
    rs = [r for r in rows if r["condition"] == cond and r.get("pred") is not None]
    if not rs:
        return None
    vals = []
    for r in rs:
        if key in r and r[key] is not None:
            vals.append(r[key])
        elif mode_fallback:
            vals.append(mode_fallback.get(r.get("mode"), float("nan")))
    return sum(vals) / len(vals) if vals else None


def fmt(x, nd=3):
    return "  -  " if x is None else f"{x:.{nd}f}"


def main():
    # gather per-gate/dataset
    rows_cache = {(g, ds): load(ds, suf) for g, suf in GATES for ds in DATASETS}

    # baselines (same across gates for a given dataset; take from flip file which is full n=100)
    print("\n" + "=" * 100)
    print("GATE ABLATION  (seed 1, n=100/dataset).  Baselines: closed_book, naive_all.")
    print("=" * 100)
    hdr = f"{'gate':13s} {'dataset':9s} | {'closed':7s} {'naive':7s} {'ADAPT':7s} | {'ctx_tok':8s} {'calls/q':8s} | matches_best?"
    print(hdr)
    print("-" * 100)

    summary = {}  # gate -> list of (matches_best bool)
    for g, suf in GATES:
        for ds in DATASETS:
            rows = rows_cache[(g, ds)]
            if not rows:
                print(f"{g:13s} {ds:9s} | (no data)")
                continue
            cb, _ = acc(rows, "closed_book")
            na, _ = acc(rows, "naive_all")
            ad, n = acc(rows, "adaptive")
            tok = avg(rows, "adaptive", "tokens")
            fallback = FLIP_MODE_CALLS if g == "flip" else None
            calls = avg(rows, "adaptive", "calls", mode_fallback=fallback)
            best = max(x for x in [cb, na] if x is not None)
            # "matches best" = adaptive within 1.5 pts of best fixed (directional; sig tested separately)
            matches = ad is not None and ad >= best - 0.015
            summary.setdefault(g, []).append(matches)
            flag = "YES" if matches else "no"
            print(f"{g:13s} {ds:9s} | {fmt(cb)} {fmt(na)} {fmt(ad)} | "
                  f"{fmt(tok,0):>8s} {fmt(calls,2):>8s} | {flag}")
        print("-" * 100)

    print("\nVERDICT (matches best fixed on BOTH regimes):")
    for g, _ in GATES:
        flags = summary.get(g, [])
        both = len(flags) == len(DATASETS) and all(flags)
        print(f"  {g:13s} -> {'*** WINS BOTH ***' if both else 'fails (loses on >=1 regime)'}")


if __name__ == "__main__":
    main()
