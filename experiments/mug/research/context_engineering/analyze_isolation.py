"""Analyze the flip-vs-filter isolation ablation (reviewer request).

The flip gate = movement TRIGGER + evaluator FILTER. To isolate each component we
run three variants on gpt-4o-mini (seeds 1-3, both regimes):

  flip           trigger + filter        (the real gate)
  flip_nofilter  trigger only            (on flip, admit the FULL pool, no filter)
  eval_only      filter only             (always filter+answer, no trigger)
  rand_trigger   random trigger + filter (fire at the flip rate on RANDOM questions)

Contrasts (paired McNemar, seed-keyed by (seed,qid)):
  flip vs flip_nofilter  -> value of the FILTER given the trigger
  flip vs eval_only      -> value of the TRIGGER given the filter
  flip vs rand_trigger   -> value of the movement SIGNAL vs equal-rate random exposure

Run: .venv/bin/python3 -m research.context_engineering.analyze_isolation --seeds 1 2 3
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

RESULTS_DIR = Path(__file__).parent / "results"
DATASETS = ["medqa", "pubmedqa"]
VARIANTS = [("flip", "_flip"), ("flip_nofilter", "_flipnf"),
            ("eval_only", "_evalonly"), ("rand_trigger", "_randtrig")]


def load_all(ds, suf, seeds):
    out = []
    for s in seeds:
        p = RESULTS_DIR / f"adaptive_{ds}{suf}_4om_s{s}.jsonl"
        if not p.exists():
            continue
        for l in open(p):
            r = json.loads(l)
            r["_seed"] = s
            out.append(r)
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


def paired_adaptive(rows_a, rows_b):
    """Pair adaptive predictions across two variant runs by (seed,qid)."""
    def index(rows):
        d = {}
        for r in rows:
            if r["condition"] == "adaptive" and r.get("pred") is not None:
                d[(r["_seed"], r["qid"])] = r["correct"]
        return d
    ia, ib = index(rows_a), index(rows_b)
    keys = set(ia) & set(ib)
    return [(ia[k], ib[k]) for k in keys]


def paired_vs_fixed(rows, best_cond):
    by = defaultdict(dict)
    for r in rows:
        by[(r["_seed"], r["qid"])][r["condition"]] = r
    out = []
    for _, c in by.items():
        a, b = c.get("adaptive"), c.get(best_cond)
        if a and b and a.get("pred") is not None and b.get("pred") is not None:
            out.append((a["correct"], b["correct"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    args = ap.parse_args()
    seeds = args.seeds

    for ds in DATASETS:
        print("=" * 92)
        print(f"ISOLATION ABLATION — {ds} (gpt-4o-mini, seeds {seeds})")
        print("=" * 92)
        data = {name: load_all(ds, suf, seeds) for name, suf in VARIANTS}
        flip_rows = data["flip"]
        if not flip_rows:
            print("  (no flip baseline)"); continue
        cb, _ = acc(flip_rows, "closed_book")
        na, _ = acc(flip_rows, "naive_all")
        best_cond = "closed_book" if (cb or 0) >= (na or 0) else "naive_all"
        best = max(v for v in [cb, na] if v is not None)
        print(f"  fixed: closed={cb:.3f} naive={na:.3f}  best={best_cond} ({best:.3f})")
        print(f"  {'variant':14s} {'adapt':>6s} {'n':>4s} {'tok':>5s} {'calls':>5s} {'in_tok':>7s} | "
              f"vs flip (b,c,p)")
        print("-" * 92)
        for name, suf in VARIANTS:
            rows = data[name]
            if not rows:
                print(f"  {name:14s} (no data)"); continue
            ad, n = acc(rows, "adaptive")
            tok = avg(rows, "adaptive", "tokens")
            calls = avg(rows, "adaptive", "calls")
            intok = avg(rows, "adaptive", "in_tokens")
            if name == "flip":
                cmp = "  (reference)"
            else:
                b, c, p = mcnemar(paired_adaptive(flip_rows, rows))
                cmp = f"  b={b} c={c} p={p:.3f}"
            f = lambda x, nd=3: "  -  " if x is None else f"{x:.{nd}f}"
            print(f"  {name:14s} {f(ad):>6s} {n:>4d} {f(tok,0):>5s} {f(calls,2):>5s} "
                  f"{f(intok,0):>7s} |{cmp}")
        # each variant vs its own best-fixed
        print("  --- each variant vs best-fixed (paired McNemar) ---")
        for name, suf in VARIANTS:
            rows = data[name]
            if not rows:
                continue
            b, c, p = mcnemar(paired_vs_fixed(rows, best_cond))
            ad, _ = acc(rows, "adaptive")
            gap = (ad - best) if ad is not None else float("nan")
            print(f"    {name:14s} adapt {ad:.3f} vs {best_cond} {best:.3f}  "
                  f"gap {gap:+.3f}  (b={b},c={c},p={p:.3f})")
        print()


if __name__ == "__main__":
    main()
