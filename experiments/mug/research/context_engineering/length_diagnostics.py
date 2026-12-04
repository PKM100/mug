"""Round-10 fix #2: length diagnostics for the poison sweep (NO new LLM calls).

Reconstructs the deterministic pools for the original (_4om) and length-matched (_4om_lm)
sweeps and reports, for gold support chunks vs. distractors:
  - full summary stats (mean/median/std/IQR/min/max) BEFORE and AFTER truncation,
  - the correlation between pool length (mean/total) and the poison rate rho, before and
    after matching (does length still covary with rho once matched?),
  - per-rate r(movement, delta) with bootstrap CIs for the length-matched sweep,
so the paper can substantiate that truncation makes length roughly constant across rho and
that the sign-crossing law survives with CIs.

Run:  .venv/bin/python3 -m research.context_engineering.length_diagnostics --seeds 1 2 3
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np

from research.context_engineering.data import CorpusIndex
from research.context_engineering.poison_sweep import (
    RESULTS_DIR, RHOS, POOL_K, support_chunks, _raw_contexts,
)
from research.context_engineering.poison_sweep_lenmatched import length_match
from research.context_engineering.pubmedqa_study import load_pubmedqa


def _wc(s: str) -> int:
    return len(s.split())


def _stats(xs: list[int]) -> dict:
    a = np.array(xs, dtype=float)
    return {
        "n": len(a), "mean": float(a.mean()), "median": float(np.median(a)),
        "std": float(a.std()), "iqr": float(np.percentile(a, 75) - np.percentile(a, 25)),
        "min": float(a.min()), "max": float(a.max()),
    }


def _fmt(name: str, s: dict) -> str:
    return (f"  {name:<26} n={s['n']:<5} mean={s['mean']:6.1f}  med={s['median']:5.1f}  "
            f"std={s['std']:5.1f}  IQR={s['iqr']:5.1f}  min={s['min']:4.0f}  max={s['max']:5.0f}")


def _pearson(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs); syy = sum((y - my) ** 2 for y in ys)
    return sxy / math.sqrt(sxx * syy) if sxx and syy else float("nan")


def collect_lengths(seeds, index):
    """Per-question gold-chunk and distractor word counts, full-length and truncated."""
    ctx_map = _raw_contexts()
    gold, dis_full, dis_matched = [], [], []
    # pool-level length vs rho: for each (q, rho) record mean pool word count
    poolrows_full, poolrows_matched = [], []
    for seed in seeds:
        qs = load_pubmedqa(100, seed)
        for qi, q in enumerate(qs):
            support = support_chunks(ctx_map.get(q["qid"], [q["gold_context"]]), POOL_K)
            dd = index.search(q["question"], k=POOL_K + 4)[:POOL_K]
            dd_full = [d["content"] for d in dd]
            dd_lm = [d["content"] for d in length_match(dd, support)]
            gold += [_wc(s) for s in support]
            dis_full += [_wc(d) for d in dd_full]
            dis_matched += [_wc(d) for d in dd_lm]
            for rho in RHOS:
                d = round(rho * POOL_K)
                pf = support[:POOL_K - d] + dd_full[:d]
                pm = support[:POOL_K - d] + dd_lm[:d]
                poolrows_full.append((rho, float(np.mean([_wc(x) for x in pf]))))
                poolrows_matched.append((rho, float(np.mean([_wc(x) for x in pm]))))
    return gold, dis_full, dis_matched, poolrows_full, poolrows_matched


def per_rate_ci(tag, seeds, boot=2000, seed0=0):
    """Per-rho r(movement, delta) with bootstrap CIs for a sweep tag."""
    rows = []
    for s in seeds:
        p = RESULTS_DIR / f"poison_pubmedqa{tag}_s{s}.jsonl"
        if p.exists():
            rows += [json.loads(l) for l in open(p) if l.strip()]
    rng = random.Random(seed0)
    out = []
    for rho in RHOS:
        rr = [x for x in rows if x["rho"] == rho]
        m = [x["movement"] for x in rr]; d = [x["delta"] for x in rr]
        r = _pearson(m, d)
        boots = []
        n = len(rr)
        for _ in range(boot):
            idx = [rng.randrange(n) for _ in range(n)]
            bm = [m[i] for i in idx]; bd = [d[i] for i in idx]
            rb = _pearson(bm, bd)
            if not math.isnan(rb):
                boots.append(rb)
        boots.sort()
        lo = boots[int(0.025 * len(boots))]; hi = boots[int(0.975 * len(boots))]
        out.append((rho, n, r, lo, hi))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    args = ap.parse_args()

    print("[LEN] loading corpus index ...")
    index = CorpusIndex().build()
    gold, dis_full, dis_matched, pf, pm = collect_lengths(args.seeds, index)

    out = RESULTS_DIR.parent.parent / "ce_paper" / "reviews" / "round10" / "length_diagnostics.txt"
    lines = []
    def emit(s=""):
        print(s); lines.append(s)

    emit("POISON-SWEEP LENGTH DIAGNOSTICS (PubMedQA, K=4; NO new LLM calls)")
    emit(f"seeds={args.seeds}  (word counts)\n")
    emit("Passage-level word counts:")
    emit(_fmt("gold support chunks", _stats(gold)))
    emit(_fmt("distractors (original)", _stats(dis_full)))
    emit(_fmt("distractors (length-matched)", _stats(dis_matched)))
    emit("")

    # pool mean-length vs rho correlation
    rf = _pearson([x[0] for x in pf], [x[1] for x in pf])
    rm = _pearson([x[0] for x in pm], [x[1] for x in pm])
    emit("Pool mean word-count vs. rho (does length still covary with the poison rate?):")
    emit(f"  original sweep     Pearson(pool_mean_len, rho) = {rf:+.3f}")
    emit(f"  length-matched     Pearson(pool_mean_len, rho) = {rm:+.3f}")
    emit("  per-rho pool mean word-count:")
    for lbl, rows in [("original", pf), ("matched ", pm)]:
        by = {r: [] for r in RHOS}
        for rho, wc in rows:
            by[rho].append(wc)
        s = "  ".join(f"rho={r:.2f}:{np.mean(by[r]):5.1f}" for r in RHOS)
        emit(f"    {lbl}: {s}")
    emit("")

    emit("Per-rate r(movement, delta) with 95% bootstrap CI (length-matched sweep):")
    emit(f"  {'rho':>5} {'n':>5} {'r':>8}   95% CI")
    for rho, n, r, lo, hi in per_rate_ci("_4om_lm", args.seeds):
        emit(f"  {rho:>5.2f} {n:>5} {r:>+8.3f}   [{lo:+.3f}, {hi:+.3f}]")
    emit("")
    emit("For comparison, original full-length sweep per-rate r + CI:")
    emit(f"  {'rho':>5} {'n':>5} {'r':>8}   95% CI")
    for rho, n, r, lo, hi in per_rate_ci("_4om", args.seeds):
        emit(f"  {rho:>5.2f} {n:>5} {r:>+8.3f}   [{lo:+.3f}, {hi:+.3f}]")

    out.write_text("\n".join(lines) + "\n")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
