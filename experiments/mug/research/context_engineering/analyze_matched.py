"""Analyze the matched-pool control (roadmap #3).

For each condition, pools per-question rows across seeds and reports:
  * naive vs closed-book accuracy (regime indicator)
  * signed correlation r(movement, benefit), benefit = na_correct - cb_correct
  * benefit within movement bins

Compares the two SWAPPED pools against their native baselines:
  medqa  (native, adverse)        vs  medqa_gold        (gold injected)
  pubmedqa (native, hungry)       vs  pubmedqa_nogold   (gold removed)

Native baselines are read from the existing logit-shift logs
(adaptive_{ds}_shift_4om_s{seed}.jsonl), matched-pool from
matched_{variant}_4om_s{seed}.jsonl.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

RESULTS_DIR = Path(__file__).parent / "results"


def _corr(mov, benefit):
    if np.std(mov) > 0 and np.std(benefit) > 0:
        return float(np.corrcoef(mov, benefit)[0, 1])
    return float("nan")


def load_native(ds: str, seeds) -> list[tuple[float, int, int]]:
    """From logit-shift logs: per-qid (movement, cb_correct, na_correct)."""
    rows = []
    for s in seeds:
        p = RESULTS_DIR / f"adaptive_{ds}_shift_4om_s{s}.jsonl"
        if not p.exists():
            continue
        by: dict[str, dict] = {}
        for line in open(p):
            r = json.loads(line)
            by.setdefault(r["qid"], {})[r["condition"]] = r
        for qid, conds in by.items():
            ad = conds.get("adaptive")
            cb = conds.get("closed_book")
            na = conds.get("naive_all")
            if not ad or ad.get("movement") is None:
                continue
            if not cb or not na or cb.get("pred") is None or na.get("pred") is None:
                continue
            rows.append((ad["movement"], int(cb["correct"]), int(na["correct"])))
    return rows


def load_matched(variant: str, seeds) -> list[tuple[float, int, int]]:
    rows = []
    for s in seeds:
        p = RESULTS_DIR / f"matched_{variant}_4om_s{s}.jsonl"
        if not p.exists():
            continue
        for line in open(p):
            r = json.loads(line)
            if r.get("cb_pred") is None or r.get("na_pred") is None:
                continue
            rows.append((r["movement"], int(r["cb_correct"]), int(r["na_correct"])))
    return rows


def report(name: str, rows: list[tuple[float, int, int]]):
    if not rows:
        print(f"\n{name}: NO DATA")
        return
    arr = np.array(rows, dtype=float)
    mov, cb, na = arr[:, 0], arr[:, 1], arr[:, 2]
    benefit = na - cb
    print(f"\n{name}: n={len(rows)}")
    print(f"  closed={cb.mean():.3f}  naive={na.mean():.3f}  "
          f"naive-closed={na.mean() - cb.mean():+.3f}  "
          f"(regime: {'HUNGRY' if na.mean() - cb.mean() > 0.02 else 'ADVERSE' if na.mean() - cb.mean() < -0.02 else 'NEUTRAL'})")
    print(f"  r(movement, benefit) = {_corr(mov, benefit):+.3f}")
    edges = [0.0, 0.05, 0.2, 0.5, 1.01]
    print(f"    {'movement bin':16s} {'n':>4s} {'closed':>7s} {'ctx':>7s} {'benefit':>8s}")
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (mov >= lo) & (mov < hi)
        if m.sum() == 0:
            continue
        print(f"    [{lo:.2f},{hi:.2f}){'':6s} {int(m.sum()):>4d} "
              f"{cb[m].mean():>7.3f} {na[m].mean():>7.3f} {na[m].mean() - cb[m].mean():>+8.3f}")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    args = ap.parse_args()
    seeds = args.seeds

    print("=" * 70)
    print("MATCHED-POOL CONTROL: does the sign track evidence quality, not dataset?")
    print(f"seeds={seeds}")
    print("=" * 70)

    print("\n### ADVERSE regime (MedQA): inject synthetic gold -> expect sign UP")
    report("MedQA native (no gold)", load_native("medqa", seeds))
    report("MedQA + synthetic gold", load_matched("medqa_gold", seeds))

    print("\n### HUNGRY regime (PubMedQA): remove gold -> expect sign DOWN")
    report("PubMedQA native (with gold)", load_native("pubmedqa", seeds))
    report("PubMedQA - gold removed", load_matched("pubmedqa_nogold", seeds))


if __name__ == "__main__":
    main()
