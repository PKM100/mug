"""Oracle-headroom analysis (round-3 review item #1, on EXISTING logs).

Reframes gate results from "matches best-fixed" to "recovers X% of the per-question
oracle headroom." For each (seed, qid) the per-question oracle is the *skyline*:
answer correctly iff EITHER admitting the full pool (naive) OR withholding it
(closed-book) would have been correct -- i.e. an omniscient regime-and-question
router. best-fixed is the better of the two single fixed policies pooled.

    headroom          = oracle_acc - best_fixed_acc      (points available)
    recovered_frac    = (gate_acc - best_fixed_acc) / headroom
    residual_regret   = oracle_acc - gate_acc            (points still on the table)

Every adaptive log carries closed_book / naive_all / adaptive rows per qid, so the
oracle is computed from the same evaluations the gate saw. Keyed by (seed, qid).
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

RES = Path(__file__).parent / "results"

# (label, filename-tag, seeds)
DEFAULT_GATES = [
    ("flip",          "flip_4om",     [1, 2, 3]),
    ("grounded",      "grounded_4om", [1, 2, 3, 4, 5, 6, 7, 8]),
    ("logit-shift",   "shift_4om",    [1, 2, 3]),
    ("flip_nofilter", "flipnf_4om",   [1, 2, 3]),
    ("eval_only",     "evalonly_4om", [1, 2, 3]),
    ("rand_trigger",  "randtrig_4om", [1, 2, 3]),
]


def load(dataset: str, tag: str, seeds: list[int]) -> dict[tuple[int, str], dict[str, int]]:
    """Return {(seed,qid): {cb,naive,adapt}} correctness, keyed by (seed,qid)."""
    out: dict[tuple[int, str], dict[str, int]] = defaultdict(dict)
    cond_key = {"closed_book": "cb", "naive_all": "naive", "adaptive": "adapt"}
    for s in seeds:
        f = RES / f"adaptive_{dataset}_{tag}_s{s}.jsonl"
        if not f.exists():
            continue
        for line in f.open():
            r = json.loads(line)
            k = cond_key.get(r["condition"])
            if k is None:
                continue
            out[(s, r["qid"])][k] = int(r["correct"])
    # keep only qids with all three conditions
    return {k: v for k, v in out.items() if {"cb", "naive", "adapt"} <= v.keys()}


def summarize(rows: dict[tuple[int, str], dict[str, int]]) -> dict[str, float]:
    n = len(rows)
    if n == 0:
        return {}
    cb = sum(v["cb"] for v in rows.values()) / n
    naive = sum(v["naive"] for v in rows.values()) / n
    adapt = sum(v["adapt"] for v in rows.values()) / n
    oracle = sum(max(v["cb"], v["naive"]) for v in rows.values()) / n
    best_fixed = max(cb, naive)
    best_name = "closed_book" if cb >= naive else "naive_all"
    headroom = oracle - best_fixed
    recovered = (adapt - best_fixed) / headroom if headroom > 1e-9 else float("nan")
    return {
        "n": n, "cb": cb, "naive": naive, "adapt": adapt, "oracle": oracle,
        "best_fixed": best_fixed, "best_name": best_name, "headroom": headroom,
        "recovered": recovered, "regret": oracle - adapt,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["medqa", "pubmedqa"])
    args = ap.parse_args()

    for ds in args.datasets:
        print("=" * 92)
        print(f"ORACLE-HEADROOM — {ds} (gpt-4o-mini)")
        print("=" * 92)
        # oracle/headroom are a property of the regime; report from the flip logs and
        # confirm the ceiling is stable across gate families.
        header = f"  {'gate':<14}{'n':>5}{'cb':>7}{'naive':>7}{'oracle':>8}{'best':>7}{'adapt':>7}{'headroom':>9}{'recovered':>10}{'regret':>8}"
        print(header)
        print("  " + "-" * (len(header) - 2))
        for label, tag, seeds in DEFAULT_GATES:
            rows = load(ds, tag, seeds)
            s = summarize(rows)
            if not s:
                print(f"  {label:<14}  (no data)")
                continue
            rec = "  n/a" if s["recovered"] != s["recovered"] else f"{s['recovered']*100:6.1f}%"
            print(f"  {label:<14}{s['n']:>5}{s['cb']:>7.3f}{s['naive']:>7.3f}"
                  f"{s['oracle']:>8.3f}{s['best_fixed']:>7.3f}{s['adapt']:>7.3f}"
                  f"{s['headroom']:>9.3f}{rec:>10}{s['regret']:>8.3f}")
        print(f"  (best-fixed = {'closed_book' if summarize(load(ds,'flip_4om',[1,2,3]))['best_name']=='closed_book' else 'naive_all'};"
              f" oracle = per-question skyline over the two fixed policies)")
        print()


if __name__ == "__main__":
    main()
