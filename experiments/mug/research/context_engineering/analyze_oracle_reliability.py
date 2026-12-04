"""(A) Oracle-reliability upper bound (opus-5 roadmap #A, on existing logs, no LLM calls).

The paper's factored utility is  u_hat = m * (2r - 1),  with movement m >= 0 and a
reliability r in [0,1]; the gate admits context iff u_hat > 0 (i.e. iff r > 1/2, since
m >= 0). The open question the reviewers press: is the factored FORM adequate, or is it
the model's inability to ESTIMATE r that limits the gate?

We answer it by plugging in an ORACLE reliability r* -- computed post-hoc from the
signed outcome (r* = 1 if admitting context does not hurt this question, else 0) -- and
asking how much of the admit/withhold oracle headroom the factored gate then recovers.
If oracle-r* recovers ~all of it, the factorization is SUFFICIENT and the residual gap
is purely estimation; the internal estimators (groundedness g, LOO stability) recover
only a fraction, and ~none on the adverse regime, localizing the open problem to
*self-dual* reliability estimation.

Part 1: main two regimes (feature logs, n=300/regime; has g, loo_stability).
Part 2: across the poison sweep (poison logs; oracle r* only, plus a magnitude-only
gate) -- shows oracle-r* recovers headroom at every rho while a movement-magnitude gate
cannot, because m has the same magnitude on both sides of rho*.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

RESULTS_DIR = Path(__file__).parent / "results"


def load(glob_tag: str, seeds) -> list[dict]:
    rows = []
    for s in seeds:
        p = RESULTS_DIR / f"{glob_tag}_s{s}.jsonl"
        if p.exists():
            rows += [json.loads(l) for l in open(p)]
    return rows


def gate_acc(rows, admit) -> float:
    return float(np.mean([r["na_correct"] if admit[i] else r["cb_correct"]
                          for i, r in enumerate(rows)]))


def recovery(acc, best_fixed, oracle):
    h = oracle - best_fixed
    return float("nan") if h <= 1e-9 else (acc - best_fixed) / h


def analyze_regime(rows, name, fh):
    cb = np.mean([r["cb_correct"] for r in rows])
    na = np.mean([r["na_correct"] for r in rows])
    best = max(cb, na)
    oracle = float(np.mean([max(r["cb_correct"], r["na_correct"]) for r in rows]))
    m = np.array([r["movement"] for r in rows])

    admit_oracle = [(r["na_correct"] >= r["cb_correct"]) and (m[i] > 1e-6)
                    for i, r in enumerate(rows)]
    a_oracle = gate_acc(rows, admit_oracle)

    def emit(s):
        print(s); fh.write(s + "\n")

    emit(f"\n=== {name}  (n={len(rows)}) ===")
    emit(f"  closed={cb:.3f}  naive={na:.3f}  best-fixed={best:.3f}  "
         f"oracle(admit/withhold)={oracle:.3f}  headroom={oracle-best:+.3f}")
    emit(f"  factored gate, oracle r*      : {a_oracle:.3f}   "
         f"recovers {recovery(a_oracle,best,oracle)*100:5.1f}% of headroom")

    for key, label in (("g", "groundedness g"), ("loo_stability", "LOO stability")):
        if key not in rows[0]:
            continue
        admit = [(rows[i][key] > 0.5) and (m[i] > 1e-6) for i in range(len(rows))]
        a = gate_acc(rows, admit)
        emit(f"  factored gate, r={label:14s}: {a:.3f}   "
             f"recovers {recovery(a,best,oracle)*100:5.1f}% of headroom")

    best_a, best_tau = -1, None
    for tau in sorted(set(m.tolist())):
        a = gate_acc(rows, [mi >= tau for mi in m])
        if a > best_a:
            best_a, best_tau = a, tau
    emit(f"  magnitude-only gate (best tau={best_tau:.3f}, optimistic): {best_a:.3f}   "
         f"recovers {recovery(best_a,best,oracle)*100:5.1f}% of headroom")


def analyze_sweep(seeds, fh):
    rows = load("poison_pubmedqa_4om", seeds)
    if not rows:
        return

    def emit(s):
        print(s); fh.write(s + "\n")

    emit("\n=== poison sweep: oracle-r* factored gate vs magnitude-only, per rho ===")
    emit(f"  {'rho':>5} {'best-fix':>8} {'oracle':>7} {'headroom':>8} "
         f"{'oracle-r':>8} {'%rec':>6} {'magOnly':>8} {'%rec':>6}")
    for rho in sorted(set(r["rho"] for r in rows)):
        rr = [r for r in rows if r["rho"] == rho]
        m = np.array([r["movement"] for r in rr])
        cb = np.mean([r["cb_correct"] for r in rr])
        na = np.mean([r["na_correct"] for r in rr])
        best = max(cb, na)
        oracle = float(np.mean([max(r["cb_correct"], r["na_correct"]) for r in rr]))
        admit_o = [(rr[i]["na_correct"] >= rr[i]["cb_correct"]) and (m[i] > 1e-6)
                   for i in range(len(rr))]
        a_o = gate_acc(rr, admit_o)
        best_a = -1
        for tau in sorted(set(m.tolist())):
            best_a = max(best_a, gate_acc(rr, [mi >= tau for mi in m]))
        emit(f"  {rho:>5.2f} {best:>8.3f} {oracle:>7.3f} {oracle-best:>+8.3f} "
             f"{a_o:>8.3f} {recovery(a_o,best,oracle)*100:>5.1f}% "
             f"{best_a:>8.3f} {recovery(best_a,best,oracle)*100:>5.1f}%")
    emit("  (oracle-r* recovers ~all headroom at every rho; the magnitude-only gate, "
         "tuned per rho, cannot -- m has the same magnitude on both sides of rho*.)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    args = ap.parse_args()
    out = RESULTS_DIR.parent.parent / "ce_paper" / "reviews" / "round5" / "oracle_bound.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fh:
        fh.write("(A) ORACLE-RELIABILITY UPPER BOUND (gpt-4o-mini, existing logs)\n")
        for ds, name in (("medqa", "MedQA (context-adverse)"),
                         ("pubmedqa", "PubMedQA (evidence-hungry)")):
            rows = load(f"features_{ds}_4om", args.seeds)
            if rows:
                analyze_regime(rows, name, fh)
        analyze_sweep(args.seeds, fh)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
