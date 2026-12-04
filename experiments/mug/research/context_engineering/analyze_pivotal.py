"""[P6] Pivotal-question re-analysis (opus-5 round-8 roadmap, existing logs, no LLM calls).

Only a minority of moved questions are PIVOTAL -- ones where admitting vs withholding context
actually changes correctness (na_correct != cb_correct): 18.5% / 41.3% / 31.2% of moved
questions on MedQA / PubMedQA / poison mixture. Sign errors on the ~60-80% NON-pivotal moved
questions are free (the outcome is identical either way), so a headline accuracy like MedQA's
0.871 is dominated by questions that do not matter. This module recomputes every estimator's
sign-accuracy ON THE PIVOTAL QUESTIONS ONLY, and further splits the pivotal set into:

  * pivotal-HELP  (r* = 1: context flips a wrong closed-book answer to right -> should ADMIT)
  * pivotal-HURT  (r* = 0: context flips a right closed-book answer to wrong -> should WITHHOLD)

The mechanistic point: an estimator that defaults to "admit" scores ~100% on pivotal-HELP and
~0% on pivotal-HURT -- it is SIGN-BLIND. Reporting per-subset accuracy shows that the paper's
negative is not "the estimator is a bit noisy" but "no available signal detects the context-
HURTS questions," which is exactly the half the factored gate needs. We report, for each
regime and estimator: overall moved accuracy, pivotal accuracy, the pivotal MAJORITY-class
rate (the trivial bar a constant predictor clears), and accuracy on the HELP and HURT halves.

Estimators: always-admit; unsupervised self-dual g and LOO-stability (threshold tuned on the
train fold); supervised L2-logistic and gradient-boost over the full feature vector -- all
under the same grouped-by-question out-of-fold protocol as analyze_supervised_reliability.

Run:
  .venv/bin/python3 -m research.context_engineering.analyze_pivotal --seeds 1 2 3 --repeats 20
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .analyze_supervised_reliability import (
    NAT_FEATS, arrays, gbm_factory, grouped_oof, load, lr_factory, unsup_oof,
)

RESULTS_DIR = Path(__file__).parent / "results"


def subset_accuracies(admit_moved, rstar_moved, piv_moved):
    """Given admit predictions and r* over MOVED questions plus a pivotal mask, return
    (pivotal-acc, help-acc, hurt-acc, n_help, n_hurt). help = pivotal & r*=1 (should admit);
    hurt = pivotal & r*=0 (should withhold)."""
    piv = piv_moved
    if piv.sum() == 0:
        return (float("nan"),) * 3 + (0, 0)
    pivotal_acc = float(np.mean(admit_moved[piv] == rstar_moved[piv]))
    help_m = piv & (rstar_moved == 1)
    hurt_m = piv & (rstar_moved == 0)
    help_acc = float(np.mean(admit_moved[help_m] == 1)) if help_m.sum() else float("nan")
    hurt_acc = float(np.mean(admit_moved[hurt_m] == 0)) if hurt_m.sum() else float("nan")
    return pivotal_acc, help_acc, hurt_acc, int(help_m.sum()), int(hurt_m.sum())


def oof_admit_over_repeats(rows, feats, factory, n_splits, repeats, base_seed):
    """Mean per-question admit RATE over repeats, on moved questions -> hard vote at 0.5.
    Returns admit_moved (bool over moved rows) and the moved mask into rows."""
    X, cb, na, m, qid, rstar = arrays(rows, feats)
    moved = m > 1e-6
    Xm, ym, gm = X[moved], rstar[moved], qid[moved]
    acc = np.zeros(len(ym))
    for rep in range(repeats):
        rng = np.random.default_rng(base_seed + rep)
        acc += grouped_oof(Xm, ym, gm, factory, n_splits, rng)
    admit_moved = (acc / repeats) >= 0.5
    return admit_moved, moved, cb, na, m, rstar


def unsup_admit_over_repeats(rows, key, n_splits, repeats, base_seed):
    X, cb, na, m, qid, rstar = arrays(rows, ["movement"])
    moved = m > 1e-6
    acc = np.zeros(int(moved.sum()))
    idx_moved = np.where(moved)[0]
    for rep in range(repeats):
        rng = np.random.default_rng(base_seed + rep)
        oof = unsup_oof(rows, key, qid, rstar, n_splits, rng, moved)  # full-length
        acc += (oof[idx_moved] == 1).astype(float)
    admit_moved = (acc / repeats) >= 0.5
    return admit_moved, moved, cb, na, m, rstar


def analyze_regime(name, rows, feats, n_splits, repeats, fh):
    def emit(s):
        print(s); fh.write(s + "\n")

    X, cb, na, m, qid, rstar = arrays(rows, feats)
    moved = m > 1e-6
    rstar_moved = rstar[moved]
    piv_moved = (cb != na)[moved]
    n_piv = int(piv_moved.sum())
    n_help = int((piv_moved & (rstar_moved == 1)).sum())
    n_hurt = int((piv_moved & (rstar_moved == 0)).sum())
    maj = max(n_help, n_hurt) / n_piv if n_piv else float("nan")

    emit(f"\n=== {name} ===")
    emit(f"  moved={int(moved.sum())}  pivotal={n_piv} ({n_piv/int(moved.sum())*100:.1f}% of moved)"
         f"  |  pivotal-HELP(r*=1)={n_help}  pivotal-HURT(r*=0)={n_hurt}"
         f"  |  pivotal majority-class rate={maj:.3f}")
    emit(f"  {'estimator':<26}{'movedAcc':>9}{'pivAcc':>8}{'HELPacc':>9}{'HURTacc':>9}"
         f"   (HURT = detect context-hurts = the sign test)")

    def row(label, admit_moved, overall_acc):
        pa, ha, hu, _, _ = subset_accuracies(admit_moved, rstar_moved, piv_moved)
        emit(f"  {label:<26}{overall_acc:>9.3f}{pa:>8.3f}{ha:>9.3f}{hu:>9.3f}")

    # always-admit
    aa = np.ones(int(moved.sum()), dtype=int)
    row("always-admit", aa, float(np.mean(aa == rstar_moved)))

    # unsupervised self-dual
    for key, lab in (("g", "unsup g (thresh)"), ("loo_stability", "unsup LOO (thresh)")):
        if key in rows[0]:
            am, mv, *_ = unsup_admit_over_repeats(rows, key, n_splits, repeats, 2000)
            row(lab, am.astype(int), float(np.mean(am.astype(int) == rstar_moved)))

    # supervised
    for fac, lab in ((lr_factory, "SUP logistic"), (gbm_factory, "SUP grad-boost")):
        am, mv, *_ = oof_admit_over_repeats(rows, feats, fac, n_splits, repeats, 1000)
        row(lab, am.astype(int), float(np.mean(am.astype(int) == rstar_moved)))

    emit("  READOUT: high movedAcc is carried by non-pivotal + the pivotal-HELP majority;"
         " HURTacc is the sign test (withhold when context hurts). Sign-blind estimators sit"
         " near HURTacc~0 while HELPacc~1.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=20)
    args = ap.parse_args()

    out = RESULTS_DIR.parent.parent / "ce_paper" / "reviews" / "round8" / "pivotal.txt"
    out.parent.mkdir(parents=True, exist_ok=True)

    med = load("features_medqa_4om", args.seeds)
    pub = load("features_pubmedqa_4om", args.seeds)
    poison = load("poison_pubmedqa_4om", args.seeds)

    with open(out, "w") as fh:
        fh.write("[P6] PIVOTAL-QUESTION RE-ANALYSIS (gpt-4o-mini, existing logs, grouped OOF)\n")
        fh.write("Sign errors on non-pivotal moved questions are free; the estimation problem"
                 " lives on the pivotal set, and its HURT half is the sign test.\n")
        if med:
            analyze_regime("MedQA (context-adverse)", med, NAT_FEATS, args.splits, args.repeats, fh)
        if pub:
            analyze_regime("PubMedQA (evidence-hungry)", pub, NAT_FEATS, args.splits, args.repeats, fh)
        if poison:
            analyze_regime("Poison mixture (all rho pooled)", poison, ["movement", "n_distract"],
                           args.splits, args.repeats, fh)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
