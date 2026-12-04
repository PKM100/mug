"""Learned signed-utility gate: train + evaluate (roadmap #5).

Tests two claims:
  (1) A single-pass learned gate that predicts signed delta-correct can match/beat
      fixed policies AND the cheap movement gate on BOTH regimes simultaneously
      (the two-regime test), and reliability features are what make that possible.
  (2) The factored parameterization  u_hat = movement * (2*reliability - 1)
      (the paper's influence x reliability hypothesis) is competitive with an
      unrestricted learned model -- i.e. the factorization is not just a description
      but an adequate functional form.

Evaluation is GroupKFold(5) grouped by qid (no question leaks across folds/seeds).
One gate is trained on BOTH regimes pooled; accuracy is reported per regime.
A question's gated accuracy = na_correct if the gate ADMITS else cb_correct.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

RESULTS_DIR = Path(__file__).parent / "results"

FEATSETS = {
    "influence":        ["movement", "agree"],
    "+confidence":      ["movement", "agree", "cb_maxprob", "ctx_maxprob", "cb_entropy", "ctx_entropy"],
    "+relevance":       ["movement", "agree", "cb_maxprob", "ctx_maxprob", "cb_entropy", "ctx_entropy", "top_score"],
    "+reliability(self)": ["movement", "agree", "cb_maxprob", "ctx_maxprob", "cb_entropy", "ctx_entropy", "top_score", "g"],
    "full(+LOO)":       ["movement", "agree", "cb_maxprob", "ctx_maxprob", "cb_entropy", "ctx_entropy", "top_score", "g", "loo_stability", "loo_robust"],
}


def load_rows(seeds) -> list[dict]:
    rows = []
    for ds in ("medqa", "pubmedqa"):
        for s in seeds:
            p = RESULTS_DIR / f"features_{ds}_4om_s{s}.jsonl"
            if not p.exists():
                continue
            for line in open(p):
                rows.append(json.loads(line))
    return rows


def gated_acc_by_regime(rows, admit_mask):
    """admit_mask: bool array aligned to rows. Returns dict regime->acc."""
    out = {}
    for ds in ("medqa", "pubmedqa"):
        idx = [i for i, r in enumerate(rows) if r["dataset"] == ds]
        if not idx:
            continue
        correct = 0
        for i in idx:
            r = rows[i]
            correct += r["na_correct"] if admit_mask[i] else r["cb_correct"]
        out[ds] = correct / len(idx)
    return out


def fixed_and_reference(rows):
    print("\n--- Reference policies (per regime) ---")
    for ds in ("medqa", "pubmedqa"):
        idx = [i for i, r in enumerate(rows) if r["dataset"] == ds]
        cb = np.mean([rows[i]["cb_correct"] for i in idx])
        na = np.mean([rows[i]["na_correct"] for i in idx])
        best = max(cb, na)
        # movement gate tau=0.15
        mv = np.array([1 if rows[i]["movement"] >= 0.15 else 0 for i in idx])
        mv_acc = np.mean([rows[i]["na_correct"] if mv[j] else rows[i]["cb_correct"]
                          for j, i in enumerate(idx)])
        # oracle admit-or-withhold
        orc = np.mean([max(rows[i]["cb_correct"], rows[i]["na_correct"]) for i in idx])
        nmoved = sum(1 for i in idx if rows[i]["cb_correct"] != rows[i]["na_correct"] or rows[i]["movement"] >= 0.15)
        print(f"  {ds:9s} n={len(idx)}  closed={cb:.3f} naive={na:.3f} best-fixed={best:.3f} "
              f"movement-gate={mv_acc:.3f}  oracle={orc:.3f}")


def eval_learned(rows, feats, seeds, seed_rng=0):
    X = np.array([[r[f] for f in feats] for r in rows], dtype=float)
    y = np.array([r["delta"] for r in rows], dtype=float)  # {-1,0,+1}
    groups = np.array([r["qid"] for r in rows])
    gkf = GroupKFold(n_splits=5)
    admit = np.zeros(len(rows), dtype=bool)
    for tr, te in gkf.split(X, y, groups):
        model = GradientBoostingRegressor(random_state=seed_rng, n_estimators=200,
                                          max_depth=2, learning_rate=0.05)
        model.fit(X[tr], y[tr])
        pred = model.predict(X[te])
        admit[te] = pred > 0.0  # admit context iff predicted signed utility > 0
    return gated_acc_by_regime(rows, admit), admit


def eval_factored(rows, reliability_key, seeds, tau=0.0):
    """u_hat = movement * (2*r - 1); admit iff u_hat > tau. No training (parameter-free
    form); r in [0,1]. Uses GroupKFold only to pick tau fairly if tau tuned -- here tau=0
    is fixed so no fitting needed."""
    admit = np.zeros(len(rows), dtype=bool)
    for i, r in enumerate(rows):
        rel = r[reliability_key]
        u = r["movement"] * (2 * rel - 1)
        admit[i] = u > tau
    return gated_acc_by_regime(rows, admit), admit


def two_regime_score(acc: dict, best_fixed: dict) -> float:
    """min over regimes of (gate - best_fixed): a gate passes the two-regime test iff >= ~0."""
    return min(acc[ds] - best_fixed[ds] for ds in acc)


def eval_learned_folds(rows, feats, best_fixed, seed_rng=0):
    """Per-fold two-regime min-delta, for fold-level variance / CI (F3)."""
    X = np.array([[r[f] for f in feats] for r in rows], dtype=float)
    y = np.array([r["delta"] for r in rows], dtype=float)
    groups = np.array([r["qid"] for r in rows])
    ds_arr = np.array([r["dataset"] for r in rows])
    gkf = GroupKFold(n_splits=5)
    fold_min = []
    for tr, te in gkf.split(X, y, groups):
        model = GradientBoostingRegressor(random_state=seed_rng, n_estimators=200,
                                          max_depth=2, learning_rate=0.05)
        model.fit(X[tr], y[tr])
        pred = model.predict(X[te])
        admit = pred > 0.0
        deltas = []
        for ds in ("medqa", "pubmedqa"):
            sel = [j for j, i in enumerate(te) if ds_arr[i] == ds]
            if not sel:
                continue
            acc = np.mean([(rows[te[j]]["na_correct"] if admit[j] else rows[te[j]]["cb_correct"])
                           for j in sel])
            deltas.append(acc - best_fixed[ds])
        if deltas:
            fold_min.append(min(deltas))
    arr = np.array(fold_min)
    return arr.mean(), arr.std(ddof=1) if len(arr) > 1 else 0.0, arr


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    args = ap.parse_args()
    rows = load_rows(args.seeds)
    if not rows:
        raise SystemExit("no feature rows found")
    print("=" * 74)
    print(f"LEARNED SIGNED-UTILITY GATE  (n={len(rows)} pooled, seeds={args.seeds})")
    print("=" * 74)

    best_fixed = {}
    for ds in ("medqa", "pubmedqa"):
        idx = [i for i, r in enumerate(rows) if r["dataset"] == ds]
        best_fixed[ds] = max(np.mean([rows[i]["cb_correct"] for i in idx]),
                             np.mean([rows[i]["na_correct"] for i in idx]))
    fixed_and_reference(rows)

    print("\n--- Learned gate (GroupKFold=5 by qid), gated accuracy per regime ---")
    print(f"  {'feature set':22s} {'MedQA':>7s} {'PubMedQA':>9s} {'two-regime min-delta':>22s}")
    for name, feats in FEATSETS.items():
        acc, _ = eval_learned(rows, feats, args.seeds)
        trs = two_regime_score(acc, best_fixed)
        m, sd, _ = eval_learned_folds(rows, feats, best_fixed)
        print(f"  {name:22s} {acc['medqa']:>7.3f} {acc['pubmedqa']:>9.3f} {trs:>+22.3f}"
              f"   fold min-delta {m:+.3f}±{sd:.3f} (n=5 folds)")

    print("\n--- Factored form  u_hat = movement*(2r-1),  admit iff u_hat>0 ---")
    for rk in ("g", "loo_stability"):
        acc, _ = eval_factored(rows, rk, args.seeds)
        trs = two_regime_score(acc, best_fixed)
        print(f"  factored(r={rk:14s}) {acc['medqa']:>7.3f} {acc['pubmedqa']:>9.3f} {trs:>+22.3f}")

    print(f"\n  best-fixed reference:   MedQA={best_fixed['medqa']:.3f}  PubMedQA={best_fixed['pubmedqa']:.3f}")
    print("  (two-regime min-delta >= 0 means the gate matches/beats best-fixed on BOTH regimes)")


if __name__ == "__main__":
    main()
