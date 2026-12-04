"""Analyze the C1 study: does Q (and each sub-term) predict QA accuracy?

Outputs:
  - Pearson/Spearman correlation of Q and each sub-term with correctness.
  - AUC of Q as a binary predictor of correctness.
  - A *learned* Q: logistic regression over the four sub-terms, evaluated with
    held-out cross-validated AUC, vs. baselines (token count, n_snippets).
  - Accuracy grouped by context 'kind' (sanity: clean top-k > polluted > none).
  - A calibration plot: accuracy vs. Q decile.

Run:
    .venv/bin/python3 -m research.context_engineering.analyze_c1 --dataset medqa
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

RESULTS_DIR = Path(__file__).parent / "results"
TERMS = ["term_sufficiency", "term_efficiency", "term_positional", "term_consistency"]


def load(dataset: str) -> pd.DataFrame:
    path = RESULTS_DIR / f"c1_{dataset}.jsonl"
    rows = [json.loads(l) for l in open(path)]
    return pd.DataFrame(rows)


def safe_auc(y, s) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def analyze(dataset: str) -> None:
    df = load(dataset)
    y = df["correct"].values
    n = len(df)
    base_acc = y.mean()
    print(f"\n=== C1 analysis: {dataset} ===")
    print(f"rows={n}  questions={df['qid'].nunique()}  overall_acc={base_acc:.3f}")

    # 1) univariate correlations with correctness
    print("\n-- correlation with correctness (point-biserial / Spearman) --")
    for col in ["Q"] + TERMS + ["tokens", "n_snippets"]:
        r_p, p_p = stats.pearsonr(df[col], y)
        r_s, p_s = stats.spearmanr(df[col], y)
        auc = safe_auc(y, df[col].values)
        print(f"  {col:20s} pearson={r_p:+.3f} (p={p_p:.1e})  spearman={r_s:+.3f}  auc={auc:.3f}")

    # 2) learned Q vs baselines, grouped CV by question (no leakage across variants)
    print("\n-- predictive AUC (GroupKFold by question) --")
    groups = df["qid"].values
    gkf = GroupKFold(n_splits=min(5, df["qid"].nunique()))

    def cv_auc(X: np.ndarray) -> float:
        aucs = []
        for tr, te in gkf.split(X, y, groups):
            if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
                continue
            clf = LogisticRegression(max_iter=1000)
            clf.fit(X[tr], y[tr])
            aucs.append(roc_auc_score(y[te], clf.predict_proba(X[te])[:, 1]))
        return float(np.mean(aucs)) if aucs else float("nan")

    feats = {
        "tokens_only": df[["tokens"]].values,
        "n_snippets_only": df[["n_snippets"]].values,
        "Q_only": df[["Q"]].values,
        "learned_Q(4 terms)": df[TERMS].values,
    }
    for name, X in feats.items():
        print(f"  {name:22s} cv_auc={cv_auc(X):.3f}")

    # learned weights (fit on all data, for interpretation)
    clf = LogisticRegression(max_iter=1000).fit(df[TERMS].values, y)
    print("\n-- learned term weights (logreg coef) --")
    for t, w in zip(TERMS, clf.coef_[0]):
        print(f"  {t:20s} {w:+.3f}")

    # 3) accuracy by context kind (sanity ordering)
    print("\n-- accuracy by context kind --")
    g = df.groupby("kind").agg(acc=("correct", "mean"), n=("correct", "size"), Q=("Q", "mean")).sort_values("Q")
    for kind, row in g.iterrows():
        print(f"  {kind:18s} n={int(row['n']):3d}  Q={row['Q']:.3f}  acc={row['acc']:.3f}")

    # 4) calibration: accuracy by Q decile
    print("\n-- accuracy by Q decile --")
    df = df.copy()
    try:
        df["Qbin"] = pd.qcut(df["Q"], 10, duplicates="drop")
        cal = df.groupby("Qbin", observed=True)["correct"].agg(["mean", "size"])
        for b, row in cal.iterrows():
            print(f"  Q in {str(b):28s} acc={row['mean']:.3f}  n={int(row['size'])}")
    except Exception as e:  # noqa: BLE001
        print(f"  (could not bin Q: {e})")

    _plot(df, dataset)


def _plot(df: pd.DataFrame, dataset: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    # calibration
    try:
        df = df.copy()
        df["Qdec"] = pd.qcut(df["Q"], 10, duplicates="drop", labels=False)
        cal = df.groupby("Qdec")["correct"].mean()
        axes[0].plot(cal.index, cal.values, "o-", color="#0B5C63")
        axes[0].set_xlabel("Q decile (low -> high)")
        axes[0].set_ylabel("QA accuracy")
        axes[0].set_title(f"Q predicts accuracy ({dataset})")
        axes[0].grid(alpha=0.3)
    except Exception:
        pass
    # accuracy by kind
    g = df.groupby("kind")["correct"].mean().sort_values()
    axes[1].barh(range(len(g)), g.values, color="#0B5C63")
    axes[1].set_yticks(range(len(g)))
    axes[1].set_yticklabels(g.index, fontsize=8)
    axes[1].set_xlabel("QA accuracy")
    axes[1].set_title("Accuracy by context kind")
    fig.tight_layout()
    out = RESULTS_DIR / f"c1_{dataset}.png"
    fig.savefig(out, dpi=130)
    print(f"\n[plot] {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="medqa")
    args = ap.parse_args()
    analyze(args.dataset)


if __name__ == "__main__":
    main()
