"""Analyze the PubMedQA evaluator experiment."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS_DIR = Path(__file__).parent / "results"
ORDER = ["closed_book", "gold_only", "naive_all", "evaluator_rel", "evaluator_mu"]


def analyze() -> None:
    path = RESULTS_DIR / "pubmedqa.jsonl"
    df = pd.DataFrame(json.loads(l) for l in open(path))
    df = df[df["pred"].notna()].copy()
    print(f"\n=== PubMedQA evaluator experiment ===")
    print(f"rows={len(df)}  questions={df['qid'].nunique()}")

    print("\n-- accuracy & cost by condition --")
    conds = [c for c in ORDER if c in set(df["condition"])]
    g = df.groupby("condition")
    tab = {}
    for c in conds:
        sub = g.get_group(c)
        tab[c] = {"acc": sub["correct"].mean(), "tokens": sub["tokens"].mean(), "n": len(sub)}
        print(f"  {c:16s} acc={tab[c]['acc']:.3f}  avg_tokens={tab[c]['tokens']:6.0f}  n={tab[c]['n']}")

    # headline comparisons
    def acc(c):
        return tab[c]["acc"] if c in tab else float("nan")

    print("\n-- headline deltas --")
    print(f"  gold_only - closed_book (headroom)      : {acc('gold_only')-acc('closed_book'):+.3f}")
    print(f"  naive_all - closed_book (naive RAG harm): {acc('naive_all')-acc('closed_book'):+.3f}")
    print(f"  evaluator_mu - naive_all (agent gain)   : {acc('evaluator_mu')-acc('naive_all'):+.3f}")
    print(f"  evaluator_mu - closed_book (net effect) : {acc('evaluator_mu')-acc('closed_book'):+.3f}")
    if "evaluator_rel" in tab:
        print(f"  evaluator_mu - evaluator_rel (objective): {acc('evaluator_mu')-acc('evaluator_rel'):+.3f}")

    # evaluator behavior
    print("\n-- evaluator behavior (filtering quality) --")
    for c in ("evaluator_mu", "evaluator_rel"):
        if c not in set(df["condition"]):
            continue
        sub = g.get_group(c)
        print(
            f"  {c:14s} kept_gold_rate={sub['kept_gold'].mean():.2f}  "
            f"avg_kept={sub['n_kept'].mean():.2f}  gate_open_rate={sub['gate'].mean():.2f}  "
            f"avg_tokens={sub['tokens'].mean():.0f}"
        )

    # paired McNemar-style: on questions where naive_all was WRONG, did evaluator_mu fix?
    piv = df.pivot_table(index="qid", columns="condition", values="correct", aggfunc="first")
    if {"naive_all", "evaluator_mu", "closed_book"}.issubset(piv.columns):
        naive_wrong = piv[piv["naive_all"] == 0]
        fixed = int((naive_wrong["evaluator_mu"] == 1).sum())
        print(f"\n  naive_all wrong: {len(naive_wrong)} ; evaluator_mu fixed {fixed}")
        cb_wrong = piv[piv["closed_book"] == 0]
        rescued = int((cb_wrong["evaluator_mu"] == 1).sum())
        print(f"  closed_book wrong: {len(cb_wrong)} ; evaluator_mu rescued {rescued}")

    _plot(tab, conds)


def _plot(tab: dict, conds: list) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    accs = [tab[c]["acc"] for c in conds]
    colors = {"closed_book": "#888", "gold_only": "#2a9d8f", "naive_all": "#e76f51",
              "evaluator_rel": "#f4a261", "evaluator_mu": "#0B5C63"}
    ax.bar(range(len(conds)), accs, color=[colors.get(c, "#333") for c in conds])
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels(conds, rotation=20, ha="right")
    ax.set_ylabel("Accuracy")
    ax.set_title("PubMedQA: context evaluator vs naive RAG vs closed-book")
    for i, a in enumerate(accs):
        ax.text(i, a + 0.01, f"{a:.2f}", ha="center", fontsize=9)
    fig.tight_layout()
    out = RESULTS_DIR / "pubmedqa.png"
    fig.savefig(out, dpi=130)
    print(f"\n[plot] {out}")


if __name__ == "__main__":
    analyze()
