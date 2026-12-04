"""Render the gate-ablation figure: adaptive accuracy vs LLM calls/question,
for each gate, on both regimes, with the best-fixed baseline as a reference line.

Left panel = MedQA (saturated), right = PubMedQA (context-hungry).
Marker = gate; y = adaptive accuracy; x = calls/question (cost).
A dashed line marks the best fixed heuristic (max of closed_book, naive_all).

Run: .venv/bin/python3 -m research.context_engineering.plot_ablation
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from research.context_engineering.plotstyle import PALETTE, apply_style, save

apply_style()

RESULTS_DIR = Path(__file__).parent / "results"
GATES = [("verbalized", "", PALETTE["red"]),
         ("self-consistency", "_sc", PALETTE["orange"]),
         ("answer-flip", "_flip", PALETTE["green"])]
DATASETS = [("medqa", "MedQA (context-adverse)"), ("pubmedqa", "PubMedQA (evidence-hungry)")]
FLIP_MODE_CALLS = {"closed_book": 2, "flip_filtered": 4, "flip_full": 4}


def load(ds, suf):
    p = RESULTS_DIR / f"adaptive_{ds}{suf}_s1.jsonl"
    return [json.loads(l) for l in open(p)] if p.exists() else []


def acc(rows, cond):
    rs = [r for r in rows if r["condition"] == cond and r.get("pred") is not None]
    return (sum(r["correct"] for r in rs) / len(rs)) if rs else None


def calls(rows, gate_name):
    rs = [r for r in rows if r["condition"] == "adaptive" and r.get("pred") is not None]
    vals = []
    for r in rs:
        if r.get("calls") is not None:
            vals.append(r["calls"])
        elif gate_name == "answer-flip":
            vals.append(FLIP_MODE_CALLS.get(r.get("mode"), 2))
    return sum(vals) / len(vals) if vals else None


fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=False)
for ax, (ds, title) in zip(axes, DATASETS):
    best = None
    for gate_name, suf, color in GATES:
        rows = load(ds, suf)
        if not rows:
            continue
        a = acc(rows, "adaptive")
        c = calls(rows, gate_name)
        cb, na = acc(rows, "closed_book"), acc(rows, "naive_all")
        best = max(v for v in [cb, na] if v is not None)
        ax.scatter(c, a, s=150, color=color, zorder=3, label=gate_name,
                   edgecolors="white", linewidths=1.0)
        ax.annotate(f"{a:.3f}", (c, a), textcoords="offset points", xytext=(9, 5),
                    fontsize=9, color=color)
    if best is not None:
        ax.axhline(best, ls=(0, (5, 3)), color=PALETTE["grey"], lw=1.0)
        ax.text(ax.get_xlim()[1], best, f" best fixed = {best:.3f}", va="bottom",
                ha="right", fontsize=8.5, color=PALETTE["grey"])
    ax.set_title(title)
    ax.set_xlabel("LLM calls per question (cost)")
    ax.set_ylabel("adaptive accuracy")

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
fig.tight_layout(rect=[0, 0.05, 1, 0.98])
out = RESULTS_DIR / "ablation_acc_vs_cost.png"
save(fig, out)
print(f"saved {out}")
