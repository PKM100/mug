"""Shared publication-quality matplotlib style for the paper figures.

Goals: match the paper's serif (Times) typography, use a restrained, muted
palette, drop chart-junk (top/right spines, boxed legends, editorial titles),
and render crisp raster at print DPI. Import ``apply_style`` before plotting and
save with ``save`` to emit both a high-DPI PNG (for the docx build) and a vector
PDF (for the LaTeX/PDF build).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Muted, colour-blind-friendly palette (Wong / Okabe-Ito, desaturated ordering).
PALETTE = {
    "blue": "#3b6ea5",
    "red": "#a6403d",
    "green": "#4c7a4c",
    "orange": "#c9873f",
    "purple": "#6f5192",
    "teal": "#3c8a8a",
    "grey": "#6b6b6b",
}
CYCLE = [PALETTE["blue"], PALETTE["red"], PALETTE["green"],
         PALETTE["orange"], PALETTE["purple"], PALETTE["teal"]]


def apply_style() -> None:
    """Install the shared rcParams. Call once before creating a figure."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIX Two Text", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 10.5,
        "axes.titlesize": 11,
        "axes.labelsize": 10.5,
        "axes.titleweight": "normal",
        "axes.edgecolor": "#3a3a3a",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#c8c8c8",
        "grid.linewidth": 0.6,
        "grid.alpha": 0.6,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.color": "#3a3a3a",
        "ytick.color": "#3a3a3a",
        "legend.fontsize": 9,
        "legend.frameon": False,
        "legend.handlelength": 1.6,
        "legend.columnspacing": 1.2,
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "axes.prop_cycle": matplotlib.cycler(color=CYCLE),
    })


def save(fig, png_path) -> Path:
    """Save a crisp PNG (docx build) plus a matching vector PDF (LaTeX build)."""
    png_path = Path(png_path)
    fig.savefig(png_path, dpi=300)
    pdf_path = png_path.with_suffix(".pdf")
    fig.savefig(pdf_path)
    return png_path
