"""Shared Matplotlib/Seaborn styling and multi-format figure export helpers."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

# Colorblind-safe Okabe-Ito inspired palette
PALETTE = {
    "blue": "#2563EB",
    "emerald": "#059669",
    "amber": "#D97706",
    "red": "#DC2626",
    "purple": "#7C3AED",
    "cyan": "#0891B2",
    "slate": "#475569",
    "dark": "#0F172A",
}

SPLIT_COLORS = {
    "train": PALETTE["blue"],
    "val": PALETTE["emerald"],
    "test": PALETTE["amber"],
}


def apply_paper_style() -> None:
    """Apply publication-grade Matplotlib rcParams for scripts and notebooks."""
    mpl.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#F8FAFC",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#CBD5E1",
            "font.family": "sans-serif",
            "svg.fonttype": "none",
        }
    )


def save_figure(
    fig: plt.Figure,
    out_path_stem: str | Path,
    dpi: int = 300,
    close: bool = True,
) -> tuple[Path, Path]:
    """Save a figure as PNG and vector SVG, returning (png_path, svg_path)."""
    stem = Path(out_path_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    png_path = stem.with_suffix(".png")
    svg_path = stem.with_suffix(".svg")
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    if close:
        plt.close(fig)
    return png_path, svg_path
