"""Shared publication-figure style (paper-figure skill).

Standards enforced here:
  - 300 DPI, vector PDF output (TrueType fonts embedded)
  - serif typography (Times New Roman -> Nimbus Roman fallback), 10 pt base
  - deuteranopia-safe palette (Wong 2011) by default; tab10 optional
  - no titles inside figures (captions live in LaTeX)
  - half-width (0.48*textwidth) / full-width (0.95*textwidth) sizing helpers

All figure scripts import from here so the look is consistent and reproducible.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from cycler import cycler  # noqa: E402

# Times New Roman is not installed on the cluster; Nimbus Roman is metric-compatible.
SERIF = ["Times New Roman", "Nimbus Roman", "Liberation Serif", "DejaVu Serif"]

# Deuteranopia-safe qualitative palette (Wong, Nature Methods 2011).
CB_SAFE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7",
           "#E69F00", "#56B4E9", "#F0E442", "#000000"]

# Single-column article \textwidth is ~6.5 in with the paper's geometry.
TEXTWIDTH_IN = 6.5
HALF_WIDTH = round(0.48 * TEXTWIDTH_IN, 2)   # ~3.12 in
FULL_WIDTH = round(0.95 * TEXTWIDTH_IN, 2)   # ~6.18 in


def apply_style(colorblind: bool = True):
    """Apply the shared rcParams; return the active color list."""
    palette = list(CB_SAFE) if colorblind else list(plt.get_cmap("tab10").colors)
    plt.rcParams.update({
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "font.family": "serif",
        "font.serif": SERIF,
        "mathtext.fontset": "stix",
        "font.size": 10,
        "axes.titlesize": 10,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "axes.prop_cycle": cycler(color=palette),
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linewidth": 0.5,
        "legend.frameon": False,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,   # embed TrueType (vector, editable text)
        "ps.fonttype": 42,
    })
    return palette


def save_pdf(fig, path: str):
    """Save a figure as a vector PDF. Callers must NOT set an in-figure title."""
    fig.savefig(path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path}")
