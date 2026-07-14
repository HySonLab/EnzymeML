"""Figure: CLEAN collapses under mechanism-aware evaluation (MechSplit).

Grouped bars of L1/L2/L3 accuracy: CLEAN on the standard split,
CLEAN retrained under MechSplit (mechanism-disjoint), and EnzymeForge best
(3-seed mean, MechSplit). EnzymeForge numbers are read from the multi-seed
summary; CLEAN reference values are the measured baseline
(reports/clean_baseline).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from paper_plot_style import apply_style, save_pdf, FULL_WIDTH
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper" / "figures" / "clean_collapse.pdf"
SUMMARY = ROOT / "reports" / "reviewer_experiments" / "all_multiseed_summary.json"

# CLEAN reference (single model, not seed-varied): measured L1/L2/L3 accuracy.
CLEAN_STANDARD = [0.950, 0.913, 0.848]     # standard split (clean_standard_trained_results.json)
CLEAN_RETRAINED = [0.411, 0.202, 0.108]    # MechSplit, mechanism-disjoint (Table 2)
LEVELS = ["acc$_{L1}$", "acc$_{L2}$", "acc$_{L3}$"]


def main():
    palette = apply_style()
    d = json.load(open(SUMMARY))["mechsplit"]["ar_scalar_forgeas"]  # EF best on MechSplit
    ef_mean = [d[f"acc_L{i}"]["mean"] for i in (1, 2, 3)]
    ef_std = [d[f"acc_L{i}"]["std"] for i in (1, 2, 3)]

    x = np.arange(len(LEVELS))
    w = 0.26
    fig, ax = plt.subplots(figsize=(FULL_WIDTH, 3.4))
    ax.bar(x - w, CLEAN_STANDARD, w, label="CLEAN (standard split)",
           color="#999999", edgecolor="white", linewidth=0.6)
    ax.bar(x, CLEAN_RETRAINED, w, label="CLEAN (MechSplit, mechanism-disjoint)",
           color=palette[1], edgecolor="white", linewidth=0.6)
    ax.bar(x + w, ef_mean, w, yerr=ef_std, capsize=3, ecolor="#333333",
           label="EnzymeForge best (MechSplit)", color=palette[2],
           edgecolor="white", linewidth=0.6)

    # Collapse annotation at L1.
    drop = CLEAN_RETRAINED[0] - CLEAN_STANDARD[0]
    ax.annotate(f"{drop*100:+.1f} pp", xy=(x[0], CLEAN_RETRAINED[0]),
                xytext=(x[0] - w, CLEAN_RETRAINED[0] + 0.07),
                fontsize=9, color=palette[1], fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=palette[1], lw=0.8))

    ax.set_ylabel("Accuracy")
    ax.set_xticks(x)
    ax.set_xticklabels(LEVELS)
    ax.set_ylim(0, 1.08)
    ax.legend(loc="upper right")
    ax.grid(axis="y")
    save_pdf(fig, str(OUT))


if __name__ == "__main__":
    main()
