"""Figure: component contribution waterfall on MechSplit acc_L1 (3-seed means).

Additive path along the best MechSplit branch -- all configs have 3-seed runs:
  baseline -> + AR head -> + ForgeAS scalar.
Values (mean +/- std) are read from the multi-seed summary; error bars show std.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from paper_plot_style import apply_style, save_pdf, FULL_WIDTH
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper" / "figures" / "improvement_waterfall.pdf"
SUMMARY = ROOT / "reports" / "reviewer_experiments" / "all_multiseed_summary.json"

# (summary row key, display label)
PATH = [
    ("baseline_no_forgeas", "Baseline"),
    ("ar_baseline", "+ AR head"),
    ("ar_scalar_forgeas", "+ ForgeAS\n(scalar)"),
]


def main():
    palette = apply_style()
    ms = json.load(open(SUMMARY))["mechsplit"]
    labels = [lbl for _, lbl in PATH]
    means = [ms[k]["acc_L1"]["mean"] for k, _ in PATH]
    stds = [ms[k]["acc_L1"]["std"] for k, _ in PATH]
    deltas = [means[0]] + [means[i] - means[i - 1] for i in range(1, len(means))]
    bottoms = [0.0] + [means[i - 1] for i in range(1, len(means))]

    fig, ax = plt.subplots(figsize=(FULL_WIDTH * 0.8, 3.4))
    colors = [palette[0]] + [palette[2]] * (len(PATH) - 1)
    ax.bar(range(len(PATH)), deltas, bottom=bottoms, color=colors,
           edgecolor="white", linewidth=1.2, width=0.6)
    # total marker with std error bar on each cumulative top
    ax.errorbar(range(len(PATH)), means, yerr=stds, fmt="none",
                ecolor="#333333", capsize=3, lw=0.9)

    for i, (b, dlt, v) in enumerate(zip(bottoms, deltas, means)):
        ax.text(i, v + stds[i] + 0.008, f"{v:.3f}", ha="center", va="bottom",
                fontsize=9, fontweight="bold")
        if i > 0:
            ax.text(i, b + dlt / 2, f"+{dlt*100:.1f}", ha="center", va="center",
                    fontsize=8, color="white", fontweight="bold")

    ax.set_xticks(range(len(PATH)))
    ax.set_xticklabels(labels)
    ax.set_ylabel("MechSplit acc$_{L1}$")
    ax.set_ylim(0, max(means) + max(stds) + 0.06)
    ax.grid(axis="y")
    save_pdf(fig, str(OUT))


if __name__ == "__main__":
    main()
