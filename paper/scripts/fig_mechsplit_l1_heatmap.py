"""Figure: macro-F1 by EC L1 class x ablation row on MechSplit.

Reads the per-EC-class summaries (per_ec_breakdown/mechsplit/*_summary.json),
which already contain L1-level macro F1, and plots a heatmap for the four
headline MechSplit configurations. NOTE: the per-EC breakdown was computed for
a single seed (42); this detailed view is single-seed by design.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from paper_plot_style import apply_style, save_pdf, FULL_WIDTH
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
SUM_DIR = ROOT / "reports" / "per_ec_breakdown" / "mechsplit"
OUT = ROOT / "paper" / "figures" / "mechsplit_l1_heatmap.pdf"

ROWS = [
    ("baseline_no_forgeas", "EF baseline"),
    ("ar_baseline", "EF + AR"),
    ("ar_scalar_forgeas", "EF + AR + FA(sc)"),
    ("gated_forgeas", "EF + G + FA"),
]
EC_L1_NAMES = {1: "Oxidoreductases", 2: "Transferases", 3: "Hydrolases",
               4: "Lyases", 5: "Isomerases", 6: "Ligases", 7: "Translocases"}
L1S = list(range(1, 8))


def l1_macro_f1(key):
    d = json.load(open(SUM_DIR / f"{key}_summary.json"))["L1"]
    return {l1: d.get(str(l1), {}).get("macro_f1", np.nan) for l1 in L1S}


def main():
    apply_style()
    data = np.full((len(ROWS), len(L1S)), np.nan)
    for i, (key, _) in enumerate(ROWS):
        vals = l1_macro_f1(key)
        for j, l1 in enumerate(L1S):
            data[i, j] = vals[l1]

    fig, ax = plt.subplots(figsize=(FULL_WIDTH, 2.9))
    im = ax.imshow(data, cmap="YlOrRd", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(range(len(L1S)))
    ax.set_xticklabels([f"EC {l1}\n{EC_L1_NAMES[l1]}" for l1 in L1S], fontsize=7.5)
    ax.set_yticks(range(len(ROWS)))
    ax.set_yticklabels([lbl for _, lbl in ROWS])
    ax.grid(False)
    for i in range(len(ROWS)):
        for j in range(len(L1S)):
            v = data[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                        color="white" if v > 0.55 else "black")
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("macro F1", fontsize=9)
    cbar.ax.tick_params(labelsize=8)
    save_pdf(fig, str(OUT))


if __name__ == "__main__":
    main()
