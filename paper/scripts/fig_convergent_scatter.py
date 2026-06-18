"""Figure: ForgeAS similarity vs sequence identity for convergent EC 3.2.1.17 pairs.

Reads reports/convergent_evolution/pairs_3_2_1_17.json (list of protein pairs with
forgeas_similarity and seq_identity) and scatters identity (x) vs ForgeAS cosine (y).
Shows that ForgeAS assigns high similarity to pairs with low sequence identity.
"""
from __future__ import annotations

import json
from pathlib import Path

from paper_plot_style import apply_style, save_pdf, HALF_WIDTH
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "reports" / "convergent_evolution" / "pairs_3_2_1_17.json"
OUT = ROOT / "paper" / "figures" / "scatter_3_2_1_17.pdf"
HILITE = {"P05105", "P50717"}  # headline convergent pair


def main():
    palette = apply_style()
    pairs = json.load(open(SRC))
    xs = [p["seq_identity"] * 100 for p in pairs]
    ys = [p["forgeas_similarity"] for p in pairs]
    hil = [(p["seq_identity"] * 100, p["forgeas_similarity"]) for p in pairs
           if p["protein_a"] in HILITE and p["protein_b"] in HILITE]

    fig, ax = plt.subplots(figsize=(HALF_WIDTH * 1.25, 3.0))
    ax.scatter(xs, ys, s=34, color=palette[0], edgecolor="white", linewidth=0.5,
               alpha=0.85, zorder=3, label="EC 3.2.1.17 pairs")
    if hil:
        hx, hy = hil[0]
        ax.scatter([hx], [hy], s=90, marker="*", color=palette[1], edgecolor="black",
                   linewidth=0.6, zorder=4, label="P05105 / P50717")
    ax.set_xlabel("Sequence identity (%)")
    ax.set_ylabel("ForgeAS cosine similarity")
    ax.set_ylim(min(ys) - 0.004, 1.001)
    ax.legend(loc="lower left")
    save_pdf(fig, str(OUT))


if __name__ == "__main__":
    main()
