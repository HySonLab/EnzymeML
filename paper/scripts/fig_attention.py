"""Figure(s): pooling-attention over residues, catalytic positions highlighted.

For each protein, reads <id>_attention.json (pool_attn: per-residue attention
weights; catalytic_positions: M-CSA catalytic residue indices) and plots the
attention profile with catalytic residues marked. One vector PDF per protein.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from paper_plot_style import apply_style, save_pdf, FULL_WIDTH
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "reports" / "attention_analysis_mechsplit"
FIG_DIR = ROOT / "paper" / "figures"
PROTEINS = ["P05105", "P50717"]


def plot_one(pid, palette):
    d = json.load(open(SRC_DIR / f"{pid}_attention.json"))
    attn = np.asarray(d["pool_attn"], dtype=float)
    pos = list(d.get("catalytic_positions", []))
    x = np.arange(len(attn))

    fig, ax = plt.subplots(figsize=(FULL_WIDTH, 2.4))
    ax.fill_between(x, attn, color=palette[0], alpha=0.35, linewidth=0)
    ax.plot(x, attn, color=palette[0], linewidth=0.8)
    for k, p in enumerate(pos):
        if 0 <= p < len(attn):
            ax.axvline(p, color=palette[1], lw=1.1, alpha=0.9,
                       label="catalytic residue" if k == 0 else None)
            ax.scatter([p], [attn[p]], color=palette[1], s=28, zorder=5,
                       edgecolor="black", linewidth=0.4)

    ax.set_xlabel(f"Residue index ({pid}, predicted EC {d.get('predicted_ec', '?')})")
    ax.set_ylabel("Pooling attention")
    ax.set_xlim(0, len(attn) - 1)
    ax.set_ylim(0, float(attn.max()) * 1.15)
    if pos:
        ax.legend(loc="upper right")
    save_pdf(fig, str(FIG_DIR / f"attn_{pid}.pdf"))


def main():
    palette = apply_style()
    for pid in PROTEINS:
        plot_one(pid, palette)


if __name__ == "__main__":
    main()
