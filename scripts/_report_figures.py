#!/usr/bin/env python3
"""Generate architecture and results figures for the weekly report."""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np


# -- Color palette --
C_SEQ = "#4C78A8"       # blue - sequence
C_STRUCT = "#F58518"     # orange - structure
C_COF = "#54A24B"        # green - cofactor
C_FORGE = "#E45756"      # red - ForgeAS
C_FUSION = "#72B7B2"     # teal - fusion
C_HEAD = "#B279A2"       # purple - classifier head
C_LOSS = "#FF9DA6"       # pink - loss
C_BG = "#FAFAFA"         # background
C_DARK = "#2F5496"       # dark blue for text


def draw_box(ax, x, y, w, h, text, color, fontsize=9, text_color="white", alpha=1.0):
    """Draw a rounded rectangle with centered text."""
    box = FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.08",
        facecolor=color, edgecolor="white", linewidth=1.5, alpha=alpha,
    )
    ax.add_patch(box)
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize,
            color=text_color, fontweight="bold", wrap=True)


def draw_arrow(ax, x1, y1, x2, y2, color="#666666", lw=1.5):
    """Draw an arrow between two points."""
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=lw),
    )


def draw_dim_label(ax, x, y, text, fontsize=7):
    """Draw a dimension annotation."""
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize,
            color="#888888", fontstyle="italic",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="#CCCCCC", alpha=0.9))


def fig_v1_architecture(output_path):
    """Generate v1 3-modality architecture diagram."""
    fig, ax = plt.subplots(1, 1, figsize=(10, 7))
    ax.set_xlim(-0.5, 10.5)
    ax.set_ylim(-0.5, 8.5)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor(C_BG)

    # Title
    ax.text(5, 8.1, "v1 Architecture: 3-Modality EnzymeForge", ha="center", va="center",
            fontsize=14, fontweight="bold", color=C_DARK)

    # -- Input layer --
    draw_box(ax, 1.8, 7, 3.0, 0.7, "ESM-C / ProtTrans\n[B, L, 1024/1152]", C_SEQ, fontsize=8)
    draw_box(ax, 5.0, 7, 2.8, 0.7, "3D Structure\n[B, L, 5, 3]", C_STRUCT, fontsize=8)
    draw_box(ax, 8.2, 7, 2.8, 0.7, "AlphaFill Cofactors\n[B, L, 21]", C_COF, fontsize=8)

    # -- Projection layer --
    draw_box(ax, 1.8, 5.5, 2.4, 0.6, "embedding_proj", C_SEQ, fontsize=8, alpha=0.75)
    draw_box(ax, 5.0, 5.5, 2.4, 0.6, "structure_proj", C_STRUCT, fontsize=8, alpha=0.75)
    draw_box(ax, 8.2, 5.5, 2.4, 0.6, "cofactor_proj", C_COF, fontsize=8, alpha=0.75)

    draw_dim_label(ax, 1.8, 4.9, "[B, L, 256]")
    draw_dim_label(ax, 5.0, 4.9, "[B, L, 256]")
    draw_dim_label(ax, 8.2, 4.9, "[B, L, 256]")

    # Arrows: input -> proj
    for x in [1.8, 5.0, 8.2]:
        draw_arrow(ax, x, 6.6, x, 5.85)

    # -- GearNet for structure --
    draw_box(ax, 5.0, 4.2, 2.8, 0.6, "GearNet\n(message passing)", C_STRUCT, fontsize=8, alpha=0.85)
    draw_arrow(ax, 5.0, 5.15, 5.0, 4.55)
    draw_dim_label(ax, 5.0, 3.6, "[B, L, 256]")

    # -- BridgeNet fusion --
    draw_box(ax, 5.0, 2.7, 3.5, 0.7, "BridgeNet\n(3-way concat/gated fusion)", C_FUSION, fontsize=9)
    draw_dim_label(ax, 5.0, 2.05, "[B, L, 256]")

    # Arrows: branches -> BridgeNet
    draw_arrow(ax, 1.8, 4.85, 3.8, 3.1, color=C_SEQ)
    draw_arrow(ax, 5.0, 3.55, 5.0, 3.1, color=C_STRUCT)
    draw_arrow(ax, 8.2, 4.85, 6.2, 3.1, color=C_COF)

    # -- Cross-attention + classifier --
    draw_box(ax, 5.0, 1.3, 3.2, 0.6, "CrossAttentionBlock\n(transformer encoder)", C_HEAD, fontsize=8)
    draw_arrow(ax, 5.0, 2.0, 5.0, 1.65)

    draw_box(ax, 5.0, 0.3, 2.6, 0.55, "EC Classifier + Focal Loss", C_LOSS, fontsize=8)
    draw_arrow(ax, 5.0, 0.95, 5.0, 0.6)

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor=C_BG)
    plt.close(fig)
    print(f"  Saved: {output_path}")


def fig_v2_architecture(output_path):
    """Generate v2 4-modality architecture diagram with ForgeAS."""
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    ax.set_xlim(-1, 13)
    ax.set_ylim(-0.5, 9)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor(C_BG)

    # Title
    ax.text(6, 8.6, "v2 Architecture: 4-Modality EnzymeForge + ForgeAS", ha="center", va="center",
            fontsize=14, fontweight="bold", color=C_DARK)

    # -- Input layer --
    draw_box(ax, 1.0, 7.3, 2.6, 0.7, "ESM-C / ProtTrans\n[B, L, 1024/1152]", C_SEQ, fontsize=8)
    draw_box(ax, 4.0, 7.3, 2.4, 0.7, "3D Structure\n[B, L, 5, 3]", C_STRUCT, fontsize=8)
    draw_box(ax, 7.0, 7.3, 2.6, 0.7, "AlphaFill Cofactors\n[B, L, 21]", C_COF, fontsize=8)
    draw_box(ax, 10.5, 7.3, 3.0, 0.7, "ForgeAS Features\n[B, L, 130]", C_FORGE, fontsize=8)

    # -- Projection layer --
    draw_box(ax, 1.0, 5.8, 2.2, 0.55, "embedding_proj", C_SEQ, fontsize=8, alpha=0.75)
    draw_box(ax, 4.0, 5.8, 2.2, 0.55, "structure_proj", C_STRUCT, fontsize=8, alpha=0.75)
    draw_box(ax, 7.0, 5.8, 2.2, 0.55, "cofactor_proj", C_COF, fontsize=8, alpha=0.75)
    draw_box(ax, 10.5, 5.8, 2.2, 0.55, "forgeas_proj", C_FORGE, fontsize=8, alpha=0.75)

    draw_dim_label(ax, 1.0, 5.2, "[B,L,256]")
    draw_dim_label(ax, 4.0, 5.2, "[B,L,256]")
    draw_dim_label(ax, 7.0, 5.2, "[B,L,256]")
    draw_dim_label(ax, 10.5, 5.2, "[B,L,256]")

    # Arrows: input -> proj
    for x in [1.0, 4.0, 7.0, 10.5]:
        draw_arrow(ax, x, 6.9, x, 6.12)

    # -- GearNet for structure --
    draw_box(ax, 4.0, 4.4, 2.4, 0.55, "GearNet", C_STRUCT, fontsize=8, alpha=0.85)
    draw_arrow(ax, 4.0, 5.48, 4.0, 4.72)

    # -- NEW badge on ForgeAS --
    ax.text(12.2, 7.85, "NEW", ha="center", va="center", fontsize=8, fontweight="bold",
            color="white", bbox=dict(boxstyle="round,pad=0.2", facecolor=C_FORGE, edgecolor="white"))

    # -- BridgeNetQuad fusion --
    draw_box(ax, 6.0, 3.0, 4.5, 0.75, "BridgeNetQuad\n(4-way concat/gated fusion)", C_FUSION, fontsize=9)
    draw_dim_label(ax, 6.0, 2.25, "[B, L, 256]")

    # Arrows: branches -> BridgeNetQuad
    draw_arrow(ax, 1.0, 5.15, 4.2, 3.45, color=C_SEQ, lw=1.8)
    draw_arrow(ax, 4.0, 4.08, 5.0, 3.45, color=C_STRUCT, lw=1.8)
    draw_arrow(ax, 7.0, 5.15, 7.0, 3.45, color=C_COF, lw=1.8)
    draw_arrow(ax, 10.5, 5.15, 7.8, 3.45, color=C_FORGE, lw=1.8)

    # -- Cross-attention + classifier --
    draw_box(ax, 6.0, 1.3, 3.5, 0.6, "CrossAttentionBlock\n(transformer encoder)", C_HEAD, fontsize=8)
    draw_arrow(ax, 6.0, 2.2, 6.0, 1.65)

    draw_box(ax, 6.0, 0.2, 3.0, 0.55, "EC Classifier + Focal Loss", C_LOSS, fontsize=8)
    draw_arrow(ax, 6.0, 0.95, 6.0, 0.5)

    # -- ForgeAS detail inset --
    inset_x, inset_y = -0.2, 2.8
    rect = mpatches.FancyBboxPatch(
        (inset_x - 0.1, inset_y - 1.6), 3.0, 3.3,
        boxstyle="round,pad=0.15", facecolor="white", edgecolor=C_FORGE,
        linewidth=1.5, linestyle="--", alpha=0.9,
    )
    ax.add_patch(rect)
    ax.text(inset_x + 1.4, inset_y + 1.5, "ForgeAS Pretrained", ha="center", va="center",
            fontsize=8, fontweight="bold", color=C_FORGE)

    small_w, small_h = 2.4, 0.4
    items = [
        (inset_x + 1.4, inset_y + 0.9, "Frozen ESM-2 650M", C_SEQ),
        (inset_x + 1.4, inset_y + 0.2, "Geometric GNN", C_STRUCT),
        (inset_x + 1.4, inset_y - 0.5, "Cross-Attention + 4 Heads", C_HEAD),
        (inset_x + 1.4, inset_y - 1.2, "Triplet Loss + MC-Dropout", C_LOSS),
    ]
    for bx, by, label, color in items:
        draw_box(ax, bx, by, small_w, small_h, label, color, fontsize=7, alpha=0.8)

    # Arrows within inset
    for i in range(len(items) - 1):
        draw_arrow(ax, items[i][0], items[i][1] - small_h / 2,
                   items[i + 1][0], items[i + 1][1] + small_h / 2, color="#999999", lw=1.0)

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor=C_BG)
    plt.close(fig)
    print(f"  Saved: {output_path}")


def fig_mechsplit_comparison(output_path, metrics):
    """Bar chart comparing MechSplit L1/L2/L3 across ablation rows."""
    rows_sorted = sorted(metrics.items(), key=lambda kv: kv[1].get("f1_L1", 0), reverse=True)

    names = [r[0] for r in rows_sorted]
    f1_l1 = [r[1].get("f1_L1", 0) for r in rows_sorted]
    f1_l2 = [r[1].get("f1_L2", 0) for r in rows_sorted]
    f1_l3 = [r[1].get("f1_L3", 0) for r in rows_sorted]

    fig, ax = plt.subplots(1, 1, figsize=(10, 5))
    fig.patch.set_facecolor(C_BG)
    ax.set_facecolor(C_BG)

    x = np.arange(len(names))
    bar_w = 0.25

    bars1 = ax.bar(x - bar_w, f1_l1, bar_w, label="f1_L1", color=C_SEQ, edgecolor="white", linewidth=0.5)
    bars2 = ax.bar(x, f1_l2, bar_w, label="f1_L2", color=C_STRUCT, edgecolor="white", linewidth=0.5)
    bars3 = ax.bar(x + bar_w, f1_l3, bar_w, label="f1_L3", color=C_COF, edgecolor="white", linewidth=0.5)

    # Highlight baseline
    baseline_idx = names.index("baseline_no_forgeas") if "baseline_no_forgeas" in names else -1
    if baseline_idx >= 0:
        ax.axhline(y=f1_l1[baseline_idx], color=C_SEQ, linestyle="--", alpha=0.4, linewidth=1)

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("F1 Score", fontsize=10)
    ax.set_title("MechSplit Hierarchical F1 by Ablation Row", fontsize=12, fontweight="bold", color=C_DARK)
    ax.legend(fontsize=9, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor=C_BG)
    plt.close(fig)
    print(f"  Saved: {output_path}")


def fig_standard_comparison(output_path, metrics):
    """Bar chart comparing standard split accuracy and F1."""
    rows_sorted = sorted(metrics.items(), key=lambda kv: kv[1].get("macro_f1", 0), reverse=True)

    names = [r[0] for r in rows_sorted]
    acc = [r[1].get("accuracy", 0) for r in rows_sorted]
    f1 = [r[1].get("macro_f1", 0) for r in rows_sorted]

    fig, ax = plt.subplots(1, 1, figsize=(7, 4.5))
    fig.patch.set_facecolor(C_BG)
    ax.set_facecolor(C_BG)

    x = np.arange(len(names))
    bar_w = 0.3

    ax.bar(x - bar_w / 2, acc, bar_w, label="Accuracy", color=C_SEQ, edgecolor="white", linewidth=0.5)
    ax.bar(x + bar_w / 2, f1, bar_w, label="Macro F1", color=C_FORGE, edgecolor="white", linewidth=0.5)

    baseline_idx = names.index("baseline_no_forgeas") if "baseline_no_forgeas" in names else -1
    if baseline_idx >= 0:
        ax.axhline(y=f1[baseline_idx], color=C_FORGE, linestyle="--", alpha=0.4, linewidth=1)
        ax.axhline(y=acc[baseline_idx], color=C_SEQ, linestyle="--", alpha=0.4, linewidth=1)

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=35, ha="right", fontsize=9)
    ax.set_ylabel("Score", fontsize=10)
    ax.set_title("Standard Split: Accuracy & Macro F1", fontsize=12, fontweight="bold", color=C_DARK)
    ax.legend(fontsize=9, loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor=C_BG)
    plt.close(fig)
    print(f"  Saved: {output_path}")


def fig_improvement_waterfall(output_path):
    """Waterfall chart showing incremental improvements over baseline on MechSplit f1_L1."""
    labels = [
        "Baseline",
        "+ ForgeAS\n(frozen)",
        "+ Scalar\nonly",
        "+ Gated\nfusion",
        "+ AR head",
        "+ AR +\nScalar",
    ]
    values = [0.359, 0.359, 0.416, 0.435, 0.448, 0.455]
    deltas = [values[0]] + [values[i] - values[i - 1] for i in range(1, len(values))]

    fig, ax = plt.subplots(1, 1, figsize=(8, 4.5))
    fig.patch.set_facecolor(C_BG)
    ax.set_facecolor(C_BG)

    colors = [C_SEQ] + [C_FORGE if d > 0 else "#CCCCCC" for d in deltas[1:]]
    bottoms = [0] + [values[i - 1] for i in range(1, len(values))]

    bars = ax.bar(range(len(labels)), deltas, bottom=bottoms, color=colors,
                  edgecolor="white", linewidth=1.5, width=0.6)

    # Add value labels on top
    for i, (b, d, v) in enumerate(zip(bottoms, deltas, values)):
        ax.text(i, v + 0.005, f"{v:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
        if i > 0 and d > 0:
            ax.text(i, b + d / 2, f"+{d:.3f}", ha="center", va="center",
                    fontsize=7, color="white", fontweight="bold")

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("MechSplit f1_L1", fontsize=10)
    ax.set_title("Incremental Improvements over Baseline (MechSplit f1_L1)",
                 fontsize=11, fontweight="bold", color=C_DARK)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(0, 0.52)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor=C_BG)
    plt.close(fig)
    print(f"  Saved: {output_path}")


if __name__ == "__main__":
    import json
    import glob

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.chdir(base_dir)
    fig_dir = os.path.join(base_dir, "reports", "figures")
    os.makedirs(fig_dir, exist_ok=True)

    print("Generating figures...")

    # Architecture diagrams
    fig_v1_architecture(os.path.join(fig_dir, "v1_architecture.png"))
    fig_v2_architecture(os.path.join(fig_dir, "v2_architecture.png"))

    # Load metrics
    ms_metrics = {}
    for d in sorted(glob.glob("reports/ablation_sweep_mechsplit/*/metrics.json")):
        name = os.path.basename(os.path.dirname(d))
        if name.startswith("_"):
            continue
        with open(d) as f:
            e = json.load(f)["eval"].get("mechsplit", {})
        ms_metrics[name] = e

    std_metrics = {}
    for d in sorted(glob.glob("reports/ablation_sweep_standard/*/metrics.json")):
        name = os.path.basename(os.path.dirname(d))
        if name.startswith("_"):
            continue
        with open(d) as f:
            e = json.load(f)["eval"].get("standard", {})
        std_metrics[name] = e

    # Results charts
    fig_mechsplit_comparison(os.path.join(fig_dir, "mechsplit_comparison.png"), ms_metrics)
    fig_standard_comparison(os.path.join(fig_dir, "standard_comparison.png"), std_metrics)
    fig_improvement_waterfall(os.path.join(fig_dir, "improvement_waterfall.png"))

    print("Done!")
