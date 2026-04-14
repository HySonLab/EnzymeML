"""
Generate publication-quality architecture diagrams for EnzymeForge paper.
Produces a single figure with side-by-side comparison:
  (a) Baseline (ESM-GearNet equivalent)
  (b) EnzymeForge (+ cofactor-aware encoding)
  (c) EnzymeForge-v3 (+ cross-attention + cofactor-aware pooling)
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.patheffects as pe
import numpy as np

# ─── Color palette (Nature-style, colorblind-friendly) ────────────────────
C_SEQ      = "#4E79A7"   # Steel blue  – sequence branch
C_STRUCT   = "#59A14F"   # Green       – structure branch
C_COFACTOR = "#E15759"   # Coral red   – cofactor branch
C_FUSION   = "#B07AA1"   # Purple      – fusion modules
C_ATTN     = "#EDC948"   # Gold        – attention
C_HEAD     = "#76B7B2"   # Teal        – classifier
C_BG       = "#FAFAFA"   # Light gray  – panel background
C_ARROW    = "#555555"   # Dark gray   – arrows
C_TEXT     = "#2B2B2B"   # Near-black  – text
C_LIGHT    = "#F0F0F0"   # Very light  – disabled/absent
C_POOL     = "#FF9D9A"   # Light coral – pooling
C_BORDER   = "#CCCCCC"

# ─── Helper functions ─────────────────────────────────────────────────────

def draw_box(ax, x, y, w, h, label, color, fontsize=8, alpha=0.9,
             sublabel=None, textcolor="white", bold=True, edgecolor=None,
             linestyle="-", linewidth=1.2):
    """Draw a rounded rectangle with centered text."""
    ec = edgecolor or color
    box = FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.06",
        facecolor=color, edgecolor=ec,
        linewidth=linewidth, alpha=alpha,
        linestyle=linestyle, zorder=2,
    )
    ax.add_patch(box)
    weight = "bold" if bold else "normal"
    ax.text(x, y + (0.08 if sublabel else 0), label,
            ha="center", va="center", fontsize=fontsize,
            fontweight=weight, color=textcolor, zorder=3)
    if sublabel:
        ax.text(x, y - 0.15, sublabel,
                ha="center", va="center", fontsize=fontsize - 1.5,
                color=textcolor, style="italic", zorder=3, alpha=0.85)


def draw_arrow(ax, x1, y1, x2, y2, color=C_ARROW, lw=1.2, style="->",
               connectionstyle="arc3,rad=0", zorder=1):
    """Draw an arrow between two points."""
    arrow = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style, color=color,
        connectionstyle=connectionstyle,
        lw=lw, zorder=zorder,
        mutation_scale=12,
    )
    ax.add_patch(arrow)


def draw_dashed_box(ax, x, y, w, h, label, fontsize=8):
    """Draw a dashed box indicating an absent/disabled module."""
    box = FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.06",
        facecolor=C_LIGHT, edgecolor=C_BORDER,
        linewidth=1.0, alpha=0.6,
        linestyle="--", zorder=2,
    )
    ax.add_patch(box)
    ax.text(x, y, label, ha="center", va="center",
            fontsize=fontsize - 1, color="#999999", zorder=3,
            style="italic")


def draw_merge_point(ax, x, y, radius=0.1):
    """Draw a small circle indicating merge/fusion point."""
    circle = plt.Circle((x, y), radius, facecolor=C_FUSION,
                         edgecolor=C_FUSION, zorder=3, alpha=0.8)
    ax.add_patch(circle)
    ax.text(x, y, "+", ha="center", va="center", fontsize=10,
            fontweight="bold", color="white", zorder=4)


def draw_panel_label(ax, label, x, y, fontsize=14):
    """Draw panel label like (a), (b), (c)."""
    ax.text(x, y, label, fontsize=fontsize, fontweight="bold",
            color=C_TEXT, ha="left", va="top", zorder=5)


def setup_ax(ax, xlim, ylim):
    """Configure axis for diagram."""
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_facecolor(C_BG)


# ─── Panel dimensions ────────────────────────────────────────────────────
BOX_W = 2.0
BOX_H = 0.5
INPUT_H = 0.45
SPACING = 0.85


# ═══════════════════════════════════════════════════════════════════════════
# DRAW FUNCTIONS FOR EACH VARIANT
# ═══════════════════════════════════════════════════════════════════════════

def draw_baseline(ax):
    """(a) Baseline: ESM-GearNet equivalent, no cofactor."""
    setup_ax(ax, (-2.2, 2.2), (-0.5, 10.5))
    draw_panel_label(ax, "(a) Baseline", -2.1, 10.4)
    ax.text(0, 10.0, "ESM-GearNet equivalent", ha="center", va="center",
            fontsize=7.5, color="#777777", style="italic")

    # ── Inputs ──
    y = 0
    draw_box(ax, -1.0, y, 1.7, INPUT_H, "Protein Sequence", C_SEQ,
             sublabel="[B, L]", fontsize=7.5)
    draw_box(ax, 1.0, y, 1.7, INPUT_H, "3D Structure", C_STRUCT,
             sublabel="[B, L, 5, 3]", fontsize=7.5)

    # ── Projections ──
    y_proj = 1.2
    draw_box(ax, -1.0, y_proj, 1.7, BOX_H, "Embedding Proj", C_SEQ,
             sublabel="Linear → [B,L,256]", fontsize=7.5)
    draw_box(ax, 1.0, y_proj, 1.7, BOX_H, "Structure Proj", C_STRUCT,
             sublabel="Linear → [B,L,256]", fontsize=7.5)

    draw_arrow(ax, -1.0, y + INPUT_H/2, -1.0, y_proj - BOX_H/2)
    draw_arrow(ax, 1.0, y + INPUT_H/2, 1.0, y_proj - BOX_H/2)

    # ── GearNet ──
    y_gear = 2.5
    draw_box(ax, 1.0, y_gear, 1.7, BOX_H, "GearNet", C_STRUCT,
             sublabel="1-step GRU msg pass", fontsize=7.5)
    draw_arrow(ax, 1.0, y_proj + BOX_H/2, 1.0, y_gear - BOX_H/2)

    # ── No cofactor (dashed) ──
    y_cof = 1.85
    # Skip — no cofactor in baseline

    # ── BridgeNet ──
    y_bridge = 4.0
    draw_box(ax, 0, y_bridge, 2.5, BOX_H, "BridgeNet (Concat)", C_FUSION,
             sublabel="Cat → MLP → [B,L,256]", fontsize=7.5)

    # Arrows to BridgeNet
    draw_arrow(ax, -1.0, y_proj + BOX_H/2, -0.5, y_bridge - BOX_H/2,
               connectionstyle="arc3,rad=-0.15")
    draw_arrow(ax, 1.0, y_gear + BOX_H/2, 0.5, y_bridge - BOX_H/2,
               connectionstyle="arc3,rad=0.15")

    # ── Self-Attention ──
    y_attn = 5.3
    draw_box(ax, 0, y_attn, 2.5, BOX_H, "Self-Attention", C_ATTN,
             sublabel="TransformerEncoder", fontsize=7.5, textcolor=C_TEXT)
    draw_arrow(ax, 0, y_bridge + BOX_H/2, 0, y_attn - BOX_H/2)

    # ── Pooling ──
    y_pool = 6.5
    draw_box(ax, 0, y_pool, 2.5, BOX_H, "Masked Mean Pooling", C_POOL,
             sublabel="[B, L, 256] → [B, 256]", fontsize=7.5, textcolor=C_TEXT)
    draw_arrow(ax, 0, y_attn + BOX_H/2, 0, y_pool - BOX_H/2)

    # ── Classifier ──
    y_cls = 7.7
    draw_box(ax, 0, y_cls, 2.5, BOX_H, "EC Classifier", C_HEAD,
             sublabel="MLP + Focal Loss", fontsize=7.5)
    draw_arrow(ax, 0, y_pool + BOX_H/2, 0, y_cls - BOX_H/2)

    # ── Output ──
    y_out = 8.7
    draw_box(ax, 0, y_out, 2.0, 0.4, "EC Prediction", "#444444",
             fontsize=8, sublabel=None)
    draw_arrow(ax, 0, y_cls + BOX_H/2, 0, y_out - 0.2)

    # ── 2-way label ──
    ax.annotate("2-way\nfusion", xy=(-1.6, y_bridge), fontsize=6.5,
                color="#777777", ha="center", va="center")


def draw_enzymeforge(ax):
    """(b) EnzymeForge: baseline + cofactor features."""
    setup_ax(ax, (-3.0, 3.0), (-0.5, 10.5))
    draw_panel_label(ax, "(b) EnzymeForge", -2.9, 10.4)
    ax.text(0, 10.0, "+ Cofactor-Aware Encoding", ha="center", va="center",
            fontsize=7.5, color=C_COFACTOR, fontweight="bold")

    # ── Inputs ──
    y = 0
    draw_box(ax, -1.8, y, 1.5, INPUT_H, "Protein Sequence", C_SEQ,
             sublabel="[B, L]", fontsize=7)
    draw_box(ax, 0, y, 1.5, INPUT_H, "3D Structure", C_STRUCT,
             sublabel="[B, L, 5, 3]", fontsize=7)
    draw_box(ax, 1.8, y, 1.5, INPUT_H, "AlphaFill", C_COFACTOR,
             sublabel="Cofactors [B,L,21]", fontsize=7)

    # ── Projections ──
    y_proj = 1.2
    draw_box(ax, -1.8, y_proj, 1.5, BOX_H, "Embed Proj", C_SEQ,
             sublabel="→ [B,L,256]", fontsize=7)
    draw_box(ax, 0, y_proj, 1.5, BOX_H, "Struct Proj", C_STRUCT,
             sublabel="→ [B,L,256]", fontsize=7)
    draw_box(ax, 1.8, y_proj, 1.5, BOX_H, "Cofactor Proj", C_COFACTOR,
             sublabel="→ [B,L,256]", fontsize=7)

    for x in [-1.8, 0, 1.8]:
        draw_arrow(ax, x, y + INPUT_H/2, x, y_proj - BOX_H/2)

    # ── GearNet ──
    y_gear = 2.5
    draw_box(ax, 0, y_gear, 1.5, BOX_H, "GearNet", C_STRUCT,
             sublabel="1-step GRU", fontsize=7)
    draw_arrow(ax, 0, y_proj + BOX_H/2, 0, y_gear - BOX_H/2)

    # ── BridgeNet ──
    y_bridge = 4.0
    draw_box(ax, 0, y_bridge, 3.2, BOX_H, "BridgeNet (3-way Concat)", C_FUSION,
             sublabel="Cat(seq, struct, cof) → MLP → [B,L,256]", fontsize=7)

    draw_arrow(ax, -1.8, y_proj + BOX_H/2, -0.8, y_bridge - BOX_H/2,
               connectionstyle="arc3,rad=-0.15")
    draw_arrow(ax, 0, y_gear + BOX_H/2, 0, y_bridge - BOX_H/2)
    draw_arrow(ax, 1.8, y_proj + BOX_H/2, 0.8, y_bridge - BOX_H/2,
               connectionstyle="arc3,rad=0.15")

    # ── Self-Attention ──
    y_attn = 5.3
    draw_box(ax, 0, y_attn, 3.2, BOX_H, "Self-Attention", C_ATTN,
             sublabel="TransformerEncoder", fontsize=7.5, textcolor=C_TEXT)
    draw_arrow(ax, 0, y_bridge + BOX_H/2, 0, y_attn - BOX_H/2)

    # ── Pooling ──
    y_pool = 6.5
    draw_box(ax, 0, y_pool, 3.2, BOX_H, "Masked Mean Pooling", C_POOL,
             sublabel="[B, L, 256] → [B, 256]", fontsize=7.5, textcolor=C_TEXT)
    draw_arrow(ax, 0, y_attn + BOX_H/2, 0, y_pool - BOX_H/2)

    # ── Classifier ──
    y_cls = 7.7
    draw_box(ax, 0, y_cls, 3.2, BOX_H, "EC Classifier", C_HEAD,
             sublabel="MLP + Focal Loss", fontsize=7.5)
    draw_arrow(ax, 0, y_pool + BOX_H/2, 0, y_cls - BOX_H/2)

    # ── Output ──
    y_out = 8.7
    draw_box(ax, 0, y_out, 2.0, 0.4, "EC Prediction", "#444444",
             fontsize=8)
    draw_arrow(ax, 0, y_cls + BOX_H/2, 0, y_out - 0.2)

    # ── 3-way label ──
    ax.annotate("3-way\nfusion", xy=(-2.3, y_bridge), fontsize=6.5,
                color=C_FUSION, ha="center", va="center", fontweight="bold")

    # ── Highlight: new component ──
    # Draw a subtle highlight box around cofactor branch
    highlight = FancyBboxPatch(
        (1.8 - 0.9, -0.35), 1.8, y_proj + BOX_H/2 + 0.55,
        boxstyle="round,pad=0.1",
        facecolor="none", edgecolor=C_COFACTOR,
        linewidth=1.5, linestyle="--", zorder=1, alpha=0.5,
    )
    ax.add_patch(highlight)
    ax.text(2.85, 0.6, "NEW\n(+5K params)", fontsize=5.5, color=C_COFACTOR,
            fontweight="bold", ha="center", va="center", rotation=0)


def draw_enzymeforge_v3(ax):
    """(c) EnzymeForge-v3: full model with cross-attention + cofactor-aware pooling."""
    setup_ax(ax, (-3.0, 3.0), (-0.5, 10.5))
    draw_panel_label(ax, "(c) EnzymeForge-v3", -2.9, 10.4)
    ax.text(0, 10.0, "+ Cross-Attention + Cofactor-Aware Pooling",
            ha="center", va="center", fontsize=7, color=C_COFACTOR,
            fontweight="bold")

    # ── Inputs ──
    y = 0
    draw_box(ax, -1.8, y, 1.5, INPUT_H, "Protein Sequence", C_SEQ,
             sublabel="[B, L]", fontsize=7)
    draw_box(ax, 0, y, 1.5, INPUT_H, "3D Structure", C_STRUCT,
             sublabel="[B, L, 5, 3]", fontsize=7)
    draw_box(ax, 1.8, y, 1.5, INPUT_H, "AlphaFill", C_COFACTOR,
             sublabel="Cofactors [B,L,21]", fontsize=7)

    # ── Projections ──
    y_proj = 1.2
    draw_box(ax, -1.8, y_proj, 1.5, BOX_H, "Embed Proj", C_SEQ,
             sublabel="→ [B,L,256]", fontsize=7)
    draw_box(ax, 0, y_proj, 1.5, BOX_H, "Struct Proj", C_STRUCT,
             sublabel="→ [B,L,256]", fontsize=7)
    draw_box(ax, 1.8, y_proj, 1.5, BOX_H, "Cofactor Proj", C_COFACTOR,
             sublabel="→ [B,L,256]", fontsize=7)

    for x in [-1.8, 0, 1.8]:
        draw_arrow(ax, x, y + INPUT_H/2, x, y_proj - BOX_H/2)

    # ── GearNet ──
    y_gear = 2.5
    draw_box(ax, 0, y_gear, 1.5, BOX_H, "GearNet", C_STRUCT,
             sublabel="1-step GRU", fontsize=7)
    draw_arrow(ax, 0, y_proj + BOX_H/2, 0, y_gear - BOX_H/2)

    # ── BridgeNet (Gated) ──
    y_bridge = 3.8
    draw_box(ax, 0, y_bridge, 3.2, BOX_H, "BridgeNet (Gated Fusion)", C_FUSION,
             sublabel="Softmax-weighted sum → [B,L,256]", fontsize=7)

    draw_arrow(ax, -1.8, y_proj + BOX_H/2, -0.8, y_bridge - BOX_H/2,
               connectionstyle="arc3,rad=-0.15")
    draw_arrow(ax, 0, y_gear + BOX_H/2, 0, y_bridge - BOX_H/2)
    draw_arrow(ax, 1.8, y_proj + BOX_H/2, 0.8, y_bridge - BOX_H/2,
               connectionstyle="arc3,rad=0.15")

    # ── Self-Attention ──
    y_attn = 5.0
    draw_box(ax, 0, y_attn, 3.2, BOX_H, "Self-Attention", C_ATTN,
             sublabel="TransformerEncoder", fontsize=7.5, textcolor=C_TEXT)
    draw_arrow(ax, 0, y_bridge + BOX_H/2, 0, y_attn - BOX_H/2)

    # ── Cofactor Cross-Attention (NEW) ──
    y_cross = 6.2
    draw_box(ax, 0, y_cross, 3.2, BOX_H, "Cofactor Cross-Attention", C_COFACTOR,
             sublabel="Q=protein, K/V=cofactor embeddings", fontsize=7,
             alpha=0.95)
    draw_arrow(ax, 0, y_attn + BOX_H/2, 0, y_cross - BOX_H/2)

    # Cofactor features feed into cross-attention as K/V
    draw_arrow(ax, 1.8, y_proj + BOX_H/2, 2.4, y_cross,
               connectionstyle="arc3,rad=0.3", color=C_COFACTOR, lw=1.5)
    ax.text(2.55, 3.8, "K, V", fontsize=6.5, color=C_COFACTOR,
            fontweight="bold", ha="center", rotation=90)

    # ── Cofactor-Aware Pooling (NEW) ──
    y_pool = 7.3
    draw_box(ax, 0, y_pool, 3.2, BOX_H, "Cofactor-Aware Pooling", C_POOL,
             sublabel="Attn-weighted by cofactor context", fontsize=7,
             textcolor=C_TEXT, edgecolor=C_COFACTOR, linewidth=1.5)
    draw_arrow(ax, 0, y_cross + BOX_H/2, 0, y_pool - BOX_H/2)

    # ── Classifier ──
    y_cls = 8.4
    draw_box(ax, 0, y_cls, 3.2, BOX_H, "EC Classifier", C_HEAD,
             sublabel="MLP + Focal Loss", fontsize=7.5)
    draw_arrow(ax, 0, y_pool + BOX_H/2, 0, y_cls - BOX_H/2)

    # ── Output ──
    y_out = 9.3
    draw_box(ax, 0, y_out, 2.0, 0.4, "EC Prediction", "#444444",
             fontsize=8)
    draw_arrow(ax, 0, y_cls + BOX_H/2, 0, y_out - 0.2)

    # ── Highlight new modules ──
    for yy, label in [(y_cross, "NEW"), (y_pool, "NEW")]:
        ax.text(-2.2, yy, label, fontsize=6, color=C_COFACTOR,
                fontweight="bold", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                          edgecolor=C_COFACTOR, linewidth=1.0, alpha=0.9))


# ═══════════════════════════════════════════════════════════════════════════
# MAIN FIGURE
# ═══════════════════════════════════════════════════════════════════════════

def main():
    fig, axes = plt.subplots(1, 3, figsize=(18, 10))
    fig.patch.set_facecolor("white")

    draw_baseline(axes[0])
    draw_enzymeforge(axes[1])
    draw_enzymeforge_v3(axes[2])

    # Title
    fig.suptitle("EnzymeForge: Architecture Variants",
                 fontsize=16, fontweight="bold", color=C_TEXT, y=0.98)

    # Legend
    legend_elements = [
        mpatches.Patch(facecolor=C_SEQ, label="Sequence branch"),
        mpatches.Patch(facecolor=C_STRUCT, label="Structure branch"),
        mpatches.Patch(facecolor=C_COFACTOR, label="Cofactor branch"),
        mpatches.Patch(facecolor=C_FUSION, label="Fusion (BridgeNet)"),
        mpatches.Patch(facecolor=C_ATTN, label="Attention"),
        mpatches.Patch(facecolor=C_POOL, label="Pooling"),
        mpatches.Patch(facecolor=C_HEAD, label="Classification"),
    ]
    fig.legend(handles=legend_elements, loc="lower center",
               ncol=7, fontsize=8.5, frameon=True,
               edgecolor=C_BORDER, fancybox=True,
               bbox_to_anchor=(0.5, 0.01))

    plt.tight_layout(rect=[0, 0.04, 1, 0.96])

    # Save
    out_dir = "/home/hanlehngoc080601@gmail.com/Documents/ai-researcher/EnzymeML/figures"
    import os
    os.makedirs(out_dir, exist_ok=True)

    fig.savefig(f"{out_dir}/enzymeforge_architecture.png",
                dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(f"{out_dir}/enzymeforge_architecture.pdf",
                bbox_inches="tight", facecolor="white")
    print(f"Saved to {out_dir}/enzymeforge_architecture.png")
    print(f"Saved to {out_dir}/enzymeforge_architecture.pdf")
    plt.close()


if __name__ == "__main__":
    main()
