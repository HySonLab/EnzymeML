"""Generate publication-quality EnzymeForge architecture diagram."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

# ── Publication defaults ──
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 8,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
})

# ── Okabe-Ito colorblind-safe palette ──
C = {
    'seq':      '#56B4E9',  # sky blue — sequence
    'struct':   '#009E73',  # green — structure
    'cof':      '#E69F00',  # orange — cofactor
    'forgeas':  '#CC79A7',  # purple — ForgeAS
    'fusion':   '#333333',  # dark grey — fusion
    'output':   '#D55E00',  # vermillion — output/loss
    'frozen':   '#BBBBBB',  # light grey — frozen backbone
    'white':    '#FFFFFF',
}


def rounded_box(ax, x, y, w, h, text, color, fontsize=7, textcolor='white',
                alpha=1.0, linewidth=0.8, edgecolor=None):
    """Draw a rounded rectangle with centered text."""
    ec = edgecolor or color
    box = FancyBboxPatch(
        (x - w/2, y - h/2), w, h,
        boxstyle="round,pad=0.02",
        facecolor=color, edgecolor=ec,
        linewidth=linewidth, alpha=alpha,
        transform=ax.transData, zorder=2
    )
    ax.add_patch(box)
    ax.text(x, y, text, ha='center', va='center', fontsize=fontsize,
            color=textcolor, fontweight='bold', zorder=3)


def arrow(ax, x1, y1, x2, y2, color='#555555'):
    """Draw a simple arrow between two points."""
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color,
                                lw=1.0, shrinkA=2, shrinkB=2),
                zorder=1)


def draw_architecture(ax, title_text):
    """Draw the full EnzymeForge architecture."""
    ax.set_xlim(-0.5, 10.5)
    ax.set_ylim(-0.5, 11.5)
    ax.set_aspect('equal')
    ax.axis('off')

    bw, bh = 2.0, 0.55  # box width, height
    sw = 1.8  # smaller box width

    # ── Row 1: Frozen backbones (top) ──
    y_bb = 10.5
    rounded_box(ax, 1.3, y_bb, sw, bh, 'ProtTrans', C['frozen'],
                textcolor='#333', fontsize=6.5)
    rounded_box(ax, 3.8, y_bb, sw, bh, 'AlphaFold DB', C['frozen'],
                textcolor='#333', fontsize=6.5)
    rounded_box(ax, 6.3, y_bb, sw, bh, 'AlphaFill', C['frozen'],
                textcolor='#333', fontsize=6.5)
    rounded_box(ax, 8.8, y_bb, sw, bh, 'ESM-2 (frozen)', C['frozen'],
                textcolor='#333', fontsize=6.5)

    # ── Row 2: Input features ──
    y_in = 9.3
    rounded_box(ax, 1.3, y_in, sw, bh, 'Seq. embeddings\n[B, L, 1024]',
                C['seq'], fontsize=5.5)
    rounded_box(ax, 3.8, y_in, sw, bh, 'CA coordinates\n[B, L, 3]',
                C['struct'], fontsize=5.5)
    rounded_box(ax, 6.3, y_in, sw, bh, 'Cofactor ID\n[B, 21]',
                C['cof'], fontsize=5.5)
    rounded_box(ax, 8.8, y_in, sw, bh, 'Per-residue emb.\n[B, L, 1280]',
                C['forgeas'], fontsize=5.5)

    # Arrows backbone -> input
    for x in [1.3, 3.8, 6.3, 8.8]:
        arrow(ax, x, y_bb - bh/2, x, y_in + bh/2)

    # ── Row 3: Per-branch encoders ──
    y_enc = 7.9
    rounded_box(ax, 1.3, y_enc, sw, bh, 'Linear + LN\n→ [B, L, 256]',
                C['seq'], fontsize=5.5)
    rounded_box(ax, 3.8, y_enc, sw, bh, 'GearNet (1 layer)\n→ [B, L, 256]',
                C['struct'], fontsize=5.5)
    rounded_box(ax, 6.3, y_enc, sw, bh, 'MLP + LN\n→ [B, 256]',
                C['cof'], fontsize=5.5)
    rounded_box(ax, 8.8, y_enc, sw, bh, 'GNN + X-Attn\n→ [B, L, 130]',
                C['forgeas'], fontsize=5.5)

    for x in [1.3, 3.8, 6.3, 8.8]:
        arrow(ax, x, y_in - bh/2, x, y_enc + bh/2)

    # ── Row 4: LayerNorm + Mean Pool ──
    y_ln = 6.7
    for i, (x, c) in enumerate([(1.3, C['seq']), (3.8, C['struct']),
                                 (6.3, C['cof']), (8.8, C['forgeas'])]):
        rounded_box(ax, x, y_ln, sw, 0.45, 'LayerNorm + Pool',
                    c, fontsize=5.5, alpha=0.7)
        arrow(ax, x, y_enc - bh/2, x, y_ln + 0.45/2)

    # Label the 4th branch
    ax.text(8.8, 6.05, 'ForgeAS\n(4th modality)', ha='center', va='top',
            fontsize=5.5, color=C['forgeas'], fontstyle='italic')

    # ── Row 5: Fusion ──
    y_fuse = 5.3
    # Draw converging arrows
    for x in [1.3, 3.8, 6.3, 8.8]:
        arrow(ax, x, y_ln - 0.45/2, 5.05, y_fuse + bh/2)

    rounded_box(ax, 5.05, y_fuse, 3.5, 0.65,
                'BridgeNetQuad\n(4-way gated cross-attention)',
                C['fusion'], fontsize=6.5)

    # Gating annotation
    ax.text(7.2, y_fuse, '  αᵢ ∈ [0,1]\n  per modality',
            ha='left', va='center', fontsize=5, color='#777',
            fontstyle='italic')

    # ── Row 6: Cross-attention + Pooling ──
    y_ca = 4.0
    arrow(ax, 5.05, y_fuse - 0.65/2, 5.05, y_ca + bh/2)
    rounded_box(ax, 5.05, y_ca, 3.0, bh,
                'CrossAttentionBlock\n(4 heads, 256d)',
                C['fusion'], fontsize=6)

    y_pool = 3.0
    arrow(ax, 5.05, y_ca - bh/2, 5.05, y_pool + bh/2)
    rounded_box(ax, 5.05, y_pool, 2.5, bh,
                'AttentionPooling\n→ [B, 256]',
                C['fusion'], fontsize=6, alpha=0.85)

    # ── Row 7: Two classifier options ──
    y_cls = 1.6
    # Flat classifier
    arrow(ax, 5.05, y_pool - bh/2, 3.0, y_cls + bh/2)
    rounded_box(ax, 3.0, y_cls, 2.2, 0.6,
                'Flat Classifier\n256 → 5,106 EC',
                C['output'], fontsize=6)

    # AR head
    arrow(ax, 5.05, y_pool - bh/2, 7.1, y_cls + bh/2)
    rounded_box(ax, 7.1, y_cls, 2.2, 0.6,
                'AR EC Head\nL1→L2→L3→L4',
                C['output'], fontsize=6)

    ax.text(5.05, y_cls, 'OR', ha='center', va='center',
            fontsize=8, fontweight='bold', color='#999')

    # ── Row 8: Loss ──
    y_loss = 0.4
    arrow(ax, 3.0, y_cls - 0.6/2, 3.0, y_loss + 0.4/2)
    arrow(ax, 7.1, y_cls - 0.6/2, 7.1, y_loss + 0.4/2)
    rounded_box(ax, 3.0, y_loss, 1.8, 0.4,
                'Focal Loss', '#AA3333', fontsize=6)
    rounded_box(ax, 7.1, y_loss, 1.8, 0.4,
                'Hierarchical Loss', '#AA3333', fontsize=6)

    # ── Title ──
    ax.text(5.05, 11.3, title_text, ha='center', va='bottom',
            fontsize=9, fontweight='bold')


# ── Create figure ──
fig, ax = plt.subplots(1, 1, figsize=(7.2, 6.5))
draw_architecture(ax, 'EnzymeForge: 4-Modality Architecture')

# ── Legend ──
legend_elements = [
    mpatches.Patch(facecolor=C['seq'], label='Sequence (ProtTrans)'),
    mpatches.Patch(facecolor=C['struct'], label='Structure (GearNet)'),
    mpatches.Patch(facecolor=C['cof'], label='Cofactor (AlphaFill)'),
    mpatches.Patch(facecolor=C['forgeas'], label='Active site (ForgeAS)'),
    mpatches.Patch(facecolor=C['fusion'], label='Fusion / Attention'),
    mpatches.Patch(facecolor=C['output'], label='Classification / Loss'),
    mpatches.Patch(facecolor=C['frozen'], label='Frozen backbone'),
]
fig.legend(handles=legend_elements, loc='lower center', ncol=4,
           fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, -0.02))

plt.tight_layout()
plt.savefig('../figures/architecture.pdf', dpi=300)
plt.savefig('../figures/architecture.png', dpi=300)
print('Saved architecture.pdf and architecture.png')
