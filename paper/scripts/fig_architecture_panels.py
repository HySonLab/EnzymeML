"""Generate multi-panel architecture figure with detailed component breakdowns.

SUPERSEDED. Figure 1 is no longer built from this script. The shipped figure is
paper/figures/architecture_panels_latest.pdf, exported by hand from
paper/figures/architecture_panels_latest.drawio (see the comment block at
paper/sections/results.tex:5-13). This file is kept because it still documents
the panel layout, but its output is not what the paper ships -- do not assume a
label here matches the figure.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 8,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.08,
})

# Okabe-Ito colorblind-safe
C = {
    'seq':    '#56B4E9',
    'struct': '#009E73',
    'cof':    '#E69F00',
    'forgeas':'#CC79A7',
    'fusion': '#333333',
    'output': '#D55E00',
    'frozen': '#BBBBBB',
    'gate':   '#8B6914',
    'attn':   '#555555',
    'white':  '#FFFFFF',
    'bg':     '#F8F8F8',
}

def box(ax, x, y, w, h, text, color, fs=6.5, tc='white', alpha=1.0, lw=0.6, ec=None):
    ec = ec or color
    b = FancyBboxPatch((x-w/2, y-h/2), w, h, boxstyle="round,pad=0.015",
                        facecolor=color, edgecolor=ec, linewidth=lw, alpha=alpha, zorder=2)
    ax.add_patch(b)
    ax.text(x, y, text, ha='center', va='center', fontsize=fs, color=tc,
            fontweight='bold', zorder=3, linespacing=1.1)

def arr(ax, x1, y1, x2, y2, color='#555', lw=0.8):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color, lw=lw,
                                shrinkA=1, shrinkB=1), zorder=1)

def darr(ax, x1, y1, x2, y2, color='#555', lw=0.8):
    """Dashed arrow."""
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color, lw=lw,
                                shrinkA=1, shrinkB=1, linestyle='dashed'), zorder=1)

# ═══════════════════════════════════════════════════════════════════════
# Create figure with 3 panels: (a) overview, (b) BridgeNetQuad, (c) ForgeAS
# ═══════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(7.5, 9.5))

# Panel layout: (a) top-left, (b) top-right, (c) bottom full-width
gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 0.9], hspace=0.35, wspace=0.25)
ax_a = fig.add_subplot(gs[0, 0])
ax_b = fig.add_subplot(gs[0, 1])
ax_c = fig.add_subplot(gs[1, :])

# ═══════════════════════════════════════════════════════════════════════
# Panel (a): High-level pipeline overview
# ═══════════════════════════════════════════════════════════════════════
ax = ax_a
ax.set_xlim(-0.5, 8.5)
ax.set_ylim(-0.3, 10.5)
ax.set_aspect('equal')
ax.axis('off')
ax.text(0, 10.2, '(a) Overall pipeline', fontsize=9, fontweight='bold')

bw, bh = 1.6, 0.5
cx = [1, 3, 5, 7]  # 4 columns
labels = ['Seq. embed.\n[B, L, 1280]', 'Backbone\n[B, L, 5, 3]', 'Cofactor\n[B, L, 21]', 'ForgeAS\n[B, L, 130]']
colors = [C['seq'], C['struct'], C['cof'], C['forgeas']]

# Frozen backbones
y = 9.5
for i, (x, lab) in enumerate(zip(cx, ['ESM-2 650M\n(frozen)', 'AlphaFold', 'AlphaFill', 'ForgeAS\n(cached)'])):
    box(ax, x, y, bw, 0.5, lab, C['frozen'], tc='#333', fs=5)

# Input features
y = 8.5
for i, (x, lab, col) in enumerate(zip(cx, labels, colors)):
    box(ax, x, y, bw, bh, lab, col, fs=5)
    arr(ax, x, 9.5-0.25, x, 8.5+bh/2)

# Encoders
y = 7.3
enc_labels = ['Linear+LN\n→[B,L,256]', 'Proj+GearNet\n+LN→[B,L,256]', 'Linear+LN\n→[B,L,256]', 'Split proj\n+LN→[B,L,256]']
for i, (x, lab, col) in enumerate(zip(cx, enc_labels, colors)):
    box(ax, x, y, bw, bh, lab, col, fs=5)
    arr(ax, x, 8.5-bh/2, x, 7.3+bh/2)

# Fusion (encoders connect directly — no pooling before fusion in v2)
y = 5.5
for x in cx:
    arr(ax, x, 7.3-bh/2, 4, 5.5+0.35)
box(ax, 4, 5.5, 3.5, 0.55, 'BridgeNetQuad\n(see panel b)', C['fusion'], fs=6)

# Cross-attention [B,L,256]
y = 4.3
arr(ax, 4, 5.5-0.55/2, 4, 4.3+0.4/2)
box(ax, 4, 4.3, 2.8, 0.4, 'CrossAttn → [B,L,256]', C['attn'], fs=5.5)

# Attention pooling [B,256]
y = 3.3
arr(ax, 4, 4.3-0.4/2, 4, 3.3+0.4/2)
box(ax, 4, 3.3, 2.8, 0.4, 'Attn Pool → [B,256]', C['attn'], fs=5.5)

# Classifiers
y = 2.1
arr(ax, 4, 3.3-0.4/2, 2.5, 2.1+0.4/2)
arr(ax, 4, 3.3-0.4/2, 5.5, 2.1+0.4/2)
box(ax, 2.5, 2.1, 2.0, 0.45, 'Flat Classifier\n256→5106', C['output'], fs=5.5)
box(ax, 5.5, 2.1, 2.0, 0.45, 'AR EC Head\n(see panel b)', C['output'], fs=5.5)
ax.text(4, 2.1, 'OR', ha='center', va='center', fontsize=7, fontweight='bold', color='#999')

# Loss
y = 0.8
arr(ax, 2.5, 2.1-0.45/2, 2.5, 0.8+0.3/2)
arr(ax, 5.5, 2.1-0.45/2, 5.5, 0.8+0.3/2)
box(ax, 2.5, 0.8, 1.6, 0.3, 'Focal Loss', '#AA3333', fs=5.5)
box(ax, 5.5, 0.8, 1.6, 0.3, 'Hier. Loss', '#AA3333', fs=5.5)

# Note about ForgeAS caching
ax.text(7, 6.5, 'ForgeAS features\nextracted offline\nand cached',
        ha='center', va='center', fontsize=4.5, color='#777', fontstyle='italic',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='#f0f0f0', edgecolor='#ccc', lw=0.5))

# ═══════════════════════════════════════════════════════════════════════
# Panel (b): BridgeNetQuad + AR Head detail
# ═══════════════════════════════════════════════════════════════════════
ax = ax_b
ax.set_xlim(-0.5, 8.5)
ax.set_ylim(-0.3, 10.5)
ax.set_aspect('equal')
ax.axis('off')
ax.text(0, 10.2, '(b) BridgeNetQuad fusion & AR head', fontsize=9, fontweight='bold')

# Input tokens
y = 9.2
tokens = [('s', C['seq'], 1.5), ('g', C['struct'], 3.2),
          ('c', C['cof'], 4.9), ('a', C['forgeas'], 6.5)]
for name, col, x in tokens:
    box(ax, x, y, 1.2, 0.4, f'h = {name}  ∈ ℝᵈ', col, fs=5.5)

# Concat all tokens
y = 8.1
for name, col, x in tokens:
    arr(ax, x, 9.2-0.4/2, 4, 8.1+0.5/2)

box(ax, 4, 8.1, 4.5, 0.5, 'Concat [h₁; h₂; h₃; h₄]\nMLP → softmax gate  α ∈ Δ⁴', C['gate'], fs=5, tc='white')

ax.text(8, 8.1, 'Learned\nper-position\nsoftmax gate\nΣαᵢ = 1', ha='center', va='center',
        fontsize=5, color=C['gate'], fontstyle='italic')

# Weighted sum
y = 6.8
arr(ax, 4, 8.1-0.5/2, 4, 6.8+0.4/2)
box(ax, 4, 6.8, 4.5, 0.4, 'Weighted sum  z = Σᵢ αᵢ·hᵢ  →  LN + MLP', C['fusion'], fs=5)

# Transformer encoder
y = 5.7
arr(ax, 4, 6.8-0.4/2, 4, 5.7+0.45/2)
box(ax, 4, 5.7, 3.5, 0.45, 'Transformer Encoder\n4-head self-attention, d=256', C['attn'], fs=5.5)

# Attention pooling
y = 4.5
arr(ax, 4, 5.7-0.45/2, 4, 4.5+0.45/2)
box(ax, 4, 4.5, 3.5, 0.45, 'Attention Pooling\nz = Σᵢ softmax(wₚᵀzᵢ)·zᵢ', C['attn'], fs=5.5)

# AR head detail
y = 3.0
arr(ax, 4, 4.5-0.45/2, 4, 3.0+0.3)
ax.text(4, 3.2, 'Autoregressive EC Head', ha='center', va='center',
        fontsize=7, fontweight='bold')

# AR chain
levels = ['L1\n(7 classes)', 'L2\n(~70)', 'L3\n(~200)', 'L4\n(5106)']
lx = [1.2, 3.1, 5.0, 6.9]
y = 2.0
for i, (x, lab) in enumerate(zip(lx, levels)):
    box(ax, x, y, 1.4, 0.5, lab, C['output'], fs=5.5)
    # z input
    darr(ax, 4, 3.0, x, y+0.5/2, color='#888')
    # chain connection
    if i > 0:
        arr(ax, lx[i-1]+1.4/2, y, x-1.4/2, y, color=C['output'], lw=1.0)

ax.text(4, 1.1, 'p(EC) = p(l₁|z) · ∏ₖ p(lₖ|lₖ₋₁, z)', ha='center', va='center',
        fontsize=6.5, fontstyle='italic', color='#444',
        bbox=dict(boxstyle='round,pad=0.2', facecolor='#fff8e0', edgecolor='#ddd', lw=0.5))
ax.text(4, 0.5, 'Each level conditioned on\nprevious → hierarchical fallback',
        ha='center', va='center', fontsize=5, color='#777')

# ═══════════════════════════════════════════════════════════════════════
# Panel (c): ForgeAS architecture
# ═══════════════════════════════════════════════════════════════════════
ax = ax_c
ax.set_xlim(-0.5, 14.5)
ax.set_ylim(-0.3, 5.5)
ax.set_aspect('equal')
ax.axis('off')
ax.text(0, 5.2, '(c) ForgeAS active-site predictor (pretrained separately)', fontsize=9, fontweight='bold')

# Input
box(ax, 1.5, 4.2, 2.0, 0.5, 'Sequence', C['frozen'], tc='#333', fs=6)

# ESM-2
box(ax, 1.5, 3.2, 2.0, 0.5, 'ESM-2 650M\n(frozen)', C['forgeas'], fs=5.5)
arr(ax, 1.5, 4.2-0.5/2, 1.5, 3.2+0.5/2)

# Projection
box(ax, 1.5, 2.2, 2.0, 0.45, 'Linear 1280→256', C['forgeas'], fs=5.5, alpha=0.8)
arr(ax, 1.5, 3.2-0.5/2, 1.5, 2.2+0.45/2)

# Structure input
box(ax, 4.5, 4.2, 2.3, 0.5, 'AlphaFold / ESMFold\n[L, 5, 3] → Cα [L, 3]', C['struct'], fs=5)

# GNN
box(ax, 4.5, 3.2, 2.0, 0.5, 'Geometric GNN\n3-layer GATConv', C['struct'], fs=5.5)
arr(ax, 4.5, 4.2-0.5/2, 4.5, 3.2+0.5/2)

# Edge features annotation
ax.text(4.5, 2.55, '28-d edges: 16 RBF\n+ 4 quaternion + 8 sep', ha='center', va='center',
        fontsize=4.5, color='#666', fontstyle='italic')

# Cross-attention fusion
box(ax, 3, 1.3, 3.5, 0.5, 'Dual Cross-Attention\nsequence ↔ structure', C['attn'], fs=5.5)
arr(ax, 1.5, 2.2-0.45/2, 3, 1.3+0.5/2)
arr(ax, 4.5, 3.2-0.5/2, 3, 1.3+0.5/2)

# Four heads
heads = [
    ('BCE\ncatalytic\nresidue', '#C44E52', 7.5),
    ('Triplet\nEC contrastive\n→ eᵢ ∈ ℝ¹²⁸', '#4C72B0', 9.5),
    ('MLM\nregularizer', '#55A868', 11.5),
    ('MC-Dropout\nuncertainty\n→ σᵢ', '#8172B2', 13.5),
]

arr(ax, 3+3.5/2, 1.3, 7.5-1.5/2, 1.3)

for label, col, x in heads:
    box(ax, x, 1.3, 1.7, 0.65, label, col, fs=5)
    if x > 7.5:
        arr(ax, x-1.7/2-0.1, 1.3, x-1.7/2, 1.3, color='#888')

# Output
box(ax, 10.5, 0.15, 5.5, 0.45, 'Output: fᵢ = [eᵢ; p̂ᵢ; σᵢ]  ∈ ℝ¹³⁰ per residue',
    C['forgeas'], fs=6)
for _, _, x in heads:
    arr(ax, x, 1.3-0.65/2, 10.5, 0.15+0.45/2, color='#888', lw=0.6)

# The shipped ForgeAS cache is UNCALIBRATED: data/generated/forgeas_features/
# extraction_manifest.json records calibrator_fitted false, so column 0 is the
# raw MC-dropout mean. Only forgeas_features_noleak / _randctrl are calibrated.
ax.text(3, 0.15, 'MC-dropout mean\n(uncalibrated)', ha='center', va='center',
        fontsize=5, color='#777', fontstyle='italic',
        bbox=dict(boxstyle='round,pad=0.2', facecolor='#f0f0f0', edgecolor='#ccc', lw=0.5))
arr(ax, 4.5, 0.15, 10.5-5.5/2, 0.15, color='#888', lw=0.6)

# ═══════════════════════════════════════════════════════════════════════
# Legend
# ═══════════════════════════════════════════════════════════════════════
legend_elements = [
    mpatches.Patch(facecolor=C['seq'], label='Sequence'),
    mpatches.Patch(facecolor=C['struct'], label='Structure'),
    mpatches.Patch(facecolor=C['cof'], label='Cofactor'),
    mpatches.Patch(facecolor=C['forgeas'], label='ForgeAS'),
    mpatches.Patch(facecolor=C['fusion'], label='Fusion'),
    mpatches.Patch(facecolor=C['output'], label='Classifier'),
    mpatches.Patch(facecolor=C['frozen'], label='Frozen'),
]
fig.legend(handles=legend_elements, loc='lower center', ncol=7,
           fontsize=6, frameon=False, bbox_to_anchor=(0.5, -0.01))

plt.savefig('../figures/architecture_panels.pdf', dpi=300)
plt.savefig('../figures/architecture_panels.png', dpi=300)
print('Saved architecture_panels.pdf/.png')
