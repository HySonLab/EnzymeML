#!/usr/bin/env python3
"""
Generate all figures for the EnzymeForge paper.

Produces 4 main figures and 4 supplementary figures in publication-quality
PDF format following Nature style guidelines (Helvetica/Arial, >= 7pt font,
single-column 89mm / double-column 183mm widths).

Usage:
    python generate_all_figures.py
    python generate_all_figures.py --results-dir ../results --output-dir .
"""

import argparse
import os
import sys
import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Nature-style constants
# ---------------------------------------------------------------------------
MM_TO_INCH = 1 / 25.4
SINGLE_COL_MM = 89
DOUBLE_COL_MM = 183
SINGLE_COL = SINGLE_COL_MM * MM_TO_INCH  # ~3.50 in
DOUBLE_COL = DOUBLE_COL_MM * MM_TO_INCH  # ~7.20 in
MIN_FONT = 7
DPI = 300

# Colour palette (colour-blind friendly, loosely Okabe-Ito)
PALETTE = [
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#009E73",  # bluish green
    "#CC79A7",  # reddish purple
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#F0E442",  # yellow
    "#000000",  # black
]

# Model display order used across figures
MODEL_ORDER = [
    "ProteInfer",
    "ProtCNN",
    "ESM-2",
    "ESM-2 + struct",
    "EnzymeForge-S",
    "EnzymeForge-M",
    "EnzymeForge-L",
]

EC_CLASSES = {
    1: "Oxidoreductases",
    2: "Transferases",
    3: "Hydrolases",
    4: "Lyases",
    5: "Isomerases",
    6: "Ligases",
    7: "Translocases",
}


# ---------------------------------------------------------------------------
# Style setup
# ---------------------------------------------------------------------------

def _set_nature_style():
    """Configure matplotlib for Nature-quality output."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "figure.dpi": DPI,
        "savefig.dpi": DPI,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,       # editable text in PDF
        "ps.fonttype": 42,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "lines.linewidth": 1.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

def _load_or_dummy_aggregated(results_dir: str) -> pd.DataFrame:
    """Load aggregated_results.csv or synthesise dummy data."""
    path = os.path.join(results_dir, "aggregated_results.csv")
    if os.path.isfile(path):
        return pd.read_csv(path)

    warnings.warn(f"{path} not found -- using dummy data for layout testing.")
    rng = np.random.default_rng(42)
    rows = []
    for model in MODEL_ORDER:
        for split in ["standard", "mechsplit"]:
            for seed in range(5):
                f1 = rng.uniform(0.55, 0.95)
                if split == "mechsplit":
                    f1 -= rng.uniform(0.05, 0.20)
                rows.append({
                    "model": model,
                    "split": split,
                    "seed": seed,
                    "f1_macro": np.clip(f1, 0, 1),
                    "accuracy": np.clip(f1 + rng.uniform(-0.03, 0.03), 0, 1),
                })
    return pd.DataFrame(rows)


def _load_or_dummy_master(results_dir: str) -> pd.DataFrame:
    """Load master_results.csv or synthesise dummy data."""
    path = os.path.join(results_dir, "master_results.csv")
    if os.path.isfile(path):
        return pd.read_csv(path)

    warnings.warn(f"{path} not found -- using dummy data for layout testing.")
    rng = np.random.default_rng(99)
    rows = []
    variants = MODEL_ORDER + [
        "EnzymeForge-L (no struct)",
        "EnzymeForge-L (no cofactor)",
        "EnzymeForge-L (no cross-attn)",
    ]
    for variant in variants:
        for ec in range(1, 8):
            for seed in range(5):
                f1 = rng.uniform(0.40, 0.95)
                rows.append({
                    "variant": variant,
                    "ec_class": ec,
                    "seed": seed,
                    "f1": np.clip(f1, 0, 1),
                    "loss": rng.uniform(0.1, 0.6),
                    "epoch": None,
                })
    # Training curves
    for variant in ["EnzymeForge-S", "EnzymeForge-M", "EnzymeForge-L"]:
        for seed in range(3):
            for epoch in range(1, 51):
                loss = 1.0 * np.exp(-0.05 * epoch) + rng.normal(0, 0.02)
                f1 = 0.9 * (1 - np.exp(-0.08 * epoch)) + rng.normal(0, 0.01)
                rows.append({
                    "variant": variant,
                    "ec_class": None,
                    "seed": seed,
                    "f1": np.clip(f1, 0, 1),
                    "loss": max(loss, 0.01),
                    "epoch": epoch,
                })
    return pd.DataFrame(rows)


def _dummy_sensitivity_data() -> pd.DataFrame:
    """Dummy MechSplit sensitivity sweep data."""
    rng = np.random.default_rng(7)
    rows = []
    for threshold in np.arange(0.3, 0.75, 0.05):
        for metric in ["test_set_size", "num_clusters"]:
            val = rng.uniform(500, 3000) if metric == "test_set_size" else rng.uniform(20, 200)
            rows.append({"threshold": round(threshold, 2), "metric": metric, "value": val})
    return pd.DataFrame(rows)


def _dummy_matched_freq_data() -> pd.DataFrame:
    """Dummy matched-frequency control data."""
    rng = np.random.default_rng(11)
    rows = []
    for model in MODEL_ORDER:
        ms_deg = rng.uniform(0.05, 0.22)
        mf_deg = rng.uniform(0.02, 0.12)
        rows.append({"model": model, "control": "mechsplit", "degradation": ms_deg})
        rows.append({"model": model, "control": "matched_freq", "degradation": mf_deg})
    return pd.DataFrame(rows)


def _dummy_alphafill_data() -> pd.DataFrame:
    """Dummy AlphaFill coverage data."""
    rng = np.random.default_rng(13)
    rows = []
    for ec in range(1, 8):
        rows.append({
            "ec_class": ec,
            "ec_name": EC_CLASSES[ec],
            "coverage": rng.uniform(0.30, 0.95),
            "n_structures": int(rng.integers(200, 5000)),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figure 1 -- Architecture placeholder
# ---------------------------------------------------------------------------

def generate_fig1(output_dir: str, **_kwargs):
    """Fig 1: Architecture diagram placeholder."""
    fig, ax = plt.subplots(figsize=(DOUBLE_COL, DOUBLE_COL * 0.55))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(
        0.5, 0.5,
        "Architecture diagram\n\nCreate in draw.io / BioRender\n\n"
        "Show: ESM-2 encoder \u2192 cross-attention with\n"
        "AlphaFill structural features \u2192 EC classification head",
        ha="center", va="center", fontsize=10,
        bbox=dict(boxstyle="round,pad=0.5", fc="#f0f0f0", ec="#999999"),
    )
    ax.set_axis_off()
    ax.set_title("Figure 1: EnzymeForge architecture", fontweight="bold", pad=10)
    out = os.path.join(output_dir, "fig1_architecture.pdf")
    fig.savefig(out)
    plt.close(fig)
    print(f"  Saved {out}")


# ---------------------------------------------------------------------------
# Figure 2 -- MechSplit benchmark
# ---------------------------------------------------------------------------

def generate_fig2(output_dir: str, agg_df: pd.DataFrame, **_kwargs):
    """Fig 2: MechSplit degradation benchmark (two panels)."""
    fig, (ax_left, ax_right) = plt.subplots(
        1, 2, figsize=(DOUBLE_COL, SINGLE_COL * 0.75),
        gridspec_kw={"width_ratios": [1.4, 1]},
    )

    # --- Left panel: standard vs mechsplit F1 per model ---
    models_in_data = [m for m in MODEL_ORDER if m in agg_df["model"].unique()]
    x = np.arange(len(models_in_data))
    width = 0.35

    for i, split in enumerate(["standard", "mechsplit"]):
        means, stds = [], []
        for m in models_in_data:
            subset = agg_df[(agg_df["model"] == m) & (agg_df["split"] == split)]
            means.append(subset["f1_macro"].mean())
            stds.append(subset["f1_macro"].std())
        offset = -width / 2 + i * width
        ax_left.bar(
            x + offset, means, width, yerr=stds,
            label=split.replace("mechsplit", "MechSplit"),
            color=PALETTE[i], edgecolor="white", linewidth=0.4,
            capsize=2, error_kw={"linewidth": 0.6},
        )

    ax_left.set_xticks(x)
    ax_left.set_xticklabels(models_in_data, rotation=35, ha="right")
    ax_left.set_ylabel("Macro F1")
    ax_left.set_ylim(0, 1.05)
    ax_left.legend(frameon=False)
    ax_left.set_title("a", fontweight="bold", loc="left", pad=6)

    # --- Right panel: performance delta ---
    deltas, delta_stds = [], []
    for m in models_in_data:
        std_f1 = agg_df[(agg_df["model"] == m) & (agg_df["split"] == "standard")]["f1_macro"]
        ms_f1 = agg_df[(agg_df["model"] == m) & (agg_df["split"] == "mechsplit")]["f1_macro"]
        delta = std_f1.mean() - ms_f1.mean()
        deltas.append(delta)
        delta_stds.append(np.sqrt(std_f1.std() ** 2 + ms_f1.std() ** 2))

    colors = [PALETTE[1] if d > 0.10 else PALETTE[0] for d in deltas]
    ax_right.barh(x, deltas, xerr=delta_stds, color=colors,
                  edgecolor="white", linewidth=0.4,
                  capsize=2, error_kw={"linewidth": 0.6})
    ax_right.set_yticks(x)
    ax_right.set_yticklabels(models_in_data)
    ax_right.set_xlabel("\u0394 F1 (standard \u2212 MechSplit)")
    ax_right.axvline(0, color="grey", linewidth=0.5, linestyle="--")
    ax_right.set_title("b", fontweight="bold", loc="left", pad=6)

    fig.tight_layout()
    out = os.path.join(output_dir, "fig2_mechsplit_benchmark.pdf")
    fig.savefig(out)
    plt.close(fig)
    print(f"  Saved {out}")


# ---------------------------------------------------------------------------
# Figure 3 -- Ablation study
# ---------------------------------------------------------------------------

def generate_fig3(output_dir: str, master_df: pd.DataFrame, **_kwargs):
    """Fig 3: Ablation grouped bar chart on MechSplit."""
    ablation_variants = [
        "EnzymeForge-L",
        "EnzymeForge-L (no struct)",
        "EnzymeForge-L (no cofactor)",
        "EnzymeForge-L (no cross-attn)",
        "EnzymeForge-M",
        "EnzymeForge-S",
    ]
    variants_present = [v for v in ablation_variants if v in master_df["variant"].unique()]

    # Aggregate over EC classes per variant/seed, then over seeds
    sub = master_df[
        master_df["variant"].isin(variants_present) & master_df["ec_class"].notna()
    ].copy()
    seed_means = sub.groupby(["variant", "seed"])["f1"].mean().reset_index()
    summary = seed_means.groupby("variant")["f1"].agg(["mean", "std"]).reindex(variants_present)

    fig, ax = plt.subplots(figsize=(SINGLE_COL, SINGLE_COL * 0.8))
    x = np.arange(len(variants_present))
    bars = ax.bar(
        x, summary["mean"], yerr=summary["std"],
        color=[PALETTE[i % len(PALETTE)] for i in range(len(variants_present))],
        edgecolor="white", linewidth=0.4,
        capsize=3, error_kw={"linewidth": 0.6},
    )
    ax.set_xticks(x)
    ax.set_xticklabels(variants_present, rotation=40, ha="right", fontsize=6.5)
    ax.set_ylabel("Macro F1 (MechSplit)")
    ax.set_ylim(0, 1.05)
    ax.set_title("Ablation study", fontsize=8, pad=8)

    fig.tight_layout()
    out = os.path.join(output_dir, "fig3_ablation.pdf")
    fig.savefig(out)
    plt.close(fig)
    print(f"  Saved {out}")


# ---------------------------------------------------------------------------
# Figure 4 -- Per-EC heatmap
# ---------------------------------------------------------------------------

def generate_fig4(output_dir: str, master_df: pd.DataFrame, **_kwargs):
    """Fig 4: Heatmap of F1 per EC class x model."""
    sub = master_df[master_df["ec_class"].notna()].copy()
    sub["ec_class"] = sub["ec_class"].astype(int)
    models = [v for v in MODEL_ORDER if v in sub["variant"].unique()]

    pivot = sub.groupby(["ec_class", "variant"])["f1"].mean().unstack()
    pivot = pivot.reindex(index=range(1, 8), columns=models)

    fig, ax = plt.subplots(figsize=(SINGLE_COL, SINGLE_COL * 0.75))
    im = ax.imshow(pivot.values, aspect="auto", cmap="YlOrRd", vmin=0, vmax=1)

    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, rotation=45, ha="right", fontsize=6.5)
    ax.set_yticks(range(7))
    ax.set_yticklabels([f"EC {i}" for i in range(1, 8)])

    # Annotate cells
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.values[i, j]
            if np.isfinite(val):
                colour = "white" if val > 0.65 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=6, color=colour)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Macro F1", fontsize=7)
    cbar.ax.tick_params(labelsize=6)
    ax.set_title("Per-EC-class performance", fontsize=8, pad=8)

    fig.tight_layout()
    out = os.path.join(output_dir, "fig4_per_ec_heatmap.pdf")
    fig.savefig(out)
    plt.close(fig)
    print(f"  Saved {out}")


# ---------------------------------------------------------------------------
# Supplementary Figure S1 -- MechSplit sensitivity
# ---------------------------------------------------------------------------

def generate_figS1(output_dir: str, **_kwargs):
    """Fig S1: MechSplit sensitivity to threshold."""
    df = _dummy_sensitivity_data()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(DOUBLE_COL, SINGLE_COL * 0.65))

    ts_df = df[df["metric"] == "test_set_size"]
    ax1.plot(ts_df["threshold"], ts_df["value"], "o-", color=PALETTE[0], markersize=4)
    ax1.set_xlabel("Sequence identity threshold")
    ax1.set_ylabel("Test set size")
    ax1.set_title("a", fontweight="bold", loc="left", pad=6)
    ax1.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))

    nc_df = df[df["metric"] == "num_clusters"]
    ax2.plot(nc_df["threshold"], nc_df["value"], "s-", color=PALETTE[1], markersize=4)
    ax2.set_xlabel("Sequence identity threshold")
    ax2.set_ylabel("Number of clusters")
    ax2.set_title("b", fontweight="bold", loc="left", pad=6)
    ax2.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))

    fig.suptitle("MechSplit sensitivity analysis", fontsize=8, y=1.02)
    fig.tight_layout()
    out = os.path.join(output_dir, "figS1_sensitivity.pdf")
    fig.savefig(out)
    plt.close(fig)
    print(f"  Saved {out}")


# ---------------------------------------------------------------------------
# Supplementary Figure S2 -- Matched-frequency control
# ---------------------------------------------------------------------------

def generate_figS2(output_dir: str, **_kwargs):
    """Fig S2: Matched-frequency control vs MechSplit degradation."""
    df = _dummy_matched_freq_data()
    models = [m for m in MODEL_ORDER if m in df["model"].unique()]

    fig, ax = plt.subplots(figsize=(SINGLE_COL, SINGLE_COL * 0.75))
    x = np.arange(len(models))
    width = 0.35

    for i, ctrl in enumerate(["mechsplit", "matched_freq"]):
        vals = [df[(df["model"] == m) & (df["control"] == ctrl)]["degradation"].values[0]
                for m in models]
        label = "MechSplit" if ctrl == "mechsplit" else "Matched freq."
        ax.bar(x + (i - 0.5) * width, vals, width,
               label=label, color=PALETTE[i],
               edgecolor="white", linewidth=0.4)

    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=35, ha="right", fontsize=6.5)
    ax.set_ylabel("F1 degradation")
    ax.legend(frameon=False)
    ax.set_title("Matched-frequency control", fontsize=8, pad=8)

    fig.tight_layout()
    out = os.path.join(output_dir, "figS2_matched_freq.pdf")
    fig.savefig(out)
    plt.close(fig)
    print(f"  Saved {out}")


# ---------------------------------------------------------------------------
# Supplementary Figure S3 -- AlphaFill coverage
# ---------------------------------------------------------------------------

def generate_figS3(output_dir: str, **_kwargs):
    """Fig S3: AlphaFill structural coverage by EC class."""
    df = _dummy_alphafill_data()

    fig, ax = plt.subplots(figsize=(SINGLE_COL, SINGLE_COL * 0.75))
    x = np.arange(len(df))
    bars = ax.bar(x, df["coverage"], color=PALETTE[2], edgecolor="white", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels([f"EC {r.ec_class}\n({r.ec_name[:8]}...)" for _, r in df.iterrows()],
                       fontsize=6, rotation=0)
    ax.set_ylabel("AlphaFill coverage (fraction)")
    ax.set_ylim(0, 1.05)

    # Annotate n_structures
    for i, row in df.iterrows():
        ax.text(i, row["coverage"] + 0.02, f"n={row.n_structures}",
                ha="center", va="bottom", fontsize=5.5)

    ax.set_title("AlphaFill coverage by EC class", fontsize=8, pad=8)
    fig.tight_layout()
    out = os.path.join(output_dir, "figS3_alphafill_coverage.pdf")
    fig.savefig(out)
    plt.close(fig)
    print(f"  Saved {out}")


# ---------------------------------------------------------------------------
# Supplementary Figure S4 -- Training curves
# ---------------------------------------------------------------------------

def generate_figS4(output_dir: str, master_df: pd.DataFrame, **_kwargs):
    """Fig S4: Training curves (loss + F1) for key variants."""
    curve_variants = ["EnzymeForge-S", "EnzymeForge-M", "EnzymeForge-L"]
    curve_variants = [v for v in curve_variants if v in master_df["variant"].unique()]
    sub = master_df[master_df["epoch"].notna() & master_df["variant"].isin(curve_variants)].copy()

    n_var = len(curve_variants)
    if n_var == 0:
        warnings.warn("No training-curve data found; skipping Fig S4.")
        return

    fig, axes = plt.subplots(n_var, 2, figsize=(DOUBLE_COL, SINGLE_COL * 0.6 * n_var),
                             sharex="col")
    if n_var == 1:
        axes = axes[np.newaxis, :]

    for row_idx, variant in enumerate(curve_variants):
        vdf = sub[sub["variant"] == variant]
        seed_groups = vdf.groupby("seed")

        # Loss
        ax_loss = axes[row_idx, 0]
        for seed, sdf in seed_groups:
            sdf_sorted = sdf.sort_values("epoch")
            ax_loss.plot(sdf_sorted["epoch"], sdf_sorted["loss"],
                         alpha=0.4, color=PALETTE[0], linewidth=0.7)
        mean_loss = vdf.groupby("epoch")["loss"].mean().sort_index()
        ax_loss.plot(mean_loss.index, mean_loss.values, color=PALETTE[0], linewidth=1.2)
        ax_loss.set_ylabel("Loss")
        ax_loss.set_title(f"{variant} -- loss", fontsize=7, pad=4)

        # F1
        ax_f1 = axes[row_idx, 1]
        for seed, sdf in seed_groups:
            sdf_sorted = sdf.sort_values("epoch")
            ax_f1.plot(sdf_sorted["epoch"], sdf_sorted["f1"],
                       alpha=0.4, color=PALETTE[1], linewidth=0.7)
        mean_f1 = vdf.groupby("epoch")["f1"].mean().sort_index()
        ax_f1.plot(mean_f1.index, mean_f1.values, color=PALETTE[1], linewidth=1.2)
        ax_f1.set_ylabel("Macro F1")
        ax_f1.set_title(f"{variant} -- F1", fontsize=7, pad=4)

    axes[-1, 0].set_xlabel("Epoch")
    axes[-1, 1].set_xlabel("Epoch")

    fig.tight_layout()
    out = os.path.join(output_dir, "figS4_training_curves.pdf")
    fig.savefig(out)
    plt.close(fig)
    print(f"  Saved {out}")


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def generate_all(results_dir: str, output_dir: str):
    """Generate every figure for the EnzymeForge paper."""
    _set_nature_style()
    os.makedirs(output_dir, exist_ok=True)

    print(f"Results dir : {results_dir}")
    print(f"Output dir  : {output_dir}")
    print()

    agg_df = _load_or_dummy_aggregated(results_dir)
    master_df = _load_or_dummy_master(results_dir)

    kwargs = dict(
        output_dir=output_dir,
        agg_df=agg_df,
        master_df=master_df,
    )

    print("Main figures:")
    generate_fig1(**kwargs)
    generate_fig2(**kwargs)
    generate_fig3(**kwargs)
    generate_fig4(**kwargs)

    print("\nSupplementary figures:")
    generate_figS1(**kwargs)
    generate_figS2(**kwargs)
    generate_figS3(**kwargs)
    generate_figS4(**kwargs)

    print("\nDone. All figures saved to:", output_dir)


def main():
    parser = argparse.ArgumentParser(
        description="Generate all EnzymeForge paper figures.",
    )
    parser.add_argument(
        "--results-dir",
        default=os.path.join(os.path.dirname(__file__), "..", "results"),
        help="Directory containing aggregated_results.csv and master_results.csv "
             "(default: ../results relative to this script)",
    )
    parser.add_argument(
        "--output-dir",
        default=os.path.dirname(__file__) or ".",
        help="Directory to save PDF figures (default: same directory as this script)",
    )
    args = parser.parse_args()
    generate_all(args.results_dir, args.output_dir)


if __name__ == "__main__":
    main()
