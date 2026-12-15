"""Figure: CLEAN under standard and entry-disjoint evaluation (MechSplit).

Grouped bars of L1/L2/L3 accuracy: CLEAN on the standard split, CLEAN
retrained on MechSplit, and the best EnzymeForge configuration on MechSplit.
CLEAN bars are the mean over its four training runs per split (the original
run, CLEAN's default seed 1234, plus retrain seeds 1-3), read from
reports/clean_baseline/; EnzymeForge bars are the 3-seed mean from the
multi-seed summary. Error bars are the standard deviation over runs.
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
CLEAN_DIR = ROOT / "reports" / "clean_baseline"
CLEAN_RETRAIN_SEEDS = (1, 2, 3)
LEVELS = ["acc$_{L1}$", "acc$_{L2}$", "acc$_{L3}$"]


def clean_runs(split: str):
    """Mean and sample SD of acc_L1..L3 over CLEAN's four runs on one split."""
    files = [CLEAN_DIR / f"clean_{split}_trained_results.json"]
    files += [CLEAN_DIR / "retrains" / f"clean_{split}_seed{s}_results.json" for s in CLEAN_RETRAIN_SEEDS]
    acc = np.array([[json.load(open(f))[f"acc_L{i}"] for i in (1, 2, 3)] for f in files])
    return acc.mean(0), acc.std(0, ddof=1)


def main():
    palette = apply_style()
    d = json.load(open(SUMMARY))["mechsplit"]["ar_scalar_forgeas"]  # EF best on MechSplit
    ef_mean = [d[f"acc_L{i}"]["mean"] for i in (1, 2, 3)]
    ef_std = [d[f"acc_L{i}"]["std"] for i in (1, 2, 3)]
    std_mean, std_sd = clean_runs("standard")
    mech_mean, mech_sd = clean_runs("mechsplit")
    print("CLEAN standard  mean", np.round(std_mean, 4), "sd", np.round(std_sd, 4))
    print("CLEAN mechsplit mean", np.round(mech_mean, 4), "sd", np.round(mech_sd, 4))

    x = np.arange(len(LEVELS))
    w = 0.26
    err = dict(capsize=3, ecolor="#333333")
    fig, ax = plt.subplots(figsize=(FULL_WIDTH, 3.4))
    ax.bar(x - w, std_mean, w, yerr=std_sd, label="CLEAN, standard split",
           color="#999999", edgecolor="white", linewidth=0.6, **err)
    ax.bar(x, mech_mean, w, yerr=mech_sd, label="CLEAN, MechSplit",
           color=palette[1], edgecolor="white", linewidth=0.6, **err)
    ax.bar(x + w, ef_mean, w, yerr=ef_std, label="EnzymeForge best, MechSplit",
           color=palette[2], edgecolor="white", linewidth=0.6, **err)

    # Drop in the four-run mean at L1.
    drop = mech_mean[0] - std_mean[0]
    ax.annotate(f"{drop*100:+.1f} pp", xy=(x[0], mech_mean[0] + mech_sd[0]),
                xytext=(x[0], mech_mean[0] + mech_sd[0] + 0.13), ha="center",
                fontsize=9, color=palette[1], fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=palette[1], lw=0.8))

    ax.set_ylabel("Accuracy")
    ax.set_xticks(x)
    ax.set_xticklabels(LEVELS)
    ax.set_ylim(0, 1.08)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False)
    ax.grid(axis="y")
    save_pdf(fig, str(OUT))


if __name__ == "__main__":
    main()
