#!/usr/bin/env python3
"""
EnzymeForge — Per-EC-Class Performance Analysis

Loads master_results.csv (or aggregates checkpoint logits), groups metrics by
EC top-level class (EC 1-7), and computes the F1 delta between 'baseline' and
'enzymeforge_v3_crossattn'.  Identifies which EC classes benefit most from
cofactor-aware modelling (expected: EC 1 — oxidoreductases).

Outputs:
  - results/per_ec_analysis.json
  - Summary table printed to stdout
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

EC_CLASS_NAMES = {
    1: "Oxidoreductases",
    2: "Transferases",
    3: "Hydrolases",
    4: "Lyases",
    5: "Isomerases",
    6: "Ligases",
    7: "Translocases",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Per-EC-class performance analysis for EnzymeForge"
    )
    parser.add_argument(
        "--master-csv",
        type=str,
        default=str(PROJECT_ROOT / "results" / "master_results.csv"),
        help="Path to master_results.csv",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=str(PROJECT_ROOT / "checkpoints"),
        help="Checkpoint directory (fallback if master CSV lacks per-EC data)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(PROJECT_ROOT / "results" / "per_ec_analysis.json"),
        help="Path to save analysis JSON",
    )
    parser.add_argument(
        "--baseline-variant",
        type=str,
        default="baseline",
        help="Variant name to use as baseline",
    )
    parser.add_argument(
        "--target-variant",
        type=str,
        default="enzymeforge_v3_crossattn",
        help="Variant name to compare against baseline",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="standard",
        help="Which split to analyse (default: standard)",
    )
    return parser.parse_args()


def load_per_ec_from_csv(csv_path: str, split: str) -> pd.DataFrame | None:
    """Try to load per-EC F1 columns from master_results.csv.

    Expects columns like 'f1_ec1', 'f1_ec2', ... 'f1_ec7'.
    Returns a DataFrame with columns: variant, seed, ec_class, f1
    or None if per-EC columns are not present.
    """
    if not os.path.exists(csv_path):
        return None

    df = pd.read_csv(csv_path)
    df = df[df["split"] == split]

    ec_cols = [c for c in df.columns if c.startswith("f1_ec")]
    if not ec_cols:
        return None

    rows = []
    for _, row in df.iterrows():
        for col in ec_cols:
            ec_num = int(col.replace("f1_ec", ""))
            rows.append({
                "variant": row["variant"],
                "seed": row.get("seed", 0),
                "ec_class": ec_num,
                "f1": row[col],
            })
    return pd.DataFrame(rows)


def load_per_ec_from_checkpoints(
    checkpoint_dir: str, split: str, variants: list[str], seeds: list[int]
) -> pd.DataFrame | None:
    """Fallback: load per-EC metrics from individual result JSONs."""
    results_dir = PROJECT_ROOT / "results"
    rows = []
    for variant in variants:
        for seed in seeds:
            json_path = results_dir / f"{variant}_{split}_seed_{seed}.json"
            if not json_path.exists():
                continue
            with open(json_path) as f:
                data = json.load(f)
            per_ec = data.get("per_ec_f1", {})
            for ec_key, f1_val in per_ec.items():
                ec_num = int(str(ec_key).replace("ec", "").replace("EC", ""))
                rows.append({
                    "variant": variant,
                    "seed": seed,
                    "ec_class": ec_num,
                    "f1": f1_val,
                })
    if not rows:
        return None
    return pd.DataFrame(rows)


def compute_deltas(
    df: pd.DataFrame, baseline: str, target: str
) -> pd.DataFrame:
    """Compute per-EC mean F1 and delta (target - baseline)."""
    grouped = (
        df.groupby(["variant", "ec_class"])["f1"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )

    base_df = grouped[grouped["variant"] == baseline][
        ["ec_class", "mean"]
    ].rename(columns={"mean": "baseline_f1"})

    target_df = grouped[grouped["variant"] == target][
        ["ec_class", "mean", "std"]
    ].rename(columns={"mean": "target_f1", "std": "target_std"})

    merged = pd.merge(base_df, target_df, on="ec_class", how="outer")
    merged["delta_f1"] = merged["target_f1"] - merged["baseline_f1"]
    merged["ec_name"] = merged["ec_class"].map(EC_CLASS_NAMES)
    merged = merged.sort_values("ec_class")
    return merged


def print_summary(delta_df: pd.DataFrame, baseline: str, target: str) -> None:
    """Print a formatted summary table."""
    print()
    print("=" * 78)
    print(f"  Per-EC F1 Analysis: {target} vs {baseline}")
    print("=" * 78)
    header = f"  {'EC':>4}  {'Class Name':<22}  {'Baseline F1':>11}  " \
             f"{'Target F1':>9}  {'Delta':>7}  {'Std':>6}"
    print(header)
    print("  " + "-" * 74)

    for _, row in delta_df.iterrows():
        ec = int(row["ec_class"])
        name = row.get("ec_name", "?") or "?"
        bf1 = row.get("baseline_f1", float("nan"))
        tf1 = row.get("target_f1", float("nan"))
        delta = row.get("delta_f1", float("nan"))
        std = row.get("target_std", float("nan"))
        marker = " ***" if ec == 1 else ""

        bf1_s = f"{bf1:.4f}" if not np.isnan(bf1) else "   N/A"
        tf1_s = f"{tf1:.4f}" if not np.isnan(tf1) else "  N/A"
        d_s = f"{delta:+.4f}" if not np.isnan(delta) else "  N/A"
        std_s = f"{std:.4f}" if not np.isnan(std) else " N/A"

        print(f"  EC {ec:>1}  {name:<22}  {bf1_s:>11}  {tf1_s:>9}  "
              f"{d_s:>7}  {std_s:>6}{marker}")

    print()
    # Identify best-helped EC class
    best_row = delta_df.loc[delta_df["delta_f1"].idxmax()]
    best_ec = int(best_row["ec_class"])
    best_name = best_row.get("ec_name", "?")
    best_delta = best_row["delta_f1"]
    print(f"  Largest gain: EC {best_ec} ({best_name}) "
          f"with delta F1 = {best_delta:+.4f}")

    if best_ec == 1:
        print("  This confirms the hypothesis: cofactor features help "
              "oxidoreductases the most.")
    else:
        print(f"  NOTE: Expected EC 1 (Oxidoreductases) to benefit most, "
              f"but EC {best_ec} ({best_name}) showed the largest gain.")
    print("=" * 78)
    print()


def main() -> None:
    args = parse_args()
    seeds = [42, 123, 456, 789, 1024]
    variants_needed = [args.baseline_variant, args.target_variant]

    # Try loading from master CSV first
    df = load_per_ec_from_csv(args.master_csv, args.split)

    # Fallback: load from individual result JSONs
    if df is None or df.empty:
        print("Per-EC columns not found in master CSV. "
              "Falling back to individual result JSONs ...")
        df = load_per_ec_from_checkpoints(
            args.checkpoint_dir, args.split, variants_needed, seeds
        )

    if df is None or df.empty:
        print("ERROR: No per-EC F1 data found. Run evaluate_all.sh first "
              "and ensure per_ec_f1 is included in result JSONs.")
        sys.exit(1)

    # Filter to the two variants we care about
    df = df[df["variant"].isin(variants_needed)]

    if df[df["variant"] == args.baseline_variant].empty:
        print(f"ERROR: No data for baseline variant '{args.baseline_variant}'")
        sys.exit(1)
    if df[df["variant"] == args.target_variant].empty:
        print(f"ERROR: No data for target variant '{args.target_variant}'")
        sys.exit(1)

    # Compute deltas
    delta_df = compute_deltas(df, args.baseline_variant, args.target_variant)

    # Print summary
    print_summary(delta_df, args.baseline_variant, args.target_variant)

    # Save JSON
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    output_data = {
        "baseline_variant": args.baseline_variant,
        "target_variant": args.target_variant,
        "split": args.split,
        "per_ec": [],
    }
    for _, row in delta_df.iterrows():
        entry = {
            "ec_class": int(row["ec_class"]),
            "ec_name": row.get("ec_name", ""),
            "baseline_f1": round(float(row.get("baseline_f1", 0)), 5),
            "target_f1": round(float(row.get("target_f1", 0)), 5),
            "delta_f1": round(float(row.get("delta_f1", 0)), 5),
            "target_std": round(float(row.get("target_std", 0)), 5),
        }
        output_data["per_ec"].append(entry)

    # Add summary fields
    best_idx = delta_df["delta_f1"].idxmax()
    best_row = delta_df.loc[best_idx]
    output_data["best_ec_class"] = int(best_row["ec_class"])
    output_data["best_ec_name"] = best_row.get("ec_name", "")
    output_data["best_delta_f1"] = round(float(best_row["delta_f1"]), 5)
    output_data["hypothesis_confirmed"] = int(best_row["ec_class"]) == 1

    with open(args.output, "w") as f:
        json.dump(output_data, f, indent=2)
    print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
