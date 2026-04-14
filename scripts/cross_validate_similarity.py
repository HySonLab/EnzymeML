#!/usr/bin/env python3
"""
EnzymeForge — Cross-validate M-CSA bond-change similarity vs Rhea-DRFP similarity.

Steps:
  1. Download Rhea reaction data and build a DRFP fingerprint cache.
  2. Fetch M-CSA catalytic entries and extract reaction signatures.
  3. Run validate_drfp_vs_mcsa to compare the two similarity measures.
  4. Save results to results/drfp_validation.json.
  5. Print a go/no-go recommendation based on correlation threshold.
"""

import argparse
import json
import os
import sys
from pathlib import Path

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cross-validate M-CSA bond-change vs Rhea-DRFP similarity"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(PROJECT_ROOT / "results" / "drfp_validation.json"),
        help="Path to save validation results JSON",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=str(PROJECT_ROOT / "data" / "drfp_cache"),
        help="Directory for DRFP fingerprint cache",
    )
    parser.add_argument(
        "--correlation-threshold",
        type=float,
        default=0.5,
        help="Minimum Spearman rho to pass go/no-go (default: 0.5)",
    )
    return parser.parse_args()


def build_drfp_cache(cache_dir: str) -> dict:
    """Download Rhea data and build DRFP fingerprint cache."""
    from enzymeforge.data.mechsplit import build_rhea_drfp_cache

    os.makedirs(cache_dir, exist_ok=True)
    print(f"[1/4] Building DRFP cache in {cache_dir} ...")
    cache = build_rhea_drfp_cache(cache_dir=cache_dir)
    print(f"       Cached {len(cache)} Rhea reaction fingerprints.")
    return cache


def fetch_mcsa_signatures() -> list:
    """Fetch M-CSA catalytic entries and extract reaction signatures."""
    from enzymeforge.data.mcsa import fetch_mcsa_entries, extract_signatures

    print("[2/4] Fetching M-CSA entries ...")
    entries = fetch_mcsa_entries()
    print(f"       Retrieved {len(entries)} M-CSA entries.")

    print("       Extracting bond-change signatures ...")
    signatures = extract_signatures(entries)
    print(f"       Extracted {len(signatures)} signatures.")
    return signatures


def run_validation(drfp_cache: dict, mcsa_signatures: list) -> dict:
    """Run the cross-validation between DRFP and M-CSA similarities."""
    from enzymeforge.data.mechsplit import validate_drfp_vs_mcsa

    print("[3/4] Running DRFP vs M-CSA cross-validation ...")
    results = validate_drfp_vs_mcsa(
        drfp_cache=drfp_cache,
        mcsa_signatures=mcsa_signatures,
    )
    return results


def main() -> None:
    args = parse_args()

    # Step 1: Build DRFP cache
    drfp_cache = build_drfp_cache(args.cache_dir)

    # Step 2: Fetch M-CSA signatures
    mcsa_signatures = fetch_mcsa_signatures()

    # Step 3: Validate
    results = run_validation(drfp_cache, mcsa_signatures)

    # Step 4: Save results
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"[4/4] Results saved to {args.output}")

    # Step 5: Go / No-go recommendation
    spearman_rho = results.get("spearman_rho", 0.0)
    n_pairs = results.get("n_pairs", 0)
    p_value = results.get("p_value", 1.0)

    print()
    print("=" * 60)
    print("  DRFP vs M-CSA Cross-Validation Summary")
    print("=" * 60)
    print(f"  Spearman rho : {spearman_rho:.4f}")
    print(f"  p-value      : {p_value:.2e}")
    print(f"  # pairs      : {n_pairs}")
    print(f"  Threshold    : {args.correlation_threshold}")
    print()

    if spearman_rho >= args.correlation_threshold and p_value < 0.05:
        print("  RECOMMENDATION: GO")
        print("  DRFP similarity correlates sufficiently with M-CSA")
        print("  bond-change similarity. Proceed with mechsplit.")
    else:
        print("  RECOMMENDATION: NO-GO")
        if spearman_rho < args.correlation_threshold:
            print(f"  Spearman rho ({spearman_rho:.4f}) below threshold "
                  f"({args.correlation_threshold}).")
        if p_value >= 0.05:
            print(f"  p-value ({p_value:.2e}) not significant (>= 0.05).")
        print("  Consider revising the similarity metric before using mechsplit.")
    print("=" * 60)


if __name__ == "__main__":
    main()
