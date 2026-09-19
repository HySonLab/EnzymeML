#!/usr/bin/env python3
# NOT USED FOR ANY PUBLISHED RESULT.
#
# This builds an ALTERNATIVE split (per-EC 70/30, deliberate L4 overlap). It is
# not the MechSplit benchmark: it consumes mechsplit.pkl and relaxes the
# entry-disjointness that benchmark enforces, so every mechanism entry appears
# on both sides. Every MechSplit number in the paper comes from mechsplit.pkl
# (6,309 test proteins); see paper/supplementary.tex, sec:supp_mechsplit.
# Retained for provenance only.
"""Build MechSplit v2: within-EC stratified split with partial L4 overlap.

MechSplit v1 assigned entire mechanism clusters to train or test, producing
0% L4 EC overlap, so acc_L4 is identically zero.  That is the benchmark's
intended property rather than a defect; this script trades it away to obtain a
split with L4 overlap, and produced no number in the paper.

MechSplit v2 keeps the same M-CSA mechanism cluster universe but splits
CLEAN proteins **per-EC** (70% train / 30% test).  This gives ~70% L4 EC
overlap while preserving the property that every mechanism cluster is
represented in both splits.

Outputs ``data/enzymeforge/processed/mechsplit_v2.pkl`` with the same schema
as ``mechsplit.pkl``.

Usage::

    python scripts/build_mechsplit_v2.py [--train-ratio 0.7] [--seed 42]
"""
from __future__ import annotations

import argparse
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


PROCESSED = Path("data/enzymeforge/processed")
DEFAULT_TRAIN_RATIO = 0.7
DEFAULT_SEED = 42
MIN_PER_EC_FOR_TEST = 3  # ECs with fewer proteins go entirely to train


def build_mechsplit_v2(
    *,
    train_ratio: float = DEFAULT_TRAIN_RATIO,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Create the v2 MechSplit split with partial L4 EC overlap.

    Returns a dict with the same schema as mechsplit.pkl.
    """
    # --- Load inputs ---
    mechsplit_pkl = PROCESSED / "mechsplit.pkl"
    clean_pkl = PROCESSED / "clean_records.pkl"

    with open(mechsplit_pkl, "rb") as f:
        ms_v1 = pickle.load(f)
    with open(clean_pkl, "rb") as f:
        clean_records = pickle.load(f)

    # Build entry -> EC map
    entry_to_ec: dict[str, str] = {}
    for r in clean_records:
        entry = r.get("entry", "")
        ec = r.get("ec", "")
        if entry and ec and ";" not in ec:  # skip multi-EC
            entry_to_ec[entry] = ec

    # Collect the MechSplit universe: all proteins from v1 train + test
    v1_universe = set(ms_v1["train_entries"]) | set(ms_v1["test_entries"])

    # Group universe proteins by their L4 EC
    ec_to_proteins: dict[str, list[str]] = defaultdict(list)
    for uid in v1_universe:
        ec = entry_to_ec.get(uid)
        if ec:
            ec_to_proteins[ec].append(uid)

    # --- Stratified per-EC splitting ---
    rng = np.random.default_rng(seed)
    train_entries: list[str] = []
    test_entries: list[str] = []
    train_only_ecs = 0

    for ec in sorted(ec_to_proteins.keys()):
        proteins = ec_to_proteins[ec]
        rng.shuffle(proteins)

        if len(proteins) < MIN_PER_EC_FOR_TEST:
            # Too few proteins — all go to train
            train_entries.extend(proteins)
            train_only_ecs += 1
        else:
            n_train = max(1, int(len(proteins) * train_ratio))
            n_train = min(n_train, len(proteins) - 1)  # at least 1 test
            train_entries.extend(proteins[:n_train])
            test_entries.extend(proteins[n_train:])

    # --- Compute overlap stats ---
    train_ecs = set(entry_to_ec[uid] for uid in train_entries if uid in entry_to_ec)
    test_ecs = set(entry_to_ec[uid] for uid in test_entries if uid in entry_to_ec)
    l4_overlap = train_ecs & test_ecs

    def prefix_set(ecs: set[str], depth: int) -> set[str]:
        return {".".join(ec.split(".")[:depth]) for ec in ecs}

    train_l3, test_l3 = prefix_set(train_ecs, 3), prefix_set(test_ecs, 3)
    train_l2, test_l2 = prefix_set(train_ecs, 2), prefix_set(test_ecs, 2)
    train_l1, test_l1 = prefix_set(train_ecs, 1), prefix_set(test_ecs, 1)

    stats = {
        "split_mode": "within_ec_stratified",
        "train_ratio": train_ratio,
        "seed": seed,
        "min_per_ec_for_test": MIN_PER_EC_FOR_TEST,
        "total_ecs": len(ec_to_proteins),
        "train_only_ecs": train_only_ecs,
        "train_proteins": len(train_entries),
        "test_proteins": len(test_entries),
        "train_unique_ecs": len(train_ecs),
        "test_unique_ecs": len(test_ecs),
        "l4_overlap": len(l4_overlap),
        "l4_overlap_pct": 100 * len(l4_overlap) / max(len(test_ecs), 1),
        "l3_overlap_pct": 100 * len(train_l3 & test_l3) / max(len(test_l3), 1),
        "l2_overlap_pct": 100 * len(train_l2 & test_l2) / max(len(test_l2), 1),
        "l1_overlap_pct": 100 * len(train_l1 & test_l1) / max(len(test_l1), 1),
        "num_clusters": ms_v1["num_clusters"],
    }

    result = {
        "train_entries": sorted(train_entries),
        "test_entries": sorted(test_entries),
        "num_clusters": ms_v1["num_clusters"],
        "stats": stats,
    }
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-ratio", type=float, default=DEFAULT_TRAIN_RATIO)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROCESSED / "mechsplit_v2.pkl",
    )
    args = parser.parse_args(argv)

    result = build_mechsplit_v2(train_ratio=args.train_ratio, seed=args.seed)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "wb") as f:
        pickle.dump(result, f, protocol=pickle.HIGHEST_PROTOCOL)

    s = result["stats"]
    print(f"MechSplit v2 written to {args.output}")
    print(f"  Train: {s['train_proteins']} proteins, {s['train_unique_ecs']} ECs")
    print(f"  Test:  {s['test_proteins']} proteins, {s['test_unique_ecs']} ECs")
    print(f"  L4 EC overlap: {s['l4_overlap']} / {s['test_unique_ecs']} ({s['l4_overlap_pct']:.1f}%)")
    print(f"  L3 overlap: {s['l3_overlap_pct']:.1f}%")
    print(f"  L2 overlap: {s['l2_overlap_pct']:.1f}%")
    print(f"  L1 overlap: {s['l1_overlap_pct']:.1f}%")
    print(f"  Train-only ECs (< {MIN_PER_EC_FOR_TEST} proteins): {s['train_only_ecs']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
