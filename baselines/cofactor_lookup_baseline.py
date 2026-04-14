#!/usr/bin/env python3
"""EC-to-cofactor lookup baseline: predicts EC from cofactor identity alone.

Establishes a floor for how much signal cofactor identity provides by using
a nearest-neighbor / majority-vote approach on cofactor feature profiles.

For each test protein:
  1. Extract its cofactor profile (which of the 20 cofactor types are present).
  2. Find training proteins with the most similar cofactor profile (Jaccard).
  3. Predict the majority EC class among those nearest neighbours.

Usage:
    python baselines/cofactor_lookup_baseline.py
    python baselines/cofactor_lookup_baseline.py --k 5 --data-dir data/enzymeforge/processed
"""

import argparse
import json
import logging
import os
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# Project root (two levels up from this script when run standalone)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "enzymeforge" / "processed"
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "cofactor_lookup_baseline.json"

# Cofactor types from cofactor_extractor.py — indices 1..20 in the 21-dim vector
COFACTOR_NAMES = [
    "HEM", "FAD", "FMN", "NAD", "NAP", "PLP", "TPP", "COA", "SAM", "ATP",
    "MG", "ZN", "FE", "FE2", "MN", "CU", "CA", "MO", "NI", "CO",
]
NUM_COFACTOR_TYPES = len(COFACTOR_NAMES)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_pickle(path, name):
    """Load a pickle file with a clear error message on failure."""
    path = Path(path)
    if not path.exists():
        logger.error("Missing required file: %s (%s)", path, name)
        sys.exit(1)
    with open(path, "rb") as fh:
        data = pickle.load(fh)
    logger.info("Loaded %s from %s (%d items)", name, path, len(data))
    return data


def extract_cofactor_profile(cofactor_tensor):
    """Extract a binary cofactor-type profile from a per-residue cofactor tensor.

    The cofactor tensor has shape [L, 21] where dim 0 is normalised distance
    and dims 1..20 are one-hot cofactor-type indicators.

    Returns:
        np.ndarray of shape (20,) — binary indicator of which cofactor types
        are present anywhere along the sequence.
    """
    if hasattr(cofactor_tensor, "numpy"):
        arr = cofactor_tensor.numpy()
    else:
        arr = np.asarray(cofactor_tensor)

    if arr.ndim < 2 or arr.shape[1] < 21:
        return np.zeros(NUM_COFACTOR_TYPES, dtype=np.float32)

    # Max-pool over residues for the 20 cofactor-type channels
    type_channels = arr[:, 1:21]  # [L, 20]
    profile = type_channels.max(axis=0)  # [20]
    # Binarise (threshold at 0.5)
    return (profile > 0.5).astype(np.float32)


def jaccard_similarity(a, b):
    """Jaccard similarity between two binary vectors."""
    union = np.sum((a > 0) | (b > 0))
    if union == 0:
        return 1.0  # both empty
    intersection = np.sum((a > 0) & (b > 0))
    return float(intersection / union)


def compute_metrics(y_true, y_pred, label=""):
    """Compute accuracy and macro-F1 for single-label classification."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    accuracy = float(np.mean(y_true == y_pred))

    classes = np.unique(np.concatenate([y_true, y_pred]))
    f1_scores = []
    for c in classes:
        tp = float(np.sum((y_pred == c) & (y_true == c)))
        fp = float(np.sum((y_pred == c) & (y_true != c)))
        fn = float(np.sum((y_pred != c) & (y_true == c)))
        precision = tp / max(tp + fp, 1e-8)
        recall = tp / max(tp + fn, 1e-8)
        f1 = 2 * precision * recall / max(precision + recall, 1e-8)
        f1_scores.append(f1)

    macro_f1 = float(np.mean(f1_scores)) if f1_scores else 0.0

    logger.info(
        "%s — accuracy: %.4f | macro-F1: %.4f (%d samples, %d classes)",
        label, accuracy, macro_f1, len(y_true), len(classes),
    )
    return {"accuracy": round(accuracy, 4), "macro_f1": round(macro_f1, 4),
            "num_samples": int(len(y_true)), "num_classes": int(len(classes))}


# ---------------------------------------------------------------------------
# Split helpers
# ---------------------------------------------------------------------------

def _build_standard_split(clean_records, ratio_val=0.1, ratio_test=0.1, seed=42):
    """Reproduce the standard random split used by the data loader."""
    rng = np.random.default_rng(seed)
    ids = list(clean_records.keys())
    rng.shuffle(ids)
    n = len(ids)
    n_test = int(n * ratio_test)
    n_val = int(n * ratio_val)
    test_ids = set(ids[:n_test])
    val_ids = set(ids[n_test:n_test + n_val])
    train_ids = set(ids[n_test + n_val:])
    return train_ids, val_ids, test_ids


def _load_mechsplit(data_dir):
    """Load MechSplit train/test protein IDs from the benchmark JSON files."""
    bench_dir = Path(data_dir) / "mechsplit_benchmark"

    train_path = bench_dir / "mechsplit_train.json"
    test_path = bench_dir / "mechsplit_test.json"

    if not train_path.exists() or not test_path.exists():
        logger.warning("MechSplit benchmark files not found in %s", bench_dir)
        return None, None

    with open(train_path, "r") as fh:
        train_data = json.load(fh)
    with open(test_path, "r") as fh:
        test_data = json.load(fh)

    train_ids = {entry["uniprot_id"] for entry in train_data["entries"]
                 if entry.get("uniprot_id")}
    test_ids = {entry["uniprot_id"] for entry in test_data["entries"]
                if entry.get("uniprot_id")}

    logger.info("MechSplit: %d train IDs, %d test IDs", len(train_ids), len(test_ids))
    return train_ids, test_ids


# ---------------------------------------------------------------------------
# Core prediction logic
# ---------------------------------------------------------------------------

def run_cofactor_knn(train_profiles, train_labels, test_profiles, k=5):
    """k-NN prediction based on Jaccard similarity of cofactor profiles.

    For each test sample, finds k nearest training neighbours by Jaccard
    similarity and predicts via majority vote on their EC labels.

    Args:
        train_profiles: np.ndarray [N_train, 20]
        train_labels: np.ndarray [N_train] (integer EC indices)
        test_profiles: np.ndarray [N_test, 20]
        k: number of neighbours

    Returns:
        np.ndarray [N_test] — predicted EC indices
    """
    predictions = []

    for i in range(len(test_profiles)):
        query = test_profiles[i]

        # Compute Jaccard similarity to all training samples
        sims = np.array([
            jaccard_similarity(query, train_profiles[j])
            for j in range(len(train_profiles))
        ])

        # Top-k indices
        top_k_idx = np.argsort(-sims)[:k]
        top_k_labels = train_labels[top_k_idx]

        # Majority vote (ties broken by first occurrence)
        counts = Counter(top_k_labels.tolist())
        pred = counts.most_common(1)[0][0]
        predictions.append(pred)

    return np.array(predictions)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="EC-to-cofactor lookup baseline: predict EC from cofactor identity alone"
    )
    parser.add_argument(
        "--data-dir", type=str, default=str(DEFAULT_DATA_DIR),
        help="Path to processed data directory (default: data/enzymeforge/processed)",
    )
    parser.add_argument(
        "--output", type=str, default=str(DEFAULT_OUTPUT),
        help="Output JSON path for results",
    )
    parser.add_argument(
        "--k", type=int, default=5,
        help="Number of nearest neighbours for majority vote (default: 5)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for standard split (default: 42)",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    data_dir = Path(args.data_dir)

    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    cofactors = _load_pickle(data_dir / "all_cofactors.pkl", "cofactors")
    ec_mapping = _load_pickle(data_dir / "ec_mapping.pkl", "ec_mapping")
    clean_records = _load_pickle(data_dir / "clean_records.pkl", "clean_records")

    # Build reverse EC mapping: EC string -> integer index
    # ec_mapping is typically {ec_string: int_index}
    if ec_mapping and isinstance(next(iter(ec_mapping.values())), int):
        ec_to_idx = ec_mapping
    else:
        # If mapping is index->ec, invert it
        ec_to_idx = {v: k for k, v in ec_mapping.items()}

    # ------------------------------------------------------------------
    # 2. Extract cofactor profiles for all proteins
    # ------------------------------------------------------------------
    profiles = {}
    ec_labels = {}

    for pid, record in clean_records.items():
        # Get EC label
        ec_str = record.get("ec_number", record.get("ec", ""))
        if not ec_str or ec_str not in ec_to_idx:
            continue

        # Get cofactor tensor
        cof = cofactors.get(pid)
        if cof is None:
            continue

        profiles[pid] = extract_cofactor_profile(cof)
        ec_labels[pid] = ec_to_idx[ec_str]

    logger.info(
        "Built cofactor profiles for %d proteins (%d unique ECs)",
        len(profiles), len(set(ec_labels.values())),
    )

    if len(profiles) == 0:
        logger.error("No proteins with both cofactor data and EC labels. Aborting.")
        sys.exit(1)

    # Summarise cofactor prevalence
    all_profiles = np.stack(list(profiles.values()))
    any_cofactor = (all_profiles.sum(axis=1) > 0).mean()
    logger.info(
        "Cofactor prevalence: %.1f%% of proteins have at least one cofactor annotation",
        100 * any_cofactor,
    )
    for i, name in enumerate(COFACTOR_NAMES):
        pct = 100.0 * all_profiles[:, i].mean()
        if pct > 0.1:
            logger.info("  %s: %.1f%%", name, pct)

    results = {"k": args.k, "seed": args.seed}

    # ------------------------------------------------------------------
    # 3. Evaluate on standard split
    # ------------------------------------------------------------------
    logger.info("=== Standard split evaluation ===")
    train_ids_std, _, test_ids_std = _build_standard_split(
        clean_records, seed=args.seed,
    )

    # Filter to proteins we have profiles for
    train_ids_std = [pid for pid in train_ids_std if pid in profiles]
    test_ids_std = [pid for pid in test_ids_std if pid in profiles]

    if train_ids_std and test_ids_std:
        train_prof = np.stack([profiles[pid] for pid in train_ids_std])
        train_lab = np.array([ec_labels[pid] for pid in train_ids_std])
        test_prof = np.stack([profiles[pid] for pid in test_ids_std])
        test_lab = np.array([ec_labels[pid] for pid in test_ids_std])

        preds_std = run_cofactor_knn(train_prof, train_lab, test_prof, k=args.k)
        metrics_std = compute_metrics(test_lab, preds_std, label="Standard split")
        results["standard_split"] = metrics_std
    else:
        logger.warning("Insufficient data for standard split evaluation.")
        results["standard_split"] = {"error": "insufficient data"}

    # ------------------------------------------------------------------
    # 4. Evaluate on MechSplit
    # ------------------------------------------------------------------
    logger.info("=== MechSplit evaluation ===")
    mech_train_ids, mech_test_ids = _load_mechsplit(data_dir)

    if mech_train_ids is not None and mech_test_ids is not None:
        # Map MechSplit UniProt IDs to our clean_records IDs
        # (they may already match, or we need to cross-reference)
        mech_train = [pid for pid in mech_train_ids if pid in profiles]
        mech_test = [pid for pid in mech_test_ids if pid in profiles]

        if mech_train and mech_test:
            train_prof_m = np.stack([profiles[pid] for pid in mech_train])
            train_lab_m = np.array([ec_labels[pid] for pid in mech_train])
            test_prof_m = np.stack([profiles[pid] for pid in mech_test])
            test_lab_m = np.array([ec_labels[pid] for pid in mech_test])

            preds_mech = run_cofactor_knn(
                train_prof_m, train_lab_m, test_prof_m, k=args.k,
            )
            metrics_mech = compute_metrics(test_lab_m, preds_mech, label="MechSplit")
            results["mechsplit"] = metrics_mech

            # Also report how many MechSplit proteins overlap with our data
            results["mechsplit_coverage"] = {
                "train_matched": len(mech_train),
                "train_total": len(mech_train_ids),
                "test_matched": len(mech_test),
                "test_total": len(mech_test_ids),
            }
        else:
            logger.warning(
                "MechSplit IDs do not overlap with cofactor data "
                "(train: %d/%d matched, test: %d/%d matched).",
                len(mech_train), len(mech_train_ids),
                len(mech_test), len(mech_test_ids),
            )
            results["mechsplit"] = {
                "error": "insufficient overlap between MechSplit IDs and cofactor data",
                "train_matched": len(mech_train),
                "test_matched": len(mech_test),
            }
    else:
        results["mechsplit"] = {"error": "MechSplit benchmark files not found"}

    # ------------------------------------------------------------------
    # 5. Save results
    # ------------------------------------------------------------------
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as fh:
        json.dump(results, fh, indent=2)

    logger.info("Results saved to %s", output_path)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
