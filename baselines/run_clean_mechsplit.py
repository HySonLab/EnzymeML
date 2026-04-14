#!/usr/bin/env python3
"""Evaluate the CLEAN pretrained model on MechSplit and standard splits.

CLEAN (Contrastive Learning of EC Numbers) is a strong baseline for enzyme
function prediction. This script runs CLEAN inference on MechSplit test
proteins and reports macro-F1 on both standard and MechSplit test sets.

Prerequisites:
    pip install clean-contact-map   # or clone https://github.com/tttianhao/CLEAN

Usage:
    python baselines/run_clean_mechsplit.py
    python baselines/run_clean_mechsplit.py --data-dir data/enzymeforge/processed
    python baselines/run_clean_mechsplit.py --clean-model-dir /path/to/clean/weights
"""

import argparse
import csv
import json
import logging
import os
import pickle
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "enzymeforge" / "processed"
DEFAULT_DATASET_DIR = PROJECT_ROOT / "dataset" / "ec_numbers"
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "clean_mechsplit_results.json"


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


def _load_mechsplit(data_dir):
    """Load MechSplit train/test entries from the benchmark JSON files.

    Returns:
        (train_entries, test_entries) — lists of dicts with 'uniprot_id' and 'ec_number'.
        Returns (None, None) if files are not found.
    """
    bench_dir = Path(data_dir) / "mechsplit_benchmark"
    train_path = bench_dir / "mechsplit_train.json"
    test_path = bench_dir / "mechsplit_test.json"

    if not train_path.exists() or not test_path.exists():
        logger.error(
            "MechSplit benchmark files not found in %s. "
            "Run the MechSplit pipeline first (enzymeforge/data/mechsplit.py).",
            bench_dir,
        )
        return None, None

    with open(train_path, "r") as fh:
        train_data = json.load(fh)
    with open(test_path, "r") as fh:
        test_data = json.load(fh)

    train_entries = train_data.get("entries", [])
    test_entries = test_data.get("entries", [])

    logger.info("MechSplit: %d train, %d test entries", len(train_entries), len(test_entries))
    return train_entries, test_entries


def _load_standard_split(dataset_dir):
    """Load standard CLEAN benchmark test set from CSV/TSV files.

    Looks for standard split files (test.csv or similar) in the dataset directory.

    Returns:
        List of dicts with 'uniprot_id', 'ec_number', 'sequence'.
    """
    dataset_dir = Path(dataset_dir)

    # Try common file names for the CLEAN test set
    candidates = [
        dataset_dir / "test.csv",
        dataset_dir / "test.tsv",
        dataset_dir / "NEW-392.csv",
        dataset_dir / "Price-149.csv",
    ]

    entries = []
    for path in candidates:
        if not path.exists():
            continue
        logger.info("Loading standard test set from %s", path)
        delimiter = "\t" if path.suffix == ".tsv" else ","
        try:
            with open(path, "r") as fh:
                # Try to detect if it has a header
                first_line = fh.readline().strip()
                fh.seek(0)

                if "uniprot" in first_line.lower() or "ec" in first_line.lower():
                    reader = csv.DictReader(fh, delimiter=delimiter)
                    for row in reader:
                        uid = (row.get("uniprot_id") or row.get("UniProt_ID")
                               or row.get("Entry") or "").strip()
                        ec = (row.get("ec_number") or row.get("EC")
                              or row.get("ec") or "").strip()
                        seq = (row.get("sequence") or row.get("Sequence") or "").strip()
                        if uid and ec:
                            entries.append({
                                "uniprot_id": uid, "ec_number": ec, "sequence": seq,
                            })
                else:
                    # Tab-separated without header: assume sequence\tEC format
                    for line in fh:
                        parts = line.strip().split(delimiter)
                        if len(parts) >= 2:
                            entries.append({
                                "uniprot_id": "",
                                "sequence": parts[0].strip(),
                                "ec_number": parts[-1].strip(),
                            })
        except Exception as exc:
            logger.warning("Failed to parse %s: %s", path, exc)

    logger.info("Loaded %d standard test entries", len(entries))
    return entries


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
# CLEAN model interface
# ---------------------------------------------------------------------------

def _try_import_clean():
    """Attempt to import the CLEAN library. Returns the module or None."""
    try:
        import CLEAN
        return CLEAN
    except ImportError:
        pass

    try:
        import clean
        return clean
    except ImportError:
        pass

    return None


def _print_install_instructions():
    """Print instructions for installing CLEAN."""
    msg = """
================================================================================
CLEAN library not found. To install CLEAN, try one of:

  Option 1 (pip):
      pip install clean-contact-map

  Option 2 (from source):
      git clone https://github.com/tttianhao/CLEAN.git
      cd CLEAN
      pip install -e .

  Option 3 (manual download):
      1. Download pretrained weights from:
         https://github.com/tttianhao/CLEAN/releases
      2. Place them in a directory and pass --clean-model-dir <path>

After installation, re-run this script.
================================================================================
"""
    print(msg, file=sys.stderr)


def run_clean_inference(sequences, clean_module=None, model_dir=None, device="cpu"):
    """Run CLEAN model inference on a list of protein sequences.

    Attempts to use the CLEAN library's built-in inference pipeline.
    Falls back to a FASTA-based approach if available.

    Args:
        sequences: List of (protein_id, sequence_string) tuples.
        clean_module: Imported CLEAN module (or None to attempt import).
        model_dir: Path to CLEAN pretrained weights directory.
        device: Torch device string.

    Returns:
        Dict mapping protein_id to predicted EC string, or None on failure.
    """
    if clean_module is None:
        clean_module = _try_import_clean()

    if clean_module is None:
        _print_install_instructions()
        return None

    logger.info("Running CLEAN inference on %d sequences...", len(sequences))

    # Try the standard CLEAN inference API
    # The CLEAN library API varies by version; try common patterns.
    predictions = {}

    try:
        # Approach 1: CLEAN.infer or CLEAN.predict (newer API)
        infer_fn = getattr(clean_module, "infer", None) or getattr(clean_module, "predict", None)
        if infer_fn is not None:
            for pid, seq in sequences:
                try:
                    result = infer_fn(seq, device=device)
                    if isinstance(result, dict):
                        ec = result.get("ec", result.get("EC", ""))
                    elif isinstance(result, str):
                        ec = result
                    elif isinstance(result, (list, tuple)):
                        ec = result[0] if result else ""
                    else:
                        ec = str(result)
                    predictions[pid] = ec
                except Exception as exc:
                    logger.warning("CLEAN inference failed for %s: %s", pid, exc)
            if predictions:
                return predictions

        # Approach 2: Write FASTA, run CLEAN CLI-style
        if hasattr(clean_module, "run") or hasattr(clean_module, "main"):
            with tempfile.TemporaryDirectory() as tmpdir:
                fasta_path = os.path.join(tmpdir, "query.fasta")
                with open(fasta_path, "w") as fh:
                    for pid, seq in sequences:
                        fh.write(f">{pid}\n{seq}\n")

                run_fn = getattr(clean_module, "run", None) or getattr(clean_module, "main", None)
                output_path = os.path.join(tmpdir, "results.csv")

                kwargs = {"input": fasta_path, "output": output_path}
                if model_dir:
                    kwargs["model_dir"] = model_dir

                run_fn(**kwargs)

                if os.path.exists(output_path):
                    with open(output_path, "r") as fh:
                        reader = csv.DictReader(fh)
                        for row in reader:
                            pid = (row.get("id") or row.get("protein_id")
                                   or row.get("query") or "")
                            ec = (row.get("ec") or row.get("EC")
                                  or row.get("predicted_ec") or "")
                            if pid and ec:
                                predictions[pid] = ec
                    return predictions if predictions else None

        # Approach 3: Direct model loading (for advanced users)
        if hasattr(clean_module, "load_model"):
            model = clean_module.load_model(model_dir or "pretrained", device=device)
            for pid, seq in sequences:
                try:
                    ec = model.predict(seq)
                    predictions[pid] = ec if isinstance(ec, str) else str(ec)
                except Exception as exc:
                    logger.warning("CLEAN model.predict failed for %s: %s", pid, exc)
            if predictions:
                return predictions

    except Exception as exc:
        logger.error("CLEAN inference pipeline failed: %s", exc)

    logger.warning(
        "Could not run CLEAN inference via any known API. "
        "The CLEAN library API may have changed. "
        "Please check https://github.com/tttianhao/CLEAN for the current usage."
    )
    return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate CLEAN pretrained model on MechSplit and standard splits"
    )
    parser.add_argument(
        "--data-dir", type=str, default=str(DEFAULT_DATA_DIR),
        help="Path to processed data directory",
    )
    parser.add_argument(
        "--dataset-dir", type=str, default=str(DEFAULT_DATASET_DIR),
        help="Path to CLEAN benchmark dataset CSVs (for standard split)",
    )
    parser.add_argument(
        "--output", type=str, default=str(DEFAULT_OUTPUT),
        help="Output JSON path for results",
    )
    parser.add_argument(
        "--clean-model-dir", type=str, default=None,
        help="Path to CLEAN pretrained model weights directory",
    )
    parser.add_argument(
        "--device", type=str, default="cpu",
        help="Torch device for CLEAN inference (default: cpu)",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    data_dir = Path(args.data_dir)
    results = {}

    # ------------------------------------------------------------------
    # 1. Check CLEAN availability
    # ------------------------------------------------------------------
    clean_module = _try_import_clean()
    if clean_module is None:
        logger.warning("CLEAN library not installed.")
        _print_install_instructions()
        results["clean_available"] = False
        results["error"] = (
            "CLEAN library not installed. Install via: pip install clean-contact-map "
            "or clone from https://github.com/tttianhao/CLEAN"
        )
    else:
        results["clean_available"] = True
        logger.info("CLEAN library found: %s", clean_module.__name__)

    # ------------------------------------------------------------------
    # 2. Load clean_records for sequence data
    # ------------------------------------------------------------------
    clean_records_path = data_dir / "clean_records.pkl"
    if clean_records_path.exists():
        clean_records = _load_pickle(clean_records_path, "clean_records")
    else:
        logger.error("clean_records.pkl not found at %s", clean_records_path)
        clean_records = {}

    ec_mapping_path = data_dir / "ec_mapping.pkl"
    if ec_mapping_path.exists():
        ec_mapping = _load_pickle(ec_mapping_path, "ec_mapping")
    else:
        logger.error("ec_mapping.pkl not found at %s", ec_mapping_path)
        ec_mapping = {}

    # Build EC string -> index mapping
    if ec_mapping and isinstance(next(iter(ec_mapping.values())), int):
        ec_to_idx = ec_mapping
    else:
        ec_to_idx = {v: k for k, v in ec_mapping.items()}

    # Build index -> EC string mapping
    idx_to_ec = {v: k for k, v in ec_to_idx.items()}

    # ------------------------------------------------------------------
    # 3. Load MechSplit benchmark
    # ------------------------------------------------------------------
    mech_train_entries, mech_test_entries = _load_mechsplit(data_dir)

    # ------------------------------------------------------------------
    # 4. Run CLEAN on MechSplit test set
    # ------------------------------------------------------------------
    if results.get("clean_available") and mech_test_entries is not None:
        logger.info("=== MechSplit evaluation ===")

        # Build sequence list for inference
        sequences = []
        ground_truth_ec = {}

        for entry in mech_test_entries:
            uid = entry.get("uniprot_id", "")
            ec = entry.get("ec_number", "")
            if not uid or not ec:
                continue

            # Look up sequence from clean_records
            record = clean_records.get(uid)
            seq = ""
            if record:
                seq = record.get("sequence", record.get("seq", ""))

            if seq:
                sequences.append((uid, seq))
                ground_truth_ec[uid] = ec
            else:
                logger.debug("No sequence found for %s, skipping", uid)

        logger.info(
            "Prepared %d sequences for CLEAN inference (%d skipped due to missing sequence)",
            len(sequences), len(mech_test_entries) - len(sequences),
        )

        if sequences:
            clean_predictions = run_clean_inference(
                sequences,
                clean_module=clean_module,
                model_dir=args.clean_model_dir,
                device=args.device,
            )

            if clean_predictions is not None:
                # Convert EC strings to indices for metric computation
                y_true = []
                y_pred = []
                matched = 0

                for uid in ground_truth_ec:
                    true_ec = ground_truth_ec[uid]
                    pred_ec = clean_predictions.get(uid, "")

                    if true_ec in ec_to_idx and pred_ec:
                        # Try exact match first
                        if pred_ec in ec_to_idx:
                            y_true.append(ec_to_idx[true_ec])
                            y_pred.append(ec_to_idx[pred_ec])
                            matched += 1
                        else:
                            # CLEAN may return EC with different formatting
                            # Try stripping trailing dashes or partial matches
                            y_true.append(ec_to_idx[true_ec])
                            y_pred.append(-1)  # unmatched prediction

                if y_true:
                    metrics_mech = compute_metrics(
                        np.array(y_true), np.array(y_pred), label="MechSplit (CLEAN)"
                    )
                    metrics_mech["matched_predictions"] = matched
                    metrics_mech["total_test"] = len(ground_truth_ec)
                    results["mechsplit"] = metrics_mech
                else:
                    results["mechsplit"] = {
                        "error": "No predictions could be evaluated (EC mapping mismatch)"
                    }
            else:
                results["mechsplit"] = {
                    "error": "CLEAN inference returned no predictions"
                }
        else:
            results["mechsplit"] = {
                "error": "No sequences available for MechSplit test proteins"
            }
    elif mech_test_entries is None:
        results["mechsplit"] = {"error": "MechSplit benchmark files not found"}

    # ------------------------------------------------------------------
    # 5. Run CLEAN on standard test set
    # ------------------------------------------------------------------
    if results.get("clean_available"):
        logger.info("=== Standard split evaluation ===")

        std_entries = _load_standard_split(args.dataset_dir)

        if std_entries:
            sequences_std = [
                (e.get("uniprot_id") or f"seq_{i}", e["sequence"])
                for i, e in enumerate(std_entries)
                if e.get("sequence")
            ]
            gt_ec_std = {
                e.get("uniprot_id") or f"seq_{i}": e["ec_number"]
                for i, e in enumerate(std_entries)
                if e.get("sequence") and e.get("ec_number")
            }

            if sequences_std:
                clean_preds_std = run_clean_inference(
                    sequences_std,
                    clean_module=clean_module,
                    model_dir=args.clean_model_dir,
                    device=args.device,
                )

                if clean_preds_std is not None:
                    y_true_std = []
                    y_pred_std = []

                    for uid, true_ec in gt_ec_std.items():
                        pred_ec = clean_preds_std.get(uid, "")
                        if true_ec in ec_to_idx:
                            y_true_std.append(ec_to_idx[true_ec])
                            if pred_ec in ec_to_idx:
                                y_pred_std.append(ec_to_idx[pred_ec])
                            else:
                                y_pred_std.append(-1)

                    if y_true_std:
                        metrics_std = compute_metrics(
                            np.array(y_true_std), np.array(y_pred_std),
                            label="Standard split (CLEAN)",
                        )
                        results["standard_split"] = metrics_std
                    else:
                        results["standard_split"] = {
                            "error": "No standard test predictions could be evaluated"
                        }
                else:
                    results["standard_split"] = {
                        "error": "CLEAN inference returned no predictions"
                    }
            else:
                results["standard_split"] = {
                    "error": "No sequences found in standard test set files"
                }
        else:
            results["standard_split"] = {
                "error": (
                    f"No standard test set files found in {args.dataset_dir}. "
                    "Expected test.csv, NEW-392.csv, or Price-149.csv."
                )
            }

    # ------------------------------------------------------------------
    # 6. Summary: MechSplit vs standard performance gap
    # ------------------------------------------------------------------
    std_f1 = (results.get("standard_split") or {}).get("macro_f1")
    mech_f1 = (results.get("mechsplit") or {}).get("macro_f1")

    if std_f1 is not None and mech_f1 is not None:
        gap = std_f1 - mech_f1
        results["performance_gap"] = {
            "standard_macro_f1": std_f1,
            "mechsplit_macro_f1": mech_f1,
            "absolute_drop": round(gap, 4),
            "relative_drop_pct": round(100 * gap / max(std_f1, 1e-8), 2),
        }
        logger.info(
            "Performance gap: standard %.4f -> MechSplit %.4f (drop: %.4f, %.1f%%)",
            std_f1, mech_f1, gap, 100 * gap / max(std_f1, 1e-8),
        )

    # ------------------------------------------------------------------
    # 7. Save results
    # ------------------------------------------------------------------
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as fh:
        json.dump(results, fh, indent=2)

    logger.info("Results saved to %s", output_path)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
