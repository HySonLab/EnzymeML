"""Evaluate CLEAN (Yu et al., Science 2023) on our standard and MechSplit test sets.

Produces CLEAN predictions using pretrained split100 weights, then computes
the same metrics as our v2 sweep for direct comparison.

Usage:
    python scripts/eval_clean_baseline.py --device cuda:1
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLEAN_ROOT = PROJECT_ROOT.parent / "CLEAN" / "app"

sys.path.insert(0, str(CLEAN_ROOT / "src"))
sys.path.insert(0, str(CLEAN_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-8s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def load_our_test_ids(split: str) -> list[str]:
    ids_dir = PROJECT_ROOT / "enzymeforge_v2" / "ablation" / "ids"
    if split == "standard":
        path = ids_dir / "standard.txt"
    else:
        path = ids_dir / "mechsplit.txt"
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def load_our_records(ids: list[str]) -> dict[str, dict]:
    """Load EC labels and sequences for our test proteins."""
    with open(PROJECT_ROOT / "data" / "enzymeforge" / "processed" / "clean_records.pkl", "rb") as f:
        clean_records = pickle.load(f)
    with open(PROJECT_ROOT / "data" / "enzymeforge" / "processed" / "ec_mapping.pkl", "rb") as f:
        ec_mapping = pickle.load(f)

    # ec_mapping is a dict with keys: ec_to_idx, idx_to_ec, num_classes
    if isinstance(ec_mapping, dict) and "idx_to_ec" in ec_mapping:
        idx_to_ec = ec_mapping["idx_to_ec"]
    elif isinstance(ec_mapping, dict):
        first_key = next(iter(ec_mapping))
        if isinstance(first_key, int):
            idx_to_ec = ec_mapping
        else:
            idx_to_ec = {v: k for k, v in ec_mapping.items()}
    else:
        idx_to_ec = {i: ec for i, ec in enumerate(ec_mapping)}

    records = {}
    id_set = set(ids)
    if isinstance(clean_records, dict):
        for uid, rec in clean_records.items():
            if uid in id_set:
                records[uid] = rec
    elif isinstance(clean_records, list):
        for rec in clean_records:
            uid = rec.get("entry", rec.get("uniprot_id", rec.get("id", "")))
            if uid in id_set:
                records[uid] = rec

    return records, idx_to_ec


def build_clean_csv(records: dict, output_path: Path):
    """Write a CSV in CLEAN's expected format: Entry, EC number, Sequence."""
    lines = ["Entry\tEC number\tSequence"]
    for uid, rec in records.items():
        ec = rec.get("ec", rec.get("EC", ""))
        seq = rec.get("sequence", rec.get("seq", ""))
        if ec and seq:
            lines.append(f"{uid}\t{ec}\t{seq}")
    output_path.write_text("\n".join(lines))
    logger.info("Wrote %d test entries to %s", len(lines) - 1, output_path)


def run_clean_inference(test_csv_name: str, device: str):
    """Run CLEAN inference using pretrained split100 model."""
    import os
    old_cwd = os.getcwd()
    os.chdir(str(CLEAN_ROOT))

    try:
        from CLEAN.utils import get_ec_id_dict, esm_embedding, seed_everything, ensure_dirs
        from CLEAN.model import LayerNormNet
        from CLEAN.distance_map import get_dist_map_test
        from CLEAN.evaluate import get_pred_labels, get_pred_probs, get_true_labels, get_eval_metrics

        use_cuda = torch.cuda.is_available()
        dev = torch.device(device if use_cuda else "cpu")
        dtype = torch.float32

        train_data = "split100"
        test_data = test_csv_name

        id_ec_train, ec_id_dict_train = get_ec_id_dict(f"./data/{train_data}.csv")
        id_ec_test, _ = get_ec_id_dict(f"./data/{test_data}.csv")

        model = LayerNormNet(512, 128, dev, dtype)
        checkpoint = torch.load(f"./data/pretrained/{train_data}.pth", map_location=dev)
        model.load_state_dict(checkpoint)
        model.eval()

        # Load precomputed EC cluster center embeddings
        emb_train = torch.load("./data/pretrained/100.pt", map_location=dev)

        # Compute test embeddings (this runs ESM on the test sequences)
        from CLEAN.utils import model_embedding_test
        logger.info("Computing ESM embeddings for test set (this may take a while)...")
        emb_test = model_embedding_test(id_ec_test, model, dev, dtype)

        # Compute distance map
        eval_dist = get_dist_map_test(emb_train, emb_test, ec_id_dict_train, id_ec_test, dev, dtype)

        seed_everything()
        eval_df = __import__("pandas").DataFrame.from_dict(eval_dist)

        # MaxSep inference
        from CLEAN.infer import infer_maxsep
        ensure_dirs("./results")
        out_filename = f"results/{test_data}"

        # Use GMM for maxsep
        gmm_path = "./data/pretrained/gmm_ensumble.pkl"

        # Run full maxsep inference
        infer_maxsep(
            train_data, test_data,
            report_metrics=True,
            pretrained=True,
            gmm=gmm_path,
        )

        # Read predictions
        pred_label = get_pred_labels(out_filename, pred_type="_maxsep")
        true_label, all_label = get_true_labels(f"./data/{test_data}")

        return pred_label, true_label, all_label, id_ec_test

    finally:
        os.chdir(old_cwd)


def compute_our_metrics(pred_label, true_label, id_ec_test):
    """Compute our standard metrics on CLEAN's predictions.

    CLEAN returns lists-of-lists (multi-label). We take the first predicted EC
    and first true EC for single-label comparison (matching our v2 eval protocol).
    """
    from sklearn.metrics import f1_score

    # Flatten: take first EC from each list
    pred_flat = [p[0] if isinstance(p, list) and p else str(p) for p in pred_label]
    true_flat = [t[0] if isinstance(t, list) and t else str(t) for t in true_label]

    results = {}
    n = len(true_flat)

    # Exact match accuracy
    correct = sum(1 for p, t in zip(pred_flat, true_flat) if p == t)
    results["accuracy"] = correct / n if n else 0

    # Macro F1
    results["macro_f1"] = f1_score(true_flat, pred_flat, average="macro", zero_division=0)

    # Hierarchical metrics
    for level in [1, 2, 3, 4]:
        pred_trunc = [".".join(p.split(".")[:level]) for p in pred_flat]
        true_trunc = [".".join(t.split(".")[:level]) for t in true_flat]
        correct_l = sum(1 for p, t in zip(pred_trunc, true_trunc) if p == t)
        results[f"acc_L{level}"] = correct_l / n if n else 0
        if level <= 3:
            results[f"f1_L{level}"] = f1_score(
                true_trunc, pred_trunc, average="macro", zero_division=0
            )

    # Also compute "any-match" accuracy (correct if ANY pred matches ANY true)
    any_correct = 0
    for p_list, t_list in zip(pred_label, true_label):
        p_set = set(p_list) if isinstance(p_list, list) else {str(p_list)}
        t_set = set(t_list) if isinstance(t_list, list) else {str(t_list)}
        if p_set & t_set:
            any_correct += 1
    results["any_match_accuracy"] = any_correct / n if n else 0

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports" / "clean_baseline")
    parser.add_argument("--splits", nargs="+", default=["standard", "mechsplit"])
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_results = {}

    for split in args.splits:
        logger.info("=== Evaluating CLEAN on %s split ===", split)

        # Load our test IDs and records
        test_ids = load_our_test_ids(split)
        records, idx_to_ec = load_our_records(test_ids)
        logger.info("Loaded %d test records for %s", len(records), split)

        # Write CLEAN-format CSV
        csv_name = f"enzymeforge_{split}"
        csv_path = CLEAN_ROOT / "data" / f"{csv_name}.csv"
        build_clean_csv(records, csv_path)

        # Run CLEAN inference
        try:
            pred_label, true_label, all_label, id_ec_test = run_clean_inference(
                csv_name, args.device
            )

            # Compute our metrics
            metrics = compute_our_metrics(pred_label, true_label, id_ec_test)
            metrics["num_samples"] = len(true_label)
            all_results[split] = metrics

            logger.info("CLEAN on %s: acc=%.4f, macro_f1=%.4f, acc_L1=%.4f, acc_L2=%.4f",
                        split, metrics["accuracy"], metrics["macro_f1"],
                        metrics["acc_L1"], metrics["acc_L2"])

        except Exception as e:
            logger.error("Failed to run CLEAN on %s: %s", split, e, exc_info=True)
            all_results[split] = {"error": str(e)}

    # Save results
    out_path = args.output_dir / "clean_results.json"
    out_path.write_text(json.dumps(all_results, indent=2))
    logger.info("Results saved to %s", out_path)

    # Print comparison table
    print("\n=== CLEAN vs EnzymeForge Comparison ===")
    print(f"{'Split':<12} {'Method':<25} {'acc':>8} {'macro_f1':>10} {'acc_L1':>8} {'acc_L2':>8} {'acc_L3':>8}")
    print("-" * 85)
    for split in args.splits:
        if split in all_results and "error" not in all_results[split]:
            m = all_results[split]
            print(f"{split:<12} {'CLEAN (split100)':<25} {m['accuracy']:>8.4f} {m['macro_f1']:>10.4f} {m['acc_L1']:>8.4f} {m['acc_L2']:>8.4f} {m['acc_L3']:>8.4f}")


if __name__ == "__main__":
    main()
