#!/usr/bin/env python3
"""Evaluate GraphEC pretrained models on our standard + MechSplit test sets.

Uses GraphEC's 5-fold pretrained checkpoints with their published inference
pipeline. Computes macro F1, accuracy, AUROC, and hierarchical metrics for
fair comparison with EnzymeForge v2.

Requirements:
    - GraphEC cloned to baselines/GraphEC/
    - Precomputed features in baselines/GraphEC/Data/ (from Zenodo zip)
    - Active site predictions in baselines/GraphEC/Active_sites/results/

Usage:
    python baselines/run_graphec_eval.py --split standard --gpu 0
    python baselines/run_graphec_eval.py --split mechsplit --gpu 0
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GRAPHEC_ROOT = PROJECT_ROOT / "baselines" / "GraphEC"

sys.path.insert(0, str(GRAPHEC_ROOT / "EC_number"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)


def load_graphec_models(device: str = "cpu", num_folds: int = 5):
    """Load all 5 fold models."""
    from model import GraphEC

    models = []
    for fold in range(num_folds):
        ckpt_path = GRAPHEC_ROOT / "EC_number" / "model" / f"fold{fold}.ckpt"
        model = GraphEC(
            node_input_dim=1024 + 9 + 184,
            edge_input_dim=450,
            hidden_dim=256,
            num_layers=3,
            dropout=0.1,
            augment_eps=0,
            device=device,
        )
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(state)
        model.to(device)
        model.eval()
        models.append(model)
    logger.info("Loaded %d GraphEC fold models", len(models))
    return models


def build_test_pkl(split: str) -> dict:
    """Build GraphEC-format test data dict from our CLEAN records.

    Returns dict: {uniprot_id: [sequence, [ec_label_idx]]}
    """
    with open(PROJECT_ROOT / "data/enzymeforge/processed/clean_records.pkl", "rb") as f:
        records = pickle.load(f)
    with open(GRAPHEC_ROOT / "EC_number/data/EC_idx.pkl", "rb") as f:
        ec_idx = pickle.load(f)

    if split == "standard":
        test_records = [r for r in records if r["split"] in ("new392", "price149")]
    elif split == "mechsplit":
        mechsplit_ids_file = PROJECT_ROOT / "enzymeforge_v2/ablation/ids/mechsplit.txt"
        mechsplit_ids = set(
            line.strip() for line in open(mechsplit_ids_file) if line.strip()
        )
        test_records = [r for r in records if r["entry"] in mechsplit_ids]
    else:
        raise ValueError(f"Unknown split: {split}")

    test_data = {}
    skipped = 0
    for r in test_records:
        ec = r["ec"].split(";")[0].strip()
        if ec in ec_idx:
            test_data[r["entry"]] = [r["sequence"], [ec_idx[ec]]]
        else:
            skipped += 1

    logger.info(
        "Built test data: %d proteins (%d skipped, EC not in GraphEC mapping)",
        len(test_data), skipped,
    )
    return test_data


def check_features(test_ids: list[str]) -> dict[str, bool]:
    """Check which test proteins have all required precomputed features."""
    result = {}
    for uid in test_ids:
        has_struct = (GRAPHEC_ROOT / "Data/Structures" / f"{uid}.tensor").exists()
        has_prottrans = (GRAPHEC_ROOT / "Data/ProtTrans" / f"{uid}.tensor").exists()
        has_dssp = (GRAPHEC_ROOT / "Data/DSSP" / f"{uid}.tensor").exists()
        result[uid] = has_struct and has_prottrans and has_dssp
    covered = sum(result.values())
    logger.info(
        "Feature coverage: %d/%d proteins have all features (%.1f%%)",
        covered, len(result), 100 * covered / max(len(result), 1),
    )
    return result


def compute_metrics(
    preds: np.ndarray,
    labels: np.ndarray,
    ec_idx: dict[str, int],
) -> dict[str, float]:
    """Compute comprehensive metrics for comparison with EnzymeForge."""
    idx_to_ec = {v: k for k, v in ec_idx.items()}
    n = len(labels)
    num_classes = preds.shape[1]

    # Argmax predictions
    pred_classes = preds.argmax(axis=1)

    # Accuracy
    accuracy = float((pred_classes == labels).mean())

    # Macro F1 averaged over classes present in `labels` only (targets-only).
    #
    # This is NOT the convention any published cell uses, and NOT what
    # EnzymeForge is scored with any more: enzymeforge_v2/train.py averages
    # over unique(targets UNION preds), which is sklearn's default. On the
    # 541-protein standard split the gap is large -- 0.28473 here against
    # 0.21250 union on the same predictions -- because 203 classes occur in
    # y_true but 272 occur in the union, so false positives on absent
    # classes are invisible to this average.
    #
    # Table 1's GraphEC macro F1 (.264) comes from
    # scripts/run_graphec_label_diffusion.py, which reports the union value
    # at lambda=1 into reports/graphec_baseline/graphec_standard_diffusion.json.
    # Do not compare the number below against any EnzymeForge row.
    #
    # Left as-is deliberately: reports/graphec_baseline/
    # graphec_standard_conventions.json records logged_macro_f1 = 0.28473 and
    # reproduces_logged_macro_f1_as_ytrue_only = true, which is the evidence
    # that the original baseline run used this convention. Changing the
    # estimator here would falsify that record without recomputing anything.
    unique_labels = np.unique(labels)
    f1s = []
    for c in unique_labels:
        tp = ((pred_classes == c) & (labels == c)).sum()
        fp = ((pred_classes == c) & (labels != c)).sum()
        fn = ((pred_classes != c) & (labels == c)).sum()
        if tp + fp + fn == 0:
            continue
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-8)
        f1s.append(float(f1))
    macro_f1 = float(np.mean(f1s)) if f1s else 0.0

    # AUROC (macro, one-vs-rest)
    from sklearn.metrics import roc_auc_score

    try:
        # One-hot encode labels
        labels_onehot = np.zeros((n, num_classes))
        labels_onehot[np.arange(n), labels] = 1
        # Only compute for classes present in test
        present_mask = labels_onehot.sum(axis=0) > 0
        auroc = float(
            roc_auc_score(
                labels_onehot[:, present_mask],
                preds[:, present_mask],
                average="macro",
            )
        )
    except ValueError:
        auroc = 0.0

    # Top-k
    top_k = {}
    for k in (1, 3, 5):
        topk_preds = np.argsort(preds, axis=1)[:, -k:]
        correct = np.array([labels[i] in topk_preds[i] for i in range(n)])
        top_k[f"top_{k}"] = float(correct.mean())

    # Hierarchical metrics
    hier = {}
    for i in range(n):
        pred_ec = idx_to_ec.get(pred_classes[i], "0.0.0.0")
        true_ec = idx_to_ec.get(labels[i], "0.0.0.0")
        pred_parts = pred_ec.split(".")
        true_parts = true_ec.split(".")
        for lvl in range(4):
            key = f"acc_L{lvl+1}"
            if key not in hier:
                hier[key] = []
            hier[key].append(
                ".".join(pred_parts[: lvl + 1]) == ".".join(true_parts[: lvl + 1])
            )
    hier_metrics = {k: float(np.mean(v)) for k, v in hier.items()}

    return {
        "num_samples": n,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "auroc": auroc,
        **top_k,
        **hier_metrics,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="standard", choices=["standard", "mechsplit"])
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()

    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"

    # Build test data
    test_data = build_test_pkl(args.split)
    test_ids = list(test_data.keys())

    # Check feature coverage
    coverage = check_features(test_ids)
    available_ids = [uid for uid in test_ids if coverage[uid]]

    if not available_ids:
        logger.error("No test proteins have precomputed features. Run feature generation first.")
        return 1

    # Filter test data to available proteins
    test_data_filtered = {uid: test_data[uid] for uid in available_ids}
    logger.info("Evaluating on %d/%d proteins with features", len(available_ids), len(test_ids))

    # Check if active site predictions exist
    active_sites_path = GRAPHEC_ROOT / "Active_sites/results/EC_test_ver1.pkl"
    if active_sites_path.exists():
        with open(active_sites_path, "rb") as f:
            active_sites = pickle.load(f)
        logger.info("Loaded active site predictions")
    else:
        logger.warning("No active site predictions found — using zeros")
        active_sites = {
            uid: [torch.zeros(len(test_data[uid][0]), 1)]
            for uid in available_ids
        }

    # Load models
    models = load_graphec_models(device)

    # Build dataset and dataloader
    from data import ProteinGraphDataset
    from torch_geometric.loader import DataLoader as PyGDataLoader

    # Need to change working directory for GraphEC's hardcoded paths
    original_cwd = os.getcwd()
    os.chdir(str(GRAPHEC_ROOT))

    dataset = ProteinGraphDataset(
        test_data_filtered, range(len(test_data_filtered)), args, active_sites
    )
    loader = PyGDataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)

    # Run inference
    from utils import padding_ver1

    all_preds = []
    all_names = []
    for batch in tqdm(loader, desc="GraphEC inference"):
        with torch.no_grad():
            batch_data, mask_data, batch_activate_site = padding_ver1(
                batch.node_feat, batch.batch, batch.node_feat.shape[1], batch.activate_site
            )
            batch.to(device)
            batch_activate_site = batch_activate_site.to(device)

            preds = [
                model(
                    batch.X, batch.node_feat, batch.edge_index, batch.seq,
                    batch.batch, batch_data, mask_data, batch_activate_site,
                )
                for model in models
            ]
            preds = torch.stack(preds, 0).mean(0)
            all_preds.append(preds.sigmoid().detach().cpu().numpy())
            all_names.extend(batch.name)

    os.chdir(original_cwd)

    all_preds = np.concatenate(all_preds)

    # Get labels
    with open(GRAPHEC_ROOT / "EC_number/data/EC_idx.pkl", "rb") as f:
        ec_idx = pickle.load(f)

    labels = np.array([test_data_filtered[name][1][0] for name in all_names])

    # Compute metrics
    metrics = compute_metrics(all_preds, labels, ec_idx)

    # Save results
    output_dir = PROJECT_ROOT / "reports" / "graphec_baseline"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"graphec_{args.split}.json"
    output_path.write_text(json.dumps(metrics, indent=2))

    logger.info("Results saved to %s", output_path)
    print(f"\nGraphEC on {args.split}:")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
