#!/usr/bin/env python3
"""Fair comparison: evaluate v2 checkpoints on the same test proteins as GraphEC.

For each split, identifies the intersection of test proteins that both
models can evaluate, then runs v2 inference on that subset and reports
metrics side-by-side with GraphEC results.

Usage:
    # Standard split
    python baselines/fair_comparison.py --split standard --gpu 0

    # MechSplit
    python baselines/fair_comparison.py --split mechsplit --gpu 0

    # Both splits
    python baselines/fair_comparison.py --split all --gpu 0

    # Specific v2 rows to compare
    python baselines/fair_comparison.py --split standard --gpu 0 \
        --rows gated_ar_baseline gated_forgeas baseline_no_forgeas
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
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GRAPHEC_ROOT = PROJECT_ROOT / "baselines" / "GraphEC"
sys.path.insert(0, str(PROJECT_ROOT))

from enzymeforge_v2.data_loader import (
    EnzymeForgeV2Dataset,
    build_records_from_pickles,
    enzymeforge_v2_collate,
)
from enzymeforge_v2.ec_tree import build_ec_tree_from_mapping
from enzymeforge_v2.model import EnzymeForgeV2Predictor
from enzymeforge_v2.train import V2TrainingConfig, evaluate_on_loader

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

GRAPHEC_DATA = PROJECT_ROOT / "baselines" / "GraphEC" / "Data"

# Default v2 rows to evaluate (best per split from sweep results)
DEFAULT_ROWS_STANDARD = [
    "gated_ar_baseline",
    "gated_forgeas",
    "gated_ar_forgeas",
    "baseline_no_forgeas",
]
DEFAULT_ROWS_MECHSPLIT = [
    "ar_scalar_forgeas",
    "ar_forgeas",
    "ar_baseline",
    "baseline_no_forgeas",
]


def get_graphec_test_ids(split: str) -> set[str]:
    """Return the set of test protein IDs that GraphEC can evaluate
    (i.e., have Structure + ProtTrans + DSSP features)."""
    with open(PROJECT_ROOT / "data/enzymeforge/processed/clean_records.pkl", "rb") as f:
        records = pickle.load(f)

    if split == "standard":
        test_entries = [r["entry"] for r in records
                        if r["split"] in ("new392", "price149")]
    elif split == "mechsplit":
        with open(PROJECT_ROOT / "data/enzymeforge/processed/mechsplit.pkl", "rb") as f:
            ms = pickle.load(f)
        test_entries = ms["test_entries"]
    else:
        raise ValueError(f"Unknown split: {split}")

    graphec_ids = set()
    for uid in test_entries:
        has_struct = (GRAPHEC_DATA / "Structures" / f"{uid}.tensor").exists()
        has_pt = (GRAPHEC_DATA / "ProtTrans" / f"{uid}.tensor").exists()
        has_dssp = (GRAPHEC_DATA / "DSSP" / f"{uid}.tensor").exists()
        if has_struct and has_pt and has_dssp:
            graphec_ids.add(uid)

    logger.info(
        "%s: %d/%d test proteins have GraphEC features",
        split, len(graphec_ids), len(test_entries),
    )
    return graphec_ids


def load_v2_model_from_checkpoint(
    ckpt_path: Path,
    device: str,
) -> tuple[EnzymeForgeV2Predictor, dict]:
    """Load a v2 model from a sweep checkpoint, restoring best weights."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    config = ckpt["config"]

    # Reconstruct ec_tree if AR head is enabled
    ec_tree = config.get("ec_tree")
    ec_level_sizes = config.get("ec_level_sizes")

    model = EnzymeForgeV2Predictor(
        input_dim=config["input_dim"],
        cofactor_dim=config["cofactor_dim"],
        active_site_dim=config["active_site_dim"],
        num_ec_classes=config["num_ec_classes"],
        embed_dim=config["embed_dim"],
        num_heads=config["num_heads"],
        gearnet_steps=config["gearnet_steps"],
        bridge_type=config["bridge_type"],
        bridge_dropout=config["bridge_dropout"],
        classifier_dropout=config["classifier_dropout"],
        use_cofactor=config["use_cofactor"],
        use_active_site=config["use_active_site"],
        autoregressive_head=config.get("autoregressive_head", False),
        use_edl=config.get("use_edl", False),
        ec_tree=ec_tree,
        ec_level_sizes=ec_level_sizes,
    )

    # Prefer best_model_state (early stopping best), fall back to model_state_dict
    best_state = ckpt.get("best_model_state")
    if best_state is not None:
        model.load_state_dict(best_state)
        logger.info("Loaded best_model_state from %s", ckpt_path.name)
    else:
        model.load_state_dict(ckpt["model_state_dict"])
        logger.info("Loaded model_state_dict from %s (no best_model_state)", ckpt_path.name)

    model.to(device)
    model.eval()
    return model, config


def evaluate_v2_on_subset(
    row_name: str,
    split: str,
    test_ids: list[str],
    device: str,
    sweep_dir: Path,
) -> dict | None:
    """Evaluate a single v2 sweep row on the given test protein subset."""
    row_dir = sweep_dir / row_name
    ckpt_path = row_dir / "checkpoint.pt"
    if not ckpt_path.exists():
        logger.warning("No checkpoint for row %s at %s", row_name, ckpt_path)
        return None

    # Load EC mapping
    ec_mapping_pkl = PROJECT_ROOT / "data/enzymeforge/processed/ec_mapping.pkl"
    with open(ec_mapping_pkl, "rb") as f:
        ec_mapping = pickle.load(f)
    ec_label_map = ec_mapping["ec_to_idx"]
    idx_to_ec = {v: k for k, v in ec_label_map.items()}

    # Load model
    model, config = load_v2_model_from_checkpoint(ckpt_path, device)

    # Build records for the subset
    records = build_records_from_pickles(
        test_ids,
        clean_records_pkl=PROJECT_ROOT / "data/enzymeforge/processed/clean_records.pkl",
        structures_pkl=PROJECT_ROOT / "data/enzymeforge/processed/all_structures.pkl",
        cofactors_pkl=PROJECT_ROOT / "data/enzymeforge/processed/all_cofactors.pkl",
        embeddings_pt_dir=PROJECT_ROOT / "data/generated/esm2_650m_pt",
        ec_label_map=ec_label_map,
    )

    if not records:
        logger.warning("No records built for row %s on %s", row_name, split)
        return None

    # Determine active site cache dir
    active_site_cache_dir = config.get("active_site_cache_dir")
    if active_site_cache_dir is None or not Path(active_site_cache_dir).exists():
        active_site_cache_dir = PROJECT_ROOT / "data/generated/forgeas_features"
    active_site_cache_dir = Path(active_site_cache_dir)
    active_site_cache_dir.mkdir(parents=True, exist_ok=True)

    dataset = EnzymeForgeV2Dataset(
        records,
        active_site_cache_dir=active_site_cache_dir,
        active_site_dim=config.get("active_site_dim", 130),
        missing_policy="zero",
        expected_input_dim=config["input_dim"],
    )
    loader = DataLoader(
        dataset,
        batch_size=16,
        collate_fn=enzymeforge_v2_collate,
        shuffle=False,
        num_workers=0,
    )

    metrics = evaluate_on_loader(
        model,
        loader,
        device=device,
        use_cofactor=config.get("use_cofactor", True),
        use_active_site=config.get("use_active_site", True),
        idx_to_ec=idx_to_ec,
    )

    result = metrics.to_dict()
    logger.info(
        "row %s on %s subset: n=%d, acc=%.4f, macro_f1=%.4f, acc_L1=%.4f",
        row_name, split, result["num_samples"], result["accuracy"],
        result["macro_f1"], result.get("acc_L1", 0),
    )
    return result


def evaluate_pretrained_graphec(
    test_ids: list[str],
    split: str,
    device: str,
) -> dict | None:
    """Run pretrained GraphEC inference on the exact same test proteins.

    Uses GraphEC's original 5-fold pretrained checkpoints + active site
    predictions, evaluated on the given test_ids (same proteins as v2).
    """
    sys.path.insert(0, str(GRAPHEC_ROOT / "EC_number"))

    # Check pretrained models exist
    ckpt_dir = GRAPHEC_ROOT / "EC_number" / "model"
    if not all((ckpt_dir / f"fold{i}.ckpt").exists() for i in range(5)):
        logger.warning("Pretrained GraphEC checkpoints not found at %s", ckpt_dir)
        return None

    with open(PROJECT_ROOT / "data/enzymeforge/processed/clean_records.pkl", "rb") as f:
        records = pickle.load(f)
    with open(GRAPHEC_ROOT / "EC_number/data/EC_idx.pkl", "rb") as f:
        ec_idx = pickle.load(f)

    records_dict = {r["entry"]: r for r in records}
    test_ids_set = set(test_ids)

    # Build GraphEC-format test data: {uid: [sequence, [ec_label_idx]]}
    test_data = {}
    for uid in test_ids:
        r = records_dict.get(uid)
        if r is None:
            continue
        ec = r["ec"].split(";")[0].strip()
        if ec not in ec_idx:
            continue
        # Verify features exist
        if not all([
            (GRAPHEC_DATA / "Structures" / f"{uid}.tensor").exists(),
            (GRAPHEC_DATA / "ProtTrans" / f"{uid}.tensor").exists(),
            (GRAPHEC_DATA / "DSSP" / f"{uid}.tensor").exists(),
        ]):
            continue
        test_data[uid] = [r["sequence"], [ec_idx[ec]]]

    if not test_data:
        logger.warning("No GraphEC-evaluable proteins in test set")
        return None

    logger.info("GraphEC: %d/%d test proteins pass feature+EC check", len(test_data), len(test_ids))

    # Load active site predictions
    as_path = GRAPHEC_ROOT / "Active_sites/results/EC_test_ver1.pkl"
    if as_path.exists():
        with open(as_path, "rb") as f:
            active_sites = pickle.load(f)
        logger.info("Loaded pretrained active site predictions (%d entries)", len(active_sites))
    else:
        logger.warning("No pretrained active site predictions — using zeros")
        active_sites = {}
    # Fill missing with zeros
    for uid, v in test_data.items():
        if uid not in active_sites:
            active_sites[uid] = [torch.zeros(len(v[0]), 1)]

    # Load 5-fold pretrained models
    from model import GraphEC
    from data import ProteinGraphDataset
    from utils import padding_ver1
    from torch_geometric.loader import DataLoader as PyGDataLoader

    models = []
    for fold in range(5):
        model = GraphEC(
            node_input_dim=1024 + 9 + 184,
            edge_input_dim=450,
            hidden_dim=256,
            num_layers=3,
            dropout=0.1,
            augment_eps=0,
            device=device,
        )
        state = torch.load(ckpt_dir / f"fold{fold}.ckpt", map_location=device, weights_only=False)
        model.load_state_dict(state)
        model.to(device)
        model.eval()
        models.append(model)
    logger.info("Loaded 5 pretrained GraphEC fold models")

    # Build dataset + run inference
    original_cwd = os.getcwd()
    os.chdir(str(GRAPHEC_ROOT))

    dataset = ProteinGraphDataset(
        test_data, range(len(test_data)), argparse.Namespace(), active_sites
    )
    loader = PyGDataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)

    all_preds = []
    all_names = []
    for batch in loader:
        with torch.no_grad():
            batch_data, mask_data, batch_activate_site = padding_ver1(
                batch.node_feat, batch.batch, batch.node_feat.shape[1], batch.activate_site
            )
            batch.to(device)
            batch_activate_site = batch_activate_site.to(device)

            preds = [
                m(batch.X, batch.node_feat, batch.edge_index, batch.seq,
                  batch.batch, batch_data, mask_data, batch_activate_site)
                for m in models
            ]
            preds = torch.stack(preds, 0).mean(0)
            all_preds.append(preds.sigmoid().detach().cpu().numpy())
            all_names.extend(batch.name)

    os.chdir(original_cwd)

    all_preds = np.concatenate(all_preds)
    labels = np.array([test_data[name][1][0] for name in all_names])

    # Compute metrics (same as run_graphec_eval.py)
    idx_to_ec_graphec = {v: k for k, v in ec_idx.items()}
    n = len(labels)
    num_classes = all_preds.shape[1]
    pred_classes = all_preds.argmax(axis=1)

    accuracy = float((pred_classes == labels).mean())

    # Macro F1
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

    # AUROC
    from sklearn.metrics import roc_auc_score
    try:
        labels_onehot = np.zeros((n, num_classes))
        labels_onehot[np.arange(n), labels] = 1
        present_mask = labels_onehot.sum(axis=0) > 0
        auroc = float(roc_auc_score(
            labels_onehot[:, present_mask], all_preds[:, present_mask], average="macro",
        ))
    except ValueError:
        auroc = 0.0

    # Top-k
    top_k = {}
    for k in (1, 3, 5):
        topk_preds = np.argsort(all_preds, axis=1)[:, -k:]
        correct = np.array([labels[i] in topk_preds[i] for i in range(n)])
        top_k[f"top_{k}"] = float(correct.mean())

    # Hierarchical metrics
    hier = {}
    for i in range(n):
        pred_ec = idx_to_ec_graphec.get(pred_classes[i], "0.0.0.0")
        true_ec = idx_to_ec_graphec.get(labels[i], "0.0.0.0")
        pred_parts = pred_ec.split(".")
        true_parts = true_ec.split(".")
        for lvl in range(4):
            key = f"acc_L{lvl+1}"
            hier.setdefault(key, []).append(
                ".".join(pred_parts[:lvl+1]) == ".".join(true_parts[:lvl+1])
            )
    hier_acc = {k: float(np.mean(v)) for k, v in hier.items()}

    # Hierarchical F1
    hier_f1 = {}
    for lvl in (1, 2, 3):
        pred_hier = []
        true_hier = []
        for i in range(n):
            pred_ec = idx_to_ec_graphec.get(pred_classes[i], "0.0.0.0")
            true_ec = idx_to_ec_graphec.get(labels[i], "0.0.0.0")
            pred_hier.append(".".join(pred_ec.split(".")[:lvl]))
            true_hier.append(".".join(true_ec.split(".")[:lvl]))
        unique_true = set(true_hier)
        lvl_f1s = []
        for cls in unique_true:
            tp = sum(1 for p, t in zip(pred_hier, true_hier) if p == cls and t == cls)
            fp = sum(1 for p, t in zip(pred_hier, true_hier) if p == cls and t != cls)
            fn = sum(1 for p, t in zip(pred_hier, true_hier) if p != cls and t == cls)
            if tp + fp + fn == 0:
                continue
            p = tp / max(tp + fp, 1)
            r = tp / max(tp + fn, 1)
            f1 = 2 * p * r / max(p + r, 1e-8)
            lvl_f1s.append(float(f1))
        hier_f1[f"f1_L{lvl}"] = float(np.mean(lvl_f1s)) if lvl_f1s else 0.0

    result = {
        "num_samples": n,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "auroc": auroc,
        **top_k,
        **hier_f1,
        **hier_acc,
    }

    logger.info(
        "GraphEC pretrained on %s subset: n=%d, acc=%.4f, macro_f1=%.4f, acc_L1=%.4f",
        split, n, accuracy, macro_f1, hier_acc.get("acc_L1", 0),
    )
    return result


def run_comparison(
    split: str, rows: list[str], device: str, output_dir: Path,
    sweep_dir_override: Path | None = None,
):
    """Run fair comparison for one split."""
    # Get the intersection of test proteins
    graphec_ids = get_graphec_test_ids(split)
    if not graphec_ids:
        logger.error("No GraphEC test proteins for %s", split)
        return

    test_ids = sorted(graphec_ids)

    # Determine sweep directory
    sweep_dir = sweep_dir_override or (PROJECT_ROOT / f"reports/ablation_sweep_{split}")
    if not sweep_dir.exists():
        logger.error("Sweep dir not found: %s", sweep_dir)
        return

    # Evaluate each v2 row on the subset
    results = {"split": split, "num_test_proteins": len(test_ids), "models": {}}

    for row_name in rows:
        logger.info("=== Evaluating %s on %s (%d proteins) ===", row_name, split, len(test_ids))
        v2_metrics = evaluate_v2_on_subset(row_name, split, test_ids, device, sweep_dir)
        if v2_metrics is not None:
            results["models"][row_name] = v2_metrics

    # Run pretrained GraphEC on the SAME test proteins (live inference)
    logger.info("=== Evaluating pretrained GraphEC on %s (%d proteins) ===", split, len(test_ids))
    graphec = evaluate_pretrained_graphec(test_ids, split, device)
    if graphec is not None:
        results["models"]["GraphEC_pretrained"] = graphec

    # Save
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"fair_comparison_{split}.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info("Results saved to %s", output_path)

    # Print comparison table
    print(f"\n{'='*100}")
    print(f"FAIR COMPARISON — {split.upper()} (n={len(test_ids)} proteins)")
    print(f"{'='*100}")

    if split == "mechsplit":
        header = f"{'Model':<25} {'n':>5} {'acc_L1':>7} {'acc_L2':>7} {'acc_L3':>7} {'f1_L1':>7} {'f1_L2':>7} {'f1_L3':>7} {'AUROC':>7} {'acc':>7}"
        print(header)
        print("-" * 100)
        for name, m in results["models"].items():
            print(
                f"{name:<25} {m.get('num_samples','?'):>5} "
                f"{m.get('acc_L1',0):>7.4f} {m.get('acc_L2',0):>7.4f} "
                f"{m.get('acc_L3',0):>7.4f} {m.get('f1_L1',0):>7.4f} "
                f"{m.get('f1_L2',0):>7.4f} {m.get('f1_L3',0):>7.4f} "
                f"{m.get('auroc',0):>7.4f} {m.get('accuracy',0):>7.4f}"
            )
    else:
        header = f"{'Model':<25} {'n':>5} {'acc':>7} {'mac_f1':>7} {'f1_L1':>7} {'f1_L2':>7} {'f1_L3':>7} {'AUROC':>7} {'top3':>7} {'top5':>7}"
        print(header)
        print("-" * 100)
        for name, m in results["models"].items():
            print(
                f"{name:<25} {m.get('num_samples','?'):>5} "
                f"{m.get('accuracy',0):>7.4f} {m.get('macro_f1',0):>7.4f} "
                f"{m.get('f1_L1',0):>7.4f} {m.get('f1_L2',0):>7.4f} "
                f"{m.get('f1_L3',0):>7.4f} {m.get('auroc',0):>7.4f} "
                f"{m.get('top_3',0):>7.4f} {m.get('top_5',0):>7.4f}"
            )
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Fair comparison: v2 vs GraphEC on the same test proteins"
    )
    parser.add_argument("--split", default="all", choices=["standard", "mechsplit", "all"])
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument(
        "--rows", nargs="+", default=None,
        help="v2 sweep rows to evaluate (default: best rows per split)",
    )
    parser.add_argument(
        "--output-dir", type=str,
        default=str(PROJECT_ROOT / "reports/fair_comparison"),
    )
    parser.add_argument(
        "--sweep-dir", type=str, default=None,
        help="Override sweep directory (default: reports/ablation_sweep_{split})",
    )
    args = parser.parse_args()

    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    output_dir = Path(args.output_dir)
    sweep_dir_override = Path(args.sweep_dir) if args.sweep_dir else None

    splits = ["standard", "mechsplit"] if args.split == "all" else [args.split]

    for split in splits:
        rows = args.rows
        if rows is None:
            rows = DEFAULT_ROWS_STANDARD if split == "standard" else DEFAULT_ROWS_MECHSPLIT
        run_comparison(split, rows, device, output_dir, sweep_dir_override=sweep_dir_override)


if __name__ == "__main__":
    main()
