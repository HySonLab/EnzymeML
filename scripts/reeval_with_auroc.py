#!/usr/bin/env python3
"""Re-evaluate standard split checkpoints with AUROC + NEW-392/Price-149 breakdown.

Loads saved checkpoints from the standard sweep, runs evaluation with the
new AUROC metric, and reports NEW-392 and Price-149 results separately
for fair comparison with GraphEC (which reports on NEW-392 only).

Usage:
    python scripts/reeval_with_auroc.py
"""
from __future__ import annotations

import json
import logging
import pickle
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from enzymeforge_v2.data_loader import (
    EnzymeForgeV2Dataset,
    V2Record,
    build_records_from_pickles,
    enzymeforge_v2_collate,
)
from enzymeforge_v2.model import EnzymeForgeV2Predictor
from enzymeforge_v2.train import evaluate_on_loader


def load_checkpoint_and_config(row_dir: Path, device: str = "cpu"):
    """Load model from checkpoint + config."""
    config_path = row_dir / "config.json"
    ckpt_path = row_dir / "checkpoint.pt"
    if not config_path.exists() or not ckpt_path.exists():
        return None, None

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    # Use the config embedded in the checkpoint (has proper types)
    config = ckpt.get("config", {})
    if hasattr(config, "__dataclass_fields__"):
        from dataclasses import asdict
        config = asdict(config)

    # Infer actual input_dim from the checkpoint weights (config may have wrong default)
    if "model_state_dict" in ckpt and "embedding_proj.weight" in ckpt["model_state_dict"]:
        actual_input_dim = ckpt["model_state_dict"]["embedding_proj.weight"].shape[1]
        config["input_dim"] = actual_input_dim

    # Build ec_tree if AR head
    ec_tree = None
    ec_level_sizes = None
    if config.get("autoregressive_head", False):
        from enzymeforge_v2.ec_tree import build_ec_tree_from_mapping

        with open(PROJECT_ROOT / "data/enzymeforge/processed/ec_mapping.pkl", "rb") as f:
            mapping = pickle.load(f)
        idx_to_ec = {v: k for k, v in mapping["ec_to_idx"].items()}
        ec_tree, ec_level_sizes = build_ec_tree_from_mapping(idx_to_ec)

    model = EnzymeForgeV2Predictor(
        input_dim=config.get("input_dim", 1280),
        cofactor_dim=config.get("cofactor_dim", 21),
        active_site_dim=config.get("active_site_dim", 130),
        num_ec_classes=config["num_ec_classes"],
        embed_dim=config.get("embed_dim", 256),
        num_heads=config.get("num_heads", 4),
        gearnet_steps=config.get("gearnet_steps", 1),
        bridge_type=config.get("bridge_type", "concat"),
        bridge_dropout=config.get("bridge_dropout", 0.2),
        classifier_dropout=config.get("classifier_dropout", 0.1),
        use_cofactor=config.get("use_cofactor", True),
        use_active_site=config.get("use_active_site", True),
        autoregressive_head=config.get("autoregressive_head", False),
        use_edl=config.get("use_edl", False),
        ec_tree=ec_tree,
        ec_level_sizes=ec_level_sizes,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    return model, config


def build_test_loader(
    records: list[V2Record],
    split_name: str,
    config: dict,
    batch_size: int = 16,
) -> DataLoader:
    """Build a DataLoader for a subset of test records."""
    cache_dir = (
        PROJECT_ROOT / "data/generated/forgeas_features"
        if config.get("use_active_site", False)
        else PROJECT_ROOT / "data/generated/_no_active_site"
    )
    ds = EnzymeForgeV2Dataset(
        records,
        active_site_cache_dir=cache_dir,
        active_site_dim=config.get("active_site_dim", 130),
        expected_input_dim=config.get("input_dim", 1280),
    )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=enzymeforge_v2_collate,
        num_workers=0,
    )


def main():
    device = "cpu"  # Use CPU — GPUs are busy with training
    sweep_dir = PROJECT_ROOT / "reports/ablation_sweep_standard"
    output_path = PROJECT_ROOT / "reports/reeval_auroc_splits.json"

    # Load data
    with open(PROJECT_ROOT / "data/enzymeforge/processed/ec_mapping.pkl", "rb") as f:
        mapping = pickle.load(f)
    ec_to_idx = mapping["ec_to_idx"]
    idx_to_ec = {v: k for k, v in ec_to_idx.items()}

    with open(PROJECT_ROOT / "data/enzymeforge/processed/clean_records.pkl", "rb") as f:
        clean_records = pickle.load(f)

    # Get test UniProt IDs by split
    new392_ids = [r["entry"] for r in clean_records if r["split"] == "new392"]
    price149_ids = [r["entry"] for r in clean_records if r["split"] == "price149"]
    all_test_ids = new392_ids + price149_ids

    all_records = build_records_from_pickles(
        all_test_ids,
        clean_records_pkl=PROJECT_ROOT / "data/enzymeforge/processed/clean_records.pkl",
        structures_pkl=PROJECT_ROOT / "data/enzymeforge/processed/all_structures.pkl",
        cofactors_pkl=PROJECT_ROOT / "data/enzymeforge/processed/all_cofactors.pkl",
        embeddings_pt_dir=PROJECT_ROOT / "data/enzymeforge/processed/embeddings_pt",
        ec_label_map=ec_to_idx,
        expected_input_dim=1280,
    )

    # Build lookup by uniprot_id
    record_by_id = {r.uniprot_id: r for r in all_records}

    # Split test records by source
    new392 = [record_by_id[uid] for uid in new392_ids if uid in record_by_id]
    price149 = [record_by_id[uid] for uid in price149_ids if uid in record_by_id]
    combined = new392 + price149

    logger.info("Test records: NEW-392=%d, Price-149=%d, combined=%d",
                len(new392), len(price149), len(combined))

    # Evaluate each checkpoint
    results = {}
    rows_to_eval = sorted([
        d.name for d in sweep_dir.iterdir()
        if d.is_dir() and (d / "checkpoint.pt").exists()
    ])

    for row_name in rows_to_eval:
        row_dir = sweep_dir / row_name
        logger.info("Evaluating %s ...", row_name)

        model, config = load_checkpoint_and_config(row_dir, device)
        if model is None:
            logger.warning("  Skipped (no checkpoint/config)")
            continue

        model.to(device)
        row_results = {}

        for split_name, records in [
            ("combined", combined),
            ("new392", new392),
            ("price149", price149),
        ]:
            if not records:
                continue
            loader = build_test_loader(records, split_name, config)
            metrics = evaluate_on_loader(
                model,
                loader,
                device=device,
                use_cofactor=config.get("use_cofactor", True),
                use_active_site=config.get("use_active_site", True),
                idx_to_ec=idx_to_ec,
            )
            row_results[split_name] = metrics.to_dict()
            logger.info(
                "  %s: F1=%.4f acc=%.4f auroc=%.4f top3=%.4f",
                split_name,
                metrics.macro_f1,
                metrics.accuracy,
                metrics.auroc or 0.0,
                metrics.top_3,
            )

        results[row_name] = row_results

    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2))
    logger.info("Wrote %s", output_path)

    # Print summary table
    print("\n" + "=" * 90)
    print(f"{'Row':<25} {'Split':<10} {'macro_f1':<10} {'accuracy':<10} {'AUROC':<10} {'top_3':<10}")
    print("=" * 90)
    for row_name, splits in results.items():
        for split_name, m in splits.items():
            print(
                f"{row_name:<25} {split_name:<10} "
                f"{m.get('macro_f1', 0):<10.4f} "
                f"{m.get('accuracy', 0):<10.4f} "
                f"{m.get('auroc', 0):<10.4f} "
                f"{m.get('top_3', 0):<10.4f}"
            )
        print()


if __name__ == "__main__":
    main()
