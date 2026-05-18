#!/usr/bin/env python3
"""Re-evaluate existing ablation sweep checkpoints with hierarchical metrics.

Loads trained v2 checkpoints from a sweep output directory and re-runs
evaluation with the updated ``evaluate_on_loader`` that computes
``acc_L1``–``acc_L4`` and ``f1_L1``–``f1_L3``.  Overwrites each row's
``metrics.json`` in-place (the old exact-match metrics are preserved;
hierarchical fields are added).

Usage
-----
.. code-block:: bash

    python scripts/reeval_sweep.py \\
        --sweep-dir reports/ablation_sweep_mechsplit \\
        --mechsplit-test-ids-file enzymeforge_v2/ablation/ids/mechsplit.txt \\
        --device cuda:0

    # Also re-evaluate on standard split
    python scripts/reeval_sweep.py \\
        --sweep-dir reports/ablation_sweep_mechsplit \\
        --mechsplit-test-ids-file enzymeforge_v2/ablation/ids/mechsplit.txt \\
        --standard-test-ids-file enzymeforge_v2/ablation/ids/standard.txt \\
        --device cuda:0
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

# --- Ensure project root is on sys.path ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from enzymeforge_v2.data_loader import (
    EnzymeForgeV2Dataset,
    build_records_from_pickles,
    enzymeforge_v2_collate,
)
from enzymeforge_v2.train import (
    EnzymeForgeV2Trainer,
    V2TrainingConfig,
    evaluate_on_loader,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def _load_ids(path: Path | None) -> list[str]:
    if path is None or not path.exists():
        return []
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sweep-dir", type=Path, required=True,
        help="Path to the sweep output directory (e.g. reports/ablation_sweep_mechsplit).",
    )
    parser.add_argument(
        "--mechsplit-test-ids-file", type=Path, default=None,
        help="Newline-delimited UniProt IDs for MechSplit test split.",
    )
    parser.add_argument(
        "--standard-test-ids-file", type=Path, default=None,
        help="Newline-delimited UniProt IDs for standard test split.",
    )
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--rows", nargs="*", default=None,
        help="Only re-evaluate these row names. Default: all rows with checkpoint.pt.",
    )
    args = parser.parse_args()

    sweep_dir: Path = args.sweep_dir.resolve()
    if not sweep_dir.exists():
        logger.error("Sweep dir does not exist: %s", sweep_dir)
        sys.exit(1)

    # --- Load EC mapping ---
    processed_dir = PROJECT_ROOT / "data" / "enzymeforge" / "processed"
    ec_mapping_pkl = processed_dir / "ec_mapping.pkl"
    with open(ec_mapping_pkl, "rb") as f:
        ec_mapping = pickle.load(f)
    ec_label_map: dict[str, int] = ec_mapping["ec_to_idx"]
    idx_to_ec: dict[int, str] = {v: k for k, v in ec_label_map.items()}
    num_ec_classes: int = ec_mapping["num_classes"]
    logger.info("Loaded ec_mapping.pkl: %d classes", num_ec_classes)

    # --- Discover row directories with checkpoints ---
    row_dirs = sorted(
        d for d in sweep_dir.iterdir()
        if d.is_dir() and (d / "checkpoint.pt").exists()
    )
    if args.rows:
        row_dirs = [d for d in row_dirs if d.name in args.rows]

    if not row_dirs:
        logger.warning("No row directories with checkpoint.pt found in %s", sweep_dir)
        sys.exit(0)

    logger.info("Found %d rows to re-evaluate: %s", len(row_dirs), [d.name for d in row_dirs])

    # --- Prepare eval splits ---
    splits: list[tuple[str, list[str]]] = []
    for split_name, ids_path in [
        ("mechsplit", args.mechsplit_test_ids_file),
        ("standard", args.standard_test_ids_file),
    ]:
        ids = _load_ids(ids_path)
        if ids:
            splits.append((split_name, ids))
            logger.info("Split %s: %d test IDs", split_name, len(ids))

    if not splits:
        logger.error("No test IDs provided. Use --mechsplit-test-ids-file or --standard-test-ids-file.")
        sys.exit(1)

    # --- Re-evaluate each row ---
    for row_dir in row_dirs:
        row_name = row_dir.name
        ckpt_path = row_dir / "checkpoint.pt"
        config_path = row_dir / "config.json"

        logger.info("=== Re-evaluating: %s ===", row_name)

        # Load row config
        if not config_path.exists():
            logger.warning("  No config.json, skipping %s", row_name)
            continue

        with open(config_path) as f:
            row_cfg = json.load(f)

        # Reconstruct V2TrainingConfig
        config = V2TrainingConfig(
            input_dim=int(row_cfg.get("input_dim", 1152)),
            cofactor_dim=int(row_cfg.get("cofactor_dim", 21)),
            active_site_dim=int(row_cfg.get("active_site_dim", 130)),
            num_ec_classes=num_ec_classes,
            embed_dim=int(row_cfg.get("embed_dim", 256)),
            num_heads=int(row_cfg.get("num_heads", 4)),
            gearnet_steps=int(row_cfg.get("gearnet_steps", 1)),
            bridge_type=row_cfg.get("bridge_type", "concat"),
            bridge_dropout=float(row_cfg.get("bridge_dropout", 0.2)),
            classifier_dropout=float(row_cfg.get("classifier_dropout", 0.1)),
            use_cofactor=row_cfg.get("use_cofactor", "True") in (True, "True"),
            use_active_site=row_cfg.get("use_active_site", "True") in (True, "True"),
        )

        # Build model and load checkpoint
        model = config.new_model()
        trainer = EnzymeForgeV2Trainer(model, config, device=args.device)
        trainer.load_checkpoint(ckpt_path)
        logger.info("  Loaded checkpoint: %s", ckpt_path)

        # Determine active-site cache dir
        as_cache_dir_str = row_cfg.get("active_site_cache_dir", "")
        if as_cache_dir_str and as_cache_dir_str != "None":
            active_site_cache_dir = Path(as_cache_dir_str)
        else:
            active_site_cache_dir = PROJECT_ROOT / "data" / "generated" / "forgeas_features"

        # Evaluate on each split
        eval_results: dict[str, dict] = {}
        for split_name, split_ids in splits:
            split_records = build_records_from_pickles(
                split_ids,
                clean_records_pkl=processed_dir / "clean_records.pkl",
                structures_pkl=processed_dir / "all_structures.pkl",
                cofactors_pkl=processed_dir / "all_cofactors.pkl",
                embeddings_pt_dir=processed_dir / "embeddings_pt",
                ec_label_map=ec_label_map,
            )
            dataset = EnzymeForgeV2Dataset(
                split_records,
                active_site_cache_dir=active_site_cache_dir,
                active_site_dim=config.active_site_dim,
                missing_policy="zero",
                expected_input_dim=config.input_dim,
            )
            loader = DataLoader(
                dataset,
                batch_size=args.batch_size,
                shuffle=False,
                collate_fn=enzymeforge_v2_collate,
                num_workers=args.num_workers,
            )

            metrics = evaluate_on_loader(
                trainer.model,
                loader,
                device=args.device,
                use_cofactor=config.use_cofactor,
                use_active_site=config.use_active_site,
                idx_to_ec=idx_to_ec,
            )
            eval_results[split_name] = metrics.to_dict()

            hier_str = ""
            if metrics.acc_L1 is not None:
                hier_str = (
                    f"  acc_L1={metrics.acc_L1:.4f}"
                    f"  acc_L2={metrics.acc_L2:.4f}"
                    f"  acc_L3={metrics.acc_L3:.4f}"
                    f"  acc_L4={metrics.acc_L4:.4f}"
                )
                if metrics.f1_L1 is not None:
                    hier_str += (
                        f"  f1_L1={metrics.f1_L1:.4f}"
                        f"  f1_L2={metrics.f1_L2:.4f}"
                        f"  f1_L3={metrics.f1_L3:.4f}"
                    )
            logger.info(
                "  %s: macro_f1=%.4f  accuracy=%.4f  (n=%d)%s",
                split_name, metrics.macro_f1, metrics.accuracy,
                metrics.num_samples, hier_str,
            )

        # Load existing metrics.json, merge hierarchical fields, and rewrite
        metrics_path = row_dir / "metrics.json"
        if metrics_path.exists():
            with open(metrics_path) as f:
                existing = json.load(f)
        else:
            existing = {"row_name": row_name, "num_ec_classes": num_ec_classes}

        existing["eval"] = eval_results
        metrics_path.write_text(json.dumps(existing, indent=2, default=str))
        logger.info("  Wrote updated metrics.json → %s", metrics_path)

    logger.info("Done. Re-evaluated %d rows.", len(row_dirs))


if __name__ == "__main__":
    main()
