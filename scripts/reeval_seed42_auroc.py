#!/usr/bin/env python3
"""Backfill AUROC for seed-42 standard-split rows that predate the metric.

The AUROC metric landed in commit 6af768f (2026-04-29); five sweep rows were
evaluated before that date and so have no ``auroc`` key in their
``metrics.json``:

    baseline_no_forgeas, forgeas_scalar_only, ar_baseline,
    forgeas_full_frozen, mechcon_forgeas

This script reloads each saved checkpoint and re-runs
:func:`enzymeforge_v2.train.evaluate_on_loader` on the same 541-protein
standard test set, mirroring ``run_sweep.py``'s eval path exactly (same ID
file, same pickles, same 1280-d ESM-2 embeddings under
``data/generated/esm2_650m_pt``, same per-row active-site cache).

The predecessor script ``scripts/reeval_with_auroc.py`` pointed at
``data/enzymeforge/processed/embeddings_pt`` (1152-d, a different encoder),
which silently mismatched the 1280-d input projection and drove accuracy to
0.0 — its numbers are not usable. This script therefore *verifies* the
reproduction: recomputed accuracy / macro_f1 must match the value already in
``metrics.json`` before the AUROC is accepted.

With ``--subsets`` the same verified checkpoints are additionally evaluated on
the NEW-392 and Price-149 partitions of the standard test set, which is the
backing artifact for supplementary Table S6.

Usage:
    python scripts/reeval_seed42_auroc.py --device cuda:0
    python scripts/reeval_seed42_auroc.py --rows baseline_no_forgeas
    python scripts/reeval_seed42_auroc.py --subsets \\
        --rows baseline_no_forgeas gated_forgeas gated_ar_forgeas \\
        --output reports/seed42_new392_price149.json
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from enzymeforge_v2.ablation.rows import get_row_by_name  # noqa: E402
from enzymeforge_v2.data_loader import (  # noqa: E402
    EnzymeForgeV2Dataset,
    build_records_from_pickles,
    enzymeforge_v2_collate,
)
from enzymeforge_v2.ec_tree import build_ec_tree_from_mapping  # noqa: E402
from enzymeforge_v2.model import EnzymeForgeV2Predictor  # noqa: E402
from enzymeforge_v2.train import evaluate_on_loader  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

SWEEP_DIR = PROJECT_ROOT / "reports/ablation_sweep_standard"
TEST_IDS = PROJECT_ROOT / "enzymeforge_v2/ablation/ids/standard.txt"
PROCESSED = PROJECT_ROOT / "data/enzymeforge/processed"
# Same default as run_sweep.py --embeddings-pt-dir (1280-d ESM-2 650M).
EMBEDDINGS_DIR = PROJECT_ROOT / "data/generated/esm2_650m_pt"

# Rows whose metrics.json has no "auroc" key.
LEGACY_ROWS = [
    "baseline_no_forgeas",
    "forgeas_scalar_only",
    "ar_baseline",
    "forgeas_full_frozen",
    "mechcon_forgeas",
]

# Tolerance for the reproduction check (eval is deterministic; allow only
# float/nondeterministic-kernel noise).
TOL = 5e-3


def build_model(row_dir: Path, idx_to_ec: dict[int, str], device: str):
    """Rebuild the model from a saved checkpoint's embedded config."""
    ckpt = torch.load(row_dir / "checkpoint.pt", map_location=device, weights_only=False)
    config = ckpt.get("config", {})
    if hasattr(config, "__dataclass_fields__"):
        config = asdict(config)

    # The checkpoint's input projection is authoritative for input_dim.
    state = ckpt["model_state_dict"]
    if "embedding_proj.weight" in state:
        config["input_dim"] = state["embedding_proj.weight"].shape[1]

    ec_tree = ec_level_sizes = None
    if config.get("autoregressive_head", False):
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
    model.load_state_dict(state)
    return model.to(device), config


def active_site_cache_dir(row_name: str) -> Path:
    """Resolve the row's active-site cache exactly as run_sweep.py does."""
    subdir = get_row_by_name(row_name).active_site_cache_subdir
    if subdir is None:
        return SWEEP_DIR / "_empty_cache"
    return PROJECT_ROOT / "data/generated" / subdir


def make_loader(records, config, row_name: str, batch_size: int) -> DataLoader:
    """Wrap records in a loader with the row's own active-site cache."""
    dataset = EnzymeForgeV2Dataset(
        records,
        active_site_cache_dir=active_site_cache_dir(row_name),
        active_site_dim=config.get("active_site_dim", 130),
        missing_policy="zero",
        expected_input_dim=config.get("input_dim", 1280),
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=enzymeforge_v2_collate,
        num_workers=0,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--rows", nargs="*", default=LEGACY_ROWS)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--subsets",
        action="store_true",
        help="Also evaluate the NEW-392 and Price-149 partitions (Table S6).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "reports/reeval_seed42_auroc.json",
    )
    args = parser.parse_args()

    with open(PROCESSED / "ec_mapping.pkl", "rb") as fh:
        mapping = pickle.load(fh)
    ec_to_idx = mapping["ec_to_idx"]
    idx_to_ec = {v: k for k, v in ec_to_idx.items()}

    test_ids = [line.strip() for line in TEST_IDS.read_text().splitlines() if line.strip()]
    records = build_records_from_pickles(
        test_ids,
        clean_records_pkl=PROCESSED / "clean_records.pkl",
        structures_pkl=PROCESSED / "all_structures.pkl",
        cofactors_pkl=PROCESSED / "all_cofactors.pkl",
        embeddings_pt_dir=EMBEDDINGS_DIR,
        ec_label_map=ec_to_idx,
    )
    logger.info("Loaded %d/%d standard test records", len(records), len(test_ids))

    # NEW-392 / Price-149 partitions of the same 541 proteins (Table S6).
    subsets: dict[str, list] = {}
    if args.subsets:
        with open(PROCESSED / "clean_records.pkl", "rb") as fh:
            clean = pickle.load(fh)
        origin = {r["entry"]: r.get("split") for r in clean if "entry" in r}
        for name in ("new392", "price149"):
            subsets[name] = [r for r in records if origin.get(r.uniprot_id) == name]
            logger.info("Subset %s: %d records", name, len(subsets[name]))

    results: dict[str, dict] = {}
    for row_name in args.rows:
        row_dir = SWEEP_DIR / row_name
        if not (row_dir / "checkpoint.pt").exists():
            logger.warning("%s: no checkpoint, skipping", row_name)
            continue

        model, config = build_model(row_dir, idx_to_ec, args.device)
        cache_dir = active_site_cache_dir(row_name)

        def run(recs, model=model, config=config, row_name=row_name):
            """Evaluate one record list; loop vars bound at definition time."""
            return evaluate_on_loader(
                model,
                make_loader(recs, config, row_name, args.batch_size),
                device=args.device,
                use_cofactor=config.get("use_cofactor", True),
                use_active_site=config.get("use_active_site", False),
                idx_to_ec=idx_to_ec,
            ).to_dict()

        metrics = run(records)
        subset_metrics = {name: run(recs) for name, recs in subsets.items() if recs}

        # --- Reproduction check against the logged metrics ---
        logged = json.loads((row_dir / "metrics.json").read_text())["eval"]["standard"]
        checks = {}
        for key in ("accuracy", "macro_f1", "acc_L1", "f1_L1", "top_3"):
            if logged.get(key) is None or metrics.get(key) is None:
                continue
            delta = abs(metrics[key] - logged[key])
            checks[key] = {
                "logged": round(logged[key], 4),
                "recomputed": round(metrics[key], 4),
                "delta": round(delta, 5),
                "ok": delta <= TOL,
            }
        reproduced = all(c["ok"] for c in checks.values()) and bool(checks)

        results[row_name] = {
            "auroc": metrics.get("auroc"),
            "reproduced": reproduced,
            "checks": checks,
            "metrics": metrics,
            "cache_dir": str(cache_dir.relative_to(PROJECT_ROOT)),
        }
        if subset_metrics:
            results[row_name]["subsets"] = subset_metrics
            for name, m in subset_metrics.items():
                logger.info(
                    "  %s (n=%d): acc=%.4f mF1=%.4f auroc=%.4f acc_L1=%.4f "
                    "top3=%.4f top5=%.4f",
                    name, m["num_samples"], m["accuracy"], m["macro_f1"],
                    m.get("auroc") or 0.0, m.get("acc_L1") or 0.0,
                    m["top_3"], m["top_5"],
                )
        logger.info(
            "%s: auroc=%.4f  acc %.4f (logged %.4f)  reproduced=%s",
            row_name,
            metrics.get("auroc") or 0.0,
            metrics["accuracy"],
            logged.get("accuracy", float("nan")),
            reproduced,
        )
        del model
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2))
    logger.info("Wrote %s", args.output)

    print()
    print(f"{'Row':<24}{'AUROC':<10}{'acc(new)':<10}{'acc(log)':<10}{'reproduced':<12}")
    print("-" * 66)
    for row_name, r in results.items():
        acc = r["checks"].get("accuracy", {})
        print(
            f"{row_name:<24}"
            f"{(r['auroc'] or 0.0):<10.4f}"
            f"{acc.get('recomputed', 0.0):<10.4f}"
            f"{acc.get('logged', 0.0):<10.4f}"
            f"{'YES' if r['reproduced'] else 'NO':<12}"
        )
    return 0 if all(r["reproduced"] for r in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
