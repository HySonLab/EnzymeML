"""Ablation sweep driver.

Runs one or more :class:`AblationRow` definitions end-to-end: overlays
each row's overrides on a base :class:`V2TrainingConfig`, verifies every
``required_artifact`` exists on disk, trains a v2 model, evaluates on
MechSplit + standard test splits, and writes a per-row ``metrics.json``.

## CLI

.. code-block:: bash

    # Dry-run: print what would happen, no training
    python -m enzymeforge_v2.ablation.run_sweep --all --dry-run

    # Run a single row by name
    python -m enzymeforge_v2.ablation.run_sweep --row forgeas_full_frozen \\
        --train-uniprot-ids-file enzymeforge_v2/ablation/ids/train.txt \\
        --mechsplit-test-ids-file enzymeforge_v2/ablation/ids/mechsplit.txt \\
        --standard-test-ids-file enzymeforge_v2/ablation/ids/standard.txt \\
        --device cuda:0

    # Run every enabled row
    python -m enzymeforge_v2.ablation.run_sweep --all --device cuda:0

    # Include rows marked enabled=False (e.g. squidly_only)
    python -m enzymeforge_v2.ablation.run_sweep --all --run-disabled

## Output layout

Every row writes to a subdirectory under ``--output-dir`` (default
``reports/ablation_sweep/``):

::

    reports/ablation_sweep/
    ├── forgeas_full_frozen/
    │   ├── checkpoint.pt
    │   ├── metrics.json          # per-split EvalMetrics
    │   ├── train_history.json    # per-step loss trajectory
    │   └── config.json           # resolved V2TrainingConfig used
    ├── baseline_no_forgeas/
    │   └── ...
    └── sweep_manifest.json       # wall-clock, rows run, error summaries

## What this driver does NOT do

- It does not run ForgeAS pretraining — that is M5's job; see
  ``enzymeforge_v2/ablation/README.md`` for the full upstream-to-
  downstream order of operations.
- It does not download ESM weights or run external tools. Required
  artifacts are verified via existence checks; missing artifacts cause
  the row to be skipped with a clear error message.
- It does not parallelize across GPUs. Each row runs sequentially. For
  multi-GPU sweeps, launch one driver instance per GPU with
  ``--device cuda:N``.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import pickle
import sys
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from torch.utils.data import DataLoader

from enzymeforge_v2.ablation.rows import (
    ROWS,
    AblationRow,
    get_row_by_name,
)
from enzymeforge_v2.data_loader import (
    EnzymeForgeV2Dataset,
    V2Record,
    build_records_from_pickles,
    enzymeforge_v2_collate,
)
from enzymeforge_v2.train import (
    EnzymeForgeV2Trainer,
    V2TrainingConfig,
    evaluate_on_loader,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Artifact resolution
# ---------------------------------------------------------------------------

# Mapping from ``AblationRow.required_artifacts`` entries → relative paths
# under the EnzymeML project root. Used by :func:`check_row_artifacts` to
# verify that everything a row depends on exists before we bother training.
ARTIFACT_PATHS: dict[str, str] = {
    "esm_cache": "data/generated/esm2_650m_pt",
    "forgeas_main_checkpoint": (
        "enzymeforge/checkpoints/forgeas/forgeas_pretrained.pt"
    ),
    "forgeas_main_features": "data/generated/forgeas_features",
    "forgeas_features": "data/generated/forgeas_features",
    "forgeas_features_det": "data/generated/forgeas_features_det",
    "forgeas_seq_only_checkpoint": (
        "enzymeforge/checkpoints/forgeas/forgeas_seq_only.pt"
    ),
    "forgeas_seq_only_features": "data/generated/forgeas_seq_only_features",
    "forgeas_struct_only_checkpoint": (
        "enzymeforge/checkpoints/forgeas/forgeas_struct_only.pt"
    ),
    "forgeas_struct_only_features": "data/generated/forgeas_struct_only_features",
    "forgeas_no_ec_loss_checkpoint": (
        "enzymeforge/checkpoints/forgeas/forgeas_no_ec_loss.pt"
    ),
    "forgeas_no_ec_loss_features": "data/generated/forgeas_no_ec_loss_features",
    "forgeas_no_mlm_checkpoint": (
        "enzymeforge/checkpoints/forgeas/forgeas_no_mlm.pt"
    ),
    "forgeas_no_mlm_features": "data/generated/forgeas_no_mlm_features",
    "squidly_features": "data/generated/squidly_features",
    "graphec_features": "data/generated/graphec_features",
    "screen_features": "data/generated/screen_features",
    "v1_baseline_cache": "data/enzymeforge/processed",
}


def resolve_artifact_path(project_root: Path, artifact_name: str) -> Path:
    """Return the expected on-disk path for a named artifact."""
    rel = ARTIFACT_PATHS.get(artifact_name)
    if rel is None:
        raise KeyError(
            f"Unknown artifact name {artifact_name!r}. "
            f"Known: {sorted(ARTIFACT_PATHS)}"
        )
    return (project_root / rel).resolve()


def check_row_artifacts(
    row: AblationRow,
    project_root: Path,
) -> tuple[bool, list[str]]:
    """Return ``(all_present, missing_list)`` for a row's required artifacts.

    ``missing_list`` entries are formatted as ``"<name> → <resolved path>"``
    so the sweep manifest can tell the operator exactly which file is absent.
    """
    missing: list[str] = []
    for name in row.required_artifacts:
        path = resolve_artifact_path(project_root, name)
        if not path.exists():
            missing.append(f"{name} → {path}")
    return (len(missing) == 0), missing


# ---------------------------------------------------------------------------
# Sweep configuration
# ---------------------------------------------------------------------------

@dataclass
class SweepConfig:
    """Driver-level hyperparameters for the sweep."""

    project_root: Path
    output_dir: Path
    clean_records_pkl: Path
    structures_pkl: Path
    cofactors_pkl: Path
    embeddings_pt_dir: Path

    train_uniprot_ids: Optional[Path] = None
    mechsplit_test_ids: Optional[Path] = None
    standard_test_ids: Optional[Path] = None

    epochs: int = 10
    batch_size: int = 4
    lr: float = 1e-4
    device: str = "cpu"
    num_workers: int = 0
    seed: int = 42

    run_disabled: bool = False
    dry_run: bool = False


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _apply_overrides(
    base: V2TrainingConfig,
    overrides: dict[str, Any],
) -> V2TrainingConfig:
    """Return a copy of ``base`` with ``overrides`` applied.

    Uses :func:`dataclasses.replace` so unknown keys raise a clear
    :class:`TypeError` — this protects against typos in row definitions.
    """
    return replace(base, **overrides)


def _load_ids(path: Optional[Path]) -> list[str]:
    """Read a newline-delimited UniProt ID file; empty if path is None/missing."""
    if path is None or not Path(path).exists():
        return []
    return [
        line.strip()
        for line in Path(path).read_text().splitlines()
        if line.strip()
    ]


def _build_loader(
    records: list[V2Record],
    active_site_cache_dir: Path,
    *,
    active_site_dim: int,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
) -> DataLoader:
    """Wrap a list of :class:`V2Record` in a DataLoader ready for training."""
    dataset = EnzymeForgeV2Dataset(
        records,
        active_site_cache_dir=active_site_cache_dir,
        active_site_dim=active_site_dim,
        missing_policy="zero",
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=enzymeforge_v2_collate,
        num_workers=num_workers,
    )


# ---------------------------------------------------------------------------
# Per-row executor
# ---------------------------------------------------------------------------

def run_single_row(
    row: AblationRow,
    sweep_config: SweepConfig,
    *,
    base_training_config: V2TrainingConfig,
) -> dict[str, Any]:
    """Execute one ablation row end-to-end and write its results.

    Returns a dict summary with at least the fields ``name``, ``index``,
    ``status``, ``duration_sec``. The ``status`` field is one of:

    - ``"ok"`` — training + evaluation succeeded, metrics written.
    - ``"skipped_disabled"`` — row has ``enabled=False`` and the driver
      was not invoked with ``run_disabled=True``.
    - ``"skipped_missing_artifacts"`` — one or more required artifacts
      were absent; the list of missing paths is in ``missing_artifacts``.
    - ``"dry_run"`` — dry-run mode, nothing executed.
    - ``"error"`` — exception raised during training/eval (logged with
      traceback, not re-raised, so the sweep continues to the next row).
    """
    start = time.time()
    row_output = sweep_config.output_dir / row.name
    row_output.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "name": row.name,
        "index": row.index,
        "description": row.description,
        "status": "unknown",
        "duration_sec": 0.0,
    }

    # --- Resume: skip rows that already have results ---
    existing_metrics = row_output / "metrics.json"
    if existing_metrics.exists():
        logger.info(
            "row %s: SKIPPED (metrics.json already exists — delete to re-run)",
            row.name,
        )
        summary["status"] = "skipped_already_done"
        summary["duration_sec"] = time.time() - start
        return summary

    # --- Enabled / disabled ---
    if not row.enabled and not sweep_config.run_disabled:
        logger.info(
            "row %s: SKIPPED (enabled=False, pass --run-disabled to include)",
            row.name,
        )
        summary["status"] = "skipped_disabled"
        summary["duration_sec"] = time.time() - start
        return summary

    # --- Artifact check ---
    ok, missing = check_row_artifacts(row, sweep_config.project_root)
    if not ok:
        logger.warning(
            "row %s: SKIPPED — %d missing artifacts:\n  %s",
            row.name, len(missing), "\n  ".join(missing),
        )
        summary["status"] = "skipped_missing_artifacts"
        summary["missing_artifacts"] = missing
        summary["duration_sec"] = time.time() - start
        return summary

    # --- Dry run ---
    if sweep_config.dry_run:
        logger.info(
            "row %s: DRY RUN — would train v2 with overrides %s",
            row.name, row.v2_config_overrides,
        )
        summary["status"] = "dry_run"
        summary["overrides"] = row.v2_config_overrides
        summary["duration_sec"] = time.time() - start
        return summary

    # --- Real run ---
    try:
        resolved_config = _apply_overrides(base_training_config, row.v2_config_overrides)

        if row.active_site_cache_subdir is not None:
            resolved_config.active_site_cache_dir = (
                sweep_config.project_root
                / f"data/generated/{row.active_site_cache_subdir}"
            )

        train_ids = _load_ids(sweep_config.train_uniprot_ids)
        if not train_ids:
            raise RuntimeError(
                "train_uniprot_ids file is empty or missing; pass "
                "--train-uniprot-ids-file pointing at the filtered training FASTA IDs."
            )

        records = build_records_from_pickles(
            train_ids,
            clean_records_pkl=sweep_config.clean_records_pkl,
            structures_pkl=sweep_config.structures_pkl,
            cofactors_pkl=sweep_config.cofactors_pkl,
            embeddings_pt_dir=sweep_config.embeddings_pt_dir,
        )
        logger.info("row %s: loaded %d training records", row.name, len(records))

        # num_ec_classes must cover the full label space (all unique ECs
        # in clean_records.pkl), not just the training subset.  The label
        # map in build_records_from_pickles assigns indices from 0..N-1
        # over ALL records, so a training protein can have ec_label >= the
        # count of unique training labels.
        with open(sweep_config.clean_records_pkl, "rb") as _fh:
            _all_recs = pickle.load(_fh)
        _all_ecs = sorted({r["ec"] for r in _all_recs if "ec" in r})
        resolved_config.num_ec_classes = len(_all_ecs)
        del _all_recs, _all_ecs

        # Auto-detect embedding dimension from data (e.g. 1024 ProtTrans, 1152 ESM-C)
        if records:
            sample_emb = records[0].load_embedding()
            resolved_config.input_dim = sample_emb.shape[-1]

        active_site_cache_dir = resolved_config.active_site_cache_dir or (
            sweep_config.output_dir / "_empty_cache"
        )
        active_site_cache_dir.mkdir(parents=True, exist_ok=True)

        train_loader = _build_loader(
            records,
            active_site_cache_dir=active_site_cache_dir,
            active_site_dim=resolved_config.active_site_dim,
            batch_size=sweep_config.batch_size,
            shuffle=True,
            num_workers=sweep_config.num_workers,
        )

        # --- Train (with epoch-level resume) ---
        model = resolved_config.new_model()
        trainer = EnzymeForgeV2Trainer(model, resolved_config, device=sweep_config.device)

        resume_ckpt = row_output / "checkpoint_resume.pt"
        start_epoch = 0
        if resume_ckpt.exists():
            ckpt = trainer.load_checkpoint(resume_ckpt)
            start_epoch = int(ckpt.get("epoch", 0)) + 1
            logger.info(
                "row %s: resumed from epoch %d (global_step=%d)",
                row.name, start_epoch, trainer.global_step,
            )

        logger.info(
            "row %s: training epochs %d-%d",
            row.name, start_epoch + 1, sweep_config.epochs,
        )
        history = []
        for epoch in range(start_epoch, sweep_config.epochs):
            epoch_hist = trainer.train_epoch(train_loader)
            history.extend(epoch_hist)
            trainer.save_checkpoint(resume_ckpt, epoch=epoch)
            if epoch_hist:
                avg = sum(s.loss for s in epoch_hist if math.isfinite(s.loss)) / max(
                    sum(1 for s in epoch_hist if math.isfinite(s.loss)), 1
                )
                logger.info(
                    "row %s: epoch %d/%d done, mean loss=%.4f",
                    row.name, epoch + 1, sweep_config.epochs, avg,
                )

        # --- Evaluate on both splits ---
        eval_results: dict[str, dict[str, float | int]] = {}
        for split_name, ids_path in [
            ("mechsplit", sweep_config.mechsplit_test_ids),
            ("standard", sweep_config.standard_test_ids),
        ]:
            split_ids = _load_ids(ids_path)
            if not split_ids:
                logger.warning(
                    "row %s: no %s test IDs provided; skipping eval on that split",
                    row.name, split_name,
                )
                continue
            split_records = build_records_from_pickles(
                split_ids,
                clean_records_pkl=sweep_config.clean_records_pkl,
                structures_pkl=sweep_config.structures_pkl,
                cofactors_pkl=sweep_config.cofactors_pkl,
                embeddings_pt_dir=sweep_config.embeddings_pt_dir,
            )
            split_loader = _build_loader(
                split_records,
                active_site_cache_dir=active_site_cache_dir,
                active_site_dim=resolved_config.active_site_dim,
                batch_size=sweep_config.batch_size,
                shuffle=False,
                num_workers=sweep_config.num_workers,
            )
            metrics = evaluate_on_loader(
                trainer.model,
                split_loader,
                device=sweep_config.device,
                use_cofactor=resolved_config.use_cofactor,
                use_active_site=resolved_config.use_active_site,
            )
            eval_results[split_name] = metrics.to_dict()
            logger.info(
                "row %s: eval on %s → macro F1 = %.4f (n=%d)",
                row.name, split_name, metrics.macro_f1, metrics.num_samples,
            )

        # --- Persist ---
        ckpt_path = row_output / "checkpoint.pt"
        trainer.save_checkpoint(ckpt_path, epoch=sweep_config.epochs - 1)

        # Remove the resume checkpoint now that training completed
        if resume_ckpt.exists():
            resume_ckpt.unlink()

        metrics_path = row_output / "metrics.json"
        metrics_path.write_text(json.dumps(
            {
                "row_name": row.name,
                "row_index": row.index,
                "num_train_records": len(records),
                "num_ec_classes": resolved_config.num_ec_classes,
                "eval": eval_results,
            },
            indent=2,
            default=str,
        ))

        history_path = row_output / "train_history.json"
        history_path.write_text(
            json.dumps([asdict(s) for s in history], indent=2)
        )

        config_path = row_output / "config.json"
        config_path.write_text(json.dumps(
            {k: str(v) for k, v in asdict(resolved_config).items()},
            indent=2,
        ))

        summary["status"] = "ok"
        summary["eval"] = eval_results

    except Exception as exc:  # noqa: BLE001  — defensive: sweep must continue
        logger.exception("row %s: training failed — %s", row.name, exc)
        summary["status"] = "error"
        summary["error"] = str(exc)

    summary["duration_sec"] = time.time() - start
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m enzymeforge_v2.ablation.run_sweep",
        description="Run the ForgeAS v2 ablation sweep (§8 of forgeas_design.md).",
    )

    mx = parser.add_mutually_exclusive_group(required=True)
    mx.add_argument("--row", type=str,
                    help="Run a single row by name (e.g. forgeas_full_frozen).")
    mx.add_argument("--all", action="store_true",
                    help="Run every enabled row in the sweep.")

    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--output-dir", type=Path,
                        default=Path("reports/ablation_sweep"))
    parser.add_argument("--train-uniprot-ids-file", type=Path, default=None)
    parser.add_argument("--mechsplit-test-ids-file", type=Path, default=None)
    parser.add_argument("--standard-test-ids-file", type=Path, default=None)
    parser.add_argument("--clean-records-pkl", type=Path,
                        default=Path("data/enzymeforge/processed/clean_records.pkl"))
    parser.add_argument("--structures-pkl", type=Path,
                        default=Path("data/enzymeforge/processed/all_structures.pkl"))
    parser.add_argument("--cofactors-pkl", type=Path,
                        default=Path("data/enzymeforge/processed/all_cofactors.pkl"))
    parser.add_argument("--embeddings-pt-dir", type=Path,
                        default=Path("data/generated/esm2_650m_pt"))

    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--run-disabled", action="store_true",
                        help="Also run rows marked enabled=False.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print what would run; do not train.")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = _build_cli()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )

    sweep_config = SweepConfig(
        project_root=args.project_root.resolve(),
        output_dir=args.output_dir.resolve(),
        clean_records_pkl=args.clean_records_pkl,
        structures_pkl=args.structures_pkl,
        cofactors_pkl=args.cofactors_pkl,
        embeddings_pt_dir=args.embeddings_pt_dir,
        train_uniprot_ids=args.train_uniprot_ids_file,
        mechsplit_test_ids=args.mechsplit_test_ids_file,
        standard_test_ids=args.standard_test_ids_file,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
        num_workers=args.num_workers,
        seed=args.seed,
        run_disabled=args.run_disabled,
        dry_run=args.dry_run,
    )

    base_training_config = V2TrainingConfig(
        lr=args.lr,
        epochs=args.epochs,
        batch_size=args.batch_size,
        device=args.device,
        seed=args.seed,
    )

    rows_to_run: list[AblationRow]
    if args.row:
        rows_to_run = [get_row_by_name(args.row)]
    else:
        rows_to_run = ROWS[:]  # run_single_row handles enabled/disabled

    sweep_config.output_dir.mkdir(parents=True, exist_ok=True)

    summaries: list[dict[str, Any]] = []
    for row in rows_to_run:
        logger.info("=== row %d: %s ===", row.index, row.name)
        summary = run_single_row(
            row, sweep_config, base_training_config=base_training_config,
        )
        summaries.append(summary)

    manifest = {
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "project_root": str(sweep_config.project_root),
        "output_dir": str(sweep_config.output_dir),
        "num_rows": len(summaries),
        "rows": summaries,
    }
    manifest_path = sweep_config.output_dir / "sweep_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str))
    logger.info("Wrote sweep manifest: %s", manifest_path)

    if any(s["status"] == "error" for s in summaries):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
