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
import os
import pickle
import sys
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import torch
from torch.utils.data import DataLoader

from enzymeforge_v2.ablation.rows import (
    ROWS,
    AblationRow,
    get_row_by_name,
)
from enzymeforge_v2.data_loader import (
    EnzymeForgeV2Dataset,
    V2Record,
    apply_cofactor_input_mode,
    build_records_from_pickles,
    enzymeforge_v2_collate,
)
from enzymeforge_v2.ec_tree import build_ec_tree_from_mapping
from enzymeforge_v2.train import (
    EnzymeForgeV2Trainer,
    V2TrainingConfig,
    evaluate_on_loader,
    seed_everything,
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
    "forgeas_features_noleak": "data/generated/forgeas_features_noleak",
    "forgeas_features_randctrl": "data/generated/forgeas_features_randctrl",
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
    "forgeas_features_graphec_gnn": "data/generated/forgeas_features_graphec_gnn",
    "forgeas_features_two_phase": "data/generated/forgeas_features_two_phase",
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

    epochs: int = 30
    batch_size: int = 16
    gradient_accumulation_steps: int = 4
    lr: float = 1e-4
    device: str = "cpu"
    num_workers: int = 4
    seed: int = 42
    # False: workers are re-created each epoch. The DataLoader then draws its
    # base seed from the shuffle generator once per epoch, exactly as with
    # num_workers=0, so the batch order does not depend on num_workers and a
    # resumed run replays the uninterrupted one. True keeps the old behaviour.
    persistent_workers: bool = True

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
    expected_input_dim: Optional[int] = None,
    seed: Optional[int] = None,
    persistent_workers: bool = True,
) -> DataLoader:
    """Wrap a list of :class:`V2Record` in a DataLoader ready for training.

    ``seed`` gives the shuffling sampler its own generator. Seeding the global
    RNG alone would also work, but only as long as every earlier consumer of
    that RNG (model init, in particular) draws exactly the same amount — so a
    harmless-looking change to the model could silently alter the batch order.
    An explicit generator makes the shuffle depend on the seed and nothing else.
    """
    dataset = EnzymeForgeV2Dataset(
        records,
        active_site_cache_dir=active_site_cache_dir,
        active_site_dim=active_site_dim,
        missing_policy="zero",
        expected_input_dim=expected_input_dim,
    )
    generator = None
    if shuffle and seed is not None:
        generator = torch.Generator()
        generator.manual_seed(int(seed))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=enzymeforge_v2_collate,
        num_workers=num_workers,
        pin_memory=(num_workers > 0),
        persistent_workers=(num_workers > 0 and persistent_workers),
        generator=generator,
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
        # Seed before anything stochastic happens: model init, dropout, and
        # DataLoader shuffling all draw from the global torch RNG. Without this
        # --seed only controlled the train/val partition below, so repeated runs
        # of the "same seed" differed and a multi-seed sweep measured
        # uncontrolled nondeterminism rather than seed sensitivity.
        seed_everything(sweep_config.seed)

        resolved_config = _apply_overrides(base_training_config, row.v2_config_overrides)
        _row_cofactors_pkl = (
            sweep_config.project_root / row.cofactors_pkl
            if row.cofactors_pkl is not None else sweep_config.cofactors_pkl)
        if row.cofactors_pkl is not None:
            if not Path(_row_cofactors_pkl).is_file():
                raise FileNotFoundError(
                    f"row {row.name}: cofactor pickle {_row_cofactors_pkl} not found")
            logger.warning("row %s: cofactor pickle %s", row.name, _row_cofactors_pkl)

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

        # Load the v1 authoritative EC label map (ec_mapping.pkl) to
        # ensure train and test records use identical label indices.
        ec_mapping_pkl = sweep_config.clean_records_pkl.parent / "ec_mapping.pkl"
        with open(ec_mapping_pkl, "rb") as _fh:
            _ec_mapping = pickle.load(_fh)
        ec_label_map: dict[str, int] = _ec_mapping["ec_to_idx"]
        idx_to_ec: dict[int, str] = {v: k for k, v in ec_label_map.items()}
        resolved_config.num_ec_classes = _ec_mapping["num_classes"]
        logger.info(
            "row %s: using ec_mapping.pkl (%d classes)",
            row.name, resolved_config.num_ec_classes,
        )
        del _ec_mapping

        # Build EC tree for AR head and MechCon loss
        ec_tree, ec_level_sizes = build_ec_tree_from_mapping(idx_to_ec)
        if resolved_config.autoregressive_head:
            resolved_config.ec_tree = ec_tree
            resolved_config.ec_level_sizes = ec_level_sizes
        # Store ec_tree on config for mechcon_loss even without AR head
        if resolved_config.contrastive_type == "mechcon":
            resolved_config.ec_tree = ec_tree

        records = build_records_from_pickles(
            train_ids,
            clean_records_pkl=sweep_config.clean_records_pkl,
            structures_pkl=sweep_config.structures_pkl,
            cofactors_pkl=_row_cofactors_pkl,
            embeddings_pt_dir=sweep_config.embeddings_pt_dir,
            ec_label_map=ec_label_map,
        )
        logger.info("row %s: loaded %d training records", row.name, len(records))

        # --- Coverage guard: catch silent data loss early ---
        survival_rate = len(records) / max(len(train_ids), 1)
        ec_classes_loaded = len({r.ec_label for r in records})
        logger.info(
            "row %s: record survival %.1f%% (%d/%d), EC classes loaded: %d/%d",
            row.name, survival_rate * 100, len(records), len(train_ids),
            ec_classes_loaded, resolved_config.num_ec_classes,
        )
        if survival_rate < 0.85:
            raise RuntimeError(
                f"row {row.name}: only {len(records)}/{len(train_ids)} training "
                f"records loaded ({survival_rate:.1%}). This usually means "
                f"embeddings or structures are missing. Check data/generated/ "
                f"directories. Aborting to prevent training on incomplete data."
            )

        # --- Cofactor input control (J-BHI review M6) ---
        # "normal" returns the same list; "zero"/"shuffle" keep the cofactor
        # branch and its parameters but remove the protein-specific signal.
        records = apply_cofactor_input_mode(
            records, resolved_config.cofactor_input_mode, seed=sweep_config.seed)
        if resolved_config.cofactor_input_mode != "normal":
            logger.info("row %s: cofactor_input_mode=%s applied to %d training records",
                        row.name, resolved_config.cofactor_input_mode, len(records))

        # --- Validation split (deterministic 90/10) ---
        import random
        val_frac = resolved_config.val_fraction
        val_loader = None
        if val_frac > 0 and len(records) > 10:
            rng = random.Random(sweep_config.seed)
            shuffled = list(records)
            rng.shuffle(shuffled)
            n_val = max(1, int(len(shuffled) * val_frac))
            val_records = shuffled[:n_val]
            train_records = shuffled[n_val:]
            logger.info(
                "row %s: split %d train / %d val (val_fraction=%.2f)",
                row.name, len(train_records), len(val_records), val_frac,
            )
        else:
            train_records = records
            val_records = []

        # Auto-detect embedding dimension from data
        if train_records:
            sample_emb = train_records[0].load_embedding()
            resolved_config.input_dim = sample_emb.shape[-1]

        active_site_cache_dir = resolved_config.active_site_cache_dir or (
            sweep_config.output_dir / "_empty_cache"
        )
        active_site_cache_dir.mkdir(parents=True, exist_ok=True)

        train_loader = _build_loader(
            train_records,
            active_site_cache_dir=active_site_cache_dir,
            active_site_dim=resolved_config.active_site_dim,
            batch_size=sweep_config.batch_size,
            shuffle=True,
            num_workers=sweep_config.num_workers,
            persistent_workers=sweep_config.persistent_workers,
            expected_input_dim=resolved_config.input_dim,
            seed=sweep_config.seed,
        )

        if val_records:
            val_loader = _build_loader(
                val_records,
                active_site_cache_dir=active_site_cache_dir,
                active_site_dim=resolved_config.active_site_dim,
                batch_size=sweep_config.batch_size,
                shuffle=False,
                num_workers=sweep_config.num_workers,
            persistent_workers=sweep_config.persistent_workers,
                expected_input_dim=resolved_config.input_dim,
            )

        # --- Train (with epoch-level resume) ---
        model = resolved_config.new_model()
        trainer = EnzymeForgeV2Trainer(model, resolved_config, device=sweep_config.device)

        resume_ckpt = row_output / "checkpoint_resume.pt"
        start_epoch = 0
        if resume_ckpt.exists():
            ckpt = trainer.load_checkpoint(
                resume_ckpt, restore_rng=True,
                loader_generator=train_loader.generator,
            )
            start_epoch = int(ckpt.get("epoch", 0)) + 1
            # Recompute total_steps for the *current* sweep run so the
            # cosine schedule uses the correct budget.  If the loaded
            # global_step exceeds the new total_steps (e.g. checkpoint
            # came from a prior sweep with different batch_size / epochs),
            # reset to avoid clamping LR at min_lr from step 0.
            steps_per_epoch_est = len(train_records) // max(sweep_config.batch_size, 1)
            accum_est = max(resolved_config.gradient_accumulation_steps, 1)
            new_total = (steps_per_epoch_est // accum_est) * resolved_config.epochs
            if trainer.global_step > new_total:
                logger.warning(
                    "row %s: stale checkpoint global_step=%d > total_steps=%d; "
                    "resetting LR schedule to avoid min_lr clamp",
                    row.name, trainer.global_step, new_total,
                )
                trainer.reset_schedule()
                start_epoch = 0
            else:
                logger.info(
                    "row %s: resumed from epoch %d (global_step=%d)",
                    row.name, start_epoch, trainer.global_step,
                )

        # Use per-row epoch count if the row overrides it, else CLI default
        row_epochs = resolved_config.epochs

        # Estimate total optimizer steps for cosine schedule
        steps_per_epoch = len(train_records) // max(sweep_config.batch_size, 1)
        micro_per_epoch = steps_per_epoch
        accum = max(resolved_config.gradient_accumulation_steps, 1)
        optim_steps_per_epoch = micro_per_epoch // accum
        total_steps = optim_steps_per_epoch * row_epochs

        logger.info(
            "row %s: training epochs %d-%d (total_optim_steps=%d, patience=%d)",
            row.name, start_epoch + 1, row_epochs,
            total_steps, resolved_config.patience,
        )
        history = []
        # Carry forward any epochs recorded before a resume. The trainer
        # checkpoint restores weights and counters but not this log, so a
        # fresh list here silently drops every pre-resume epoch -- a 19 h
        # run under a 12 h walltime always resumes, so the file would always
        # under-report the epoch budget it is read for.
        epoch_history = []
        _prior_hist = row_output / "epoch_history.json"
        if start_epoch > 0 and _prior_hist.is_file():
            try:
                _prior = json.loads(_prior_hist.read_text())
            except (json.JSONDecodeError, OSError):
                _prior = []
            if isinstance(_prior, list):
                epoch_history = [e for e in _prior
                                 if isinstance(e, dict)
                                 and int(e.get("epoch", 0)) <= start_epoch]
                logger.info("row %s: carried forward %d pre-resume epoch records",
                            row.name, len(epoch_history))
        def _flush_epoch_history() -> None:
            """Persist epoch_history.json after every epoch, not just at the end.

            A walltime kill is the normal termination path for these runs, so a
            file written only on row completion never exists when the resume
            reads it. Written via a temp file and os.replace so a kill mid-write
            cannot leave a truncated JSON behind.
            """
            dst = row_output / "epoch_history.json"
            tmp = dst.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(epoch_history, indent=2))
            os.replace(tmp, dst)

        def _save_resume(ep: int) -> None:
            """Write the resume checkpoint at the END of epoch ``ep``.

            It is written after validation and the early-stop update, not right
            after training: the resume then carries the best-metric and
            patience counters of the epoch it continues from, and the RNG state
            includes the draw the (generator-less) validation loader makes from
            the global stream each epoch.
            """
            trainer.save_checkpoint(
                resume_ckpt, epoch=ep, loader_generator=train_loader.generator,
            )

        for epoch in range(start_epoch, row_epochs):
            _t_epoch = time.time()
            epoch_hist = trainer.train_epoch(
                train_loader, total_steps=total_steps,
            )
            history.extend(epoch_hist)
            if epoch_hist:
                avg = sum(s.loss for s in epoch_hist if math.isfinite(s.loss)) / max(
                    sum(1 for s in epoch_hist if math.isfinite(s.loss)), 1
                )
                logger.info(
                    "row %s: epoch %d/%d done, mean loss=%.4f, lr=%.2e",
                    row.name, epoch + 1, row_epochs, avg,
                    epoch_hist[-1].lr,
                )

                # Build epoch summary for epoch_history.json
                epoch_summary: dict[str, Any] = {
                    "epoch": epoch + 1,
                    "mean_loss": avg,
                    "lr": epoch_hist[-1].lr,
                    # elapsed seconds, so per-epoch cost survives a lost log
                    "train_s": round(time.time() - _t_epoch, 1),
                }

                # Early stopping on val macro F1 if val set exists, else train loss
                logger.warning(
                    "row %s: epoch %d/%d trained in %.0f s, mean loss=%.4f",
                    row.name, epoch + 1, row_epochs, epoch_summary["train_s"], avg,
                )
                if val_loader is not None:
                    val_metrics = evaluate_on_loader(
                        trainer.model,
                        val_loader,
                        device=sweep_config.device,
                        use_cofactor=resolved_config.use_cofactor,
                        use_active_site=resolved_config.use_active_site,
                        idx_to_ec=idx_to_ec,
                    )
                    logger.info(
                        "row %s: epoch %d val macro_f1=%.4f acc=%.4f",
                        row.name, epoch + 1, val_metrics.macro_f1, val_metrics.accuracy,
                    )
                    epoch_summary["epoch_wall_s"] = round(time.time() - _t_epoch, 1)
                    epoch_summary["val_macro_f1"] = val_metrics.macro_f1
                    epoch_summary["val_accuracy"] = val_metrics.accuracy
                    if val_metrics.acc_L1 is not None:
                        epoch_summary["val_acc_L1"] = val_metrics.acc_L1
                        epoch_summary["val_acc_L2"] = val_metrics.acc_L2
                        epoch_summary["val_acc_L3"] = val_metrics.acc_L3
                    if trainer.check_early_stop(val_metrics.macro_f1, higher_is_better=True):
                        logger.info(
                            "row %s: early stopping at epoch %d (no val improvement for %d epochs)",
                            row.name, epoch + 1, resolved_config.patience,
                        )
                        epoch_history.append(epoch_summary)
                        _flush_epoch_history()
                        _save_resume(epoch)
                        break
                else:
                    if trainer.check_early_stop(avg, higher_is_better=False):
                        logger.info(
                            "row %s: early stopping at epoch %d (no improvement for %d epochs)",
                            row.name, epoch + 1, resolved_config.patience,
                        )
                        epoch_history.append(epoch_summary)
                        _flush_epoch_history()
                        _save_resume(epoch)
                        break

                epoch_history.append(epoch_summary)
                _flush_epoch_history()
            _save_resume(epoch)

        # Restore best model before evaluation
        trainer.restore_best_model()

        # --- Stage 2 (class-balanced classifier retraining) ---
        if resolved_config.stage2_epochs > 0:
            trainer.run_stage2(
                train_loader,
                val_loader=val_loader,
                idx_to_ec=idx_to_ec,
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
                cofactors_pkl=_row_cofactors_pkl,
                embeddings_pt_dir=sweep_config.embeddings_pt_dir,
                ec_label_map=ec_label_map,
            )
            # Same control at test time; a different seed so the test
            # permutation is not tied to the training one.
            split_records = apply_cofactor_input_mode(
                split_records, resolved_config.cofactor_input_mode,
                seed=sweep_config.seed + 1)
            split_loader = _build_loader(
                split_records,
                active_site_cache_dir=active_site_cache_dir,
                active_site_dim=resolved_config.active_site_dim,
                batch_size=sweep_config.batch_size,
                shuffle=False,
                num_workers=sweep_config.num_workers,
            persistent_workers=sweep_config.persistent_workers,
                expected_input_dim=resolved_config.input_dim,
            )
            pred_out: dict[str, Any] = {}
            metrics = evaluate_on_loader(
                trainer.model,
                split_loader,
                device=sweep_config.device,
                use_cofactor=resolved_config.use_cofactor,
                use_active_site=resolved_config.use_active_site,
                idx_to_ec=idx_to_ec,
                predictions_out=pred_out,
            )
            if pred_out.get("uniprot_ids"):
                # Per-protein record for paired / clustered / stratified reads.
                # cofactor_present is taken from the records AFTER the input
                # control, so it is all-False on the zero arm by construction;
                # stratify with the normal arm's mask.
                import numpy as _np
                _np.savez_compressed(
                    row_output / f"{split_name}_pred.npz",
                    uniprot_ids=_np.asarray(pred_out["uniprot_ids"]),
                    preds=pred_out["preds"], targets=pred_out["targets"],
                    cofactor_present=_np.asarray(
                        [bool(r.cofactor.abs().sum() > 0) for r in split_records]),
                )
            eval_results[split_name] = metrics.to_dict()
            hier_str = ""
            if metrics.acc_L1 is not None:
                hier_str = (
                    f", acc_L1={metrics.acc_L1:.4f}"
                    f", acc_L2={metrics.acc_L2:.4f}"
                    f", acc_L3={metrics.acc_L3:.4f}"
                )
            logger.info(
                "row %s: eval on %s → macro F1 = %.4f (n=%d)%s",
                row.name, split_name, metrics.macro_f1, metrics.num_samples,
                hier_str,
            )

        # --- Persist ---
        ckpt_path = row_output / "checkpoint.pt"
        trainer.save_checkpoint(ckpt_path, epoch=row_epochs - 1)

        # Remove the resume checkpoint now that training completed
        if resume_ckpt.exists():
            resume_ckpt.unlink()

        metrics_path = row_output / "metrics.json"
        metrics_path.write_text(json.dumps(
            {
                "row_name": row.name,
                "row_index": row.index,
                "num_train_records": len(train_records),
                "num_ec_classes": resolved_config.num_ec_classes,
                "cofactors_pkl": str(_row_cofactors_pkl),
                "cofactor_input_mode": resolved_config.cofactor_input_mode,
                "eval": eval_results,
            },
            indent=2,
            default=str,
        ))

        history_path = row_output / "train_history.json"
        history_path.write_text(
            json.dumps([asdict(s) for s in history], indent=2)
        )

        epoch_history_path = row_output / "epoch_history.json"
        epoch_history_path.write_text(
            json.dumps(epoch_history, indent=2)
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

    parser.add_argument("--epochs", type=int, default=30)
    # Row v2_config_overrides win over these CLI values (see _apply_overrides),
    # so --patience only takes effect on rows that do not pin it themselves.
    # It exists so a budget-matched control -- e.g. the concat baseline at the
    # AR rows' 50 epochs / patience 8 -- can be requested without editing rows.py.
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--no-persistent-workers", dest="persistent_workers",
                        action="store_false",
                        help="Re-create DataLoader workers every epoch so batch order "
                             "matches num_workers=0 and resumes replay exactly.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--packed-store", action="append", default=[], metavar="SRC_DIR=PREFIX",
        help="Serve SRC_DIR/{uid}.pt from the packed store PREFIX(.bin/.index.json) "
             "built by scripts/pack_feature_store.py. Repeatable. Values are "
             "bit-identical to torch.load; only the file access changes.")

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

    if args.packed_store:
        from enzymeforge_v2.packed_store import register_store
        for spec in args.packed_store:
            src, sep, prefix = spec.partition("=")
            if not sep or not src or not prefix:
                parser.error(f"--packed-store expects SRC_DIR=PREFIX, got {spec!r}")
            store = register_store(src, prefix)
            logger.warning("packed store: %s -> %s (%d tensors, max_cols=%s)",
                           src, prefix, len(store), store.max_cols)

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
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        lr=args.lr,
        device=args.device,
        num_workers=args.num_workers,
        persistent_workers=args.persistent_workers,
        seed=args.seed,
        run_disabled=args.run_disabled,
        dry_run=args.dry_run,
    )

    _tc_kwargs = dict(
        lr=args.lr,
        epochs=args.epochs,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        device=args.device,
        seed=args.seed,
    )
    if args.patience is not None:
        _tc_kwargs["patience"] = args.patience
    base_training_config = V2TrainingConfig(**_tc_kwargs)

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
        "packed_stores": list(args.packed_store),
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
