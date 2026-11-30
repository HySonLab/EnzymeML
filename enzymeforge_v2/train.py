"""Training script for EnzymeForge v2 (``active_site_predicted`` experiment).

This is a deliberately minimal training loop designed to get the v2
ablation rows 0 / 4 / 10 running end-to-end. It does **not** try to
match every feature of v1's ``train_enzymeforge.py`` (which has ~1 k LOC
covering mixup, label smoothing, EC hierarchy smoothing, cosine + linear
schedules, supcon co-training, stage-2 classifier retraining, EDL, etc.).

The goal is: given cached ForgeAS features, a list of UniProt IDs, and
the standard v1 processed pickles, train the v2 predictor and report the
final macro F1 on whatever split the user supplies. Fancy features can
be added later without changing the public interface of this module.

## Reuses from v1

- ``enzymeforge.train.losses.ec_focal_loss`` as the primary training loss
- ``enzymeforge.evaluate.statistics`` helpers for final metrics (imported
  lazily in ``main`` so ``train.py`` can be unit-tested without them)

## Public API

- :class:`V2TrainingConfig` — hyperparameters + paths.
- :class:`EnzymeForgeV2Trainer` — thin wrapper over the model + optimizer
  + loss + loop for ``train_one_epoch``. Designed for unit-testability:
  the core training step takes a DataLoader and runs a single epoch,
  making it trivial to assert "loss decreases after N steps".
- :func:`main` — CLI entry point that wires
  :func:`build_records_from_pickles` →
  :class:`EnzymeForgeV2Dataset` → DataLoader → trainer.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import pickle
import random
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from enzymeforge.train.losses import (
    autoregressive_ec_loss,
    ec_focal_loss,
    edl_loss,
    mechcon_loss,
    sigmoid_focal_bce,
    supcon_loss,
)
from enzymeforge_v2.data_loader import (
    EnzymeForgeV2Dataset,
    build_records_from_pickles,
    enzymeforge_v2_collate,
)
from enzymeforge_v2.model import DEFAULT_ACTIVE_SITE_DIM, EnzymeForgeV2Predictor

logger = logging.getLogger(__name__)


def capture_rng_state(loader_generator: Optional[torch.Generator] = None) -> dict:
    """Snapshot every generator a resumed run has to continue from.

    Covers Python, NumPy, the PyTorch CPU and CUDA streams and, when given,
    the training DataLoader's own generator. PyTorch draws a base seed from the
    global stream whenever *any* DataLoader iterator is created, so even a
    non-shuffling validation loader advances it each epoch; the snapshot must
    therefore be taken at the point the next epoch would start from.
    """
    state: dict = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    if loader_generator is not None:
        state["loader_generator"] = loader_generator.get_state()
    return state


def restore_rng_state(
    state: dict, loader_generator: Optional[torch.Generator] = None
) -> list[str]:
    """Restore a snapshot from :func:`capture_rng_state`.

    Returns the names of the generators that could not be restored (empty when
    everything was). A CUDA stream is skipped, not guessed, when the device
    count differs from the one the checkpoint was written on.
    """
    skipped: list[str] = []
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(torch.as_tensor(state["torch_cpu"]).cpu())
    cuda = state.get("torch_cuda")
    if cuda is not None and torch.cuda.is_available():
        if len(cuda) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all([torch.as_tensor(x).cpu() for x in cuda])
        else:
            skipped.append("torch_cuda (device count differs)")
    elif cuda is not None:
        skipped.append("torch_cuda (no CUDA device)")
    gen = state.get("loader_generator")
    if gen is not None and loader_generator is not None:
        loader_generator.set_state(torch.as_tensor(gen).cpu())
    elif gen is not None:
        skipped.append("loader_generator (none supplied)")
    elif loader_generator is not None:
        skipped.append("loader_generator (not in checkpoint)")
    return skipped


def seed_everything(seed: int) -> None:
    """Set all random seeds for full reproducibility.

    Covers Python stdlib, numpy, PyTorch CPU/CUDA, and cuDNN.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class V2TrainingConfig:
    """Hyperparameters + paths for v2 training.

    ``num_ec_classes`` defaults to ``None`` — it must be set explicitly
    (or auto-derived from the training data by ``main()`` / the sweep
    driver) before :meth:`new_model` is called. A silent default like
    ``7`` would silently build a tiny classifier and crash deep inside
    the focal loss if real data has more classes.
    """

    # --- Model ---
    input_dim: int = 1280
    cofactor_dim: int = 21
    active_site_dim: int = DEFAULT_ACTIVE_SITE_DIM
    num_ec_classes: Optional[int] = None
    embed_dim: int = 256
    num_heads: int = 4
    gearnet_steps: int = 1
    bridge_type: str = "concat"
    bridge_dropout: float = 0.2
    classifier_dropout: float = 0.1
    use_cofactor: bool = True
    use_active_site: bool = True
    use_structure: bool = True
    # Cofactor input control (J-BHI review M6): "normal" | "zero" | "shuffle".
    # Applied to records by the sweep driver; the model is unchanged.
    cofactor_input_mode: str = "normal"

    # --- Optimizer ---
    lr: float = 1e-4
    min_lr: float = 1e-6
    weight_decay: float = 1e-4
    max_grad_norm: float = 1.0
    batch_size: int = 16
    gradient_accumulation_steps: int = 4
    epochs: int = 30
    warmup_steps: int = 500
    patience: int = 5
    num_workers: int = 4

    # --- Loss ---
    loss_type: str = "focal"  # "focal" (softmax) or "sigmoid_bce" (per-class)
    focal_alpha: float = 0.25
    focal_gamma: float = 2.0
    label_smoothing: float = 0.1

    # --- Validation / early stopping ---
    val_fraction: float = 0.1

    # --- Autoregressive head ---
    autoregressive_head: bool = False
    ar_global_weight: float = 0.6
    ec_tree: Optional[dict] = None
    ec_level_sizes: Optional[tuple] = None

    # --- EDL (Evidential Deep Learning) ---
    use_edl: bool = False
    edl_annealing_epochs: int = 10

    # --- Contrastive co-training ---
    contrastive_weight: float = 0.0
    contrastive_type: str = "none"  # "none", "supcon", "mechcon"
    contrastive_temperature: float = 0.07

    # --- Modality dropout (DPFunc-style) ---
    active_site_dropout_prob: float = 0.15

    # --- Label diffusion (GraphEC-inspired, eval-time only) ---
    use_label_diffusion: bool = False
    label_diffusion_lam: float = 1.0

    # --- Stage 2 (class-balanced classifier retraining) ---
    stage2_epochs: int = 0
    stage2_lr_factor: float = 0.1

    # --- Paths ---
    active_site_cache_dir: Optional[Path] = None
    clean_records_pkl: Optional[Path] = None
    structures_pkl: Optional[Path] = None
    cofactors_pkl: Optional[Path] = None
    embeddings_pt_dir: Optional[Path] = None
    uniprot_ids_file: Optional[Path] = None
    output_dir: Optional[Path] = None

    # --- Misc ---
    device: str = "cpu"
    seed: int = 42
    log_every_n_steps: int = 10

    def new_model(self) -> EnzymeForgeV2Predictor:
        if self.num_ec_classes is None:
            raise ValueError(
                "V2TrainingConfig.num_ec_classes is None — it must be set "
                "explicitly (or auto-derived from training data) before "
                "calling new_model(). Typical source: "
                "len(unique_ec_labels_in_clean_records)."
            )
        return EnzymeForgeV2Predictor(
            input_dim=self.input_dim,
            cofactor_dim=self.cofactor_dim,
            active_site_dim=self.active_site_dim,
            num_ec_classes=self.num_ec_classes,
            embed_dim=self.embed_dim,
            num_heads=self.num_heads,
            gearnet_steps=self.gearnet_steps,
            bridge_type=self.bridge_type,
            bridge_dropout=self.bridge_dropout,
            classifier_dropout=self.classifier_dropout,
            use_cofactor=self.use_cofactor,
            use_active_site=self.use_active_site,
            use_structure=self.use_structure,
            autoregressive_head=self.autoregressive_head,
            use_edl=self.use_edl,
            ec_tree=self.ec_tree,
            ec_level_sizes=self.ec_level_sizes,
        )


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

@dataclass
class V2StepResult:
    """Per-step metrics returned by :meth:`EnzymeForgeV2Trainer.step`."""

    loss: float
    batch_size: int
    lr: float


class EnzymeForgeV2Trainer:
    """Wraps :class:`EnzymeForgeV2Predictor` + optimizer + focal loss."""

    def __init__(
        self,
        model: EnzymeForgeV2Predictor,
        config: V2TrainingConfig,
        *,
        device: Optional[torch.device | str] = None,
    ) -> None:
        self.config = config
        self.device = torch.device(device or config.device)
        self.model = model.to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay,
        )
        self.global_step = 0
        self._nan_count = 0
        self._accum_steps = max(config.gradient_accumulation_steps, 1)
        self._micro_step = 0  # tracks micro-steps within an accumulation window
        self.current_epoch = 0
        # Best metric tracking for early stopping
        self.best_val_metric: float = float("-inf")
        self.epochs_without_improvement: int = 0
        self.best_model_state: dict | None = None

    def reset_schedule(self) -> None:
        """Reset global_step and early-stopping state for a fresh run.

        Must be called when starting a new training run from scratch,
        even if the model weights are loaded from a prior checkpoint.
        Prevents the resume bug where ``global_step > total_steps``
        clamps the cosine schedule to ``min_lr`` from step 0.
        """
        self.global_step = 0
        self._micro_step = 0
        self._nan_count = 0
        self.current_epoch = 0
        self.best_val_metric = float("-inf")
        self.epochs_without_improvement = 0

    def _update_lr(self, total_steps: int) -> None:
        """Linear warmup then cosine decay to min_lr."""
        if self.global_step < self.config.warmup_steps:
            # Linear warmup
            scale = self.global_step / max(self.config.warmup_steps, 1)
            lr = self.config.lr * scale
        else:
            # Cosine decay — use steps *since warmup ended* over the
            # remaining budget.  Clamp progress to [0, 1] to handle
            # edge cases where total_steps is underestimated.
            decay_budget = max(total_steps - self.config.warmup_steps, 1)
            progress = (self.global_step - self.config.warmup_steps) / decay_budget
            progress = min(progress, 1.0)
            lr = self.config.min_lr + 0.5 * (self.config.lr - self.config.min_lr) * (
                1.0 + math.cos(math.pi * progress)
            )
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr

    def step(self, batch: dict[str, Any], *, total_steps: int = 0) -> V2StepResult:
        """One micro-step: forward + scaled backward.

        The optimizer only steps every ``gradient_accumulation_steps``
        micro-steps, giving an effective batch size of
        ``batch_size * gradient_accumulation_steps``.
        """
        self.model.train()
        self._update_lr(total_steps)

        labels = batch["ec_labels"].to(self.device)
        use_contrastive = (
            self.config.contrastive_weight > 0
            and self.config.contrastive_type != "none"
        )

        # --- Modality dropout (DPFunc-style): zero out active-site feats
        # per-sample with probability p during training.  Prevents the model
        # from learning to suppress the noisy 4th branch and forces the
        # fusion module to work with partial information. ---
        as_feats = None
        if self.config.use_active_site:
            as_feats = batch["active_site"].to(self.device)
            p = self.config.active_site_dropout_prob
            if self.model.training and p > 0:
                drop_mask = torch.rand(as_feats.shape[0], device=self.device) < p
                if drop_mask.any():
                    as_feats = as_feats.clone()
                    as_feats[drop_mask] = 0.0

        fwd_kwargs = dict(
            embeddings=batch["embedding"].to(self.device),
            structure_feats=batch["structure"].to(self.device),
            adj_matrix=batch["adj_matrix"].to(self.device),
            cofactor_feats=batch["cofactor"].to(self.device) if self.config.use_cofactor else None,
            active_site_feats=as_feats,
            mask=batch["mask"].to(self.device),
            return_both=use_contrastive,
        )
        if self.config.autoregressive_head:
            fwd_kwargs["target_ec"] = labels

        output = self.model(**fwd_kwargs)

        if use_contrastive:
            output, pooled = output

        # Compute primary loss
        if self.config.autoregressive_head and isinstance(output, dict):
            loss = autoregressive_ec_loss(
                output,
                labels,
                self.model.ar_head.full_to_levels,
                alpha=self.config.focal_alpha,
                gamma=self.config.focal_gamma,
                global_weight=self.config.ar_global_weight,
            )
        elif self.config.use_edl and isinstance(output, dict):
            loss = edl_loss(
                output["alpha"],
                labels,
                num_classes=self.config.num_ec_classes,
                epoch=self.current_epoch,
                annealing_epochs=self.config.edl_annealing_epochs,
            )
            # Replace output with logits for downstream metrics
            output = output["logits"]
        elif self.config.loss_type == "sigmoid_bce":
            loss = sigmoid_focal_bce(
                output,
                labels,
                alpha=self.config.focal_alpha,
                gamma=self.config.focal_gamma,
            )
        else:
            loss = ec_focal_loss(
                output,
                labels,
                alpha=self.config.focal_alpha,
                gamma=self.config.focal_gamma,
                label_smoothing=self.config.label_smoothing,
            )

        # Add contrastive loss
        if use_contrastive:
            if self.config.contrastive_type == "supcon":
                c_loss = supcon_loss(
                    pooled, labels,
                    temperature=self.config.contrastive_temperature,
                )
            elif self.config.contrastive_type == "mechcon":
                c_loss = mechcon_loss(
                    pooled, labels,
                    full_to_levels=self.model.ar_head.full_to_levels
                    if self.config.autoregressive_head
                    else self.config.ec_tree["full_to_levels"],
                    temperature=self.config.contrastive_temperature,
                )
            else:
                c_loss = torch.tensor(0.0, device=self.device)
            w = self.config.contrastive_weight
            loss = (1 - w) * loss + w * c_loss

        loss_val = float(loss.item())
        if not math.isfinite(loss_val):
            self._nan_count += 1
            if self._nan_count <= 5:
                logger.warning(
                    "step=%d: NaN/Inf loss detected (count=%d), skipping optimizer update",
                    self.global_step, self._nan_count,
                )
            self._micro_step += 1
            if self._micro_step >= self._accum_steps:
                self.optimizer.zero_grad()
                self._micro_step = 0
                self.global_step += 1
            return V2StepResult(loss=loss_val, batch_size=int(labels.shape[0]),
                                lr=float(self.optimizer.param_groups[0]["lr"]))

        # Scale loss by accumulation steps so the mean gradient is correct
        scaled_loss = loss / self._accum_steps
        scaled_loss.backward()

        self._micro_step += 1
        if self._micro_step >= self._accum_steps:
            if self.config.max_grad_norm > 0:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
            self.optimizer.step()
            self.optimizer.zero_grad()
            self._micro_step = 0
            self.global_step += 1

        return V2StepResult(
            loss=loss_val,
            batch_size=int(labels.shape[0]),
            lr=float(self.optimizer.param_groups[0]["lr"]),
        )

    def train_epoch(
        self,
        loader: Iterable[dict[str, Any]],
        *,
        log_interval: Optional[int] = None,
        total_steps: int = 0,
    ) -> list[V2StepResult]:
        """Iterate over one epoch worth of batches; return per-step history."""
        interval = log_interval if log_interval is not None else self.config.log_every_n_steps
        self.optimizer.zero_grad()  # ensure clean gradients at epoch start
        history: list[V2StepResult] = []
        for batch_idx, batch in enumerate(loader):
            result = self.step(batch, total_steps=total_steps)
            history.append(result)
            if interval and interval > 0 and batch_idx % interval == 0:
                logger.info(
                    "step=%d loss=%.4f lr=%.2e bs=%d",
                    self.global_step, result.loss, result.lr, result.batch_size,
                )
        # Flush any remaining accumulated gradients at end of epoch
        if self._micro_step > 0:
            if self.config.max_grad_norm > 0:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
            self.optimizer.step()
            self.optimizer.zero_grad()
            self._micro_step = 0
            self.global_step += 1
        return history

    def check_early_stop(
        self, metric: float, *, higher_is_better: bool = True
    ) -> bool:
        """Return True if training should stop (no improvement for ``patience`` epochs).

        When ``higher_is_better=True`` (e.g. val macro F1), improvement means
        the metric increased. When False (e.g. val loss), improvement means
        the metric decreased.
        """
        improved = (
            metric > self.best_val_metric
            if higher_is_better
            else metric < self.best_val_metric
        )
        if improved:
            self.best_val_metric = metric
            self.epochs_without_improvement = 0
            import copy
            self.best_model_state = copy.deepcopy(self.model.state_dict())
            return False
        self.epochs_without_improvement += 1
        return self.epochs_without_improvement >= self.config.patience

    def restore_best_model(self) -> None:
        """Restore the model weights from the best validation checkpoint."""
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
            logger.info("Restored best model state (val_metric=%.4f)", self.best_val_metric)

    def run_stage2(
        self,
        train_loader: DataLoader,
        val_loader: Optional[Iterable[dict[str, Any]]] = None,
        *,
        idx_to_ec: dict[int, str] | None = None,
    ) -> list[V2StepResult]:
        """Stage 2: freeze backbone, retrain classifier with class-balanced sampling.

        Parameters
        ----------
        train_loader : DataLoader
            Training loader (its dataset must have ``records`` for label extraction).
        val_loader : optional
            Validation loader for logging.
        idx_to_ec : optional
            For hierarchical eval during stage 2.

        Returns
        -------
        Combined step history from all stage-2 epochs.
        """
        from collections import Counter
        from torch.utils.data import WeightedRandomSampler

        stage2_epochs = self.config.stage2_epochs
        if stage2_epochs <= 0:
            return []

        logger.info("Stage 2: freezing backbone, retraining classifier for %d epochs", stage2_epochs)

        # Freeze everything except classifier head
        head_params = set()
        if self.model.ar_head is not None:
            for p in self.model.ar_head.parameters():
                head_params.add(id(p))
        elif self.model.ec_classifier is not None:
            for p in self.model.ec_classifier.parameters():
                head_params.add(id(p))

        for p in self.model.parameters():
            if id(p) not in head_params:
                p.requires_grad_(False)

        # Build class-balanced sampler
        dataset = train_loader.dataset
        label_counts: Counter[int] = Counter()
        for rec in dataset.records:
            label_counts[rec.ec_label] += 1
        weights = [1.0 / max(label_counts[rec.ec_label], 1) for rec in dataset.records]
        sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)

        _nw = self.config.num_workers
        balanced_loader = DataLoader(
            dataset,
            batch_size=train_loader.batch_size or self.config.batch_size,
            sampler=sampler,
            collate_fn=enzymeforge_v2_collate,
            num_workers=_nw,
            pin_memory=("cuda" in self.config.device),
            persistent_workers=(_nw > 0),
        )

        # New optimizer for unfrozen params only
        stage2_lr = self.config.lr * self.config.stage2_lr_factor
        unfrozen = [p for p in self.model.parameters() if p.requires_grad]
        stage2_optimizer = torch.optim.AdamW(unfrozen, lr=stage2_lr, weight_decay=self.config.weight_decay)
        old_optimizer = self.optimizer
        self.optimizer = stage2_optimizer

        total_steps = len(dataset) // max(self.config.batch_size, 1) * stage2_epochs
        history: list[V2StepResult] = []
        for ep in range(stage2_epochs):
            ep_hist = self.train_epoch(balanced_loader, total_steps=total_steps)
            history.extend(ep_hist)
            if ep_hist:
                avg = sum(s.loss for s in ep_hist if math.isfinite(s.loss)) / max(
                    sum(1 for s in ep_hist if math.isfinite(s.loss)), 1
                )
                logger.info("stage2 epoch %d/%d mean loss=%.4f", ep + 1, stage2_epochs, avg)
            if val_loader is not None:
                val_metrics = evaluate_on_loader(
                    self.model, val_loader,
                    device=self.device,
                    use_cofactor=self.config.use_cofactor,
                    use_active_site=self.config.use_active_site,
                    idx_to_ec=idx_to_ec,
                )
                logger.info("stage2 epoch %d val macro_f1=%.4f", ep + 1, val_metrics.macro_f1)

        # Unfreeze all
        for p in self.model.parameters():
            p.requires_grad_(True)
        self.optimizer = old_optimizer
        logger.info("Stage 2 complete, all params unfrozen")
        return history

    def save_checkpoint(
        self,
        path: str | Path,
        *,
        epoch: int = 0,
        loader_generator: Optional[torch.Generator] = None,
    ) -> None:
        """Write a checkpoint, including the RNG state a resume needs.

        Pass the training loader's generator so the shuffle order of later
        epochs can be continued rather than replayed from epoch 1.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "global_step": self.global_step,
                "epoch": epoch,
                "config": asdict(self.config),
                "best_val_metric": self.best_val_metric,
                "epochs_without_improvement": self.epochs_without_improvement,
                "best_model_state": self.best_model_state,
                "rng_state": capture_rng_state(loader_generator),
            },
            path,
        )

    def load_checkpoint(
        self,
        path: str | Path,
        *,
        restore_rng: bool = False,
        loader_generator: Optional[torch.Generator] = None,
    ) -> dict:
        """Load checkpoint and return the full dict (caller can read 'epoch').

        ``restore_rng=True`` also restores the saved generator states, which a
        resumed *training* run needs; evaluation callers leave it False so the
        global RNG is not touched. Checkpoints written before RNG state was
        recorded cannot be resumed bit-identically; that is logged, not hidden.
        """
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.global_step = int(ckpt.get("global_step", 0))
        # Backward compat: old checkpoints used "best_val_loss"
        self.best_val_metric = float(
            ckpt.get("best_val_metric", ckpt.get("best_val_loss", float("-inf")))
        )
        self.epochs_without_improvement = int(ckpt.get("epochs_without_improvement", 0))
        # Restore best_model_state so restore_best_model() works after resume
        self.best_model_state = ckpt.get("best_model_state", None)
        if self.best_model_state is not None:
            logger.info(
                "Loaded best_model_state from checkpoint (best_val_metric=%.4f)",
                self.best_val_metric,
            )
        else:
            logger.warning(
                "Checkpoint has no best_model_state; restore_best_model() will "
                "use current weights. Consider re-running from scratch."
            )
        if restore_rng:
            if "rng_state" in ckpt:
                skipped = restore_rng_state(ckpt["rng_state"], loader_generator)
                if skipped:
                    logger.warning("RNG state only partly restored; skipped: %s", skipped)
                else:
                    logger.info("Restored RNG state from checkpoint")
            else:
                logger.warning(
                    "Checkpoint has no rng_state (written before it was recorded): "
                    "shuffling and dropout will NOT continue the original run, so "
                    "this resume is not bit-identical. Re-run from scratch for that."
                )
        return ckpt


# ---------------------------------------------------------------------------
# Evaluation helpers (macro F1 + top-k accuracy)
# ---------------------------------------------------------------------------

@dataclass
class EvalMetrics:
    """Per-split evaluation metrics returned by :func:`evaluate_on_loader`.

    ``macro_f1`` and ``f1_L1``--``f1_L3`` average over ``y_true`` union
    ``y_pred`` (the scikit-learn default), matching how the CLEAN and GraphEC
    baselines are scored. ``macro_f1_lenient`` is the same quantity averaged
    only over classes present in ``y_true`` --- the convention this file used
    historically. It is reported alongside so the two are never confused
    again; do not compare it against a baseline.
    """

    num_samples: int
    accuracy: float
    macro_f1: float
    f1_max: float
    top_1: float
    top_3: float
    top_5: float
    macro_f1_lenient: float | None = None
    auroc: float | None = None
    acc_L1: float | None = None
    acc_L2: float | None = None
    acc_L3: float | None = None
    acc_L4: float | None = None
    f1_L1: float | None = None
    f1_L2: float | None = None
    f1_L3: float | None = None

    def to_dict(self) -> dict[str, float | int]:
        d: dict[str, float | int] = {
            "num_samples": self.num_samples,
            "accuracy": self.accuracy,
            "macro_f1": self.macro_f1,
            "f1_max": self.f1_max,
            "top_1": self.top_1,
            "top_3": self.top_3,
            "top_5": self.top_5,
        }
        if self.macro_f1_lenient is not None:
            d["macro_f1_lenient"] = self.macro_f1_lenient
        if self.auroc is not None:
            d["auroc"] = self.auroc
        for lvl in range(1, 5):
            val = getattr(self, f"acc_L{lvl}")
            if val is not None:
                d[f"acc_L{lvl}"] = val
        for lvl in range(1, 4):
            val = getattr(self, f"f1_L{lvl}")
            if val is not None:
                d[f"f1_L{lvl}"] = val
        return d


def _build_level_map(
    idx_to_ec: dict[int, str], num_classes: int
) -> torch.Tensor:
    """Build ``[num_classes, 4]`` tensor mapping each class index to per-level indices.

    Given an EC like ``"2.7.11.1"``, level prefixes are ``"2"``, ``"2.7"``,
    ``"2.7.11"``, ``"2.7.11.1"``.  Each unique prefix at a given level gets a
    distinct integer index so that ``level_map[pred, lvl] == level_map[target, lvl]``
    iff they share the same EC prefix at that depth.
    """
    level_prefixes: list[list[str]] = []
    for i in range(num_classes):
        ec = idx_to_ec.get(i, "0.0.0.0")
        parts = ec.split(".")
        while len(parts) < 4:
            parts.append("0")
        level_prefixes.append([".".join(parts[: k + 1]) for k in range(4)])

    level_map = torch.zeros(num_classes, 4, dtype=torch.long)
    for lvl in range(4):
        vocab: dict[str, int] = {}
        for i in range(num_classes):
            prefix = level_prefixes[i][lvl]
            if prefix not in vocab:
                vocab[prefix] = len(vocab)
            level_map[i, lvl] = vocab[prefix]
    return level_map


def _macro_f1_from_labels(
    preds: torch.Tensor, targets: torch.Tensor, *, average_over: str = "union"
) -> float:
    """Macro F1 over arbitrary integer labels.

    ``average_over`` selects the averaging set, which is *not* a cosmetic
    choice --- it changes the denominator and therefore the score:

    ``"union"`` (default)
        Average over every class in ``targets`` OR ``preds``. This is
        ``sklearn.metrics.f1_score(average="macro")``'s default and what the
        CLEAN and GraphEC baselines are scored with, so it is the only setting
        that makes cross-method comparison valid. Classes the model predicts
        but that never occur in the test set contribute F1 = 0, i.e. false
        positives on absent classes are penalised.

    ``"targets"``
        Average only over classes present in ``targets``. False positives on
        absent classes become invisible. This was the historical behaviour of
        this function and it inflated the reported macro F1 substantially
        (on the 541-protein standard split, 34% of predictions landed on
        classes absent from the test set, lifting macro F1 from .33 to .50).
        Retained only so the old numbers can be reproduced for comparison.
    """
    if average_over == "union":
        all_labels = torch.unique(torch.cat([targets.reshape(-1), preds.reshape(-1)]))
    elif average_over == "targets":
        all_labels = targets.unique()
    else:
        raise ValueError(
            f"average_over must be 'union' or 'targets', got {average_over!r}"
        )
    f1s: list[float] = []
    for c in all_labels.tolist():
        tp = int(((preds == c) & (targets == c)).sum().item())
        fp = int(((preds == c) & (targets != c)).sum().item())
        fn = int(((preds != c) & (targets == c)).sum().item())
        if tp + fp + fn == 0:
            continue
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        if precision + recall == 0:
            f1s.append(0.0)
        else:
            f1s.append(2 * precision * recall / (precision + recall))
    return float(np.mean(f1s)) if f1s else 0.0


def _threshold_sweep_f1_max(
    probs: torch.Tensor, targets: torch.Tensor, num_thresholds: int = 51
) -> float:
    """CLEAN-style threshold-sweep F1-max.

    Sweeps confidence thresholds on softmax probabilities and returns the
    macro-F1 at the optimal threshold. Samples whose max probability falls
    below the threshold are treated as incorrect (pred = -1).
    """
    max_probs, max_classes = probs.max(dim=-1)
    thresholds = torch.linspace(0.0, 1.0, num_thresholds)
    present = targets.unique()
    best_f1 = 0.0
    for t in thresholds:
        preds = torch.where(
            max_probs >= t, max_classes, torch.full_like(max_classes, -1)
        )
        f1_sum = 0.0
        count = 0
        for c in present:
            c_val = c.item()
            tp = ((preds == c_val) & (targets == c_val)).float().sum()
            fp = ((preds == c_val) & (targets != c_val)).float().sum()
            fn = ((preds != c_val) & (targets == c_val)).float().sum()
            precision = tp / (tp + fp).clamp(min=1e-8)
            recall = tp / (tp + fn).clamp(min=1e-8)
            f1 = 2 * precision * recall / (precision + recall).clamp(min=1e-8)
            f1_sum += f1.item()
            count += 1
        best_f1 = max(best_f1, f1_sum / max(count, 1))
    return best_f1


def _average_ranks(scores: torch.Tensor) -> torch.Tensor:
    """Ascending 1-based ranks, with tied scores sharing their mean rank.

    Tie handling is the whole point: an ordinal ranking of tied scores silently
    rewards whatever order ``argsort`` happened to produce.
    """
    order = torch.argsort(scores)
    ordered = scores[order]
    _, counts = torch.unique_consecutive(ordered, return_counts=True)
    # First 0-based position of each tie group, then its mean 1-based rank.
    starts = torch.cumsum(
        torch.cat([counts.new_zeros(1), counts[:-1]]), dim=0
    ).to(torch.float64)
    group_mean_rank = starts + (counts.to(torch.float64) - 1) / 2 + 1
    ranks = torch.empty_like(scores, dtype=torch.float64)
    ranks[order] = torch.repeat_interleave(group_mean_rank, counts)
    return ranks


def _macro_auroc(probs: torch.Tensor, targets: torch.Tensor) -> float:
    """Macro-averaged AUROC (one-vs-rest, over classes present in ``targets``).

    Computed via the rank-based Mann-Whitney U identity with mean ranks for
    ties, which is numerically identical to
    ``sklearn.metrics.roc_auc_score(..., average="macro")`` over the same
    classes --- the estimator the baselines are scored with.

    The previous implementation integrated the ROC curve over descending-sorted
    scores with no tie correction. That is order-dependent whenever scores tie,
    and the autoregressive head ties massively: it masks every EC that is not a
    child of the argmax-L3 node to -6e4, so ~98% of the softmax underflows to
    exactly 0. On one real test class, reshuffling only the tied block moved the
    reported AUROC across 0.002-0.957. See tests/test_metrics_auroc.py.
    """
    aurocs: list[float] = []
    for c in targets.unique().tolist():
        binary_target = targets == c                       # [N] bool
        n_pos = int(binary_target.sum().item())
        n_neg = int(binary_target.numel() - n_pos)
        if n_pos == 0 or n_neg == 0:
            continue
        ranks = _average_ranks(probs[:, c].to(torch.float64))
        rank_sum_pos = float(ranks[binary_target].sum().item())
        auc = (rank_sum_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
        aurocs.append(auc)
    return float(np.mean(aurocs)) if aurocs else 0.0


@torch.no_grad()
def evaluate_on_loader(
    model: EnzymeForgeV2Predictor,
    loader: Iterable[dict[str, Any]],
    *,
    device: torch.device | str = "cpu",
    use_cofactor: bool = True,
    use_active_site: bool = True,
    idx_to_ec: dict[int, str] | None = None,
    predictions_out: dict[str, Any] | None = None,
) -> EvalMetrics:
    """Run a trained v2 model on a DataLoader and return macro F1 + top-k accuracy.

    If ``predictions_out`` is a dict it is filled with per-protein
    ``uniprot_ids``, argmax ``preds`` and ``targets`` (loader order), so a run
    can be re-read protein by protein without re-scoring its checkpoint.

    Parameters
    ----------
    model : EnzymeForgeV2Predictor
        Trained v2 model. Will be moved to ``device`` and put in eval mode.
    loader : iterable
        Yields collated batches from :func:`enzymeforge_v2_collate`.
    device : str or torch.device
        Inference device.
    use_cofactor, use_active_site : bool
        Whether to pass the respective modality tensors to the model.
        Must match the flags the model was trained with.
    idx_to_ec : dict mapping class index → EC string, optional
        When provided, hierarchical accuracy (``acc_L1``–``acc_L4``) and
        hierarchical macro F1 (``f1_L1``–``f1_L3``) are computed.  This is
        essential for MechSplit where train/test EC sets are disjoint and
        exact-match metrics are always 0.

    Returns
    -------
    :class:`EvalMetrics`. Macro F1 and top-k are computed across all
    samples seen by the loader, without padding / batch-size bias.
    """
    device = torch.device(device)
    model.to(device)
    model.eval()

    all_probs: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []
    all_uids: list[str] = []

    for batch in loader:
        output = model(
            embeddings=batch["embedding"].to(device),
            structure_feats=batch["structure"].to(device),
            adj_matrix=batch["adj_matrix"].to(device),
            cofactor_feats=batch["cofactor"].to(device) if use_cofactor else None,
            active_site_feats=batch["active_site"].to(device) if use_active_site else None,
            mask=batch["mask"].to(device),
        )
        # AR head returns a dict; extract flat logits
        if isinstance(output, dict):
            logits = output["logits"]
        else:
            logits = output
        probs = torch.softmax(logits, dim=-1).detach().cpu()
        all_probs.append(probs)
        all_targets.append(batch["ec_labels"].detach().cpu())
        all_uids.extend(batch.get("uniprot_ids", []))

    if not all_probs:
        return EvalMetrics(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    probs = torch.cat(all_probs, dim=0)                          # [N, C]
    targets = torch.cat(all_targets, dim=0)                      # [N]
    n, num_classes = int(probs.shape[0]), int(probs.shape[1])
    preds = probs.argmax(dim=-1)
    if predictions_out is not None:
        predictions_out["uniprot_ids"] = list(all_uids)
        predictions_out["preds"] = preds.numpy().copy()
        predictions_out["targets"] = targets.numpy().copy()

    accuracy = float((preds == targets).float().mean().item())

    # Macro F1: mean of per-class F1 scores, hand-computed to avoid a
    # hard dependency on scikit-learn just for this one metric.
    macro_f1 = _macro_f1_from_labels(preds, targets)
    macro_f1_lenient = _macro_f1_from_labels(preds, targets, average_over="targets")

    # CLEAN-style threshold-sweep F1-max
    f1_max = _threshold_sweep_f1_max(probs, targets)

    # Macro-averaged AUROC (one-vs-rest, per present class).
    # Matches GraphEC's AUC metric — threshold-independent.
    auroc = _macro_auroc(probs, targets)

    # Top-k accuracy (k = 1, 3, 5). Clamp k to num_classes so small C
    # doesn't break indexing.
    top_k_vals: dict[int, float] = {}
    for k in (1, 3, 5):
        k_eff = min(k, num_classes)
        topk = probs.topk(k_eff, dim=-1).indices              # [N, k_eff]
        correct = (topk == targets.unsqueeze(-1)).any(dim=-1)
        top_k_vals[k] = float(correct.float().mean().item())

    # Hierarchical accuracy + F1 (acc_L1–L4, f1_L1–L3)
    hier: dict[str, float] = {}
    if idx_to_ec is not None:
        level_map = _build_level_map(idx_to_ec, num_classes)   # [C, 4]
        pred_levels = level_map[preds]                          # [N, 4]
        target_levels = level_map[targets]                      # [N, 4]
        for lvl in range(4):
            hier[f"acc_L{lvl + 1}"] = float(
                (pred_levels[:, lvl] == target_levels[:, lvl]).float().mean().item()
            )
        # Macro F1 at coarser levels (L1–L3); L4 = exact-match macro_f1
        for lvl in range(3):
            hier[f"f1_L{lvl + 1}"] = _macro_f1_from_labels(
                pred_levels[:, lvl], target_levels[:, lvl]
            )

    return EvalMetrics(
        num_samples=n,
        accuracy=accuracy,
        macro_f1=macro_f1,
        macro_f1_lenient=macro_f1_lenient,
        f1_max=f1_max,
        top_1=top_k_vals[1],
        top_3=top_k_vals[3],
        top_5=top_k_vals[5],
        auroc=auroc,
        acc_L1=hier.get("acc_L1"),
        acc_L2=hier.get("acc_L2"),
        acc_L3=hier.get("acc_L3"),
        acc_L4=hier.get("acc_L4"),
        f1_L1=hier.get("f1_L1"),
        f1_L2=hier.get("f1_L2"),
        f1_L3=hier.get("f1_L3"),
    )


# ---------------------------------------------------------------------------
# Ensemble evaluation (GraphEC-inspired: 5-fold model averaging)
# ---------------------------------------------------------------------------


def ensemble_evaluate(
    models: list[EnzymeForgeV2Predictor],
    loader: Iterable[dict[str, Any]],
    *,
    device: torch.device | str = "cpu",
    use_cofactor: bool = True,
    use_active_site: bool = True,
    idx_to_ec: dict[int, str] | None = None,
) -> EvalMetrics:
    """Evaluate an ensemble of models by averaging their softmax outputs.

    This implements GraphEC's 5-fold ensemble strategy: each model produces
    independent softmax probabilities, and the final prediction is the
    element-wise mean. Typically yields +1-2% F1 over single-model eval.

    Parameters
    ----------
    models : list[EnzymeForgeV2Predictor]
        List of trained models (e.g., from different seeds or CV folds).
    loader : iterable
        Yields collated batches.
    device, use_cofactor, use_active_site, idx_to_ec
        Same as :func:`evaluate_on_loader`.

    Returns
    -------
    :class:`EvalMetrics`
    """
    device = torch.device(device)
    for m in models:
        m.to(device)
        m.eval()

    all_probs: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []

    # Materialize loader so we can iterate it K times
    batches = list(loader)

    for batch in batches:
        batch_probs_sum = None
        for model in models:
            output = model(
                embeddings=batch["embedding"].to(device),
                structure_feats=batch["structure"].to(device),
                adj_matrix=batch["adj_matrix"].to(device),
                cofactor_feats=batch["cofactor"].to(device) if use_cofactor else None,
                active_site_feats=batch["active_site"].to(device) if use_active_site else None,
                mask=batch["mask"].to(device),
            )
            if isinstance(output, dict):
                logits = output["logits"]
            else:
                logits = output
            probs = torch.softmax(logits, dim=-1).detach().cpu()
            if batch_probs_sum is None:
                batch_probs_sum = probs
            else:
                batch_probs_sum = batch_probs_sum + probs

        # Average across models
        avg_probs = batch_probs_sum / len(models)
        all_probs.append(avg_probs)
        all_targets.append(batch["ec_labels"].detach().cpu())

    if not all_probs:
        return EvalMetrics(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    probs = torch.cat(all_probs, dim=0)
    targets = torch.cat(all_targets, dim=0)
    n, num_classes = int(probs.shape[0]), int(probs.shape[1])
    preds = probs.argmax(dim=-1)

    accuracy = float((preds == targets).float().mean().item())
    macro_f1 = _macro_f1_from_labels(preds, targets)
    macro_f1_lenient = _macro_f1_from_labels(preds, targets, average_over="targets")
    f1_max = _threshold_sweep_f1_max(probs, targets)

    top_k_vals: dict[int, float] = {}
    for k in (1, 3, 5):
        k_eff = min(k, num_classes)
        topk = probs.topk(k_eff, dim=-1).indices
        correct = (topk == targets.unsqueeze(-1)).any(dim=-1)
        top_k_vals[k] = float(correct.float().mean().item())

    hier: dict[str, float] = {}
    if idx_to_ec is not None:
        level_map = _build_level_map(idx_to_ec, num_classes)
        pred_levels = level_map[preds]
        target_levels = level_map[targets]
        for lvl in range(4):
            hier[f"acc_L{lvl + 1}"] = float(
                (pred_levels[:, lvl] == target_levels[:, lvl]).float().mean().item()
            )
        for lvl in range(3):
            hier[f"f1_L{lvl + 1}"] = _macro_f1_from_labels(
                pred_levels[:, lvl], target_levels[:, lvl]
            )

    return EvalMetrics(
        num_samples=n,
        accuracy=accuracy,
        macro_f1=macro_f1,
        macro_f1_lenient=macro_f1_lenient,
        f1_max=f1_max,
        top_1=top_k_vals[1],
        top_3=top_k_vals[3],
        top_5=top_k_vals[5],
        acc_L1=hier.get("acc_L1"),
        acc_L2=hier.get("acc_L2"),
        acc_L3=hier.get("acc_L3"),
        acc_L4=hier.get("acc_L4"),
        f1_L1=hier.get("f1_L1"),
        f1_L2=hier.get("f1_L2"),
        f1_L3=hier.get("f1_L3"),
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def load_yaml_config(path: Path) -> dict[str, Any]:
    """Load a v2 training YAML config and flatten nested sections.

    The human-readable YAML at ``enzymeforge_v2/configs/active_site_predicted.yaml``
    is organised into ``model:``, ``train:``, ``data:``, ``checkpoint:``
    sections. This helper flattens everything one level so the resulting
    dict can be splatted directly into :class:`V2TrainingConfig`. Unknown
    keys (keys not in ``V2TrainingConfig.__dataclass_fields__``) are
    dropped with a warning so config drift is visible but doesn't crash.

    Parameters
    ----------
    path : Path
        YAML file path. Nested ``{section_name: {key: value}}`` structure
        is flattened by discarding the section name. Top-level scalars
        are preserved as-is.

    Returns
    -------
    dict[str, Any] — ready to splat into ``V2TrainingConfig(**out)``.
    """
    import yaml

    path = Path(path)
    with path.open() as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML root in {path} must be a dict, got {type(data).__name__}")

    flat: dict[str, Any] = {}
    for key, value in data.items():
        if isinstance(value, dict):
            # Nested section → merge its children up a level.
            for sub_key, sub_value in value.items():
                flat[sub_key] = sub_value
        else:
            flat[key] = value

    # Drop fields the dataclass doesn't know about (e.g. `checkpoint:` subkeys
    # like `save_dir` that map to paths the sweep driver handles separately).
    known = set(V2TrainingConfig.__dataclass_fields__)
    kept: dict[str, Any] = {}
    ignored: list[str] = []
    for key, value in flat.items():
        if key in known:
            kept[key] = value
        else:
            ignored.append(key)
    if ignored:
        logger.info(
            "load_yaml_config(%s): ignored %d unknown keys: %s",
            path, len(ignored), sorted(ignored),
        )
    return kept


def _build_cli() -> argparse.ArgumentParser:
    """Build the v2 train CLI.

    Design notes:

    - **``argparse.SUPPRESS`` defaults**. Overridable fields use
      ``default=argparse.SUPPRESS`` so ``vars(args)`` only contains
      keys the user *explicitly* passed. This lets the YAML loader
      provide defaults without being stomped on by argparse's own
      defaults when the user didn't pass the flag.
    - **``--no-cofactor`` instead of ``--use-cofactor``**. The previous
      CLI defaulted to cofactor *off*, which silently ran row 4 of the
      ablation matrix even when the YAML said row 10. The new default
      matches the YAML: both modalities on unless explicitly disabled.
    - **``--config YAML``** loads the YAML config via
      :func:`load_yaml_config` before CLI flags are applied. CLI flags
      override YAML values — the standard convention.
    """
    parser = argparse.ArgumentParser(
        prog="python -m enzymeforge_v2.train",
        description="Train EnzymeForge v2 with the ForgeAS active-site modality.",
    )
    parser.add_argument(
        "--config", type=Path, default=None,
        help="Optional YAML config file. CLI flags override YAML values.",
    )
    parser.add_argument("--active-site-cache-dir", type=Path, default=argparse.SUPPRESS,
                        help="Directory of ForgeAS {uniprot_id}.pt feature tensors from M6.")
    parser.add_argument("--uniprot-ids-file", type=Path, required=True,
                        help="Text file with one UniProt ID per line.")
    parser.add_argument("--clean-records-pkl", type=Path, default=argparse.SUPPRESS)
    parser.add_argument("--structures-pkl", type=Path, default=argparse.SUPPRESS)
    parser.add_argument("--cofactors-pkl", type=Path, default=argparse.SUPPRESS)
    parser.add_argument("--embeddings-pt-dir", type=Path, default=argparse.SUPPRESS)
    parser.add_argument("--output-dir", type=Path, default=argparse.SUPPRESS)
    parser.add_argument("--epochs", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--batch-size", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--lr", type=float, default=argparse.SUPPRESS)
    parser.add_argument("--device", default=argparse.SUPPRESS)
    parser.add_argument("--bridge-type", choices=["concat", "gated"],
                        default=argparse.SUPPRESS,
                        help="BridgeNet fusion variant (concat or gated).")
    parser.add_argument("--no-cofactor", action="store_true",
                        help="Disable the cofactor branch. "
                             "Default: cofactor modality is enabled (matches YAML).")
    parser.add_argument("--no-active-site", action="store_true",
                        help="Disable the ForgeAS active-site branch. "
                             "Default: active-site modality is enabled (matches YAML).")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser


# Path fields in V2TrainingConfig that need to be coerced from str → Path
# when loaded from YAML. Non-path fields pass through untouched.
_CONFIG_PATH_FIELDS = (
    "active_site_cache_dir",
    "clean_records_pkl",
    "structures_pkl",
    "cofactors_pkl",
    "embeddings_pt_dir",
    "uniprot_ids_file",
    "output_dir",
)


def _coerce_config_paths(raw: dict[str, Any]) -> dict[str, Any]:
    """Convert known path fields in a raw config dict to :class:`Path`."""
    out = dict(raw)
    for name in _CONFIG_PATH_FIELDS:
        if name in out and out[name] is not None and not isinstance(out[name], Path):
            out[name] = Path(str(out[name]))
    return out


def _default_config_paths() -> dict[str, Any]:
    """Fallback path defaults for fields the user hasn't supplied in YAML or CLI."""
    return {
        "clean_records_pkl": Path("data/enzymeforge/processed/clean_records.pkl"),
        "structures_pkl": Path("data/enzymeforge/processed/all_structures.pkl"),
        "cofactors_pkl": Path("data/enzymeforge/processed/all_cofactors.pkl"),
        "embeddings_pt_dir": Path("data/generated/esm2_650m_pt"),
        "output_dir": Path("enzymeforge_v2/checkpoints"),
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = _build_cli()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )

    # --- Layered config construction ---
    # 1. Start from fallback path defaults (previously hard-coded in argparse).
    # 2. Overlay YAML config (if --config given).
    # 3. Overlay explicit CLI args (only keys the user passed, thanks to
    #    argparse.SUPPRESS).
    # 4. Apply the two boolean flags (--no-cofactor, --no-active-site).
    resolved: dict[str, Any] = dict(_default_config_paths())

    if args.config is not None:
        yaml_overrides = load_yaml_config(args.config)
        resolved.update(yaml_overrides)
        logger.info("Loaded %d fields from YAML config %s",
                    len(yaml_overrides), args.config)

    # Explicit CLI flags (everything whose default was argparse.SUPPRESS
    # and that the user passed). `vars(args)` only contains those plus
    # the always-present flags (config, uniprot_ids_file, no_cofactor,
    # no_active_site, log_level) which we handle separately below.
    explicit_cli = {
        k: v for k, v in vars(args).items()
        if k in V2TrainingConfig.__dataclass_fields__
    }
    resolved.update(explicit_cli)

    # Boolean flags always have a value (False if flag absent); they
    # override any YAML setting because the user's intent is explicit.
    resolved["use_cofactor"] = not args.no_cofactor
    resolved["use_active_site"] = not args.no_active_site
    resolved["uniprot_ids_file"] = args.uniprot_ids_file

    resolved = _coerce_config_paths(resolved)

    # Drop any keys that aren't actually in V2TrainingConfig (defensive).
    resolved = {
        k: v for k, v in resolved.items()
        if k in V2TrainingConfig.__dataclass_fields__
    }
    config = V2TrainingConfig(**resolved)

    # Validate that required paths are populated after the layered merge.
    if config.use_active_site and config.active_site_cache_dir is None:
        parser.error(
            "--active-site-cache-dir is required when use_active_site=True "
            "(pass it as a CLI flag, set it in a --config YAML, or use --no-active-site)."
        )

    seed_everything(config.seed)

    logger.info("Loading UniProt IDs: %s", config.uniprot_ids_file)
    uniprot_ids = [
        line.strip()
        for line in config.uniprot_ids_file.read_text().splitlines()
        if line.strip()
    ]
    logger.info("Loaded %d UniProt IDs", len(uniprot_ids))

    # Load the canonical ec_mapping.pkl (5,106 single-EC classes) to ensure
    # compatibility with the sweep driver and v1 evaluation.
    ec_mapping_pkl = config.clean_records_pkl.parent / "ec_mapping.pkl"
    with open(ec_mapping_pkl, "rb") as fh:
        _ec_mapping = pickle.load(fh)
    ec_to_idx: dict[str, int] = _ec_mapping["ec_to_idx"]
    idx_to_ec: dict[int, str] = {v: k for k, v in ec_to_idx.items()}
    config.num_ec_classes = _ec_mapping["num_classes"]
    logger.info("num_ec_classes from ec_mapping.pkl: %d", config.num_ec_classes)

    records = build_records_from_pickles(
        uniprot_ids,
        clean_records_pkl=config.clean_records_pkl,
        structures_pkl=config.structures_pkl,
        cofactors_pkl=config.cofactors_pkl,
        embeddings_pt_dir=config.embeddings_pt_dir,
        ec_label_map=ec_to_idx,
    )
    logger.info("Built %d V2Record objects", len(records))

    # Auto-detect embedding dimension from data (e.g. 1024 ProtTrans, 1152 ESM-C)
    if records:
        sample_emb = records[0].load_embedding()
        config.input_dim = sample_emb.shape[-1]
        logger.info("input_dim inferred from embeddings: %d", config.input_dim)

    n_val = max(1, int(len(records) * config.val_fraction))
    rng = torch.Generator().manual_seed(config.seed)
    perm = torch.randperm(len(records), generator=rng).tolist()
    val_indices = perm[:n_val]
    train_indices = perm[n_val:]

    train_records = [records[i] for i in train_indices]
    val_records = [records[i] for i in val_indices]
    logger.info("Train/val split: %d train, %d val", len(train_records), len(val_records))

    cache_dir = config.active_site_cache_dir or (config.output_dir / "_empty_cache")
    train_dataset = EnzymeForgeV2Dataset(
        train_records,
        active_site_cache_dir=cache_dir,
        active_site_dim=config.active_site_dim,
        missing_policy="zero",
    )
    val_dataset = EnzymeForgeV2Dataset(
        val_records,
        active_site_cache_dir=cache_dir,
        active_site_dim=config.active_site_dim,
        missing_policy="zero",
    )
    _nw = config.num_workers
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=enzymeforge_v2_collate,
        num_workers=_nw,
        pin_memory=("cuda" in config.device),
        persistent_workers=(_nw > 0),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=enzymeforge_v2_collate,
        num_workers=_nw,
        pin_memory=("cuda" in config.device),
        persistent_workers=(_nw > 0),
    )

    model = config.new_model()
    logger.info(
        "EnzymeForgeV2Predictor trainable params: %d",
        model.num_trainable_parameters(),
    )

    trainer = EnzymeForgeV2Trainer(model, config)
    total_steps = len(train_dataset) // max(config.batch_size, 1) * config.epochs

    for epoch in range(config.epochs):
        logger.info("=== Epoch %d/%d ===", epoch + 1, config.epochs)
        trainer.current_epoch = epoch
        history = trainer.train_epoch(train_loader, total_steps=total_steps)
        if history:
            avg_loss = sum(s.loss for s in history if math.isfinite(s.loss)) / max(
                sum(1 for s in history if math.isfinite(s.loss)), 1
            )
            logger.info("epoch %d mean loss: %.4f", epoch + 1, avg_loss)

        # Validation
        val_metrics = evaluate_on_loader(
            model, val_loader,
            device=config.device,
            use_cofactor=config.use_cofactor,
            use_active_site=config.use_active_site,
            idx_to_ec=idx_to_ec,
        )
        logger.info(
            "epoch %d val: macro_f1=%.4f acc=%.4f top1=%.4f",
            epoch + 1, val_metrics.macro_f1, val_metrics.accuracy, val_metrics.top_1,
        )

        if trainer.check_early_stop(val_metrics.macro_f1, higher_is_better=True):
            logger.info(
                "Early stopping at epoch %d (no improvement for %d epochs)",
                epoch + 1, config.patience,
            )
            break

    trainer.restore_best_model()

    config.output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = config.output_dir / "enzymeforge_v2_pretrained.pt"
    trainer.save_checkpoint(ckpt_path, epoch=epoch + 1)
    logger.info("Wrote checkpoint: %s", ckpt_path)

    summary = {
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "num_records": len(records),
        "num_train": len(train_records),
        "num_val": len(val_records),
        "num_ec_classes": config.num_ec_classes,
        "final_step": trainer.global_step,
        "best_val_macro_f1": trainer.best_val_metric,
        "epochs_trained": epoch + 1,
    }
    (config.output_dir / "train_summary.json").write_text(
        json.dumps(summary, indent=2, default=str)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
