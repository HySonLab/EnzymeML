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
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from enzymeforge.train.losses import ec_focal_loss
from enzymeforge_v2.data_loader import (
    EnzymeForgeV2Dataset,
    build_records_from_pickles,
    enzymeforge_v2_collate,
)
from enzymeforge_v2.model import DEFAULT_ACTIVE_SITE_DIM, EnzymeForgeV2Predictor

logger = logging.getLogger(__name__)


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

    # --- Optimizer ---
    lr: float = 1e-4
    weight_decay: float = 1e-4
    max_grad_norm: float = 1.0
    batch_size: int = 4
    epochs: int = 10
    warmup_steps: int = 500

    # --- Loss ---
    focal_alpha: float = 0.25
    focal_gamma: float = 2.0
    label_smoothing: float = 0.0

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

    def _warmup_lr(self) -> None:
        """Apply linear warmup: scale LR from 0 → config.lr over warmup_steps."""
        if self.config.warmup_steps <= 0 or self.global_step >= self.config.warmup_steps:
            return
        scale = self.global_step / self.config.warmup_steps
        for pg in self.optimizer.param_groups:
            pg["lr"] = self.config.lr * scale

    def step(self, batch: dict[str, Any]) -> V2StepResult:
        """One optimizer step on a single collated batch."""
        self.model.train()
        self._warmup_lr()
        self.optimizer.zero_grad()

        logits = self.model(
            embeddings=batch["embedding"].to(self.device),
            structure_feats=batch["structure"].to(self.device),
            adj_matrix=batch["adj_matrix"].to(self.device),
            cofactor_feats=batch["cofactor"].to(self.device) if self.config.use_cofactor else None,
            active_site_feats=batch["active_site"].to(self.device) if self.config.use_active_site else None,
            mask=batch["mask"].to(self.device),
        )
        labels = batch["ec_labels"].to(self.device)

        loss = ec_focal_loss(
            logits,
            labels,
            alpha=self.config.focal_alpha,
            gamma=self.config.focal_gamma,
            label_smoothing=self.config.label_smoothing,
        )

        loss_val = float(loss.item())
        if not math.isfinite(loss_val):
            self._nan_count += 1
            if self._nan_count <= 5:
                logger.warning(
                    "step=%d: NaN/Inf loss detected (count=%d), skipping optimizer update",
                    self.global_step, self._nan_count,
                )
            self.optimizer.zero_grad()
            self.global_step += 1
            return V2StepResult(loss=loss_val, batch_size=int(labels.shape[0]),
                                lr=float(self.optimizer.param_groups[0]["lr"]))

        loss.backward()
        if self.config.max_grad_norm > 0:
            nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
        self.optimizer.step()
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
    ) -> list[V2StepResult]:
        """Iterate over one epoch worth of batches; return per-step history."""
        interval = log_interval if log_interval is not None else self.config.log_every_n_steps
        history: list[V2StepResult] = []
        for batch_idx, batch in enumerate(loader):
            result = self.step(batch)
            history.append(result)
            if interval and interval > 0 and batch_idx % interval == 0:
                logger.info(
                    "step=%d loss=%.4f lr=%.2e bs=%d",
                    self.global_step, result.loss, result.lr, result.batch_size,
                )
        return history

    def save_checkpoint(self, path: str | Path, *, epoch: int = 0) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "global_step": self.global_step,
                "epoch": epoch,
                "config": asdict(self.config),
            },
            path,
        )

    def load_checkpoint(self, path: str | Path) -> dict:
        """Load checkpoint and return the full dict (caller can read 'epoch')."""
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.global_step = int(ckpt.get("global_step", 0))
        return ckpt


# ---------------------------------------------------------------------------
# Evaluation helpers (macro F1 + top-k accuracy)
# ---------------------------------------------------------------------------

@dataclass
class EvalMetrics:
    """Per-split evaluation metrics returned by :func:`evaluate_on_loader`."""

    num_samples: int
    accuracy: float
    macro_f1: float
    top_1: float
    top_3: float
    top_5: float

    def to_dict(self) -> dict[str, float | int]:
        return {
            "num_samples": self.num_samples,
            "accuracy": self.accuracy,
            "macro_f1": self.macro_f1,
            "top_1": self.top_1,
            "top_3": self.top_3,
            "top_5": self.top_5,
        }


@torch.no_grad()
def evaluate_on_loader(
    model: EnzymeForgeV2Predictor,
    loader: Iterable[dict[str, Any]],
    *,
    device: torch.device | str = "cpu",
    use_cofactor: bool = True,
    use_active_site: bool = True,
) -> EvalMetrics:
    """Run a trained v2 model on a DataLoader and return macro F1 + top-k accuracy.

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

    for batch in loader:
        logits = model(
            embeddings=batch["embedding"].to(device),
            structure_feats=batch["structure"].to(device),
            adj_matrix=batch["adj_matrix"].to(device),
            cofactor_feats=batch["cofactor"].to(device) if use_cofactor else None,
            active_site_feats=batch["active_site"].to(device) if use_active_site else None,
            mask=batch["mask"].to(device),
        )
        probs = torch.softmax(logits, dim=-1).detach().cpu()
        all_probs.append(probs)
        all_targets.append(batch["ec_labels"].detach().cpu())

    if not all_probs:
        return EvalMetrics(0, 0.0, 0.0, 0.0, 0.0, 0.0)

    probs = torch.cat(all_probs, dim=0)                          # [N, C]
    targets = torch.cat(all_targets, dim=0)                      # [N]
    n, num_classes = int(probs.shape[0]), int(probs.shape[1])
    preds = probs.argmax(dim=-1)

    accuracy = float((preds == targets).float().mean().item())

    # Macro F1: mean of per-class F1 scores, hand-computed to avoid a
    # hard dependency on scikit-learn just for this one metric.
    f1s: list[float] = []
    for c in range(num_classes):
        tp = int(((preds == c) & (targets == c)).sum().item())
        fp = int(((preds == c) & (targets != c)).sum().item())
        fn = int(((preds != c) & (targets == c)).sum().item())
        if tp + fp + fn == 0:
            continue  # class not present in targets or preds — skip (sklearn-style)
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        if precision + recall == 0:
            f1s.append(0.0)
        else:
            f1s.append(2 * precision * recall / (precision + recall))
    macro_f1 = float(np.mean(f1s)) if f1s else 0.0

    # Top-k accuracy (k = 1, 3, 5). Clamp k to num_classes so small C
    # doesn't break indexing.
    top_k_vals: dict[int, float] = {}
    for k in (1, 3, 5):
        k_eff = min(k, num_classes)
        topk = probs.topk(k_eff, dim=-1).indices              # [N, k_eff]
        correct = (topk == targets.unsqueeze(-1)).any(dim=-1)
        top_k_vals[k] = float(correct.float().mean().item())

    return EvalMetrics(
        num_samples=n,
        accuracy=accuracy,
        macro_f1=macro_f1,
        top_1=top_k_vals[1],
        top_3=top_k_vals[3],
        top_5=top_k_vals[5],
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

    torch.manual_seed(config.seed)

    logger.info("Loading UniProt IDs: %s", config.uniprot_ids_file)
    uniprot_ids = [
        line.strip()
        for line in config.uniprot_ids_file.read_text().splitlines()
        if line.strip()
    ]
    logger.info("Loaded %d UniProt IDs", len(uniprot_ids))

    records = build_records_from_pickles(
        uniprot_ids,
        clean_records_pkl=config.clean_records_pkl,
        structures_pkl=config.structures_pkl,
        cofactors_pkl=config.cofactors_pkl,
        embeddings_pt_dir=config.embeddings_pt_dir,
    )
    logger.info("Built %d V2Record objects", len(records))

    # Derive num_ec_classes from the data before building the model.
    # This is the ONLY place num_ec_classes is set in the real CLI path —
    # the V2TrainingConfig dataclass defaults it to None to prevent the
    # silent "7-class landmine" if anyone builds a model without doing this.
    with open(config.clean_records_pkl, "rb") as fh:
        recs = pickle.load(fh)
    unique_ecs = sorted({r["ec"] for r in recs if "ec" in r})
    config.num_ec_classes = len(unique_ecs)
    logger.info("num_ec_classes inferred from clean_records: %d", config.num_ec_classes)

    # Auto-detect embedding dimension from data (e.g. 1024 ProtTrans, 1152 ESM-C)
    if records:
        sample_emb = records[0].load_embedding()
        config.input_dim = sample_emb.shape[-1]
        logger.info("input_dim inferred from embeddings: %d", config.input_dim)

    dataset = EnzymeForgeV2Dataset(
        records,
        active_site_cache_dir=config.active_site_cache_dir
        or (config.output_dir / "_empty_cache"),
        active_site_dim=config.active_site_dim,
        missing_policy="zero",
    )
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=enzymeforge_v2_collate,
        num_workers=0,
    )

    model = config.new_model()
    logger.info(
        "EnzymeForgeV2Predictor trainable params: %d",
        model.num_trainable_parameters(),
    )

    trainer = EnzymeForgeV2Trainer(model, config)

    for epoch in range(config.epochs):
        logger.info("=== Epoch %d/%d ===", epoch + 1, config.epochs)
        history = trainer.train_epoch(loader)
        if history:
            avg_loss = sum(s.loss for s in history) / len(history)
            logger.info("epoch %d mean loss: %.4f", epoch + 1, avg_loss)

    config.output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = config.output_dir / "enzymeforge_v2_pretrained.pt"
    trainer.save_checkpoint(ckpt_path)
    logger.info("Wrote checkpoint: %s", ckpt_path)

    summary = {
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "num_records": len(records),
        "num_ec_classes": config.num_ec_classes,
        "final_step": trainer.global_step,
    }
    (config.output_dir / "train_summary.json").write_text(
        json.dumps(summary, indent=2, default=str)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
