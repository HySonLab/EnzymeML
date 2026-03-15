"""Accelerated multi-GPU training engine for EnzymeForge.

Provides DDP + mixed precision + gradient accumulation + torch.compile
for efficient training on multi-GPU setups (tested on 4×A100 40GB).

Usage:
    # Single-GPU (auto-detects)
    engine = TrainingEngine(config)
    engine.train(train_loader, val_loader)

    # Multi-GPU via torchrun
    torchrun --nproc_per_node=4 -m enzymeforge.train.accelerated --config config.yaml

    # Multi-seed parallel (distributes seeds across GPUs)
    results = run_multi_seed(config, seeds=[42, 123, 456, 789, 1024])
"""

import json
import logging
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.cuda.amp import GradScaler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from enzymeforge.models import EnzymeForgePredictor
from enzymeforge.train.data_loader_ec import enzymeforge_collate_fn
from enzymeforge.utils.features_extractors import get_adjacency_matrix

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainConfig:
    """Immutable training configuration."""

    # Model
    input_dim: int = 1152
    embed_dim: int = 256
    num_heads: int = 4
    cofactor_dim: int = 21
    num_ec_classes: int = 7
    gearnet_steps: int = 1
    bridge_type: str = "concat"
    use_cofactor: bool = True
    bridge_dropout: float = 0.2
    classifier_dropout: float = 0.1
    variant: str = ""  # "baseline", "enzymeforge", "enhanced", or "" for explicit params

    # Training
    epochs: int = 100
    batch_size: int = 4
    lr: float = 1e-4
    weight_decay: float = 1e-5
    grad_clip: float = 1.0
    patience: int = 10
    focal_alpha: float = 0.25
    focal_gamma: float = 2.0

    # Acceleration
    grad_accum_steps: int = 4  # effective batch = batch_size × grad_accum × n_gpus
    use_amp: bool = True  # mixed precision (bf16 on A100, fp16 otherwise)
    use_compile: bool = True  # torch.compile (PyTorch 2.0+)
    num_workers: int = 4  # DataLoader workers per GPU
    pin_memory: bool = True
    prefetch_factor: int = 2

    # Checkpointing
    save_dir: str = "checkpoints"
    save_prefix: str = "enzymeforge"

    # Seed
    seed: int = 42


def set_seed(seed):
    """Set random seeds for reproducibility."""
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _get_amp_dtype():
    """Return optimal AMP dtype for current hardware."""
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16  # A100/H100
    return torch.float16


def _is_distributed():
    """Check if running in DDP mode."""
    return dist.is_available() and dist.is_initialized()


def _get_rank():
    """Return local rank (0 if not distributed)."""
    if _is_distributed():
        return dist.get_rank()
    return 0


def _get_world_size():
    """Return world size (1 if not distributed)."""
    if _is_distributed():
        return dist.get_world_size()
    return 1


class TrainingEngine:
    """Multi-GPU training engine with AMP + gradient accumulation.

    Effective batch size = batch_size × grad_accum_steps × world_size.
    On 4×A100 with batch_size=4, grad_accum=4: effective = 64.

    Args:
        config: TrainConfig with all hyperparameters.
        device: Target device (auto-detected if None).
    """

    def __init__(self, config, device=None):
        self.config = config
        self.rank = _get_rank()
        self.world_size = _get_world_size()
        self.is_main = self.rank == 0

        if device is not None:
            self.device = torch.device(device)
        elif _is_distributed():
            local_rank = int(os.environ.get("LOCAL_RANK", 0))
            self.device = torch.device(f"cuda:{local_rank}")
            torch.cuda.set_device(self.device)
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")

        self.amp_dtype = _get_amp_dtype() if config.use_amp else torch.float32
        self.scaler = GradScaler(enabled=config.use_amp and self.amp_dtype == torch.float16)

        effective_bs = config.batch_size * config.grad_accum_steps * self.world_size
        if self.is_main:
            logger.info(
                "TrainingEngine: device=%s, world_size=%d, amp=%s (%s), "
                "effective_batch=%d (bs=%d × accum=%d × gpus=%d)",
                self.device,
                self.world_size,
                config.use_amp,
                self.amp_dtype,
                effective_bs,
                config.batch_size,
                config.grad_accum_steps,
                self.world_size,
            )

    def build_model(self):
        """Create model, optionally wrap with DDP and torch.compile."""
        if self.config.variant:
            model = EnzymeForgePredictor(
                input_dim=self.config.input_dim,
                cofactor_dim=self.config.cofactor_dim,
                num_ec_classes=self.config.num_ec_classes,
                variant=self.config.variant,
            ).to(self.device)
        else:
            model = EnzymeForgePredictor(
                input_dim=self.config.input_dim,
                cofactor_dim=self.config.cofactor_dim,
                num_ec_classes=self.config.num_ec_classes,
                embed_dim=self.config.embed_dim,
                num_heads=self.config.num_heads,
                gearnet_steps=self.config.gearnet_steps,
                bridge_type=self.config.bridge_type,
                use_cofactor=self.config.use_cofactor,
                bridge_dropout=self.config.bridge_dropout,
                classifier_dropout=self.config.classifier_dropout,
            ).to(self.device)

        # torch.compile for PyTorch 2.0+
        if self.config.use_compile and hasattr(torch, "compile"):
            try:
                model = torch.compile(model, mode="reduce-overhead")
                if self.is_main:
                    logger.info("torch.compile enabled (reduce-overhead)")
            except Exception as exc:
                if self.is_main:
                    logger.warning("torch.compile failed, using eager mode: %s", exc)

        # DDP wrap
        if _is_distributed():
            model = DDP(model, device_ids=[self.device], find_unused_parameters=False)
            if self.is_main:
                logger.info("DDP enabled on %d GPUs", self.world_size)

        return model

    def build_dataloaders(self, train_dataset, val_dataset, test_dataset=None):
        """Create optimized DataLoaders with optional DistributedSampler.

        Returns:
            Dict with 'train', 'val', and optionally 'test' DataLoaders.
        """
        cfg = self.config

        train_sampler = None
        val_sampler = None
        test_sampler = None

        if _is_distributed():
            train_sampler = DistributedSampler(
                train_dataset, num_replicas=self.world_size, rank=self.rank, shuffle=True,
            )
            val_sampler = DistributedSampler(
                val_dataset, num_replicas=self.world_size, rank=self.rank, shuffle=False,
            )
            if test_dataset is not None:
                test_sampler = DistributedSampler(
                    test_dataset, num_replicas=self.world_size, rank=self.rank, shuffle=False,
                )

        loader_kwargs = {
            "batch_size": cfg.batch_size,
            "collate_fn": enzymeforge_collate_fn,
            "num_workers": cfg.num_workers,
            "pin_memory": cfg.pin_memory,
            "prefetch_factor": cfg.prefetch_factor if cfg.num_workers > 0 else None,
            "persistent_workers": cfg.num_workers > 0,
        }

        loaders = {
            "train": DataLoader(
                train_dataset,
                sampler=train_sampler,
                shuffle=(train_sampler is None),
                **loader_kwargs,
            ),
            "val": DataLoader(
                val_dataset,
                sampler=val_sampler,
                shuffle=False,
                **loader_kwargs,
            ),
        }

        if test_dataset is not None:
            loaders["test"] = DataLoader(
                test_dataset,
                sampler=test_sampler,
                shuffle=False,
                **loader_kwargs,
            )

        return loaders

    def train(self, model, train_loader, val_loader, checkpoint_path=None, resume=False):
        """Full training loop with AMP, gradient accumulation, and early stopping.

        Args:
            model: EnzymeForgePredictor (optionally DDP-wrapped).
            train_loader: Training DataLoader.
            val_loader: Validation DataLoader.
            checkpoint_path: Path to save best checkpoint.
            resume: If True, resume from checkpoint_path (loads model, optimizer,
                scheduler state, and continues from the saved epoch).

        Returns:
            Dict with best metrics and training history.
        """
        cfg = self.config
        set_seed(cfg.seed)

        if checkpoint_path is None:
            os.makedirs(cfg.save_dir, exist_ok=True)
            checkpoint_path = os.path.join(cfg.save_dir, f"{cfg.save_prefix}_seed{cfg.seed}.pt")

        optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg.epochs, eta_min=1e-6,
        )

        best_f1 = 0.0
        patience_counter = 0
        history = []
        start_epoch = 0

        # Resume from checkpoint if requested
        if resume and os.path.exists(checkpoint_path):
            ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
            raw_model = model.module if hasattr(model, "module") else model
            raw_model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            start_epoch = ckpt.get("epoch", 0) + 1
            best_f1 = ckpt.get("best_f1", 0.0)
            history = ckpt.get("history", [])
            # Advance scheduler to the correct epoch
            for _ in range(start_epoch):
                scheduler.step()
            if self.is_main:
                tqdm.write(
                    f"Resumed from epoch {start_epoch} (best macro-F1={best_f1:.4f})"
                )

        for epoch in range(start_epoch, cfg.epochs):
            # Set epoch for DistributedSampler
            if hasattr(train_loader, "sampler") and hasattr(train_loader.sampler, "set_epoch"):
                train_loader.sampler.set_epoch(epoch)

            train_loss = self._train_one_epoch(model, train_loader, optimizer, epoch)
            val_loss, val_metrics = self._validate(model, val_loader)
            scheduler.step()

            epoch_data = {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                **{k: round(v, 6) if isinstance(v, (int, float)) else v for k, v in val_metrics.items()},
                "lr": optimizer.param_groups[0]["lr"],
            }
            history.append(epoch_data)

            if self.is_main:
                tqdm.write(
                    f"Epoch {epoch + 1}/{cfg.epochs} | "
                    f"train_loss={train_loss:.4f} | "
                    f"val_loss={val_loss:.4f} | "
                    f"macro-F1={val_metrics.get('macro_f1', 0):.4f} | "
                    f"acc={val_metrics.get('accuracy', 0):.4f}"
                )

            # Checkpoint + early stopping (main process only)
            current_f1 = val_metrics.get("macro_f1", 0.0)
            if current_f1 > best_f1:
                best_f1 = current_f1
                patience_counter = 0
                if self.is_main:
                    raw_model = model.module if hasattr(model, "module") else model
                    torch.save(
                        {
                            "epoch": epoch,
                            "model_state_dict": raw_model.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            "best_f1": best_f1,
                            "config": vars(cfg),
                            "metrics": val_metrics,
                            "history": history,
                        },
                        checkpoint_path,
                    )
                    tqdm.write(f"  -> Saved best model (macro-F1={best_f1:.4f})")
            else:
                patience_counter += 1
                if patience_counter >= cfg.patience:
                    if self.is_main:
                        tqdm.write(f"Early stopping at epoch {epoch + 1}")
                    break

        return {
            "best_macro_f1": best_f1,
            "best_checkpoint": checkpoint_path,
            "history": history,
            "epochs_trained": len(history),
        }

    def evaluate(self, model, test_loader):
        """Run evaluation on test set.

        Returns:
            Dict with aggregate metrics.
        """
        _, metrics = self._validate(model, test_loader)
        return metrics

    def _train_one_epoch(self, model, loader, optimizer, epoch):
        """Train one epoch with AMP + gradient accumulation."""
        cfg = self.config
        model.train()
        total_loss = 0.0
        optimizer.zero_grad()

        pbar = tqdm(loader, desc=f"Epoch {epoch + 1}", disable=not self.is_main)

        for step, (embeddings, ec_labels, mask, structure, cofactor) in enumerate(pbar):
            embeddings = embeddings.to(self.device, non_blocking=True)
            ec_labels = ec_labels.to(self.device, non_blocking=True)
            mask = mask.to(self.device, non_blocking=True).float()
            structure = structure.to(self.device, non_blocking=True).float()
            cofactor = cofactor.to(self.device, non_blocking=True).float()

            structure = structure.reshape(structure.size(0), structure.size(1), 5, 3)
            adj = get_adjacency_matrix(structure)

            with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=cfg.use_amp):
                logits = model(embeddings, structure, adj, cofactor, mask.bool())
                loss = _focal_loss_ec(
                    logits, ec_labels, alpha=cfg.focal_alpha, gamma=cfg.focal_gamma,
                )
                loss = loss / cfg.grad_accum_steps

            self.scaler.scale(loss).backward()

            if (step + 1) % cfg.grad_accum_steps == 0:
                self.scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.grad_clip)
                self.scaler.step(optimizer)
                self.scaler.update()
                optimizer.zero_grad()

            total_loss += loss.item() * cfg.grad_accum_steps
            pbar.set_postfix(loss=f"{loss.item() * cfg.grad_accum_steps:.4f}")

        return total_loss / max(len(loader), 1)

    @torch.no_grad()
    def _validate(self, model, loader):
        """Validation with AMP inference."""
        cfg = self.config
        model.eval()
        total_loss = 0.0
        all_logits = []
        all_targets = []

        for embeddings, ec_labels, mask, structure, cofactor in loader:
            embeddings = embeddings.to(self.device, non_blocking=True)
            ec_labels = ec_labels.to(self.device, non_blocking=True)
            mask = mask.to(self.device, non_blocking=True).float()
            structure = structure.to(self.device, non_blocking=True).float()
            cofactor = cofactor.to(self.device, non_blocking=True).float()

            structure = structure.reshape(structure.size(0), structure.size(1), 5, 3)
            adj = get_adjacency_matrix(structure)

            with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=cfg.use_amp):
                logits = model(embeddings, structure, adj, cofactor, mask.bool())
                loss = _focal_loss_ec(
                    logits, ec_labels, alpha=cfg.focal_alpha, gamma=cfg.focal_gamma,
                )

            total_loss += loss.item()
            all_logits.append(logits.cpu())
            all_targets.append(ec_labels.cpu())

        avg_loss = total_loss / max(len(loader), 1)

        all_logits = torch.cat(all_logits)
        all_targets = torch.cat(all_targets)

        # Gather from all ranks in DDP
        if _is_distributed():
            gathered_logits = [torch.zeros_like(all_logits) for _ in range(self.world_size)]
            gathered_targets = [torch.zeros_like(all_targets) for _ in range(self.world_size)]
            dist.all_gather(gathered_logits, all_logits)
            dist.all_gather(gathered_targets, all_targets)
            all_logits = torch.cat(gathered_logits)
            all_targets = torch.cat(gathered_targets)

        metrics = _compute_metrics(all_logits, all_targets, cfg.num_ec_classes)
        return avg_loss, metrics


def _focal_loss_ec(logits, targets, alpha=0.25, gamma=2.0):
    """Focal loss for single-label EC classification."""
    ce = nn.functional.cross_entropy(logits, targets, reduction="none")
    pt = torch.exp(-ce)
    focal = alpha * (1 - pt) ** gamma * ce
    return focal.mean()


def _compute_metrics(logits, targets, num_classes):
    """Compute micro-F1, macro-F1, accuracy, ECE, coverage."""
    preds = logits.argmax(dim=-1)
    accuracy = (preds == targets).float().mean().item()

    # Per-class F1
    per_class_f1 = []
    tp_total, fp_total, fn_total = 0, 0, 0

    for c in range(num_classes):
        tp = ((preds == c) & (targets == c)).float().sum().item()
        fp = ((preds == c) & (targets != c)).float().sum().item()
        fn = ((preds != c) & (targets == c)).float().sum().item()

        tp_total += tp
        fp_total += fp
        fn_total += fn

        prec = tp / max(tp + fp, 1e-8)
        rec = tp / max(tp + fn, 1e-8)
        f1 = 2 * prec * rec / max(prec + rec, 1e-8) if (prec + rec) > 0 else 0.0
        per_class_f1.append(f1)

    micro_prec = tp_total / max(tp_total + fp_total, 1e-8)
    micro_rec = tp_total / max(tp_total + fn_total, 1e-8)
    micro_f1 = 2 * micro_prec * micro_rec / max(micro_prec + micro_rec, 1e-8)

    macro_f1 = sum(per_class_f1) / max(len(per_class_f1), 1)

    # Coverage: fraction of classes with F1 > 0.5
    coverage = sum(1 for f1 in per_class_f1 if f1 > 0.5) / max(num_classes, 1)

    # ECE (Expected Calibration Error) — 10 bins
    probs = torch.softmax(logits, dim=-1)
    confidences, predicted = probs.max(dim=-1)
    correct = (predicted == targets).float()

    ece = 0.0
    n_bins = 10
    for i in range(n_bins):
        lo = i / n_bins
        hi = (i + 1) / n_bins
        in_bin = (confidences > lo) & (confidences <= hi)
        if in_bin.sum() > 0:
            bin_acc = correct[in_bin].mean().item()
            bin_conf = confidences[in_bin].mean().item()
            ece += in_bin.float().sum().item() * abs(bin_acc - bin_conf)
    ece /= max(len(targets), 1)

    return {
        "micro_f1": round(micro_f1, 6),
        "macro_f1": round(macro_f1, 6),
        "accuracy": round(accuracy, 6),
        "ece": round(ece, 6),
        "coverage": round(coverage, 6),
        "per_class_f1": [round(f, 4) for f in per_class_f1],
    }


def run_multi_seed(
    train_dataset,
    val_dataset,
    test_dataset,
    config_overrides=None,
    seeds=None,
    results_path=None,
):
    """Run training across multiple seeds, distributing across available GPUs.

    If 4 GPUs are available, runs seeds in parallel (1 seed per GPU).
    Otherwise runs sequentially.

    Args:
        train_dataset: Training dataset.
        val_dataset: Validation dataset.
        test_dataset: Test dataset.
        config_overrides: Dict of overrides for TrainConfig defaults.
        seeds: List of seeds (default: [42, 123, 456, 789, 1024]).
        results_path: Path to save aggregated results JSON.

    Returns:
        Dict with per-seed results and aggregated statistics.
    """
    if seeds is None:
        seeds = [42, 123, 456, 789, 1024]

    base_kwargs = config_overrides or {}
    n_gpus = torch.cuda.device_count()
    all_results = {}

    if n_gpus > 1 and not _is_distributed():
        # Parallel seeds across GPUs (round-robin)
        import concurrent.futures

        def _train_single_seed(seed, gpu_id):
            device = f"cuda:{gpu_id}"
            cfg = TrainConfig(**{**base_kwargs, "seed": seed})
            engine = TrainingEngine(cfg, device=device)
            model = engine.build_model()
            loaders = engine.build_dataloaders(train_dataset, val_dataset, test_dataset)
            train_result = engine.train(model, loaders["train"], loaders["val"])

            # Evaluate on test
            raw_model = model.module if hasattr(model, "module") else model
            test_metrics = engine.evaluate(raw_model, loaders["test"])

            return {
                "seed": seed,
                "gpu": gpu_id,
                **train_result,
                "test_metrics": test_metrics,
            }

        logger.info("Running %d seeds across %d GPUs in parallel", len(seeds), n_gpus)

        with concurrent.futures.ThreadPoolExecutor(max_workers=n_gpus) as executor:
            futures = {}
            for i, seed in enumerate(seeds):
                gpu_id = i % n_gpus
                futures[executor.submit(_train_single_seed, seed, gpu_id)] = seed

            for future in concurrent.futures.as_completed(futures):
                seed = futures[future]
                try:
                    all_results[seed] = future.result()
                except Exception as exc:
                    logger.error("Seed %d failed: %s", seed, exc)
                    all_results[seed] = {"seed": seed, "error": str(exc)}
    else:
        # Sequential (single GPU or already in DDP)
        for seed in seeds:
            cfg = TrainConfig(**{**base_kwargs, "seed": seed})
            engine = TrainingEngine(cfg)
            model = engine.build_model()
            loaders = engine.build_dataloaders(train_dataset, val_dataset, test_dataset)
            train_result = engine.train(model, loaders["train"], loaders["val"])

            raw_model = model.module if hasattr(model, "module") else model
            test_metrics = engine.evaluate(raw_model, loaders["test"])

            all_results[seed] = {
                "seed": seed,
                **train_result,
                "test_metrics": test_metrics,
            }

    # Aggregate
    test_f1s = [
        r["test_metrics"]["micro_f1"]
        for r in all_results.values()
        if isinstance(r.get("test_metrics"), dict)
    ]

    import numpy as np

    aggregated = {
        "per_seed": {str(k): v for k, v in all_results.items()},
        "aggregate": {
            "micro_f1_mean": round(float(np.mean(test_f1s)), 6) if test_f1s else None,
            "micro_f1_std": round(float(np.std(test_f1s)), 6) if test_f1s else None,
            "n_seeds": len(test_f1s),
            "seeds": seeds,
        },
    }

    if results_path is not None:
        os.makedirs(os.path.dirname(results_path), exist_ok=True)
        # Serialize — strip non-JSON-safe types
        serializable = _make_json_serializable(aggregated)
        with open(results_path, "w") as f:
            json.dump(serializable, f, indent=2)
        logger.info("Multi-seed results saved to %s", results_path)

    return aggregated


def run_ddp_training(config_overrides=None, n_gpus=None):
    """Launch DDP training via torchrun subprocess.

    Useful from notebooks: spawns a torchrun process that handles DDP setup.

    Args:
        config_overrides: Dict of config overrides.
        n_gpus: Number of GPUs (auto-detected if None).

    Returns:
        subprocess.CompletedProcess result.
    """
    if n_gpus is None:
        n_gpus = torch.cuda.device_count()

    if n_gpus <= 1:
        logger.info("Single GPU detected, running without DDP")
        return None

    # Write config to temp file
    fd, config_path = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    with open(config_path, "w") as f:
        json.dump(config_overrides or {}, f)

    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        f"--nproc_per_node={n_gpus}",
        "-m",
        "enzymeforge.train.accelerated",
        "--config-json",
        config_path,
    ]

    logger.info("Launching DDP: %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)

    os.unlink(config_path)
    return result


def _make_json_serializable(obj):
    """Recursively convert non-serializable types."""
    import numpy as np

    if isinstance(obj, dict):
        return {k: _make_json_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_make_json_serializable(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, torch.Tensor):
        return obj.tolist()
    return obj


def init_distributed():
    """Initialize DDP process group (called by torchrun)."""
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)


def cleanup_distributed():
    """Destroy DDP process group."""
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config-json", type=str, default=None)
    parser.add_argument(
        "--config", type=str,
        default="enzymeforge/configs/enzymeforge_config.yaml",
        help="Path to YAML config file",
    )
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint")
    args = parser.parse_args()

    init_distributed()

    overrides = {}
    if args.config_json and os.path.exists(args.config_json):
        with open(args.config_json) as f:
            overrides = json.load(f)

    # Load data via standard pipeline
    from enzymeforge.train.data_loader_ec import create_dataloaders
    import yaml

    config_yaml = overrides.pop("config_path", args.config)
    loaders = create_dataloaders(config_yaml)

    # Get num_ec_classes and input_dim from data loader (processed format)
    num_ec_classes = loaders.pop("num_ec_classes", overrides.get("num_ec_classes", 7))
    input_dim = loaders.pop("input_dim", overrides.get("input_dim", 1152))

    # Merge YAML config values with overrides
    with open(config_yaml, "r") as f:
        yaml_config = yaml.safe_load(f)
    model_cfg = yaml_config.get("model", {})
    train_cfg = yaml_config.get("train", {})

    cfg_kwargs = {
        "input_dim": input_dim,
        "embed_dim": model_cfg.get("embed_dim", 384),
        "num_heads": model_cfg.get("num_heads", 6),
        "cofactor_dim": model_cfg.get("cofactor_dim", 21),
        "num_ec_classes": num_ec_classes,
        "gearnet_steps": model_cfg.get("gearnet_steps", 3),
        "bridge_dropout": model_cfg.get("bridge_dropout", 0.2),
        "classifier_dropout": model_cfg.get("classifier_dropout", 0.1),
        "lr": train_cfg.get("lr", 3e-4),
        "weight_decay": train_cfg.get("weight_decay", 1e-4),
        "batch_size": train_cfg.get("batch_size", 4),
        "epochs": train_cfg.get("epochs", 100),
        "patience": train_cfg.get("patience", 10),
        "focal_alpha": train_cfg.get("focal_loss_alpha", 0.25),
        "focal_gamma": train_cfg.get("focal_loss_gamma", 2.0),
        "grad_clip": train_cfg.get("grad_clip", 1.0),
        "seed": train_cfg.get("seed", 42),
        **overrides,
    }

    cfg = TrainConfig(**cfg_kwargs)
    engine = TrainingEngine(cfg)
    model = engine.build_model()

    # Rebuild loaders with engine's DDP-aware method
    train_ds = loaders["train"].dataset
    val_ds = loaders["val"].dataset
    test_ds = loaders["test"].dataset if "test" in loaders else None
    engine_loaders = engine.build_dataloaders(train_ds, val_ds, test_ds)

    train_result = engine.train(
        model, engine_loaders["train"], engine_loaders["val"],
        resume=args.resume,
    )

    # Evaluate on test set
    if test_ds is not None and engine.is_main:
        raw_model = model.module if hasattr(model, "module") else model
        ckpt_path = train_result["best_checkpoint"]
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location=engine.device, weights_only=False)
            raw_model.load_state_dict(ckpt["model_state_dict"])
        test_metrics = engine.evaluate(raw_model, engine_loaders["test"])
        tqdm.write(f"Test metrics: {test_metrics}")

    cleanup_distributed()
