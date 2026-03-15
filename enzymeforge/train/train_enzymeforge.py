"""Training script for EnzymeForgePredictor (EC number prediction).

Usage (from EnzymeML root):
    python -m enzymeforge.train.train_enzymeforge --config enzymeforge/configs/enzymeforge_config.yaml
    python -m enzymeforge.train.train_enzymeforge --config enzymeforge/configs/enzymeforge_config.yaml --device cuda:1
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import torch
import yaml
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

# Add EnzymeML root to path for shared model components
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from enzymeforge.train.data_loader_ec import create_dataloaders
from enzymeforge.train.losses import ec_focal_loss
from enzymeforge.models import EnzymeForgePredictor
from enzymeforge.utils.features_extractors import get_adjacency_matrix

logger = logging.getLogger(__name__)


def load_config(path):
    """Load YAML config from *path*."""
    with open(path, "r") as f:
        return yaml.safe_load(f)


def set_seed(seed):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_metrics(logits, targets, num_classes):
    """Compute evaluation metrics for EC prediction (single-label).

    Args:
        logits: Raw predictions ``[N, C]``.
        targets: Class indices ``[N]``.
        num_classes: Total number of classes.

    Returns:
        Dict with ``f1_max``, ``macro_f1``, ``accuracy``, ``top_k``.
    """
    preds = logits.argmax(dim=-1)
    accuracy = (preds == targets).float().mean().item()

    f1_scores = []
    for c in range(num_classes):
        tp = ((preds == c) & (targets == c)).float().sum()
        fp = ((preds == c) & (targets != c)).float().sum()
        fn = ((preds != c) & (targets == c)).float().sum()
        precision = tp / (tp + fp).clamp(min=1e-8)
        recall = tp / (tp + fn).clamp(min=1e-8)
        f1 = 2 * precision * recall / (precision + recall).clamp(min=1e-8)
        f1_scores.append(f1.item())

    macro_f1 = sum(f1_scores) / max(len(f1_scores), 1)

    # Top-k accuracy
    top_k = {}
    for k in [1, 3, 5]:
        if k <= num_classes:
            top_k_preds = logits.topk(k, dim=-1).indices
            hits = (top_k_preds == targets.unsqueeze(-1)).any(dim=-1).float().mean().item()
            top_k[f"top_{k}"] = round(hits, 4)

    return {
        "f1_max": max(f1_scores) if f1_scores else 0.0,
        "macro_f1": macro_f1,
        "accuracy": accuracy,
        **top_k,
    }


def validate(model, val_loader, device, num_classes):
    """Run validation and return loss + metrics."""
    model.eval()
    total_loss = 0.0
    all_logits = []
    all_targets = []

    with torch.no_grad():
        for embeddings, ec_labels, mask, structure, cofactor in val_loader:
            embeddings = embeddings.to(device)
            ec_labels = ec_labels.to(device)
            mask = mask.to(device).float()
            structure = structure.to(device).float()
            cofactor = cofactor.to(device).float()

            structure = structure.reshape(structure.size(0), structure.size(1), 5, 3)
            adj = get_adjacency_matrix(structure)

            logits = model(embeddings, structure, adj, cofactor, mask.bool())
            loss = ec_focal_loss(logits, ec_labels)
            total_loss += loss.item()

            all_logits.append(logits.cpu())
            all_targets.append(ec_labels.cpu())

    avg_loss = total_loss / max(len(val_loader), 1)
    metrics = compute_metrics(torch.cat(all_logits), torch.cat(all_targets), num_classes)

    return avg_loss, metrics


def build_scheduler(optimizer, config):
    """Build LR scheduler from config."""
    sched_cfg = config.get("scheduler", {})
    sched_type = sched_cfg.get("type", "cosine")
    epochs = config["train"]["epochs"]

    if sched_type == "cosine":
        min_lr = sched_cfg.get("min_lr", 1e-6)
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=min_lr
        )

    # step scheduler fallback
    return torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)


def train(config_path, device_override=None, seed_override=None, resume=False,
          split="standard", variant=None):
    """Main training loop.

    Args:
        config_path: Path to enzymeforge_config.yaml.
        device_override: Optional device string override.
        seed_override: Optional seed override.
        resume: If True, resume from the latest checkpoint in save_dir.
        split: Data split to use — "standard" (CLEAN) or "mechsplit".
        variant: Model variant — "baseline" (no cofactor, matches ESM-GearNet),
            "enzymeforge" (+ cofactor only), "enhanced" (all autoresearch
            improvements), or None to use config values.
    """
    config = load_config(config_path)
    train_cfg = config["train"]
    model_cfg = config["model"]
    seq_cfg = config["sequence_encoder"]
    ckpt_cfg = config.get("checkpoint", {})
    log_cfg = config.get("logging", {})

    device = device_override or config.get("device", "cpu")
    seed = seed_override if seed_override is not None else train_cfg.get("seed", 42)
    set_seed(seed)

    # --- Data ---
    loaders = create_dataloaders(config_path, split=split)

    # Use num_ec_classes and input_dim from data if available (processed format),
    # otherwise fall back to config values
    num_ec_classes = loaders.pop("num_ec_classes", model_cfg["num_ec_classes"])
    input_dim = loaders.pop("input_dim", seq_cfg["input_dim"])

    # --- Model ---
    if variant is not None:
        # Use variant preset — overrides config values
        model = EnzymeForgePredictor(
            input_dim=input_dim,
            cofactor_dim=model_cfg.get("cofactor_dim", 21),
            num_ec_classes=num_ec_classes,
            variant=variant,
        ).to(device)
        tqdm.write(f"Using variant: {variant}")
    else:
        model = EnzymeForgePredictor(
            input_dim=input_dim,
            cofactor_dim=model_cfg.get("cofactor_dim", 21),
            num_ec_classes=num_ec_classes,
            embed_dim=model_cfg.get("embed_dim", 256),
            num_heads=model_cfg.get("num_heads", 4),
            gearnet_steps=model_cfg.get("gearnet_steps", 1),
            bridge_type=model_cfg.get("bridge_type", "concat"),
            use_cofactor=model_cfg.get("use_cofactor", True),
            bridge_dropout=model_cfg.get("bridge_dropout", 0.2),
            classifier_dropout=model_cfg.get("classifier_dropout", 0.1),
        ).to(device)

    # --- Optimizer & Scheduler ---
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg["lr"],
        weight_decay=train_cfg.get("weight_decay", 1e-4),
    )
    scheduler = build_scheduler(optimizer, config)

    # --- TensorBoard ---
    variant_label = variant or "custom"
    run_label = f"{variant_label}_{split}"
    tb_base = log_cfg.get("tensorboard_dir", "runs/enzymeforge")
    tb_dir = os.path.join(tb_base, run_label)
    writer = SummaryWriter(log_dir=tb_dir)

    # --- Training state ---
    best_f1 = 0.0
    patience_counter = 0
    patience = train_cfg.get("patience", 5)
    save_base = ckpt_cfg.get("save_dir", "checkpoints/enzymeforge")
    save_dir = os.path.join(save_base, run_label)
    save_path = os.path.join(save_dir, "best.pt")
    grad_clip = train_cfg.get("grad_clip", 1.0)
    epochs = train_cfg["epochs"]
    alpha = train_cfg.get("focal_loss_alpha", 0.25)
    gamma = train_cfg.get("focal_loss_gamma", 2.0)

    os.makedirs(save_dir, exist_ok=True)

    # --- Resume from checkpoint ---
    start_epoch = 0
    if resume and os.path.exists(save_path):
        ckpt = torch.load(save_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_f1 = ckpt.get("best_f1", 0.0)
        tqdm.write(
            f"Resumed from epoch {start_epoch} (best macro-F1={best_f1:.4f})"
        )

    train_loader = loaders["train"]
    val_loader = loaders["val"]

    for epoch in range(start_epoch, epochs):
        model.train()
        total_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}")

        for embeddings, ec_labels, mask, structure, cofactor in pbar:
            embeddings = embeddings.to(device)
            ec_labels = ec_labels.to(device)
            mask = mask.to(device).float()
            structure = structure.to(device).float()
            cofactor = cofactor.to(device).float()

            structure = structure.reshape(structure.size(0), structure.size(1), 5, 3)
            adj = get_adjacency_matrix(structure)

            logits = model(embeddings, structure, adj, cofactor, mask.bool())
            loss = ec_focal_loss(logits, ec_labels, alpha=alpha, gamma=gamma)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg_train_loss = total_loss / max(len(train_loader), 1)
        scheduler.step()

        # --- Validation ---
        avg_val_loss, val_metrics = validate(model, val_loader, device, num_ec_classes)

        # --- Logging ---
        writer.add_scalar("Loss/train", avg_train_loss, epoch)
        writer.add_scalar("Loss/val", avg_val_loss, epoch)
        writer.add_scalar("Metrics/f1_max", val_metrics["f1_max"], epoch)
        writer.add_scalar("Metrics/macro_f1", val_metrics["macro_f1"], epoch)
        writer.add_scalar("Metrics/accuracy", val_metrics["accuracy"], epoch)
        writer.add_scalar("LR", optimizer.param_groups[0]["lr"], epoch)

        tqdm.write(
            f"Epoch {epoch + 1} | "
            f"train_loss={avg_train_loss:.4f} | "
            f"val_loss={avg_val_loss:.4f} | "
            f"F1-max={val_metrics['f1_max']:.4f} | "
            f"macro-F1={val_metrics['macro_f1']:.4f} | "
            f"acc={val_metrics['accuracy']:.4f}"
        )

        # --- Checkpoint (best by macro-F1) ---
        current_f1 = val_metrics["macro_f1"]
        if current_f1 > best_f1:
            best_f1 = current_f1
            patience_counter = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_f1": best_f1,
                    "config": config,
                    "config_path": str(config_path),
                },
                save_path,
            )
            tqdm.write(f"  -> Best model saved (macro-F1={best_f1:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                tqdm.write(f"Early stopping at epoch {epoch + 1}")
                break

    writer.close()
    return best_f1


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Train EnzymeForgePredictor")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/enzymeforge_config.yaml",
        help="Path to YAML config file",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed override")
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device override (e.g. cuda:0, cpu)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from the latest checkpoint",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="standard",
        choices=["standard", "mechsplit"],
        help="Data split: 'standard' (CLEAN) or 'mechsplit'",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default=None,
        choices=["baseline", "enzymeforge", "enhanced"],
        help=(
            "Model variant: "
            "'baseline' (ESM-GearNet, no cofactor), "
            "'enzymeforge' (baseline + cofactor), "
            "'enhanced' (gated fusion + multi-step GearNet + cofactor)"
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    best = train(
        args.config,
        device_override=args.device,
        seed_override=args.seed,
        resume=args.resume,
        split=args.split,
        variant=args.variant,
    )
    tqdm.write(f"Training complete. Best macro-F1: {best:.4f}")
