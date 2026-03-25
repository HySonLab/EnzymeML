"""Training script for EnzymeForgePredictor (EC number prediction).

Usage (from EnzymeML root):
    # Standard training
    python -m enzymeforge.train.train_enzymeforge --config enzymeforge/configs/enzymeforge_config.yaml
    python -m enzymeforge.train.train_enzymeforge --config enzymeforge/configs/enzymeforge_config.yaml --device cuda:1

    # Contrastive pre-training then fine-tuning (rc-20260317 innovation)
    python -m enzymeforge.train.train_enzymeforge --config enzymeforge/configs/enzymeforge_config.yaml \\
        --variant mechsplit_robust --split mechsplit --pretrain contrastive --device cuda:0

    # Gated ensemble (requires a trained checkpoint)
    python -m enzymeforge.train.train_enzymeforge --config enzymeforge/configs/enzymeforge_config.yaml \\
        --variant mechsplit_robust --split mechsplit --ensemble gated \\
        --checkpoint checkpoints/enzymeforge/mechsplit_robust/mechsplit/seed_42/best.pt --device cuda:0
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import torch
import yaml
try:
    from torch.amp import GradScaler, autocast
except ImportError:
    from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

# Add EnzymeML root to path for shared model components
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from enzymeforge.train.data_loader_ec import create_dataloaders
from enzymeforge.train.losses import ec_focal_loss, mixup_ec_focal_loss, hierarchical_ec_loss, supcon_loss
from enzymeforge.models import EnzymeForgePredictor, GatedEnsembleClassifier
from enzymeforge.models.components import PhyloContrastivePretrainer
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
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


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


def validate(model, val_loader, device, num_classes, use_amp=False,
             label_smoothing=0.0, alpha=0.25, gamma=2.0):
    """Run validation and return loss + metrics."""
    model.eval()
    total_loss = 0.0
    all_logits = []
    all_targets = []

    with torch.no_grad():
        for embeddings, ec_labels, mask, structure, cofactor in val_loader:
            embeddings = embeddings.to(device, non_blocking=True)
            ec_labels = ec_labels.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True).float()
            structure = structure.to(device, non_blocking=True).float()
            cofactor = cofactor.to(device, non_blocking=True).float()

            structure = structure.reshape(structure.size(0), structure.size(1), 5, 3)
            adj = get_adjacency_matrix(structure)

            with autocast(device_type="cuda", enabled=use_amp):
                output = model(embeddings, structure, adj, cofactor, mask.bool())
                if isinstance(output, dict):
                    logits = output["logits"]
                else:
                    logits = output
                loss = ec_focal_loss(logits, ec_labels, alpha=alpha, gamma=gamma,
                                     label_smoothing=label_smoothing)
            total_loss += loss.item()

            all_logits.append(logits.float().cpu())
            all_targets.append(ec_labels.cpu())

    avg_loss = total_loss / max(len(val_loader), 1)
    metrics = compute_metrics(torch.cat(all_logits), torch.cat(all_targets), num_classes)

    return avg_loss, metrics


def build_ec_hierarchy(config_path):
    """Build EC hierarchy mapping from the ec_mapping pickle.

    Parses EC numbers like '2.7.11.1' into 4-level hierarchy indices,
    and returns the mapping plus per-level class counts.

    Returns:
        (ec_hierarchy, ec_level_sizes) or (None, None) if data unavailable.
        ec_hierarchy: {full_ec_idx: (level1_idx, level2_idx, level3_idx, level4_idx)}
        ec_level_sizes: (num_level1, num_level2, num_level3, num_level4)
    """
    import pickle
    project_root = Path(config_path).resolve().parent.parent.parent
    config = load_config(config_path)
    processed_dir = config.get('data', {}).get('processed_dir')
    if processed_dir is None:
        return None, None

    ec_mapping_path = project_root / processed_dir / 'ec_mapping.pkl'
    if not ec_mapping_path.exists():
        return None, None

    with open(ec_mapping_path, 'rb') as f:
        ec_mapping = pickle.load(f)

    idx_to_ec = ec_mapping.get('idx_to_ec', {})
    if not idx_to_ec:
        return None, None

    # Build level mappings
    level_sets = [set(), set(), set(), set()]  # unique values at each level
    for ec_str in idx_to_ec.values():
        parts = str(ec_str).split('.')
        for lvl in range(4):
            if lvl < len(parts):
                key = '.'.join(parts[:lvl + 1])
                level_sets[lvl].add(key)

    # Create stable index mappings for each level
    level_maps = []
    for lvl in range(4):
        sorted_keys = sorted(level_sets[lvl])
        level_maps.append({k: i for i, k in enumerate(sorted_keys)})

    # Build hierarchy: full_ec_idx -> (l1_idx, l2_idx, l3_idx, l4_idx)
    ec_hierarchy = {}
    for full_idx, ec_str in idx_to_ec.items():
        parts = str(ec_str).split('.')
        level_indices = []
        for lvl in range(4):
            if lvl < len(parts):
                key = '.'.join(parts[:lvl + 1])
                level_indices.append(level_maps[lvl].get(key, 0))
            else:
                level_indices.append(0)
        ec_hierarchy[full_idx] = tuple(level_indices)

    ec_level_sizes = tuple(len(lm) for lm in level_maps)
    logger.info("EC hierarchy: levels %s", ec_level_sizes)
    return ec_hierarchy, ec_level_sizes


def mixup_data(embeddings, structure, cofactor, targets, alpha=0.2):
    """Apply mixup augmentation to a batch.

    Linearly interpolates between random pairs of samples in the batch.

    Args:
        embeddings: [B, L, D]
        structure: [B, L, 5, 3]
        cofactor: [B, L, 21]
        targets: [B] class indices
        alpha: Beta distribution parameter (0 = no mixup).

    Returns:
        (mixed_emb, mixed_struct, mixed_cof, targets_a, targets_b, lam)
    """
    if alpha <= 0:
        return embeddings, structure, cofactor, targets, targets, 1.0

    lam = torch.distributions.Beta(alpha, alpha).sample().item()
    lam = max(lam, 1 - lam)  # ensure lam >= 0.5 for stability

    batch_size = embeddings.size(0)
    index = torch.randperm(batch_size, device=embeddings.device)

    mixed_emb = lam * embeddings + (1 - lam) * embeddings[index]
    mixed_struct = lam * structure + (1 - lam) * structure[index]
    mixed_cof = lam * cofactor + (1 - lam) * cofactor[index]

    return mixed_emb, mixed_struct, mixed_cof, targets, targets[index], lam


def build_scheduler(optimizer, config):
    """Build LR scheduler from config with optional linear warmup.

    When ``scheduler.warmup_epochs > 0``, the LR ramps linearly from
    ``min_lr`` to the optimizer's base LR over *warmup_epochs*, then
    follows the configured decay schedule (cosine or step) for the
    remaining epochs.
    """
    sched_cfg = config.get("scheduler", {})
    sched_type = sched_cfg.get("type", "cosine")
    epochs = config["train"]["epochs"]
    warmup_epochs = sched_cfg.get("warmup_epochs", 0)
    min_lr = sched_cfg.get("min_lr", 1e-6)

    # Main decay scheduler
    if sched_type == "cosine":
        main_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(epochs - warmup_epochs, 1), eta_min=min_lr
        )
    else:
        main_scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=10, gamma=0.5
        )

    if warmup_epochs <= 0:
        return main_scheduler

    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=min_lr / optimizer.defaults["lr"],
        total_iters=warmup_epochs,
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, main_scheduler],
        milestones=[warmup_epochs],
    )


def train(config_path, device_override=None, seed_override=None, resume=False,
          split="standard", variant=None, pretrained_encoder_path=None):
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
        pretrained_encoder_path: Optional path to a contrastive pre-trained
            encoder checkpoint. If provided, loads encoder weights before
            fine-tuning (projection head is discarded).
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

    # --- Performance ---
    torch.set_float32_matmul_precision("high")  # allow TF32 on Ampere+

    # --- EC Hierarchy (for hierarchical head variants) ---
    ec_hierarchy, ec_level_sizes = build_ec_hierarchy(config_path)

    # --- Model ---
    if variant is not None:
        # Use variant preset — overrides config values
        model = EnzymeForgePredictor(
            input_dim=input_dim,
            cofactor_dim=model_cfg.get("cofactor_dim", 21),
            num_ec_classes=num_ec_classes,
            variant=variant,
            ec_level_sizes=ec_level_sizes,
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

    # --- Load pre-trained encoder if provided ---
    if pretrained_encoder_path is not None and os.path.exists(pretrained_encoder_path):
        pretrain_ckpt = torch.load(pretrained_encoder_path, map_location=device,
                                   weights_only=False)
        model.load_state_dict(pretrain_ckpt["encoder_state_dict"])
        tqdm.write(f"Loaded pre-trained encoder from {pretrained_encoder_path}")

    # --- Optimizer & Scheduler ---
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg["lr"],
        weight_decay=train_cfg.get("weight_decay", 1e-4),
    )
    scheduler = build_scheduler(optimizer, config)

    # --- TensorBoard ---
    variant_label = variant or "custom"
    seed_label = f"seed_{seed}"
    run_label = f"{variant_label}_{split}/{seed_label}"
    tb_base = log_cfg.get("tensorboard_dir", "runs/enzymeforge")
    tb_dir = os.path.join(tb_base, run_label)
    writer = SummaryWriter(log_dir=tb_dir)

    # --- Training state ---
    best_f1 = 0.0
    patience_counter = 0
    patience = train_cfg.get("patience", 5)
    save_base = ckpt_cfg.get("save_dir", "checkpoints/enzymeforge")
    save_dir = os.path.join(save_base, variant_label, split, seed_label)
    save_path = os.path.join(save_dir, "best.pt")
    grad_clip = train_cfg.get("grad_clip", 1.0)
    epochs = train_cfg["epochs"]
    alpha = train_cfg.get("focal_loss_alpha", 0.25)
    gamma = train_cfg.get("focal_loss_gamma", 2.0)
    label_smoothing = train_cfg.get("label_smoothing", 0.0)

    # Mixup and hierarchical settings from variant
    use_mixup = getattr(model, 'mixup_alpha', 0.0) > 0
    mixup_alpha_val = getattr(model, 'mixup_alpha', 0.0)
    use_hier = getattr(model, 'use_hierarchical_head', False) and model.hierarchical_head is not None

    os.makedirs(save_dir, exist_ok=True)

    # --- Resume from checkpoint ---
    start_epoch = 0
    if resume and os.path.exists(save_path):
        ckpt = torch.load(save_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            try:
                scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            except (KeyError, TypeError):
                tqdm.write(
                    "Warning: scheduler state incompatible with current "
                    "scheduler type — skipping scheduler resume"
                )
        start_epoch = ckpt["epoch"] + 1
        best_f1 = ckpt.get("best_f1", 0.0)
        tqdm.write(
            f"Resumed from epoch {start_epoch} (best macro-F1={best_f1:.4f})"
        )

    train_loader = loaders["train"]
    val_loader = loaders["val"]

    # --- Mixed precision & gradient accumulation ---
    use_amp = device.startswith("cuda")
    scaler = GradScaler("cuda", enabled=use_amp)
    grad_accum_steps = train_cfg.get("grad_accum_steps", 1)

    for epoch in range(start_epoch, epochs):
        model.train()
        total_loss = 0.0
        optimizer.zero_grad()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}")

        for step, (embeddings, ec_labels, mask, structure, cofactor) in enumerate(pbar):
            embeddings = embeddings.to(device, non_blocking=True)
            ec_labels = ec_labels.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True).float()
            structure = structure.to(device, non_blocking=True).float()
            cofactor = cofactor.to(device, non_blocking=True).float()

            structure = structure.reshape(structure.size(0), structure.size(1), 5, 3)

            # Apply mixup augmentation
            if use_mixup and model.training:
                embeddings, structure, cofactor, targets_a, targets_b, lam = mixup_data(
                    embeddings, structure, cofactor, ec_labels, alpha=mixup_alpha_val,
                )
            else:
                targets_a, targets_b, lam = ec_labels, ec_labels, 1.0

            adj = get_adjacency_matrix(structure)

            with autocast(device_type="cuda", enabled=use_amp):
                output = model(embeddings, structure, adj, cofactor, mask.bool())

                if use_hier and isinstance(output, dict):
                    # Hierarchical loss
                    loss_a = hierarchical_ec_loss(
                        output, targets_a, ec_hierarchy, alpha=alpha, gamma=gamma,
                    )
                    if lam < 1.0:
                        loss_b = hierarchical_ec_loss(
                            output, targets_b, ec_hierarchy, alpha=alpha, gamma=gamma,
                        )
                        loss = lam * loss_a + (1 - lam) * loss_b
                    else:
                        loss = loss_a
                else:
                    logits = output if not isinstance(output, dict) else output["logits"]
                    if lam < 1.0:
                        loss = mixup_ec_focal_loss(
                            logits, targets_a, targets_b, lam,
                            alpha=alpha, gamma=gamma,
                            label_smoothing=label_smoothing,
                        )
                    else:
                        loss = ec_focal_loss(
                            logits, ec_labels, alpha=alpha, gamma=gamma,
                            label_smoothing=label_smoothing,
                        )
                loss = loss / grad_accum_steps

            scaler.scale(loss).backward()

            if (step + 1) % grad_accum_steps == 0 or (step + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            total_loss += loss.item() * grad_accum_steps
            pbar.set_postfix(loss=f"{loss.item() * grad_accum_steps:.4f}")

        avg_train_loss = total_loss / max(len(train_loader), 1)
        scheduler.step()

        # --- Validation ---
        avg_val_loss, val_metrics = validate(model, val_loader, device, num_ec_classes,
                                             use_amp=use_amp, label_smoothing=label_smoothing,
                                             alpha=alpha, gamma=gamma)

        # --- Logging ---
        writer.add_scalar("Loss/train", avg_train_loss, epoch)
        writer.add_scalar("Loss/val", avg_val_loss, epoch)
        writer.add_scalar("Metrics/f1_max", val_metrics["f1_max"], epoch)
        writer.add_scalar("Metrics/macro_f1", val_metrics["macro_f1"], epoch)
        writer.add_scalar("Metrics/accuracy", val_metrics["accuracy"], epoch)
        writer.add_scalar("LR", optimizer.param_groups[0]["lr"], epoch)

        print(
            f"\n>>> Epoch {epoch + 1} | "
            f"train_loss={avg_train_loss:.4f} | "
            f"val_loss={avg_val_loss:.4f} | "
            f"F1-max={val_metrics['f1_max']:.4f} | "
            f"macro-F1={val_metrics['macro_f1']:.4f} | "
            f"acc={val_metrics['accuracy']:.4f}\n",
            flush=True,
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


def pretrain_contrastive(config_path, device_override=None, seed_override=None,
                         split="mechsplit", variant="mechsplit_robust",
                         pretrain_epochs=20, proj_dim=128,
                         temp_start=0.1, temp_end=0.05):
    """Contrastive pre-training with phylogenetic hard negatives (rc-20260317).

    Pre-trains the encoder using supervised contrastive loss with temperature
    annealing and curriculum hard-negative scheduling. Saves the encoder
    weights (without projection head) for subsequent fine-tuning.

    Args:
        config_path: Path to enzymeforge_config.yaml.
        device_override: Optional device string.
        seed_override: Optional seed.
        split: Data split ("standard" or "mechsplit").
        variant: Model variant preset for the encoder.
        pretrain_epochs: Number of contrastive pre-training epochs.
        proj_dim: Contrastive projection dimension.
        temp_start: Starting contrastive temperature.
        temp_end: Ending contrastive temperature.

    Returns:
        Path to saved pre-trained encoder checkpoint.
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
    num_ec_classes = loaders.pop("num_ec_classes", model_cfg["num_ec_classes"])
    input_dim = loaders.pop("input_dim", seq_cfg["input_dim"])
    ec_hierarchy, ec_level_sizes = build_ec_hierarchy(config_path)

    # --- Model ---
    encoder = EnzymeForgePredictor(
        input_dim=input_dim,
        cofactor_dim=model_cfg.get("cofactor_dim", 21),
        num_ec_classes=num_ec_classes,
        variant=variant,
        ec_level_sizes=ec_level_sizes,
    ).to(device)

    embed_dim = encoder.embed_dim
    pretrainer = PhyloContrastivePretrainer(
        encoder, embed_dim=embed_dim, proj_dim=proj_dim,
        temp_start=temp_start, temp_end=temp_end,
    ).to(device)

    # --- Optimizer ---
    optimizer = torch.optim.AdamW(
        pretrainer.parameters(),
        lr=train_cfg["lr"],
        weight_decay=train_cfg.get("weight_decay", 1e-4),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=pretrain_epochs, eta_min=1e-6,
    )

    # --- TensorBoard ---
    seed_label = f"seed_{seed}"
    tb_base = log_cfg.get("tensorboard_dir", "runs/enzymeforge")
    tb_dir = os.path.join(tb_base, f"pretrain_{variant}_{split}", seed_label)
    writer = SummaryWriter(log_dir=tb_dir)

    # --- Save path ---
    save_base = ckpt_cfg.get("save_dir", "checkpoints/enzymeforge")
    save_dir = os.path.join(save_base, f"pretrain_{variant}", split, seed_label)
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "pretrained_encoder.pt")

    train_loader = loaders["train"]
    use_amp = device.startswith("cuda")
    scaler = GradScaler("cuda", enabled=use_amp)
    grad_clip = train_cfg.get("grad_clip", 1.0)

    best_loss = float("inf")

    for epoch in range(pretrain_epochs):
        pretrainer.train()
        total_loss = 0.0
        temperature = pretrainer.get_temperature(epoch, pretrain_epochs)
        hard_ratio = pretrainer.get_hard_negative_ratio(epoch, pretrain_epochs)

        pbar = tqdm(train_loader, desc=f"Pretrain {epoch + 1}/{pretrain_epochs}")
        for embeddings, ec_labels, mask, structure, cofactor in pbar:
            embeddings = embeddings.to(device, non_blocking=True)
            ec_labels = ec_labels.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True).float()
            structure = structure.to(device, non_blocking=True).float()
            cofactor = cofactor.to(device, non_blocking=True).float()
            structure = structure.reshape(structure.size(0), structure.size(1), 5, 3)
            adj = get_adjacency_matrix(structure)

            optimizer.zero_grad()
            with autocast(device_type="cuda", enabled=use_amp):
                projections = pretrainer(embeddings, structure, adj, cofactor, mask.bool())
                loss = supcon_loss(projections, ec_labels, temperature=temperature)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(pretrainer.parameters(), max_norm=grad_clip)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}", temp=f"{temperature:.3f}",
                             hard=f"{hard_ratio:.1f}")

        avg_loss = total_loss / max(len(train_loader), 1)
        scheduler.step()

        writer.add_scalar("Pretrain/loss", avg_loss, epoch)
        writer.add_scalar("Pretrain/temperature", temperature, epoch)
        writer.add_scalar("Pretrain/hard_ratio", hard_ratio, epoch)
        writer.add_scalar("Pretrain/lr", optimizer.param_groups[0]["lr"], epoch)

        print(
            f"\n>>> Pretrain Epoch {epoch + 1} | loss={avg_loss:.4f} | "
            f"temp={temperature:.3f} | hard_ratio={hard_ratio:.1f}\n",
            flush=True,
        )

        if avg_loss < best_loss:
            best_loss = avg_loss
            # Save only the encoder state (discard projection head)
            torch.save(
                {
                    "epoch": epoch,
                    "encoder_state_dict": pretrainer.encoder.state_dict(),
                    "best_loss": best_loss,
                    "variant": variant,
                    "config": config,
                },
                save_path,
            )
            tqdm.write(f"  -> Best pre-trained encoder saved (loss={best_loss:.4f})")

    writer.close()
    tqdm.write(f"Contrastive pre-training complete. Encoder saved to: {save_path}")
    return save_path


def train_gated_ensemble(config_path, checkpoint_path, device_override=None,
                         seed_override=None, split="standard", variant=None,
                         ensemble_epochs=10, gate_hidden_dim=64):
    """Train a GatedEnsembleClassifier on top of a trained model (rc-20260317).

    Loads a pre-trained EnzymeForgePredictor checkpoint, freezes it, and
    trains a lightweight gate that blends sequence-similarity scores with
    the neural model's predictions.

    Similarity logits are computed as cosine-similarity-based k-NN transfer
    from the training set embeddings (BLAST-like approach using ESM-C
    embeddings as a proxy for sequence similarity).

    Args:
        config_path: Path to enzymeforge_config.yaml.
        checkpoint_path: Path to a trained EnzymeForgePredictor checkpoint.
        device_override: Optional device string.
        seed_override: Optional seed.
        split: Data split.
        variant: Variant used to train the checkpoint.
        ensemble_epochs: Number of epochs to train the gate.
        gate_hidden_dim: Hidden dimension in gating network.

    Returns:
        Best macro-F1 achieved by the ensemble.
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
    num_ec_classes = loaders.pop("num_ec_classes", model_cfg["num_ec_classes"])
    input_dim = loaders.pop("input_dim", seq_cfg["input_dim"])
    ec_hierarchy, ec_level_sizes = build_ec_hierarchy(config_path)

    # --- Load trained model ---
    neural_model = EnzymeForgePredictor(
        input_dim=input_dim,
        cofactor_dim=model_cfg.get("cofactor_dim", 21),
        num_ec_classes=num_ec_classes,
        variant=variant,
        ec_level_sizes=ec_level_sizes,
    ).to(device)

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    neural_model.load_state_dict(ckpt["model_state_dict"])
    tqdm.write(f"Loaded neural model from {checkpoint_path}")

    # --- Build similarity index from training embeddings ---
    # Collect training set embeddings and labels for k-NN similarity baseline
    tqdm.write("Building similarity index from training set...")
    train_loader = loaders["train"]
    train_embeddings_list = []
    train_labels_list = []

    with torch.no_grad():
        for embeddings, ec_labels, mask, structure, cofactor in train_loader:
            # Mean-pool embeddings for per-protein representation
            mask_float = mask.float().unsqueeze(-1)
            pooled = (embeddings * mask_float).sum(dim=1) / mask_float.sum(dim=1).clamp(min=1)
            train_embeddings_list.append(pooled)
            train_labels_list.append(ec_labels)

    train_embs = torch.cat(train_embeddings_list, dim=0)  # [N_train, D]
    train_labels = torch.cat(train_labels_list, dim=0)     # [N_train]
    # Normalize for cosine similarity
    train_embs_norm = torch.nn.functional.normalize(train_embs, dim=-1).to(device)

    # Build label-to-logits mapping: for each training label, accumulate
    # a prototype embedding for k-NN transfer
    train_labels_device = train_labels.to(device)

    def compute_similarity_logits(batch_embeddings, batch_mask, k=5):
        """Compute k-NN similarity-based logits for a batch."""
        mask_float = batch_mask.float().unsqueeze(-1)
        pooled = (batch_embeddings * mask_float).sum(dim=1) / mask_float.sum(dim=1).clamp(min=1)
        pooled_norm = torch.nn.functional.normalize(pooled, dim=-1)

        # Cosine similarity to all training samples
        sim = torch.mm(pooled_norm, train_embs_norm.t())  # [B, N_train]

        # Top-k neighbors
        topk_sim, topk_idx = sim.topk(k, dim=-1)  # [B, k]
        topk_labels = train_labels_device[topk_idx]  # [B, k]

        # Weighted vote: accumulate similarity-weighted scores per class
        logits = torch.zeros(pooled.size(0), num_ec_classes, device=pooled.device)
        topk_weights = torch.softmax(topk_sim, dim=-1)  # [B, k]
        for i in range(k):
            logits.scatter_add_(
                1,
                topk_labels[:, i:i+1],
                topk_weights[:, i:i+1],
            )
        return logits

    # --- Ensemble model ---
    ensemble = GatedEnsembleClassifier(
        neural_model, num_ec_classes=num_ec_classes,
        gate_hidden_dim=gate_hidden_dim, freeze_neural=True,
    ).to(device)

    # Only train gate parameters
    gate_params = [p for p in ensemble.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(gate_params, lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=ensemble_epochs, eta_min=1e-5,
    )

    # --- TensorBoard ---
    seed_label = f"seed_{seed}"
    tb_base = log_cfg.get("tensorboard_dir", "runs/enzymeforge")
    tb_dir = os.path.join(tb_base, f"ensemble_{variant}_{split}", seed_label)
    writer = SummaryWriter(log_dir=tb_dir)

    # --- Save path ---
    save_base = ckpt_cfg.get("save_dir", "checkpoints/enzymeforge")
    save_dir = os.path.join(save_base, f"ensemble_{variant}", split, seed_label)
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "best.pt")

    val_loader = loaders["val"]
    use_amp = device.startswith("cuda")
    grad_clip = train_cfg.get("grad_clip", 1.0)
    alpha = train_cfg.get("focal_loss_alpha", 0.25)
    gamma = train_cfg.get("focal_loss_gamma", 2.0)
    best_f1 = 0.0
    patience_counter = 0
    patience = 5

    for epoch in range(ensemble_epochs):
        ensemble.train()
        total_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Ensemble {epoch + 1}/{ensemble_epochs}")

        for embeddings, ec_labels, mask, structure, cofactor in pbar:
            embeddings = embeddings.to(device, non_blocking=True)
            ec_labels = ec_labels.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True).float()
            structure = structure.to(device, non_blocking=True).float()
            cofactor = cofactor.to(device, non_blocking=True).float()
            structure = structure.reshape(structure.size(0), structure.size(1), 5, 3)
            adj = get_adjacency_matrix(structure)

            # Compute similarity logits (detached, no grad)
            with torch.no_grad():
                sim_logits = compute_similarity_logits(embeddings, mask)

            optimizer.zero_grad()
            with autocast(device_type="cuda", enabled=use_amp):
                # Ensemble forward: blends sim_logits with neural model
                log_probs = ensemble(
                    sim_logits, embeddings, structure, adj, cofactor, mask=mask.bool(),
                )
                # NLL loss on log-probabilities
                loss = torch.nn.functional.nll_loss(log_probs, ec_labels)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(gate_params, max_norm=grad_clip)
            optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg_train_loss = total_loss / max(len(train_loader), 1)
        scheduler.step()

        # --- Validation ---
        ensemble.eval()
        all_logits = []
        all_targets = []
        val_loss = 0.0

        with torch.no_grad():
            for embeddings, ec_labels, mask, structure, cofactor in val_loader:
                embeddings = embeddings.to(device, non_blocking=True)
                ec_labels = ec_labels.to(device, non_blocking=True)
                mask = mask.to(device, non_blocking=True).float()
                structure = structure.to(device, non_blocking=True).float()
                cofactor = cofactor.to(device, non_blocking=True).float()
                structure = structure.reshape(structure.size(0), structure.size(1), 5, 3)
                adj = get_adjacency_matrix(structure)

                sim_logits = compute_similarity_logits(embeddings, mask)
                log_probs = ensemble(
                    sim_logits, embeddings, structure, adj, cofactor, mask=mask.bool(),
                )
                loss = torch.nn.functional.nll_loss(log_probs, ec_labels)
                val_loss += loss.item()

                # Convert log-probs to logits for metrics
                all_logits.append(log_probs.float().cpu())
                all_targets.append(ec_labels.cpu())

        avg_val_loss = val_loss / max(len(val_loader), 1)
        val_metrics = compute_metrics(torch.cat(all_logits), torch.cat(all_targets), num_ec_classes)

        writer.add_scalar("Loss/train", avg_train_loss, epoch)
        writer.add_scalar("Loss/val", avg_val_loss, epoch)
        writer.add_scalar("Metrics/macro_f1", val_metrics["macro_f1"], epoch)
        writer.add_scalar("Metrics/accuracy", val_metrics["accuracy"], epoch)

        print(
            f"\n>>> Ensemble Epoch {epoch + 1} | "
            f"train_loss={avg_train_loss:.4f} | "
            f"val_loss={avg_val_loss:.4f} | "
            f"macro-F1={val_metrics['macro_f1']:.4f} | "
            f"acc={val_metrics['accuracy']:.4f}\n",
            flush=True,
        )

        current_f1 = val_metrics["macro_f1"]
        if current_f1 > best_f1:
            best_f1 = current_f1
            patience_counter = 0
            torch.save(
                {
                    "epoch": epoch,
                    "ensemble_state_dict": ensemble.state_dict(),
                    "neural_checkpoint": checkpoint_path,
                    "best_f1": best_f1,
                    "variant": variant,
                    "config": config,
                },
                save_path,
            )
            tqdm.write(f"  -> Best ensemble saved (macro-F1={best_f1:.4f})")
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
        choices=["standard", "mechsplit", "matched_freq"],
        help="Data split: 'standard' (CLEAN), 'mechsplit', or 'matched_freq'",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default=None,
        choices=[
            "baseline", "enzymeforge", "enhanced",
            "enzymeforge_v2", "enzymeforge_v2_full",
            "enzymeforge_v3_crossattn", "enzymeforge_v3_film", "enzymeforge_v3_full",
            "enzymeforge_v4", "enzymeforge_v4_lite",
            "seq_only", "cofactor_only", "seq_cofactor_only",
            "binary_cofactor", "mechsplit_robust", "mechsplit_robust_binary",
        ],
        help="Model variant preset (see VARIANT_PRESETS in enzymeforge.py)",
    )
    parser.add_argument(
        "--pretrain",
        type=str,
        default=None,
        choices=["contrastive"],
        help="Pre-training mode: 'contrastive' for SupCon with curriculum "
             "hard negatives. After pre-training, runs standard fine-tuning "
             "from the pre-trained encoder weights.",
    )
    parser.add_argument(
        "--pretrain-epochs",
        type=int,
        default=20,
        help="Number of contrastive pre-training epochs (default: 20)",
    )
    parser.add_argument(
        "--ensemble",
        type=str,
        default=None,
        choices=["gated"],
        help="Ensemble mode: 'gated' trains a learned gate blending "
             "similarity-based scores with neural model predictions. "
             "Requires --checkpoint.",
    )
    parser.add_argument(
        "--ensemble-epochs",
        type=int,
        default=10,
        help="Number of ensemble training epochs (default: 10)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to a trained model checkpoint (required for --ensemble)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.pretrain == "contrastive":
        # Phase 1: contrastive pre-training
        pretrain_path = pretrain_contrastive(
            args.config,
            device_override=args.device,
            seed_override=args.seed,
            split=args.split,
            variant=args.variant or "mechsplit_robust",
            pretrain_epochs=args.pretrain_epochs,
        )
        # Phase 2: fine-tune from pre-trained encoder
        tqdm.write(f"\n{'='*60}")
        tqdm.write("Starting fine-tuning from pre-trained encoder...")
        tqdm.write(f"{'='*60}\n")

        # Load the pre-trained encoder weights into the training function
        # by temporarily saving config override
        best = train(
            args.config,
            device_override=args.device,
            seed_override=args.seed,
            resume=False,
            split=args.split,
            variant=args.variant or "mechsplit_robust",
            pretrained_encoder_path=pretrain_path,
        )
        tqdm.write(f"Fine-tuning complete. Best macro-F1: {best:.4f}")

    elif args.ensemble == "gated":
        if args.checkpoint is None:
            raise ValueError("--checkpoint is required for --ensemble gated")
        best = train_gated_ensemble(
            args.config,
            checkpoint_path=args.checkpoint,
            device_override=args.device,
            seed_override=args.seed,
            split=args.split,
            variant=args.variant,
            ensemble_epochs=args.ensemble_epochs,
        )
        tqdm.write(f"Ensemble training complete. Best macro-F1: {best:.4f}")

    else:
        # Standard training
        best = train(
            args.config,
            device_override=args.device,
            seed_override=args.seed,
            resume=args.resume,
            split=args.split,
            variant=args.variant,
        )
        tqdm.write(f"Training complete. Best macro-F1: {best:.4f}")
