"""V2 training script for EnzymeForge with active site features.

Reuses enzymeforge's training utilities (losses, metrics, adjacency)
but uses v2 data loader and v2 model from new_enzyme_function_prediction/.

Usage (from EnzymeML root):
    python -m new_enzyme_function_prediction.train.train_v2 \
        --config enzymeforge/configs/enzymeforge_config.yaml \
        --variant active_site --split standard --device cuda:0

    # Autoregressive head (append _ar to any variant):
    python -m new_enzyme_function_prediction.train.train_v2 \
        --config enzymeforge/configs/enzymeforge_config.yaml \
        --variant active_site_mechsplit_ar --split mechsplit_expanded --device cuda:0
"""

import argparse
import collections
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

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from new_enzyme_function_prediction.train.data_loader_v2 import (
    create_dataloaders_v2, collate_fn_v2,
)
from new_enzyme_function_prediction.models.predictor_v2 import (
    EnzymeForgeV2Predictor, V2_VARIANT_PRESETS, _resolve_v2_variant,
)
from enzymeforge.train.losses import ec_focal_loss, autoregressive_ec_loss
from enzymeforge.train.train_enzymeforge import (
    compute_metrics, compute_class_weights, set_seed, load_config,
    build_ec_tree,
)
from enzymeforge.utils.features_extractors import get_adjacency_matrix

logger = logging.getLogger(__name__)

ACTIVE_SITE_PATH = "new_enzyme_function_prediction/data/active_site_features.pkl"


def _forward_step(model, embeddings, structure, adj, cofactor, mask,
                  active_site, ec_labels, use_ar):
    """Single forward pass, returns (output, logits_for_metrics)."""
    if use_ar:
        output = model(embeddings, structure, adj, cofactor,
                       mask.bool(), active_site_feats=active_site,
                       target_ec=ec_labels if model.training else None)
        # For metrics: use local flow L4 logits
        logits = output["logits"] if isinstance(output, dict) else output
    else:
        output = model(embeddings, structure, adj, cofactor,
                       mask.bool(), active_site_feats=active_site)
        logits = output
    return output, logits


def _compute_loss(output, ec_labels, use_ar, ar_full_to_levels,
                  alpha, gamma, class_weights,
                  ar_global_weight, ar_level_weights):
    """Compute loss for flat or AR mode."""
    if use_ar and isinstance(output, dict):
        return autoregressive_ec_loss(
            output, ec_labels, ar_full_to_levels,
            level_weights=ar_level_weights,
            alpha=alpha, gamma=gamma,
            class_weights=class_weights,
            global_weight=ar_global_weight,
        )
    else:
        logits = output if not isinstance(output, dict) else output["logits"]
        return ec_focal_loss(logits, ec_labels, alpha=alpha, gamma=gamma,
                             class_weights=class_weights)


def validate_v2(model, val_loader, device, num_classes, use_amp=False,
                alpha=0.25, gamma=2.0, class_weights=None,
                use_ar=False, ar_full_to_levels=None,
                ar_global_weight=0.6, ar_level_weights=(0.25, 0.25, 0.25, 0.25)):
    """Run validation with 6-tuple batches."""
    model.eval()
    total_loss = 0.0
    all_logits = []
    all_targets = []

    with torch.no_grad():
        for embeddings, ec_labels, mask, structure, cofactor, active_site in val_loader:
            embeddings = embeddings.to(device, non_blocking=True)
            ec_labels = ec_labels.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True).float()
            structure = structure.to(device, non_blocking=True).float()
            cofactor = cofactor.to(device, non_blocking=True).float()
            active_site = active_site.to(device, non_blocking=True).float()

            structure = structure.reshape(structure.size(0), structure.size(1), 5, 3)
            adj = get_adjacency_matrix(structure)

            with autocast(device_type="cuda", enabled=use_amp):
                output, logits = _forward_step(
                    model, embeddings, structure, adj, cofactor, mask,
                    active_site, ec_labels, use_ar)
                loss = _compute_loss(
                    output, ec_labels, use_ar, ar_full_to_levels,
                    alpha, gamma, class_weights,
                    ar_global_weight, ar_level_weights)

            total_loss += loss.item()
            all_logits.append(logits.float().cpu())
            all_targets.append(ec_labels.cpu())

    avg_loss = total_loss / max(len(val_loader), 1)
    all_logits_cat = torch.cat(all_logits)
    all_targets_cat = torch.cat(all_targets)

    # Debug: prediction distribution
    preds = all_logits_cat.argmax(dim=-1)
    unique_preds = preds.unique()
    unique_targets = all_targets_cat.unique()
    tqdm.write(f"  [DEBUG] unique preds: {len(unique_preds)}, unique targets: {len(unique_targets)}, "
               f"top-5 pred classes: {preds.bincount().topk(min(5, len(preds.bincount()))).indices.tolist()}, "
               f"logit range: [{all_logits_cat.min().item():.2f}, {all_logits_cat.max().item():.2f}]")

    metrics = compute_metrics(all_logits_cat, all_targets_cat, num_classes)
    return avg_loss, metrics


def train_v2(config_path, variant="active_site", split="standard",
             device_override=None, seed_override=None,
             active_site_path=ACTIVE_SITE_PATH):
    """Train V2 model with active site features."""
    config = load_config(config_path)
    train_cfg = config["train"]
    model_cfg = config.get("model", {})

    device = device_override or config.get("device", "cpu")
    seed = seed_override if seed_override is not None else train_cfg.get("seed", 42)
    set_seed(seed)

    # --- Resolve variant (check _ar suffix) ---
    _, is_ar = _resolve_v2_variant(variant)

    # --- Data (v2 with active site features) ---
    loaders = create_dataloaders_v2(config_path, split=split,
                                    active_site_path=active_site_path)
    num_ec_classes = loaders.pop("num_ec_classes")
    input_dim = loaders.pop("input_dim")

    torch.set_float32_matmul_precision("high")

    # --- EC Tree (for autoregressive head) ---
    ec_tree, ec_level_sizes = None, None
    ar_full_to_levels = None
    if is_ar:
        ec_tree, ec_level_sizes = build_ec_tree(config_path)
        if ec_tree is None:
            raise RuntimeError(
                "Cannot use _ar variant: build_ec_tree returned None. "
                "Check that ec_mapping.pkl exists in processed data dir.")

    # --- Model (v2) ---
    model = EnzymeForgeV2Predictor(
        input_dim=input_dim,
        num_ec_classes=num_ec_classes,
        variant=variant,
        ec_level_sizes=ec_level_sizes,
        ec_tree=ec_tree,
    ).to(device)

    if is_ar:
        ar_full_to_levels = model.autoregressive_head_module.full_to_levels

    num_params = sum(p.numel() for p in model.parameters())
    head_type = "autoregressive" if is_ar else "cosine/flat"
    tqdm.write(f"V2 model: variant={variant}, head={head_type}, params={num_params:,}, "
               f"split={split}, device={device}")
    if is_ar and ec_level_sizes is not None:
        tqdm.write(f"  EC levels: {ec_level_sizes}")

    # --- Optimizer & Scheduler ---
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg["lr"],
        weight_decay=train_cfg.get("weight_decay", 1e-4),
    )
    warmup_epochs = config.get("scheduler", {}).get("warmup_epochs", 3)
    cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(train_cfg["epochs"] - warmup_epochs, 1),
        eta_min=config.get("scheduler", {}).get("min_lr", 1e-6),
    )
    if warmup_epochs > 0:
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=1e-2, total_iters=warmup_epochs,
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[warmup_epochs],
        )
    else:
        scheduler = cosine_scheduler

    # --- TensorBoard (v2 logs separate from v1) ---
    tb_dir = os.path.join("new_enzyme_function_prediction", "runs",
                          f"{variant}_{split}", f"seed_{seed}")
    writer = SummaryWriter(log_dir=tb_dir)

    # --- Training state (checkpoints under new_enzyme_function_prediction/) ---
    best_f1 = 0.0
    patience_counter = 0
    start_epoch = 0
    patience = train_cfg.get("patience", 12 if is_ar else 5)
    save_dir = os.path.join("new_enzyme_function_prediction", "checkpoints",
                            variant, split, f"seed_{seed}")
    save_path = os.path.join(save_dir, "best.pt")
    last_path = os.path.join(save_dir, "last.pt")
    os.makedirs(save_dir, exist_ok=True)

    # --- Resume from last checkpoint if available ---
    if os.path.exists(last_path):
        ckpt = torch.load(last_path, map_location=device, weights_only=False)
        try:
            model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            start_epoch = ckpt["epoch"] + 1
            best_f1 = ckpt.get("best_f1", 0.0)
            patience_counter = ckpt.get("patience_counter", 0)
            tqdm.write(f"Resumed from epoch {start_epoch} (best_f1={best_f1:.4f})")
        except (RuntimeError, KeyError) as e:
            tqdm.write(f"WARNING: Checkpoint incompatible ({e}), training from scratch.")
            os.remove(last_path)
            if os.path.exists(save_path):
                os.remove(save_path)

    grad_clip = train_cfg.get("grad_clip", 1.0)
    epochs = train_cfg["epochs"]
    alpha = train_cfg.get("focal_loss_alpha", 0.25)
    gamma = train_cfg.get("focal_loss_gamma", 2.0)
    # MechSplit has heavier tail distribution; GOBoost (Bioinformatics 2025)
    # shows higher gamma improves tail-class F1 by up to 35%.
    if "mechsplit" in split:
        gamma = max(gamma, 3.0)

    # AR loss config
    ar_global_weight = train_cfg.get("ar_global_weight", 0.6)
    ar_level_weights = tuple(train_cfg.get("ar_level_weights", [0.25, 0.25, 0.25, 0.25]))

    train_loader = loaders["train"]
    val_loader = loaders["val"]

    # --- Class weights ---
    tqdm.write("Computing class weights...")
    counts = collections.Counter()
    dataset = train_loader.dataset
    if hasattr(dataset, 'indices'):
        underlying = dataset.dataset
        base_items = underlying.base.items
        for idx in dataset.indices:
            ec_label = base_items[idx][1][1]
            counts[ec_label] += 1
    else:
        base_items = dataset.base.items if hasattr(dataset, 'base') else None
        if base_items is not None:
            for i in range(len(dataset)):
                ec_label = base_items[i][1][1]
                counts[ec_label] += 1
        else:
            for i in range(len(dataset)):
                _, ec_label, _, _, _, _ = dataset[i]
                counts[ec_label.item()] += 1
    class_weights = torch.zeros(num_ec_classes, dtype=torch.float32)
    beta = 0.9999
    for cls_idx in range(num_ec_classes):
        n = counts.get(cls_idx, 0)
        if n > 0:
            effective_num = (1.0 - beta ** n) / (1.0 - beta)
            class_weights[cls_idx] = 1.0 / effective_num
    # Normalize over observed classes; give unseen classes a small weight
    # so they still receive gradients (prevents mode collapse).
    seen_mask = class_weights > 0
    if seen_mask.any():
        mean_w = class_weights[seen_mask].mean()
        class_weights[seen_mask] = class_weights[seen_mask] / mean_w
        class_weights[~seen_mask] = 1.0
    class_weights = class_weights.to(device)

    # --- Mixed precision ---
    use_amp = device.startswith("cuda")
    scaler = GradScaler("cuda", enabled=use_amp)
    grad_accum_steps = train_cfg.get("grad_accum_steps", 1)

    if is_ar:
        tqdm.write(f"AR config: global_weight={ar_global_weight}, "
                   f"level_weights={ar_level_weights}, gamma={gamma}")

    # --- Training loop ---
    for epoch in range(start_epoch, epochs):
        model.train()
        total_loss = 0.0
        optimizer.zero_grad()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}")

        for step, (embeddings, ec_labels, mask, structure, cofactor, active_site) in enumerate(pbar):
            embeddings = embeddings.to(device, non_blocking=True)
            ec_labels = ec_labels.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True).float()
            structure = structure.to(device, non_blocking=True).float()
            cofactor = cofactor.to(device, non_blocking=True).float()
            active_site = active_site.to(device, non_blocking=True).float()

            structure = structure.reshape(structure.size(0), structure.size(1), 5, 3)
            adj = get_adjacency_matrix(structure)

            with autocast(device_type="cuda", enabled=use_amp):
                output, _ = _forward_step(
                    model, embeddings, structure, adj, cofactor, mask,
                    active_site, ec_labels, is_ar)
                loss = _compute_loss(
                    output, ec_labels, is_ar, ar_full_to_levels,
                    alpha, gamma, class_weights,
                    ar_global_weight, ar_level_weights)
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

        scheduler.step()
        avg_train_loss = total_loss / max(len(train_loader), 1)

        # Validate
        avg_val_loss, metrics = validate_v2(
            model, val_loader, device, num_ec_classes,
            use_amp=use_amp, alpha=alpha, gamma=gamma,
            class_weights=class_weights,
            use_ar=is_ar, ar_full_to_levels=ar_full_to_levels,
            ar_global_weight=ar_global_weight,
            ar_level_weights=ar_level_weights,
        )

        # Log
        writer.add_scalar("loss/train", avg_train_loss, epoch)
        writer.add_scalar("loss/val", avg_val_loss, epoch)
        for k, v in metrics.items():
            writer.add_scalar(f"metrics/{k}", v, epoch)
        writer.add_scalar("lr", optimizer.param_groups[0]["lr"], epoch)

        macro_f1 = metrics["macro_f1"]
        f1_max = metrics["f1_max"]
        acc = metrics["accuracy"]

        tqdm.write(
            f"Epoch {epoch + 1} | train_loss={avg_train_loss:.4f} | "
            f"val_loss={avg_val_loss:.4f} | macro-F1={macro_f1:.4f} | "
            f"F1-max={f1_max:.4f} | acc={acc:.4f}"
        )

        # Early stopping on macro-F1
        if macro_f1 > best_f1:
            best_f1 = macro_f1
            patience_counter = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_f1": best_f1,
                "metrics": metrics,
                "variant": variant,
                "split": split,
            }, save_path)
            tqdm.write(f"  -> New best macro-F1: {best_f1:.4f} (saved to {save_path})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                tqdm.write(f"Early stopping at epoch {epoch + 1} (patience={patience})")
                break

        # Always save last checkpoint for resuming
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_f1": best_f1,
            "patience_counter": patience_counter,
            "variant": variant,
            "split": split,
        }, last_path)

    writer.close()

    # --- Stage 2: Classifier retraining with class-balanced sampling ---
    # Kang et al., ICLR 2020: "Decoupling Representation and Classifier"
    # Freeze backbone, retrain only classifier with class-balanced sampling.
    # For AR mode, retrain all head modules (local + global heads).
    stage2_epochs = train_cfg.get("stage2_epochs", 5)
    if stage2_epochs > 0:
        tqdm.write(f"\n=== Stage 2: Classifier retraining ({stage2_epochs} epochs) ===")

        # Reload best checkpoint from stage 1
        if os.path.exists(save_path):
            ckpt = torch.load(save_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])

        # Freeze everything except classifier head(s)
        classifier_keywords = ["ec_classifier", "cosine_head",
                               "autoregressive_head_module"]
        for name, param in model.named_parameters():
            if any(kw in name for kw in classifier_keywords):
                param.requires_grad = True
            else:
                param.requires_grad = False

        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in model.parameters())
        tqdm.write(f"  Trainable: {trainable:,} / {total_params:,} params")

        # Class-balanced sampler
        dataset = train_loader.dataset
        sample_weights = torch.ones(len(dataset))
        label_counts = collections.Counter()

        if hasattr(dataset, 'indices'):
            underlying = dataset.dataset
            base_items = underlying.base.items
            for i, idx in enumerate(dataset.indices):
                ec_label = base_items[idx][1][1]
                label_counts[ec_label] += 1
            for i, idx in enumerate(dataset.indices):
                ec_label = base_items[idx][1][1]
                sample_weights[i] = 1.0 / label_counts[ec_label]
        else:
            base_items = dataset.base.items if hasattr(dataset, 'base') else None
            if base_items is not None:
                for i in range(len(dataset)):
                    ec_label = base_items[i][1][1]
                    label_counts[ec_label] += 1
                for i in range(len(dataset)):
                    ec_label = base_items[i][1][1]
                    sample_weights[i] = 1.0 / label_counts[ec_label]
            else:
                for i in range(len(dataset)):
                    _, ec_label, _, _, _, _ = dataset[i]
                    label_counts[ec_label.item()] += 1
                for i in range(len(dataset)):
                    _, ec_label, _, _, _, _ = dataset[i]
                    sample_weights[i] = 1.0 / label_counts[ec_label.item()]

        balanced_sampler = torch.utils.data.WeightedRandomSampler(
            sample_weights, num_samples=len(dataset), replacement=True,
        )
        balanced_loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=train_cfg["batch_size"],
            sampler=balanced_sampler,
            num_workers=train_cfg.get("num_workers", 0),
            collate_fn=collate_fn_v2,
            pin_memory=True,
        )

        stage2_lr = train_cfg["lr"] * 0.1
        stage2_optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=stage2_lr, weight_decay=train_cfg.get("weight_decay", 1e-4),
        )

        for s2_epoch in range(stage2_epochs):
            model.train()
            s2_loss = 0.0
            pbar = tqdm(balanced_loader, desc=f"Stage2 {s2_epoch + 1}/{stage2_epochs}")
            for embeddings, ec_labels, mask, structure, cofactor, active_site in pbar:
                embeddings = embeddings.to(device, non_blocking=True)
                ec_labels = ec_labels.to(device, non_blocking=True)
                mask = mask.to(device, non_blocking=True).float()
                structure = structure.to(device, non_blocking=True).float()
                cofactor = cofactor.to(device, non_blocking=True).float()
                active_site = active_site.to(device, non_blocking=True).float()

                structure = structure.reshape(structure.size(0), structure.size(1), 5, 3)
                adj = get_adjacency_matrix(structure)

                with autocast(device_type="cuda", enabled=use_amp):
                    output, _ = _forward_step(
                        model, embeddings, structure, adj, cofactor, mask,
                        active_site, ec_labels, is_ar)
                    loss = _compute_loss(
                        output, ec_labels, is_ar, ar_full_to_levels,
                        alpha, gamma, class_weights,
                        ar_global_weight, ar_level_weights)

                stage2_optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(stage2_optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                scaler.step(stage2_optimizer)
                scaler.update()
                s2_loss += loss.item()
                pbar.set_postfix(loss=f"{loss.item():.4f}")

            avg_s2_val_loss, s2_metrics = validate_v2(
                model, val_loader, device, num_ec_classes,
                use_amp=use_amp, alpha=alpha, gamma=gamma,
                class_weights=class_weights,
                use_ar=is_ar, ar_full_to_levels=ar_full_to_levels,
                ar_global_weight=ar_global_weight,
                ar_level_weights=ar_level_weights,
            )
            tqdm.write(
                f"Stage2 Epoch {s2_epoch + 1} | "
                f"val_loss={avg_s2_val_loss:.4f} | "
                f"macro-F1={s2_metrics['macro_f1']:.4f} | "
                f"acc={s2_metrics['accuracy']:.4f}"
            )

            if s2_metrics["macro_f1"] > best_f1:
                best_f1 = s2_metrics["macro_f1"]
                torch.save({
                    "epoch": epochs + s2_epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": stage2_optimizer.state_dict(),
                    "best_f1": best_f1,
                    "metrics": s2_metrics,
                    "variant": variant,
                    "split": split,
                    "stage": 2,
                }, save_path)
                tqdm.write(f"  -> Stage2 best model saved (macro-F1={best_f1:.4f})")

        # Unfreeze all params
        for param in model.parameters():
            param.requires_grad = True

    # --- Final test evaluation ---
    test_loader = loaders["test"]
    if os.path.exists(save_path):
        ckpt = torch.load(save_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
    test_loss, test_metrics = validate_v2(
        model, test_loader, device, num_ec_classes,
        use_amp=use_amp, alpha=alpha, gamma=gamma,
        use_ar=is_ar, ar_full_to_levels=ar_full_to_levels,
        ar_global_weight=ar_global_weight,
        ar_level_weights=ar_level_weights,
    )
    tqdm.write(f"\n{'='*60}")
    tqdm.write(f"TEST RESULTS (v2_{variant}, {split})")
    tqdm.write(f"{'='*60}")
    for k, v in test_metrics.items():
        tqdm.write(f"  {k}: {v:.4f}")
    tqdm.write(f"{'='*60}\n")

    return test_metrics


def main():
    parser = argparse.ArgumentParser(description="EnzymeForge V2 Training")
    parser.add_argument("--config", type=str, required=True,
                        help="Path to enzymeforge_config.yaml")
    parser.add_argument("--variant", type=str, default="active_site",
                        help="V2 model variant (append '_ar' for autoregressive head)")
    parser.add_argument("--split", type=str, default="standard",
                        choices=["standard", "mechsplit", "mechsplit_expanded"],
                        help="Data split")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--active-site-path", type=str, default=ACTIVE_SITE_PATH,
                        help="Path to active_site_features.pkl (relative to project root)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(name)s - %(message)s")

    train_v2(
        config_path=args.config,
        variant=args.variant,
        split=args.split,
        device_override=args.device,
        seed_override=args.seed,
        active_site_path=args.active_site_path,
    )


if __name__ == "__main__":
    main()
