"""Training script for 3Di and homolog experiments (exp 5-8).

Usage (from EnzymeML root):
    # Exp 5: 3Di, standard split
    python -m new_enzyme_function_prediction.train.train_3di_homolog \
        --config enzymeforge/configs/enzymeforge_config.yaml \
        --variant threedi_ar --split standard --device cuda:0

    # Exp 6: 3Di, MechSplit
    python -m new_enzyme_function_prediction.train.train_3di_homolog \
        --config enzymeforge/configs/enzymeforge_config.yaml \
        --variant threedi_ar --split mechsplit_expanded --device cuda:0

    # Exp 7: Homolog, standard
    python -m new_enzyme_function_prediction.train.train_3di_homolog \
        --config enzymeforge/configs/enzymeforge_config.yaml \
        --variant homolog_ar --split standard --device cuda:0

    # Exp 8: Homolog, MechSplit
    python -m new_enzyme_function_prediction.train.train_3di_homolog \
        --config enzymeforge/configs/enzymeforge_config.yaml \
        --variant homolog_ar --split mechsplit_expanded --device cuda:0
"""

import argparse
import collections
import logging
import os
import sys

import torch
try:
    from torch.amp import GradScaler, autocast
except ImportError:
    from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from new_enzyme_function_prediction.train.data_loader_3di_homolog import (
    create_dataloaders_3di_homolog, collate_fn_3di_homolog,
)
from new_enzyme_function_prediction.models.predictor_3di_homolog import (
    ExpPredictor, EXP_VARIANT_PRESETS, _resolve_exp_variant,
)
from enzymeforge.train.losses import ec_focal_loss, autoregressive_ec_loss
from enzymeforge.train.train_enzymeforge import (
    compute_metrics, set_seed, load_config, build_ec_tree,
)
from enzymeforge.utils.features_extractors import get_adjacency_matrix

logger = logging.getLogger(__name__)

THREEDI_PATH = "new_enzyme_function_prediction/data/3di/all_3di_tokens.pkl"
HOMOLOG_PATH = "new_enzyme_function_prediction/data/homologs/homolog_ec_histograms.pkl"


def _forward_step(model, embeddings, structure, adj, cofactor, mask,
                  threedi, homolog, ec_labels, use_ar):
    """Single forward pass."""
    kwargs = dict(
        threedi_tokens=threedi,
        homolog_hist=homolog,
    )
    if use_ar:
        output = model(embeddings, structure, adj, cofactor, mask.bool(),
                       target_ec=ec_labels if model.training else None, **kwargs)
        logits = output["logits"] if isinstance(output, dict) else output
    else:
        output = model(embeddings, structure, adj, cofactor, mask.bool(), **kwargs)
        logits = output
    return output, logits


def _compute_loss(output, ec_labels, use_ar, ar_full_to_levels,
                  alpha, gamma, class_weights,
                  ar_global_weight, ar_level_weights):
    if use_ar and isinstance(output, dict):
        return autoregressive_ec_loss(
            output, ec_labels, ar_full_to_levels,
            level_weights=ar_level_weights,
            alpha=alpha, gamma=gamma,
            class_weights=class_weights,
            global_weight=ar_global_weight)
    else:
        logits = output if not isinstance(output, dict) else output["logits"]
        return ec_focal_loss(logits, ec_labels, alpha=alpha, gamma=gamma,
                             class_weights=class_weights)


def validate(model, val_loader, device, num_classes, use_amp=False,
             alpha=0.25, gamma=2.0, class_weights=None,
             use_ar=False, ar_full_to_levels=None,
             ar_global_weight=0.6, ar_level_weights=(0.25, 0.25, 0.25, 0.25)):
    model.eval()
    total_loss = 0.0
    all_logits, all_targets = [], []

    with torch.no_grad():
        for batch in val_loader:
            embeddings, ec_labels, mask, structure, cofactor, threedi, homolog = batch
            embeddings = embeddings.to(device, non_blocking=True)
            ec_labels = ec_labels.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True).float()
            structure = structure.to(device, non_blocking=True).float()
            cofactor = cofactor.to(device, non_blocking=True).float()
            threedi = threedi.to(device, non_blocking=True)
            homolog = homolog.to(device, non_blocking=True).float()

            structure = structure.reshape(structure.size(0), structure.size(1), 5, 3)
            adj = get_adjacency_matrix(structure)

            with autocast(device_type="cuda", enabled=use_amp):
                output, logits = _forward_step(
                    model, embeddings, structure, adj, cofactor, mask,
                    threedi, homolog, ec_labels, use_ar)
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

    preds = all_logits_cat.argmax(dim=-1)
    tqdm.write(f"  [DEBUG] unique preds: {len(preds.unique())}, "
               f"unique targets: {len(all_targets_cat.unique())}, "
               f"logit range: [{all_logits_cat.min().item():.2f}, {all_logits_cat.max().item():.2f}]")

    metrics = compute_metrics(all_logits_cat, all_targets_cat, num_classes)
    return avg_loss, metrics


def train(config_path, variant="threedi_ar", split="standard",
          device_override=None, seed_override=None):
    config = load_config(config_path)
    train_cfg = config["train"]

    device = device_override or config.get("device", "cpu")
    seed = seed_override if seed_override is not None else train_cfg.get("seed", 42)
    set_seed(seed)

    _, is_ar = _resolve_exp_variant(variant)

    # Determine which feature files to load based on variant
    preset, _ = _resolve_exp_variant(variant)
    threedi_path = THREEDI_PATH if preset.get("use_3di") else None
    homolog_path = HOMOLOG_PATH if preset.get("use_homolog") else None

    loaders = create_dataloaders_3di_homolog(
        config_path, split=split,
        threedi_path=threedi_path, homolog_path=homolog_path)
    num_ec_classes = loaders.pop("num_ec_classes")
    input_dim = loaders.pop("input_dim")

    torch.set_float32_matmul_precision("high")

    # EC tree for AR head
    ec_tree, ec_level_sizes = None, None
    ar_full_to_levels = None
    if is_ar:
        ec_tree, ec_level_sizes = build_ec_tree(config_path)
        if ec_tree is None:
            raise RuntimeError("build_ec_tree returned None")

    # Model
    model = ExpPredictor(
        input_dim=input_dim,
        num_ec_classes=num_ec_classes,
        variant=variant,
        ec_level_sizes=ec_level_sizes,
        ec_tree=ec_tree,
    ).to(device)

    if is_ar:
        ar_full_to_levels = model.autoregressive_head_module.full_to_levels

    num_params = sum(p.numel() for p in model.parameters())
    head_type = "autoregressive" if is_ar else "flat"
    tqdm.write(f"Model: variant={variant}, head={head_type}, params={num_params:,}, "
               f"split={split}, device={device}")

    # Optimizer & scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=train_cfg["lr"],
        weight_decay=train_cfg.get("weight_decay", 1e-4))
    warmup_epochs = config.get("scheduler", {}).get("warmup_epochs", 3)
    cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(train_cfg["epochs"] - warmup_epochs, 1),
        eta_min=config.get("scheduler", {}).get("min_lr", 1e-6))
    if warmup_epochs > 0:
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=1e-2, total_iters=warmup_epochs)
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[warmup_epochs])
    else:
        scheduler = cosine_scheduler

    # Paths
    tb_dir = os.path.join("new_enzyme_function_prediction", "runs",
                          f"{variant}_{split}", f"seed_{seed}")
    writer = SummaryWriter(log_dir=tb_dir)
    save_dir = os.path.join("new_enzyme_function_prediction", "checkpoints",
                            variant, split, f"seed_{seed}")
    save_path = os.path.join(save_dir, "best.pt")
    last_path = os.path.join(save_dir, "last.pt")
    os.makedirs(save_dir, exist_ok=True)

    best_f1 = 0.0
    patience_counter = 0
    start_epoch = 0
    patience = train_cfg.get("patience", 12 if is_ar else 5)
    epochs = train_cfg["epochs"]

    # Resume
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
    alpha = train_cfg.get("focal_loss_alpha", 0.25)
    gamma = train_cfg.get("focal_loss_gamma", 2.0)
    if "mechsplit" in split:
        gamma = max(gamma, 3.0)
    ar_global_weight = train_cfg.get("ar_global_weight", 0.6)
    ar_level_weights = tuple(train_cfg.get("ar_level_weights", [0.25, 0.25, 0.25, 0.25]))
    grad_accum_steps = train_cfg.get("grad_accum_steps", 1)

    train_loader = loaders["train"]
    val_loader = loaders["val"]

    # Class weights
    tqdm.write("Computing class weights...")
    counts = collections.Counter()
    dataset = train_loader.dataset
    if hasattr(dataset, 'indices'):
        underlying = dataset.dataset
        base_items = underlying.base.items
        for idx in dataset.indices:
            counts[base_items[idx][1][1]] += 1
    else:
        base_items = dataset.base.items if hasattr(dataset, 'base') else None
        if base_items is not None:
            for i in range(len(dataset)):
                counts[base_items[i][1][1]] += 1
        else:
            for i in range(len(dataset)):
                counts[dataset[i][1].item()] += 1

    class_weights = torch.zeros(num_ec_classes, dtype=torch.float32)
    beta = 0.9999
    for cls_idx in range(num_ec_classes):
        n = counts.get(cls_idx, 0)
        if n > 0:
            effective_num = (1.0 - beta ** n) / (1.0 - beta)
            class_weights[cls_idx] = 1.0 / effective_num
    seen_mask = class_weights > 0
    if seen_mask.any():
        mean_w = class_weights[seen_mask].mean()
        class_weights[seen_mask] /= mean_w
        class_weights[~seen_mask] = 1.0
    class_weights = class_weights.to(device)

    use_amp = device.startswith("cuda")
    scaler = GradScaler("cuda", enabled=use_amp)

    if is_ar and ec_level_sizes is not None:
        tqdm.write(f"AR config: levels={ec_level_sizes}, gamma={gamma}")

    # Training loop
    for epoch in range(start_epoch, epochs):
        model.train()
        total_loss = 0.0
        optimizer.zero_grad()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}")

        for step, batch in enumerate(pbar):
            embeddings, ec_labels, mask, structure, cofactor, threedi, homolog = batch
            embeddings = embeddings.to(device, non_blocking=True)
            ec_labels = ec_labels.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True).float()
            structure = structure.to(device, non_blocking=True).float()
            cofactor = cofactor.to(device, non_blocking=True).float()
            threedi = threedi.to(device, non_blocking=True)
            homolog = homolog.to(device, non_blocking=True).float()

            structure = structure.reshape(structure.size(0), structure.size(1), 5, 3)
            adj = get_adjacency_matrix(structure)

            with autocast(device_type="cuda", enabled=use_amp):
                output, _ = _forward_step(
                    model, embeddings, structure, adj, cofactor, mask,
                    threedi, homolog, ec_labels, is_ar)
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

        avg_val_loss, metrics = validate(
            model, val_loader, device, num_ec_classes,
            use_amp=use_amp, alpha=alpha, gamma=gamma,
            class_weights=class_weights,
            use_ar=is_ar, ar_full_to_levels=ar_full_to_levels,
            ar_global_weight=ar_global_weight, ar_level_weights=ar_level_weights)

        writer.add_scalar("loss/train", avg_train_loss, epoch)
        writer.add_scalar("loss/val", avg_val_loss, epoch)
        for k, v in metrics.items():
            writer.add_scalar(f"metrics/{k}", v, epoch)

        macro_f1 = metrics["macro_f1"]
        tqdm.write(
            f"Epoch {epoch + 1} | train={avg_train_loss:.4f} | "
            f"val={avg_val_loss:.4f} | F1={macro_f1:.4f} | "
            f"F1-max={metrics['f1_max']:.4f} | acc={metrics['accuracy']:.4f}")

        if macro_f1 > best_f1:
            best_f1 = macro_f1
            patience_counter = 0
            torch.save({
                "epoch": epoch, "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_f1": best_f1, "metrics": metrics,
                "variant": variant, "split": split,
            }, save_path)
            tqdm.write(f"  -> Best F1: {best_f1:.4f}")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                tqdm.write(f"Early stopping (patience={patience})")
                break

        torch.save({
            "epoch": epoch, "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_f1": best_f1, "patience_counter": patience_counter,
            "variant": variant, "split": split,
        }, last_path)

    writer.close()

    # Stage 2: classifier retraining
    stage2_epochs = train_cfg.get("stage2_epochs", 5)
    if stage2_epochs > 0:
        tqdm.write(f"\n=== Stage 2: Classifier retraining ({stage2_epochs} epochs) ===")
        if os.path.exists(save_path):
            ckpt = torch.load(save_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])

        classifier_kw = ["ec_classifier", "autoregressive_head_module"]
        for name, param in model.named_parameters():
            param.requires_grad = any(kw in name for kw in classifier_kw)

        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        tqdm.write(f"  Trainable: {trainable:,} / {sum(p.numel() for p in model.parameters()):,}")

        dataset = train_loader.dataset
        sample_weights = torch.ones(len(dataset))
        label_counts = collections.Counter()
        base_items = dataset.base.items if hasattr(dataset, 'base') else None
        if base_items:
            for i in range(len(dataset)):
                label_counts[base_items[i][1][1]] += 1
            for i in range(len(dataset)):
                sample_weights[i] = 1.0 / label_counts[base_items[i][1][1]]

        balanced_sampler = torch.utils.data.WeightedRandomSampler(
            sample_weights, num_samples=len(dataset), replacement=True)
        balanced_loader = torch.utils.data.DataLoader(
            dataset, batch_size=train_cfg["batch_size"],
            sampler=balanced_sampler, num_workers=0,
            collate_fn=collate_fn_3di_homolog, pin_memory=True)

        s2_opt = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=train_cfg["lr"] * 0.1, weight_decay=train_cfg.get("weight_decay", 1e-4))

        for s2_ep in range(stage2_epochs):
            model.train()
            pbar = tqdm(balanced_loader, desc=f"Stage2 {s2_ep+1}/{stage2_epochs}")
            for batch in pbar:
                emb, ec, msk, stru, cof, tdi, hom = batch
                emb = emb.to(device, non_blocking=True)
                ec = ec.to(device, non_blocking=True)
                msk = msk.to(device, non_blocking=True).float()
                stru = stru.to(device, non_blocking=True).float()
                cof = cof.to(device, non_blocking=True).float()
                tdi = tdi.to(device, non_blocking=True)
                hom = hom.to(device, non_blocking=True).float()
                stru = stru.reshape(stru.size(0), stru.size(1), 5, 3)
                adj = get_adjacency_matrix(stru)

                with autocast(device_type="cuda", enabled=use_amp):
                    out, _ = _forward_step(model, emb, stru, adj, cof, msk, tdi, hom, ec, is_ar)
                    loss = _compute_loss(out, ec, is_ar, ar_full_to_levels,
                                         alpha, gamma, class_weights,
                                         ar_global_weight, ar_level_weights)
                s2_opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(s2_opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                scaler.step(s2_opt)
                scaler.update()
                pbar.set_postfix(loss=f"{loss.item():.4f}")

            _, s2_m = validate(model, val_loader, device, num_ec_classes,
                               use_amp=use_amp, alpha=alpha, gamma=gamma,
                               class_weights=class_weights, use_ar=is_ar,
                               ar_full_to_levels=ar_full_to_levels,
                               ar_global_weight=ar_global_weight,
                               ar_level_weights=ar_level_weights)
            tqdm.write(f"Stage2 {s2_ep+1} | F1={s2_m['macro_f1']:.4f} | acc={s2_m['accuracy']:.4f}")
            if s2_m["macro_f1"] > best_f1:
                best_f1 = s2_m["macro_f1"]
                torch.save({"epoch": epochs + s2_ep, "model_state_dict": model.state_dict(),
                             "best_f1": best_f1, "metrics": s2_m,
                             "variant": variant, "split": split, "stage": 2}, save_path)
                tqdm.write(f"  -> Stage2 best: {best_f1:.4f}")

        for p in model.parameters():
            p.requires_grad = True

    # Test
    test_loader = loaders["test"]
    if os.path.exists(save_path):
        ckpt = torch.load(save_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
    _, test_m = validate(model, test_loader, device, num_ec_classes,
                         use_amp=use_amp, alpha=alpha, gamma=gamma,
                         use_ar=is_ar, ar_full_to_levels=ar_full_to_levels,
                         ar_global_weight=ar_global_weight,
                         ar_level_weights=ar_level_weights)
    tqdm.write(f"\n{'='*60}\nTEST ({variant}, {split})\n{'='*60}")
    for k, v in test_m.items():
        tqdm.write(f"  {k}: {v:.4f}")
    return test_m


def main():
    parser = argparse.ArgumentParser(description="EnzymeForge 3Di/Homolog Training")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--variant", type=str, default="threedi_ar",
                        help="Variant (append _ar for autoregressive)")
    parser.add_argument("--split", type=str, default="standard",
                        choices=["standard", "mechsplit", "mechsplit_expanded"])
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--resume", action="store_true",
                        help="Accepted for compatibility (auto-resumes from last.pt)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(name)s - %(message)s")
    train(config_path=args.config, variant=args.variant, split=args.split,
          device_override=args.device, seed_override=args.seed)


if __name__ == "__main__":
    main()
