"""Training script for EnzymeForgePredictor (EC number prediction).

Usage (from EnzymeML root):
    # Standard training
    python -m enzymeforge.train.train_enzymeforge --config enzymeforge/configs/enzymeforge_config.yaml
    python -m enzymeforge.train.train_enzymeforge --config enzymeforge/configs/enzymeforge_config.yaml --device cuda:1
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

# Add EnzymeML root to path for shared model components
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from enzymeforge.train.data_loader_ec import create_dataloaders
from enzymeforge.evaluate.metrics import compute_metrics
from enzymeforge.train.losses import (
    ec_focal_loss, mixup_ec_focal_loss, hierarchical_ec_loss,
    autoregressive_ec_loss, sigmoid_focal_bce, supcon_loss,
    mechcon_loss, hierarchy_aware_smooth, edl_loss,
)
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
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def compute_class_weights(train_loader, num_classes, device, beta=0.9999):
    """Compute class-balanced weights using effective number of samples.

    Uses the effective number formulation from Cui et al., "Class-Balanced
    Loss Based on Effective Number of Samples", CVPR 2019:
        E_n = (1 - beta^n) / (1 - beta)
        weight = 1 / E_n

    This smooths inverse-frequency weighting so singleton classes don't get
    extreme weights. beta=0.9999 is recommended for extreme imbalance (1000+ classes).

    Returns a tensor ``[num_classes]`` normalized so mean weight = 1.0.
    """
    counts = collections.Counter()
    dataset = train_loader.dataset  # may be a Subset
    if hasattr(dataset, 'indices'):
        underlying = dataset.dataset
        for idx in dataset.indices:
            _, ec_label, _, _, _ = underlying[idx]
            counts[ec_label.item()] += 1
    else:
        for i in range(len(dataset)):
            _, ec_label, _, _, _ = dataset[i]
            counts[ec_label.item()] += 1

    weights = torch.ones(num_classes, dtype=torch.float32)
    for cls_idx in range(num_classes):
        n = counts.get(cls_idx, 0)
        if n > 0:
            effective_num = (1.0 - beta ** n) / (1.0 - beta)
            weights[cls_idx] = 1.0 / effective_num
        else:
            weights[cls_idx] = 1.0  # unseen class gets unit weight

    # Normalize so mean weight = 1.0
    weights = weights / weights.mean()

    logger.info("Class weights (effective number, beta=%.4f): min=%.4f, max=%.4f, median=%.4f",
                beta, weights.min().item(), weights.max().item(), weights.median().item())
    return weights.to(device)


def validate(model, val_loader, device, num_classes, use_amp=False,
             label_smoothing=0.0, alpha=0.25, gamma=2.0, class_weights=None,
             loss_type="focal", use_ar=False, ar_full_to_levels=None,
             ar_global_weight=0.6, ar_level_weights=(0.25, 0.25, 0.25, 0.25),
             use_edl=False, edl_annealing_epochs=10, edl_epoch=0):
    """Run validation and return loss + metrics.

    For autoregressive models the global flow (HIT-EC-style) keeps the loss
    finite.  The local flow provides per-level cascaded metrics.  Only a
    single forward pass is needed — no teacher forcing during validation.
    """
    model.eval()
    total_loss = 0.0
    all_logits = []
    all_targets = []
    # Per-level accuracy tracking for autoregressive mode
    level_correct = [0, 0, 0, 0] if use_ar else None
    level_total = [0, 0, 0, 0] if use_ar else None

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
                # Single forward — no target_ec → autoregressive local flow
                output = model(embeddings, structure, adj, cofactor,
                               mask.bool())

                if isinstance(output, dict):
                    # For AR models, use global-flow L4 logits (always finite)
                    # instead of local-flow "logits" which contain -inf masks
                    if use_ar and "global_level_4" in output:
                        logits = output["global_level_4"]
                    else:
                        logits = output["logits"]
                else:
                    logits = output

                if use_edl and isinstance(output, dict) and "alpha" in output:
                    loss = edl_loss(output["alpha"], ec_labels, num_classes,
                                    epoch=edl_epoch, annealing_epochs=edl_annealing_epochs)
                elif use_ar and isinstance(output, dict) and ar_full_to_levels is not None:
                    # Dual-flow loss (global flow keeps it finite)
                    loss = autoregressive_ec_loss(
                        output, ec_labels, ar_full_to_levels,
                        level_weights=ar_level_weights,
                        alpha=alpha, gamma=gamma,
                        class_weights=class_weights,
                        global_weight=ar_global_weight,
                    )
                    # Per-level accuracy from global flow (always finite)
                    targets_per_level = ar_full_to_levels[ec_labels]
                    B = ec_labels.size(0)
                    for lvl in range(4):
                        gk = f'global_level_{lvl + 1}'
                        if gk in output:
                            preds = output[gk].argmax(dim=-1)
                            level_correct[lvl] += (preds == targets_per_level[:, lvl]).sum().item()
                            level_total[lvl] += B
                elif loss_type == "sigmoid_bce":
                    loss = sigmoid_focal_bce(logits, ec_labels, alpha=alpha,
                                             gamma=gamma, class_weights=class_weights)
                else:
                    loss = ec_focal_loss(logits, ec_labels, alpha=alpha, gamma=gamma,
                                         label_smoothing=label_smoothing,
                                         class_weights=class_weights)
            total_loss += loss.item()

            all_logits.append(logits.float().cpu())
            all_targets.append(ec_labels.cpu())

    avg_loss = total_loss / max(len(val_loader), 1)
    metrics = compute_metrics(torch.cat(all_logits), torch.cat(all_targets), num_classes)

    # Add per-level accuracy to metrics for autoregressive mode
    if use_ar and level_total is not None:
        for lvl in range(4):
            if level_total[lvl] > 0:
                metrics[f"acc_L{lvl+1}"] = round(level_correct[lvl] / level_total[lvl], 4)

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


def build_ec_tree(config_path):
    """Build EC tree tensors for the autoregressive head.

    Creates parent→children boolean masks and a full_to_levels mapping tensor
    needed by ``AutoregressiveECHead``.

    Returns:
        (ec_tree, ec_level_sizes) or (None, None) if data unavailable.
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

    # Build level mappings (same logic as build_ec_hierarchy)
    level_sets = [set(), set(), set(), set()]
    for ec_str in idx_to_ec.values():
        parts = str(ec_str).split('.')
        for lvl in range(4):
            if lvl < len(parts):
                key = '.'.join(parts[:lvl + 1])
                level_sets[lvl].add(key)

    level_maps = []
    for lvl in range(4):
        sorted_keys = sorted(level_sets[lvl])
        level_maps.append({k: i for i, k in enumerate(sorted_keys)})

    ec_level_sizes = tuple(len(lm) for lm in level_maps)
    num_full = len(idx_to_ec)

    # full_to_levels: [num_EC, 4] maps full EC index to per-level indices
    full_to_levels = torch.zeros(num_full, 4, dtype=torch.long)
    for full_idx, ec_str in idx_to_ec.items():
        parts = str(ec_str).split('.')
        for lvl in range(4):
            if lvl < len(parts):
                key = '.'.join(parts[:lvl + 1])
                full_to_levels[full_idx, lvl] = level_maps[lvl].get(key, 0)

    # Parent→children boolean masks
    child_mask_l1l2 = torch.zeros(ec_level_sizes[0], ec_level_sizes[1], dtype=torch.bool)
    child_mask_l2l3 = torch.zeros(ec_level_sizes[1], ec_level_sizes[2], dtype=torch.bool)
    child_mask_l3l4 = torch.zeros(ec_level_sizes[2], ec_level_sizes[3], dtype=torch.bool)

    for full_idx in range(num_full):
        l1_idx = full_to_levels[full_idx, 0].item()
        l2_idx = full_to_levels[full_idx, 1].item()
        l3_idx = full_to_levels[full_idx, 2].item()
        child_mask_l1l2[l1_idx, l2_idx] = True
        child_mask_l2l3[l2_idx, l3_idx] = True
        child_mask_l3l4[l3_idx, full_idx] = True

    ec_tree = {
        'child_mask_l1l2': child_mask_l1l2,
        'child_mask_l2l3': child_mask_l2l3,
        'child_mask_l3l4': child_mask_l3l4,
        'full_to_levels': full_to_levels,
    }

    logger.info("EC tree: levels %s, masks L1→L2 %s, L2→L3 %s, L3→L4 %s",
                ec_level_sizes, child_mask_l1l2.shape, child_mask_l2l3.shape,
                child_mask_l3l4.shape)
    return ec_tree, ec_level_sizes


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
          split="standard", variant=None, run_tag=None):
    """Main training loop.

    Args:
        config_path: Path to enzymeforge_config.yaml.
        device_override: Optional device string override.
        seed_override: Optional seed override.
        resume: If True, resume from the latest checkpoint in save_dir.
        split: Data split to use — "standard" (CLEAN) or "mechsplit".
        variant: Model variant — "baseline", "enzymeforge", "enzymeforge_v3_crossattn",
            "enzymeforge_v4", "seq_only", "mechsplit_robust", or None to use config values.
            Append "_ar" for autoregressive EC head (e.g. "enzymeforge_ar").
        run_tag: Optional tag appended to variant name in save/log paths.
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
    num_ec_classes = loaders.pop("num_ec_classes", model_cfg.get("num_ec_classes"))
    input_dim = loaders.pop("input_dim", seq_cfg["input_dim"])
    if num_ec_classes is None:
        raise ValueError(
            "num_ec_classes could not be determined. Ensure ec_mapping.pkl exists "
            "in data.processed_dir or set model.num_ec_classes in config."
        )
    # Persist auto-detected value into config so checkpoints carry it
    model_cfg["num_ec_classes"] = num_ec_classes

    # --- Performance ---
    torch.set_float32_matmul_precision("high")  # allow TF32 on Ampere+

    # --- EC Hierarchy (for hierarchical head variants) ---
    ec_hierarchy, ec_level_sizes = build_ec_hierarchy(config_path)

    # --- EC Tree (for autoregressive head variants) ---
    ec_tree, ar_level_sizes = build_ec_tree(config_path)
    # Prefer autoregressive level sizes when available
    if ar_level_sizes is not None:
        ec_level_sizes = ar_level_sizes

    # --- Model ---
    if variant is not None:
        # Use variant preset — overrides config values
        model = EnzymeForgePredictor(
            input_dim=input_dim,
            cofactor_dim=model_cfg.get("cofactor_dim", 21),
            num_ec_classes=num_ec_classes,
            variant=variant,
            ec_level_sizes=ec_level_sizes,
            ec_tree=ec_tree,
            embed_noise_std=model_cfg.get("embed_noise_std", 0.0),
            crossattn_dropout=model_cfg.get("crossattn_dropout", None),
            use_skip_gate=model_cfg.get("use_skip_gate", False),
            evidential_head=model_cfg.get("evidential_head", False),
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
    if run_tag:
        variant_label = f"{variant_label}_{run_tag}"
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
    last_path = os.path.join(save_dir, "last.pt")
    grad_clip = train_cfg.get("grad_clip", 1.0)
    epochs = train_cfg["epochs"]
    alpha = train_cfg.get("focal_loss_alpha", 0.25)
    gamma = train_cfg.get("focal_loss_gamma", 2.0)
    label_smoothing = train_cfg.get("label_smoothing", 0.0)
    loss_type = train_cfg.get("loss_type", "focal")  # focal, sigmoid_bce, or supcon
    ar_global_weight = train_cfg.get("ar_global_weight", 0.6)
    ar_level_weights = tuple(train_cfg.get("ar_level_weights", [0.25, 0.25, 0.25, 0.25]))

    # Mixup, hierarchical, and autoregressive settings from variant
    use_mixup = getattr(model, 'mixup_alpha', 0.0) > 0
    mixup_alpha_val = getattr(model, 'mixup_alpha', 0.0)
    use_hier = getattr(model, 'use_hierarchical_head', False) and model.hierarchical_head is not None
    use_ar = getattr(model, 'use_autoregressive_head', False) and model.autoregressive_head_module is not None
    ar_full_to_levels = None
    if use_ar:
        # Get full_to_levels tensor from the autoregressive head (already on device after .to())
        ar_full_to_levels = model.autoregressive_head_module.full_to_levels
        tqdm.write(f"AR config: global_weight={ar_global_weight}, "
                   f"level_weights={ar_level_weights}")

    os.makedirs(save_dir, exist_ok=True)

    # --- Resume from checkpoint (prefer last.pt over best.pt) ---
    start_epoch = 0
    resume_path = None
    if resume:
        if os.path.exists(last_path):
            resume_path = last_path
        elif os.path.exists(save_path):
            resume_path = save_path
    if resume_path:
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        missing, unexpected = model.load_state_dict(ckpt["model_state_dict"], strict=False)
        if missing:
            logger.warning("Missing keys on resume (new components, randomly initialized): %s", missing)
        if unexpected:
            logger.warning("Unexpected keys on resume (removed components, ignored): %s", unexpected)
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
            f"Resumed from {os.path.basename(resume_path)} epoch {start_epoch} "
            f"(best macro-F1={best_f1:.4f})"
        )

    train_loader = loaders["train"]
    val_loader = loaders["val"]

    # --- Class weights for imbalanced loss ---
    tqdm.write("Computing class weights from training set...")
    class_weights = compute_class_weights(train_loader, num_ec_classes, device)

    # --- Literature-grounded improvements (gated behind config flags) ---
    # Proposal 1: MechCon loss
    mechcon_weight = train_cfg.get("mechcon_weight", 0.0)
    mechcon_temperature = train_cfg.get("mechcon_temperature", 0.07)
    mechcon_full_to_levels = None
    if mechcon_weight > 0 and ec_tree is not None:
        mechcon_full_to_levels = ec_tree["full_to_levels"]
        tqdm.write(f"MechCon loss enabled: weight={mechcon_weight}, "
                   f"temperature={mechcon_temperature}")

    # Proposal 2: CofFocal (cofactor-conditioned focal loss)
    use_cofocal = train_cfg.get("cofactor_conditioned_focal", False)
    cofocal_gamma_no_cof = train_cfg.get("cofocal_gamma_no_cof", 3.0)
    if use_cofocal:
        tqdm.write(f"CofFocal enabled: gamma_no_cof={cofocal_gamma_no_cof}")

    # Proposal 3: EC-hierarchy-aware label smoothing
    hierarchy_smooth_eps = train_cfg.get("hierarchy_smooth_eps", 0.0)
    hierarchy_smooth_matrix = None
    if hierarchy_smooth_eps > 0 and ec_hierarchy is not None:
        hierarchy_smooth_matrix = hierarchy_aware_smooth(ec_hierarchy, num_ec_classes)
        tqdm.write(f"Hierarchy-aware smoothing enabled: eps={hierarchy_smooth_eps}")
        # Override label_smoothing with hierarchy_smooth_eps
        label_smoothing = hierarchy_smooth_eps

    # Proposal 4: Evidential head
    use_edl = (hasattr(model, 'evidential_head_module')
               and model.evidential_head_module is not None)
    edl_annealing_epochs = train_cfg.get("edl_annealing_epochs", 10)
    if use_edl:
        tqdm.write(f"EDL head enabled: annealing_epochs={edl_annealing_epochs}")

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

            # CofFocal: detect cofactor presence per sample (Proposal 2)
            cof_present = None
            if use_cofocal:
                cof_present = cofactor.abs().sum(dim=(1, 2)) > 1e-6  # [B]

            with autocast(device_type="cuda", enabled=use_amp):
                if loss_type == "supcon":
                    # Supervised contrastive: extract pooled features, skip classifier
                    pooled_feats = model(embeddings, structure, adj, cofactor,
                                         mask.bool(), return_features=True)
                    loss = supcon_loss(pooled_feats, ec_labels, temperature=0.07)
                elif loss_type == "sigmoid_bce":
                    output = model(embeddings, structure, adj, cofactor, mask.bool(),
                                   target_ec=ec_labels)
                    logits = output if not isinstance(output, dict) else output["logits"]
                    loss = sigmoid_focal_bce(
                        logits, ec_labels, alpha=alpha, gamma=gamma,
                        class_weights=class_weights,
                    )
                elif use_ar:
                    # Autoregressive: teacher forcing (target_ec passed to model)
                    output = model(embeddings, structure, adj, cofactor, mask.bool(),
                                   target_ec=ec_labels)
                    loss = autoregressive_ec_loss(
                        output, ec_labels, ar_full_to_levels,
                        level_weights=ar_level_weights,
                        alpha=alpha, gamma=gamma,
                        class_weights=class_weights,
                        global_weight=ar_global_weight,
                    )
                elif use_edl:
                    # Evidential deep learning (Proposal 4)
                    output = model(embeddings, structure, adj, cofactor, mask.bool())
                    loss = edl_loss(output["alpha"], ec_labels, num_ec_classes,
                                    epoch=epoch, annealing_epochs=edl_annealing_epochs)
                else:
                    output = model(embeddings, structure, adj, cofactor, mask.bool(),
                                   target_ec=ec_labels)
                    if use_hier and isinstance(output, dict):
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
                                class_weights=class_weights,
                            )
                        else:
                            loss = ec_focal_loss(
                                logits, ec_labels, alpha=alpha, gamma=gamma,
                                label_smoothing=label_smoothing,
                                class_weights=class_weights,
                                cofactor_present=cof_present,
                                cofocal_gamma_no_cof=cofocal_gamma_no_cof,
                                hierarchy_smooth_matrix=hierarchy_smooth_matrix,
                            )

                # MechCon: add mechanism-level contrastive loss (Proposal 1)
                if mechcon_weight > 0 and mechcon_full_to_levels is not None:
                    pooled = model(embeddings, structure, adj, cofactor,
                                   mask.bool(), return_features=True)
                    mc_loss = mechcon_loss(
                        pooled, ec_labels, mechcon_full_to_levels,
                        temperature=mechcon_temperature,
                    )
                    loss = (1.0 - mechcon_weight) * loss + mechcon_weight * mc_loss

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
        avg_val_loss, val_metrics = validate(
            model, val_loader, device, num_ec_classes,
            use_amp=use_amp, label_smoothing=label_smoothing,
            alpha=alpha, gamma=gamma,
            class_weights=class_weights, loss_type=loss_type,
            use_ar=use_ar,
            ar_full_to_levels=ar_full_to_levels if use_ar else None,
            ar_global_weight=ar_global_weight,
            ar_level_weights=ar_level_weights,
            use_edl=use_edl,
            edl_annealing_epochs=edl_annealing_epochs,
            edl_epoch=epoch,
        )

        # --- Logging ---
        writer.add_scalar("Loss/train", avg_train_loss, epoch)
        writer.add_scalar("Loss/val", avg_val_loss, epoch)
        writer.add_scalar("Metrics/f1_max", val_metrics["f1_max"], epoch)
        writer.add_scalar("Metrics/macro_f1", val_metrics["macro_f1"], epoch)
        writer.add_scalar("Metrics/macro_precision", val_metrics["macro_precision"], epoch)
        writer.add_scalar("Metrics/macro_recall", val_metrics["macro_recall"], epoch)
        writer.add_scalar("Metrics/accuracy", val_metrics["accuracy"], epoch)
        writer.add_scalar("LR", optimizer.param_groups[0]["lr"], epoch)
        if use_ar:
            for lvl in range(4):
                lk = f"acc_L{lvl+1}"
                if lk in val_metrics:
                    writer.add_scalar(f"Metrics/{lk}", val_metrics[lk], epoch)

        # --- Print ---
        level_str = ""
        if use_ar:
            level_accs = [f"L{i+1}={val_metrics.get(f'acc_L{i+1}', 0):.4f}" for i in range(4)]
            level_str = f" | levels=[{', '.join(level_accs)}]"

        print(
            f"\n>>> Epoch {epoch + 1} | "
            f"train_loss={avg_train_loss:.4f} | "
            f"val_loss={avg_val_loss:.4f} | "
            f"F1-max={val_metrics['f1_max']:.4f} | "
            f"macro-F1={val_metrics['macro_f1']:.4f} | "
            f"P={val_metrics['macro_precision']:.4f} | "
            f"R={val_metrics['macro_recall']:.4f} | "
            f"acc={val_metrics['accuracy']:.4f}"
            f"{level_str}\n",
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

        # Always save last.pt for crash-safe resume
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
            last_path,
        )

    writer.close()

    # --- Stage 2: Classifier retraining with class-balanced sampling ---
    # Kang et al., ICLR 2020: "Decoupling Representation and Classifier"
    # Freeze backbone, retrain only the classifier head with class-balanced
    # sampling for a few extra epochs.
    stage2_epochs = train_cfg.get("stage2_epochs", 5)
    if stage2_epochs > 0:
        tqdm.write(f"\n=== Stage 2: Classifier retraining ({stage2_epochs} epochs) ===")

        # Reload best checkpoint from stage 1
        if os.path.exists(save_path):
            ckpt = torch.load(save_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"], strict=False)

        # Freeze everything except classifier head
        for name, param in model.named_parameters():
            if "ec_classifier" in name or "cosine_head" in name:
                param.requires_grad = True
            else:
                param.requires_grad = False

        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in model.parameters())
        tqdm.write(f"  Trainable: {trainable:,} / {total_params:,} params")

        # Class-balanced sampler: each class equally likely to be sampled
        dataset = train_loader.dataset
        sample_weights = torch.ones(len(dataset))
        label_counts = collections.Counter()
        indices = dataset.indices if hasattr(dataset, 'indices') else range(len(dataset))
        underlying = dataset.dataset if hasattr(dataset, 'indices') else dataset
        for i, idx in enumerate(indices):
            _, ec_label, _, _, _ = underlying[idx]
            label_counts[ec_label.item()] += 1

        for i, idx in enumerate(indices):
            _, ec_label, _, _, _ = underlying[idx]
            sample_weights[i] = 1.0 / label_counts[ec_label.item()]

        balanced_sampler = torch.utils.data.WeightedRandomSampler(
            sample_weights, num_samples=len(dataset), replacement=True,
        )
        balanced_loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=train_cfg["batch_size"],
            sampler=balanced_sampler,
            num_workers=train_cfg.get("num_workers", 0),
            collate_fn=train_loader.collate_fn if hasattr(train_loader, 'collate_fn') else None,
            pin_memory=True,
        )

        # Smaller LR for stage 2
        stage2_lr = train_cfg["lr"] * 0.1
        stage2_optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=stage2_lr, weight_decay=train_cfg.get("weight_decay", 1e-4),
        )

        for s2_epoch in range(stage2_epochs):
            model.train()
            s2_loss = 0.0
            pbar = tqdm(balanced_loader, desc=f"Stage2 {s2_epoch + 1}/{stage2_epochs}")
            for embeddings, ec_labels, mask, structure, cofactor in pbar:
                embeddings = embeddings.to(device, non_blocking=True)
                ec_labels = ec_labels.to(device, non_blocking=True)
                mask = mask.to(device, non_blocking=True).float()
                structure = structure.to(device, non_blocking=True).float()
                cofactor = cofactor.to(device, non_blocking=True).float()
                structure = structure.reshape(structure.size(0), structure.size(1), 5, 3)
                adj = get_adjacency_matrix(structure)

                with autocast(device_type="cuda", enabled=use_amp):
                    output = model(embeddings, structure, adj, cofactor, mask.bool())
                    logits = output if not isinstance(output, dict) else output["logits"]
                    loss = ec_focal_loss(logits, ec_labels, alpha=alpha, gamma=gamma,
                                         class_weights=class_weights)

                stage2_optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(stage2_optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                scaler.step(stage2_optimizer)
                scaler.update()
                s2_loss += loss.item()
                pbar.set_postfix(loss=f"{loss.item():.4f}")

            # Validate stage 2
            avg_s2_val_loss, s2_metrics = validate(
                model, val_loader, device, num_ec_classes,
                use_amp=use_amp, alpha=alpha, gamma=gamma,
                class_weights=class_weights,
            )
            print(
                f"\n>>> Stage2 Epoch {s2_epoch + 1} | "
                f"val_loss={avg_s2_val_loss:.4f} | "
                f"macro-F1={s2_metrics['macro_f1']:.4f} | "
                f"acc={s2_metrics['accuracy']:.4f}\n",
                flush=True,
            )

            if s2_metrics["macro_f1"] > best_f1:
                best_f1 = s2_metrics["macro_f1"]
                torch.save(
                    {
                        "epoch": epochs + s2_epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": stage2_optimizer.state_dict(),
                        "best_f1": best_f1,
                        "config": config,
                        "config_path": str(config_path),
                        "stage": 2,
                    },
                    save_path,
                )
                tqdm.write(f"  -> Stage2 best model saved (macro-F1={best_f1:.4f})")

        # Unfreeze all params for potential future use
        for param in model.parameters():
            param.requires_grad = True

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
        choices=["standard", "mechsplit", "mechsplit_expanded", "matched_freq"],
        help="Data split: 'standard' (CLEAN), 'mechsplit', 'mechsplit_expanded', or 'matched_freq'",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default=None,
        help="Model variant preset. Base variants: baseline, enzymeforge, "
             "enzymeforge_v3_crossattn, enzymeforge_v4, seq_only, mechsplit_robust. "
             "Append '_ar' for autoregressive EC head (e.g. enzymeforge_ar, "
             "enzymeforge_v3_crossattn_ar).",
    )
    parser.add_argument(
        "--run-tag",
        type=str,
        default=None,
        help="Tag appended to variant name in save/log paths "
             "(e.g. --run-tag reg saves to <variant>_reg/)",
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
        run_tag=args.run_tag,
    )
    tqdm.write(f"Training complete. Best macro-F1: {best:.4f}")
