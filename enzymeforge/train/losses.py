"""Loss functions for EnzymeForge EC number prediction.

All functions return new tensors (no mutation of inputs).

Functions:
    focal_loss: Per-residue binary focal loss with padding mask.
    ec_focal_loss: Multi-class EC focal loss (single-label or multi-label).
    hierarchical_ec_loss: 4-level hierarchical EC loss (Issue #8).
"""

import torch
import torch.nn.functional as F


def focal_loss(logits, targets, mask, alpha=0.25, gamma=2.0):
    """Focal loss for per-residue prediction with padding mask.

    Args:
        logits: Raw model output (before sigmoid) ``[B, L]``.
        targets: Ground truth binary labels ``[B, L]``.
        mask: Padding mask (1 = real, 0 = padding) ``[B, L]``.
        alpha: Balancing factor for the positive class.
        gamma: Focusing parameter (higher = more focus on hard examples).

    Returns:
        Scalar loss tensor.
    """
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probs = torch.sigmoid(logits)
    pt = torch.where(targets == 1, probs, 1 - probs)
    pt = pt.clamp(min=1e-6, max=1.0 - 1e-6)
    fl = alpha * (1 - pt) ** gamma * bce
    masked_fl = fl * mask

    denom = mask.sum()
    if denom == 0:
        return torch.tensor(0.0, device=logits.device, requires_grad=True)
    return masked_fl.sum() / denom


def ec_focal_loss(logits, targets, alpha=0.25, gamma=2.0, label_smoothing=0.0):
    """Focal loss for multi-class EC number prediction.

    Handles class imbalance by down-weighting well-classified examples.
    Works for both multi-label (sigmoid) and single-label (softmax) setups.

    Args:
        logits: Raw model output ``[B, C]`` (C = num_ec_classes).
        targets: Ground truth labels ``[B, C]`` (multi-hot) or ``[B]`` (class indices).
        alpha: Balancing factor.
        gamma: Focusing parameter.
        label_smoothing: Label smoothing factor (0.0 = no smoothing).

    Returns:
        Scalar loss tensor.
    """
    eps = 1e-6
    if targets.dim() == 1:
        # Single-label: targets are class indices [B]
        ce = F.cross_entropy(logits, targets, reduction="none",
                             label_smoothing=label_smoothing)  # [B]
        probs = torch.softmax(logits, dim=-1)
        pt = probs[torch.arange(probs.shape[0], device=probs.device), targets]  # [B]
        pt = pt.clamp(min=eps, max=1.0 - eps)
        fl = alpha * (1 - pt) ** gamma * ce
        return fl.mean()

    # Multi-label: targets are multi-hot [B, C]
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")  # [B, C]
    probs = torch.sigmoid(logits)
    pt = torch.where(targets == 1, probs, 1 - probs)
    pt = pt.clamp(min=eps, max=1.0 - eps)
    fl = alpha * (1 - pt) ** gamma * bce
    return fl.mean()


def mixup_ec_focal_loss(logits, targets_a, targets_b, lam,
                        alpha=0.25, gamma=2.0, label_smoothing=0.1):
    """Focal loss for mixup-augmented samples.

    Computes a weighted combination of focal losses for the two mixed targets.

    Args:
        logits: Raw model output ``[B, C]``.
        targets_a: First class indices ``[B]``.
        targets_b: Second class indices ``[B]``.
        lam: Mixup interpolation coefficient (scalar).
        alpha: Focal loss balancing factor.
        gamma: Focal loss focusing parameter.
        label_smoothing: Label smoothing factor.

    Returns:
        Scalar loss tensor.
    """
    loss_a = ec_focal_loss(logits, targets_a, alpha=alpha, gamma=gamma,
                           label_smoothing=label_smoothing)
    loss_b = ec_focal_loss(logits, targets_b, alpha=alpha, gamma=gamma,
                           label_smoothing=label_smoothing)
    return lam * loss_a + (1 - lam) * loss_b


def supcon_loss(projections, labels, temperature=0.1, exclude_singletons=True):
    """Supervised contrastive loss with singleton-aware exclusion.

    From the ECHOS benchmark (rc-20260317): SupCon variant that excludes
    singleton-label samples from the loss denominator to avoid gradient bias
    when many EC classes have only one representative in the batch.

    Args:
        projections: L2-normalized embeddings [B, D].
        labels: Class labels [B].
        temperature: Contrastive temperature (default 0.1).
        exclude_singletons: If True, skip samples whose label appears only
            once in the batch (no positive pairs available).

    Returns:
        Scalar loss tensor.
    """
    device = projections.device
    B = projections.shape[0]
    if B <= 1:
        return torch.tensor(0.0, device=device, requires_grad=True)

    # L2 normalize
    projections = F.normalize(projections, dim=-1)

    # Similarity matrix [B, B]
    sim = torch.mm(projections, projections.t()) / temperature

    # Mask: same label, excluding self
    labels_eq = labels.unsqueeze(0) == labels.unsqueeze(1)  # [B, B]
    self_mask = ~torch.eye(B, dtype=torch.bool, device=device)
    pos_mask = labels_eq & self_mask  # [B, B]

    # Count positives per sample
    num_pos = pos_mask.float().sum(dim=1)  # [B]

    if exclude_singletons:
        # Only compute loss for samples with at least one positive pair
        valid = num_pos > 0  # [B]
        if valid.sum() == 0:
            return torch.tensor(0.0, device=device, requires_grad=True)
    else:
        valid = torch.ones(B, dtype=torch.bool, device=device)

    # Numerical stability: subtract max
    sim_max, _ = sim.max(dim=1, keepdim=True)
    sim = sim - sim_max.detach()

    # Log-sum-exp over all negatives + positives (excluding self)
    exp_sim = torch.exp(sim) * self_mask.float()
    log_sum_exp = torch.log(exp_sim.sum(dim=1).clamp(min=1e-8))  # [B]

    # Mean log-prob of positives
    log_prob = sim - log_sum_exp.unsqueeze(1)  # [B, B]
    mean_log_prob_pos = (log_prob * pos_mask.float()).sum(dim=1) / num_pos.clamp(min=1)

    # Loss: only for valid (non-singleton) samples
    loss = -(mean_log_prob_pos * valid.float()).sum() / valid.float().sum().clamp(min=1)
    return loss


def hierarchical_ec_loss(level_logits, targets, ec_hierarchy,
                         level_weights=(0.1, 0.15, 0.25, 0.5),
                         alpha=0.25, gamma=2.0):
    """Hierarchical focal loss for 4-level EC classification (Issue #8).

    Computes focal loss at each EC hierarchy level and combines them
    with level-specific weights. Finer levels (closer to full EC number)
    receive higher weight.

    Args:
        level_logits: Dict from HierarchicalECHead with keys
            'level_1' through 'level_4', each [B, num_classes_at_level].
        targets: Full EC class indices [B] (finest level).
        ec_hierarchy: Dict mapping full EC index to per-level indices:
            {full_ec_idx: (level1_idx, level2_idx, level3_idx, level4_idx)}.
        level_weights: Tuple of 4 weights for levels 1-4 (should sum to 1).
        alpha: Focal loss balancing factor.
        gamma: Focal loss focusing parameter.

    Returns:
        Scalar loss tensor (weighted sum across all levels).
    """
    device = targets.device
    total_loss = torch.tensor(0.0, device=device, requires_grad=True)

    # Build per-level targets from the hierarchy mapping
    B = targets.shape[0]
    num_levels = len(level_weights)

    for level_idx in range(num_levels):
        level_key = f"level_{level_idx + 1}"
        if level_key not in level_logits:
            continue

        logits = level_logits[level_key]

        # Map full EC targets to this level's targets
        level_targets = torch.zeros(B, dtype=torch.long, device=device)
        for i in range(B):
            full_idx = targets[i].item()
            if full_idx in ec_hierarchy:
                level_targets[i] = ec_hierarchy[full_idx][level_idx]
            # else: maps to 0 (unknown/other)

        # Focal loss at this level
        level_loss = ec_focal_loss(logits, level_targets, alpha=alpha, gamma=gamma)
        total_loss = total_loss + level_weights[level_idx] * level_loss

    return total_loss
