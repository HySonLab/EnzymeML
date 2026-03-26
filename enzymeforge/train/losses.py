"""Loss functions for EnzymeForge EC number prediction.

All functions return new tensors (no mutation of inputs).

Functions:
    focal_loss: Per-residue binary focal loss with padding mask.
    ec_focal_loss: Multi-class EC focal loss (single-label or multi-label).
    mixup_ec_focal_loss: Focal loss for mixup-augmented samples.
    hierarchical_ec_loss: 4-level hierarchical EC loss.
    sigmoid_focal_bce: Per-class binary focal loss (ProteInfer-style).
    supcon_loss: Supervised contrastive loss (Khosla et al., NeurIPS 2020).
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


def ec_focal_loss(logits, targets, alpha=0.25, gamma=2.0, label_smoothing=0.0,
                  class_weights=None):
    """Focal loss for multi-class EC number prediction.

    Handles class imbalance by down-weighting well-classified examples.
    Works for both multi-label (sigmoid) and single-label (softmax) setups.

    Args:
        logits: Raw model output ``[B, C]`` (C = num_ec_classes).
        targets: Ground truth labels ``[B, C]`` (multi-hot) or ``[B]`` (class indices).
        alpha: Balancing factor (uniform scalar, used when class_weights is None).
        gamma: Focusing parameter.
        label_smoothing: Label smoothing factor (0.0 = no smoothing).
        class_weights: Optional per-class weight tensor ``[C]`` (inverse-frequency).
            When provided, replaces the uniform alpha with per-sample weights
            looked up from the target class.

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
        if class_weights is not None:
            # Per-sample weight from class_weights lookup
            w = class_weights.to(logits.device)[targets]  # [B]
        else:
            w = alpha
        fl = w * (1 - pt) ** gamma * ce
        return fl.mean()

    # Multi-label: targets are multi-hot [B, C]
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")  # [B, C]
    probs = torch.sigmoid(logits)
    pt = torch.where(targets == 1, probs, 1 - probs)
    pt = pt.clamp(min=eps, max=1.0 - eps)
    fl = alpha * (1 - pt) ** gamma * bce
    return fl.mean()


def mixup_ec_focal_loss(logits, targets_a, targets_b, lam,
                        alpha=0.25, gamma=2.0, label_smoothing=0.1,
                        class_weights=None):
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
        class_weights: Optional per-class weight tensor ``[C]``.

    Returns:
        Scalar loss tensor.
    """
    loss_a = ec_focal_loss(logits, targets_a, alpha=alpha, gamma=gamma,
                           label_smoothing=label_smoothing,
                           class_weights=class_weights)
    loss_b = ec_focal_loss(logits, targets_b, alpha=alpha, gamma=gamma,
                           label_smoothing=label_smoothing,
                           class_weights=class_weights)
    return lam * loss_a + (1 - lam) * loss_b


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


def sigmoid_focal_bce(logits, targets, alpha=0.25, gamma=2.0, class_weights=None):
    """Per-class binary focal loss for independent sigmoid outputs.

    ProteInfer-style (Sanderson et al., eLife 2023): treats each EC class as
    an independent binary classification problem. Naturally handles multi-label
    prediction and avoids softmax competition between classes.

    Args:
        logits: Raw model output ``[B, C]`` (before sigmoid).
        targets: Class indices ``[B]`` (converted to multi-hot internally)
            or multi-hot ``[B, C]``.
        alpha: Focal loss balancing factor for the positive class.
        gamma: Focusing parameter.
        class_weights: Optional per-class weight tensor ``[C]``.

    Returns:
        Scalar loss tensor.
    """
    eps = 1e-6
    C = logits.shape[-1]

    # Convert single-label indices to multi-hot if needed
    if targets.dim() == 1:
        multi_hot = torch.zeros_like(logits)
        multi_hot.scatter_(1, targets.unsqueeze(1), 1.0)
        targets = multi_hot

    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")  # [B, C]
    probs = torch.sigmoid(logits)
    pt = torch.where(targets == 1, probs, 1 - probs)
    pt = pt.clamp(min=eps, max=1.0 - eps)

    fl = (1 - pt) ** gamma * bce  # [B, C]

    if class_weights is not None:
        # Apply per-class weights across all samples
        w = class_weights.to(logits.device).unsqueeze(0)  # [1, C]
        fl = fl * w
    else:
        fl = fl * alpha

    return fl.mean()


def supcon_loss(features, labels, temperature=0.07):
    """Supervised contrastive loss (SupCon).

    Pulls together embeddings of the same EC class and pushes apart
    embeddings of different classes. Used as an alternative to
    classification loss to learn an embedding space for nearest-neighbor
    retrieval (similar to CLEAN, Yu et al., Science 2023).

    Reference: Khosla et al., "Supervised Contrastive Learning", NeurIPS 2020.

    Args:
        features: L2-normalized embeddings ``[B, D]``.
        labels: Class indices ``[B]``.
        temperature: Softmax temperature (lower = sharper).

    Returns:
        Scalar loss tensor.
    """
    device = features.device
    B = features.shape[0]

    if B <= 1:
        return torch.tensor(0.0, device=device, requires_grad=True)

    # Normalize features
    features = F.normalize(features, dim=-1)

    # Compute pairwise similarity
    sim = torch.mm(features, features.t()) / temperature  # [B, B]

    # Mask: same class = 1, different class = 0
    labels_col = labels.unsqueeze(0)  # [1, B]
    labels_row = labels.unsqueeze(1)  # [B, 1]
    positive_mask = (labels_row == labels_col).float()  # [B, B]

    # Remove self-similarity from mask
    self_mask = torch.eye(B, device=device)
    positive_mask = positive_mask - self_mask

    # Count positives per anchor (skip anchors with no positives)
    num_positives = positive_mask.sum(dim=1)  # [B]
    has_positive = num_positives > 0

    if not has_positive.any():
        return torch.tensor(0.0, device=device, requires_grad=True)

    # Log-sum-exp trick for numerical stability
    logits_max = sim.detach().max(dim=1, keepdim=True).values
    sim = sim - logits_max

    # Denominator: sum over all non-self pairs
    exp_sim = torch.exp(sim) * (1 - self_mask)
    log_denom = torch.log(exp_sim.sum(dim=1, keepdim=True).clamp(min=1e-6))

    # Log probability of positives
    log_prob = sim - log_denom  # [B, B]

    # Mean of log-prob over positive pairs
    mean_log_prob = (positive_mask * log_prob).sum(dim=1) / num_positives.clamp(min=1)

    # Loss: average over anchors that have at least one positive
    loss = -mean_log_prob[has_positive].mean()

    return loss
