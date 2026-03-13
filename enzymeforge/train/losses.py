"""Loss functions for EnzymeForge EC number prediction.

All functions return new tensors (no mutation of inputs).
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
    fl = alpha * (1 - pt) ** gamma * bce
    masked_fl = fl * mask

    denom = mask.sum()
    if denom == 0:
        return torch.tensor(0.0, device=logits.device, requires_grad=True)
    return masked_fl.sum() / denom


def ec_focal_loss(logits, targets, alpha=0.25, gamma=2.0):
    """Focal loss for multi-class EC number prediction.

    Handles class imbalance by down-weighting well-classified examples.
    Works for both multi-label (sigmoid) and single-label (softmax) setups.

    Args:
        logits: Raw model output ``[B, C]`` (C = num_ec_classes).
        targets: Ground truth labels ``[B, C]`` (multi-hot) or ``[B]`` (class indices).
        alpha: Balancing factor.
        gamma: Focusing parameter.

    Returns:
        Scalar loss tensor.
    """
    if targets.dim() == 1:
        # Single-label: targets are class indices [B]
        ce = F.cross_entropy(logits, targets, reduction="none")  # [B]
        probs = torch.softmax(logits, dim=-1)
        pt = probs[torch.arange(probs.shape[0], device=probs.device), targets]  # [B]
        fl = alpha * (1 - pt) ** gamma * ce
        return fl.mean()

    # Multi-label: targets are multi-hot [B, C]
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")  # [B, C]
    probs = torch.sigmoid(logits)
    pt = torch.where(targets == 1, probs, 1 - probs)
    fl = alpha * (1 - pt) ** gamma * bce
    return fl.mean()
