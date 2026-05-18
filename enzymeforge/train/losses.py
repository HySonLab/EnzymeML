"""Loss functions for EnzymeForge EC number prediction.

All functions return new tensors (no mutation of inputs).

Functions:
    focal_loss: Per-residue binary focal loss with padding mask.
    ec_focal_loss: Multi-class EC focal loss (single-label or multi-label).
    mixup_ec_focal_loss: Focal loss for mixup-augmented samples.
    hierarchical_ec_loss: 4-level hierarchical EC loss.
    sigmoid_focal_bce: Per-class binary focal loss (ProteInfer-style).
    supcon_loss: Supervised contrastive loss (Khosla et al., NeurIPS 2020).
    mechcon_loss: Mechanism-level contrastive loss at EC level-1/level-2.
    hierarchy_aware_smooth: EC-hierarchy-aware label smoothing matrix.
    edl_loss: Evidential deep learning loss (Dirichlet-based).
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
                  class_weights=None, cofactor_present=None,
                  cofocal_gamma_no_cof=3.0, hierarchy_smooth_matrix=None):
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
        cofactor_present: Optional boolean tensor ``[B]`` indicating whether each
            sample has cofactor annotations.  When provided, enables CofFocal:
            gamma stays at ``gamma`` for cofactor-present samples and increases
            to ``cofocal_gamma_no_cof`` for cofactor-absent samples (harder mining).
        cofocal_gamma_no_cof: Gamma for cofactor-absent samples (default 3.0).
        hierarchy_smooth_matrix: Optional ``[C, C]`` row-normalized soft-target
            matrix from ``hierarchy_aware_smooth()``.  When provided, replaces
            uniform label smoothing with EC-hierarchy-aware smoothing.

    Returns:
        Scalar loss tensor.
    """
    eps = 1e-6
    # Clamp logits to prevent overflow in softmax/cross_entropy
    logits = logits.clamp(-30.0, 30.0)
    if targets.dim() == 1:
        # Single-label: targets are class indices [B]

        # EC-hierarchy-aware label smoothing (Proposal 3)
        if hierarchy_smooth_matrix is not None and label_smoothing > 0:
            # Build soft targets: (1 - eps) * one_hot + eps * hierarchy_row
            C = logits.shape[-1]
            one_hot = torch.zeros_like(logits).scatter_(1, targets.unsqueeze(1), 1.0)
            smooth_targets = hierarchy_smooth_matrix.to(logits.device)[targets]  # [B, C]
            soft_targets = (1.0 - label_smoothing) * one_hot + label_smoothing * smooth_targets
            # Manual cross-entropy with soft targets
            log_probs = torch.log_softmax(logits, dim=-1)
            ce = -(soft_targets * log_probs).sum(dim=-1)  # [B]
        else:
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

        # CofFocal: per-sample gamma based on cofactor availability (Proposal 2)
        if cofactor_present is not None:
            gamma_vec = torch.where(cofactor_present, gamma,
                                    cofocal_gamma_no_cof)  # [B]
            fl = w * (1 - pt) ** gamma_vec * ce
        else:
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


def autoregressive_ec_loss(level_logits, target_ec, full_to_levels,
                           level_weights=(0.25, 0.25, 0.25, 0.25),
                           alpha=0.25, gamma=2.0, class_weights=None,
                           global_weight=0.6):
    """Dual-flow focal loss for the AutoregressiveECHead.

    Combines losses from two prediction flows following HIT-EC design:

    **Local flow** (``level_1`` … ``level_4``): cascaded masked logits with
    teacher forcing — trains the autoregressive path.

    **Global flow** (``global_level_1`` … ``global_level_4``): independent
    per-level predictions — always finite, prevents error cascade.

    Total loss = (1 - global_weight) * local_loss + global_weight * global_loss

    Args:
        level_logits: Dict with local (``level_*``) and global
            (``global_level_*``) logits from ``AutoregressiveECHead``.
        target_ec: Full EC class indices ``[B]``.
        full_to_levels: ``[num_EC, 4]`` tensor mapping full EC index to
            per-level indices.
        level_weights: Loss weight per level (should sum to 1).
        alpha: Focal loss alpha.
        gamma: Focal loss gamma.
        class_weights: Optional per-class weights ``[num_EC]`` for level 4.
        global_weight: Weight for the global flow loss (0.6 = 60% global,
            aligned with HIT-EC beta=0.59).

    Returns:
        Scalar loss tensor (always finite).
    """
    device = target_ec.device
    targets_per_level = full_to_levels.to(device)[target_ec]  # [B, 4]

    local_loss = torch.tensor(0.0, device=device, requires_grad=True)
    global_loss = torch.tensor(0.0, device=device, requires_grad=True)

    for lvl in range(4):
        targets = targets_per_level[:, lvl]
        cw = class_weights if lvl == 3 else None

        # Local flow (cascaded, masked logits — may have -1e9 at target
        # when parent prediction was wrong and target is masked out)
        local_key = f'level_{lvl + 1}'
        if local_key in level_logits:
            logits = level_logits[local_key]
            # Only include samples where the target class is valid (not masked)
            target_logit = logits[torch.arange(logits.size(0), device=device), targets]
            valid = target_logit > -5e4  # threshold between real logits and -6e4 mask
            if valid.any():
                local_loss = local_loss + level_weights[lvl] * ec_focal_loss(
                    logits[valid], targets[valid], alpha=alpha, gamma=gamma,
                    class_weights=cw,
                )

        # Global flow (independent, always finite)
        global_key = f'global_level_{lvl + 1}'
        if global_key in level_logits:
            global_loss = global_loss + level_weights[lvl] * ec_focal_loss(
                level_logits[global_key], targets, alpha=alpha, gamma=gamma,
                class_weights=cw,
            )

    return (1 - global_weight) * local_loss + global_weight * global_loss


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


# ---------------------------------------------------------------------------
# Proposal 1: Mechanism-Level Contrastive Loss (MechCon)
# ---------------------------------------------------------------------------

def mechcon_loss(features, labels, full_to_levels, temperature=0.07,
                 level_weights=(0.5, 0.5)):
    """Mechanism-level contrastive loss at EC level-1 and level-2.

    Multi-granularity supervised contrastive loss that pulls together enzymes
    sharing the same reaction type (level-1) or substrate class (level-2),
    creating mechanism-invariant representations that transfer to unseen EC
    numbers within the same mechanism class.

    Inspired by CLEAN-Contact (2024) and ProtDETR (ICLR 2025), but operates
    at mechanism granularity rather than full-EC granularity.

    Args:
        features: L2-normalized pooled embeddings ``[B, D]``.
        labels: Full EC class indices ``[B]``.
        full_to_levels: ``[num_EC, 4]`` tensor mapping full EC to per-level indices.
        temperature: Contrastive temperature.
        level_weights: Weights for level-1 and level-2 contrastive losses.

    Returns:
        Scalar loss tensor.
    """
    device = features.device
    per_level = full_to_levels.to(device)[labels]  # [B, 4]
    total = torch.tensor(0.0, device=device, requires_grad=True)
    for lvl, w in enumerate(level_weights):
        if w <= 0:
            continue
        level_labels = per_level[:, lvl]  # [B]
        sc = supcon_loss(features, level_labels, temperature=temperature)
        total = total + w * sc
    return total


# ---------------------------------------------------------------------------
# Proposal 3: EC-Hierarchy-Aware Label Smoothing
# ---------------------------------------------------------------------------

def hierarchy_aware_smooth(ec_hierarchy, num_classes):
    """Precompute a ``[C, C]`` hierarchy-aware smoothing matrix.

    Each row ``i`` encodes how similar class ``i`` is to every other class
    based on shared EC prefix depth:
        - Same level-3 prefix (X.Y.Z.*): similarity = 3/4
        - Same level-2 prefix (X.Y.*.*): similarity = 2/4
        - Same level-1 prefix (X.*.*.*): similarity = 1/4
        - Different level-1:             similarity = 0

    Rows are normalized to sum to 1 (excluding self). When used with
    ``label_smoothing > 0``, this redistributes probability mass
    proportionally to EC hierarchy distance instead of uniformly.

    Inspired by GraphEC (Nat Comm 2024) label diffusion, but uses the EC
    tree directly (free, already built) instead of expensive BLAST homology.

    Args:
        ec_hierarchy: Dict ``{full_ec_idx: (l1, l2, l3, l4)}`` from
            ``build_ec_hierarchy()``.
        num_classes: Total number of EC classes.

    Returns:
        Row-normalized similarity matrix ``[C, C]`` (float32 CPU tensor).
    """
    sim = torch.zeros(num_classes, num_classes, dtype=torch.float32)

    # Pre-extract hierarchy tuples for all classes
    hier = {}
    for idx, levels in ec_hierarchy.items():
        if idx < num_classes:
            hier[idx] = levels

    for i in range(num_classes):
        if i not in hier:
            continue
        li = hier[i]
        for j in range(num_classes):
            if i == j or j not in hier:
                continue
            lj = hier[j]
            # Count shared prefix depth
            if li[0] == lj[0]:
                if li[1] == lj[1]:
                    if li[2] == lj[2]:
                        sim[i, j] = 3.0 / 4.0
                    else:
                        sim[i, j] = 2.0 / 4.0
                else:
                    sim[i, j] = 1.0 / 4.0

    # Row-normalize (each row sums to 1, excluding self)
    row_sums = sim.sum(dim=1, keepdim=True).clamp(min=1e-8)
    sim = sim / row_sums

    return sim


# ---------------------------------------------------------------------------
# Proposal 4: Evidential Deep Learning Loss
# ---------------------------------------------------------------------------

def edl_loss(alpha_params, targets, num_classes, epoch=0, annealing_epochs=10):
    """Evidential deep learning loss for uncertainty-aware EC prediction.

    Uses a Dirichlet distribution over class probabilities to provide
    calibrated uncertainty (epistemic vs aleatoric) without ensemble overhead.

    Loss = E[CE] + KL(Dir(alpha) || Dir(1)) with annealing.

    Inspired by HIT-EC (Nat Comm 2026) evidential deep learning for
    trustworthy EC prediction.

    Args:
        alpha_params: Dirichlet concentration parameters ``[B, C]``
            (output of EvidentialClassifier, all > 0).
        targets: Class indices ``[B]``.
        num_classes: Number of classes.
        epoch: Current training epoch (for KL annealing).
        annealing_epochs: Number of epochs to anneal KL weight from 0 to 1.

    Returns:
        Scalar loss tensor.
    """
    device = alpha_params.device
    B = alpha_params.shape[0]

    # One-hot encode targets
    one_hot = torch.zeros(B, num_classes, device=device)
    one_hot.scatter_(1, targets.unsqueeze(1), 1.0)

    S = alpha_params.sum(dim=-1, keepdim=True)  # Dirichlet strength [B, 1]

    # Expected cross-entropy under Dirichlet
    expected_ce = (one_hot * (torch.digamma(S) - torch.digamma(alpha_params))).sum(dim=-1)

    # KL divergence: Dir(alpha) || Dir(1)
    # Remove evidence for the correct class to avoid penalizing correct predictions
    alpha_tilde = alpha_params - one_hot + 1.0  # remove true-class evidence
    alpha_tilde = alpha_tilde.clamp(min=1.0)
    S_tilde = alpha_tilde.sum(dim=-1, keepdim=True)

    kl = (torch.lgamma(S_tilde) - torch.lgamma(torch.tensor(num_classes, dtype=torch.float32, device=device))
          - torch.lgamma(alpha_tilde).sum(dim=-1, keepdim=True)
          + ((alpha_tilde - 1.0) * (torch.digamma(alpha_tilde) - torch.digamma(S_tilde))).sum(dim=-1, keepdim=True))
    kl = kl.squeeze(-1)

    # Annealing coefficient for KL
    annealing = min(1.0, epoch / max(annealing_epochs, 1))

    loss = (expected_ce + annealing * kl).mean()
    return loss
