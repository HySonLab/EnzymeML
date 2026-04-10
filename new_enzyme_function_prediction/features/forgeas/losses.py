"""ForgeAS training losses (milestone M4).

Implements the three training objectives from §4.7 of
``new_enzyme_function_prediction/docs/forgeas_design.md``:

1. **Head A — catalytic BCE** with positive-class weighting and an
   optional sampling mask that implements the 1:10 hard-negative
   sampling strategy from §5.2. Helper :func:`sample_hard_negatives`
   builds the mask from per-residue labels + Cα coordinates.
2. **Head B — EC triplet margin** with in-batch hardest-positive /
   hardest-negative mining in cosine space, grouped by EC at a
   configurable digit level (default 3 digits, e.g. ``2.7.11`` → same
   family). Skips anchors with no positive or no negative in the batch.
3. **Head C — masked-LM cross-entropy** computed only over randomly
   selected positions (default 15 %). Helper :func:`sample_mlm_mask`
   builds the per-residue boolean mask.

The total loss weighting ``λ_bce · L_A + λ_ec · L_B + λ_mlm · L_C`` is
handled by the training loop (M5), not here — losses.py only provides
the individual scalars so the training loop can log them separately.
"""
from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

DEFAULT_CATALYTIC_POS_WEIGHT = 10.0
DEFAULT_NEGATIVE_RATIO = 10
DEFAULT_HARD_NEGATIVE_FRACTION = 0.3
DEFAULT_HARD_NEGATIVE_RADIUS = 8.0  # Å

DEFAULT_TRIPLET_MARGIN = 0.2
DEFAULT_EC_LEVEL = 3

DEFAULT_MLM_MASK_PROB = 0.15


# ---------------------------------------------------------------------------
# Head A — catalytic BCE + hard-negative sampling helper
# ---------------------------------------------------------------------------

def catalytic_bce_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    pos_weight: float = DEFAULT_CATALYTIC_POS_WEIGHT,
    sampling_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Binary cross-entropy on per-residue catalytic logits.

    Parameters
    ----------
    logits : Tensor ``[L]``
        Pre-sigmoid logits from :attr:`ForgeASOutput.catalytic_logits`.
    labels : Tensor ``[L]``
        Binary catalytic labels (float). Values in ``{0.0, 1.0}``.
    pos_weight : float
        Scalar weight applied to the positive class inside
        ``binary_cross_entropy_with_logits``. Default 10.0 matches §4.7 —
        calibrated for the 1:10 positive:negative ratio produced by
        :func:`sample_hard_negatives`.
    sampling_mask : Tensor ``[L]`` bool or None
        If provided, only residues marked ``True`` contribute to the
        loss. Used to drop sampled-out negatives. If all entries are
        ``False``, returns a scalar zero tensor connected to ``logits``
        so the optimizer can still step through the computation graph.

    Returns
    -------
    Scalar ``Tensor``. The loss is the mean over the selected residues.
    """
    if logits.shape != labels.shape:
        raise ValueError(
            f"logits {tuple(logits.shape)} and labels {tuple(labels.shape)} must match"
        )

    pw = torch.tensor(pos_weight, dtype=logits.dtype, device=logits.device)
    per_residue = F.binary_cross_entropy_with_logits(
        logits.float(), labels.float(), pos_weight=pw, reduction="none"
    )  # [L]

    if sampling_mask is None:
        return per_residue.mean()

    if sampling_mask.shape != logits.shape:
        raise ValueError(
            f"sampling_mask {tuple(sampling_mask.shape)} must match logits {tuple(logits.shape)}"
        )

    mask_f = sampling_mask.to(per_residue.dtype)
    denom = mask_f.sum()
    if denom.item() == 0:
        # Degenerate: no samples selected. Return a differentiable zero so the
        # training loop doesn't crash on an all-masked batch.
        return (per_residue * 0.0).sum()

    return (per_residue * mask_f).sum() / denom


def sample_hard_negatives(
    labels: torch.Tensor,
    ca_coords: torch.Tensor,
    *,
    num_negatives_per_positive: int = DEFAULT_NEGATIVE_RATIO,
    hard_negative_fraction: float = DEFAULT_HARD_NEGATIVE_FRACTION,
    hard_negative_radius: float = DEFAULT_HARD_NEGATIVE_RADIUS,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Build a boolean sampling mask per §5.2 of the design doc.

    All positive (catalytic) residues are always included. Negatives are
    sampled at a fixed ratio; of those negatives, ``hard_negative_fraction``
    are drawn from residues within ``hard_negative_radius`` Å of a
    catalytic residue (i.e. the "active-site rim") and the rest are drawn
    uniformly from the remaining residues.

    Parameters
    ----------
    labels : Tensor ``[L]``
        Binary catalytic labels (0 or 1).
    ca_coords : Tensor ``[L, 3]``
        Cα coordinates. NaN rows are treated as "no position" — they
        cannot be hard negatives and are only eligible as random negatives.
    num_negatives_per_positive : int
        Target negative-to-positive ratio. Default 10.
    hard_negative_fraction : float
        Fraction of sampled negatives to draw from the active-site rim.
        Default 0.3.
    hard_negative_radius : float
        "Near catalytic" cutoff in Å. Default 8.0.
    generator : torch.Generator or None
        Random generator for reproducibility.

    Returns
    -------
    Tensor ``[L]`` bool. ``True`` for selected positives and negatives.

    Notes
    -----
    If the protein has zero catalytic residues, the mask is all-zeros
    (the protein contributes no signal to this loss and :func:`catalytic_bce_loss`
    returns a differentiable zero).
    """
    length = int(labels.shape[0])
    device = labels.device

    pos_idx = (labels > 0.5).nonzero(as_tuple=True)[0]
    neg_idx = (labels <= 0.5).nonzero(as_tuple=True)[0]
    num_pos = int(pos_idx.numel())
    num_neg_total = int(neg_idx.numel())

    mask = torch.zeros(length, dtype=torch.bool, device=device)
    if num_pos == 0 or num_neg_total == 0:
        # Still mark positives (none) — nothing to do.
        mask[pos_idx] = True
        return mask
    mask[pos_idx] = True

    target_negs = num_pos * num_negatives_per_positive
    target_negs = min(target_negs, num_neg_total)
    target_hard = int(round(target_negs * hard_negative_fraction))

    # Compute distance from each negative to the nearest positive.
    # NaN coordinates are treated as "infinity" so they fall outside the rim.
    nan_row = torch.isnan(ca_coords).any(dim=-1)
    neg_coords = ca_coords[neg_idx]
    pos_coords = ca_coords[pos_idx]

    # If all positives are NaN, fall back to purely random sampling.
    pos_nan = torch.isnan(pos_coords).any(dim=-1)
    if pos_nan.all():
        rim_mask = torch.zeros(num_neg_total, dtype=torch.bool, device=device)
    else:
        pos_valid = pos_coords[~pos_nan]
        # Replace NaN negative rows with a sentinel that is always > radius.
        safe_neg = torch.where(
            nan_row[neg_idx].unsqueeze(-1),
            torch.full_like(neg_coords, 1e9),
            neg_coords,
        )
        dists = torch.cdist(safe_neg, pos_valid)  # [num_neg_total, num_pos_valid]
        min_dist = dists.min(dim=-1).values
        rim_mask = min_dist < hard_negative_radius

    rim_neg_local = rim_mask.nonzero(as_tuple=True)[0]
    bulk_neg_local = (~rim_mask).nonzero(as_tuple=True)[0]

    # Sample hard negatives from the rim pool (or as many as available).
    num_hard = min(target_hard, int(rim_neg_local.numel()))
    num_bulk = target_negs - num_hard
    # If we couldn't get enough hard negatives, pull the slack from bulk.
    num_bulk = min(num_bulk, int(bulk_neg_local.numel()))

    if num_hard > 0:
        perm = torch.randperm(int(rim_neg_local.numel()), generator=generator, device=device)
        chosen_rim_local = rim_neg_local[perm[:num_hard]]
        mask[neg_idx[chosen_rim_local]] = True
    if num_bulk > 0:
        perm = torch.randperm(int(bulk_neg_local.numel()), generator=generator, device=device)
        chosen_bulk_local = bulk_neg_local[perm[:num_bulk]]
        mask[neg_idx[chosen_bulk_local]] = True

    return mask


# ---------------------------------------------------------------------------
# Head B — EC triplet margin with in-batch hardest mining
# ---------------------------------------------------------------------------

def ec_at_level(ec_str: str, level: int = DEFAULT_EC_LEVEL) -> str:
    """Return the first ``level`` dot-separated components of an EC number.

    Parameters
    ----------
    ec_str : str
        EC number like ``"2.7.11.1"`` or ``"2.7.11.-"``.
    level : int
        Number of leading components to keep. Default 3.

    Returns
    -------
    str

    Examples
    --------
    >>> ec_at_level("2.7.11.1")
    '2.7.11'
    >>> ec_at_level("1.-.-.-", level=2)
    '1.-'
    """
    if not isinstance(ec_str, str):
        raise TypeError(f"ec_str must be str, got {type(ec_str).__name__}")
    parts = ec_str.split(".")
    if len(parts) < level:
        # Pad with dashes so shorter strings still produce a well-defined key.
        parts = parts + ["-"] * (level - len(parts))
    return ".".join(parts[:level])


def ec_triplet_loss(
    embeddings: torch.Tensor,
    ec_labels: Sequence[str],
    *,
    margin: float = DEFAULT_TRIPLET_MARGIN,
    ec_digit_level: int = DEFAULT_EC_LEVEL,
) -> torch.Tensor:
    """In-batch hardest-mining triplet margin loss on EC family labels.

    Works in cosine-distance space: assumes ``embeddings`` are L2-normalized
    (as produced by :attr:`ForgeASOutput.ec_embedding`). Cosine distance is
    ``1 - u · v``, range ``[0, 2]``.

    For each anchor:
      - Hardest positive = same-EC sample with the **largest** distance.
      - Hardest negative = different-EC sample with the **smallest** distance.
      - Per-anchor loss = ``max(d(a, p) - d(a, n) + margin, 0)``.

    Anchors without any same-class positive or any different-class negative
    in the batch are skipped (they contribute 0 to the mean).

    Parameters
    ----------
    embeddings : Tensor ``[B, D]``
        L2-normalized per-protein EC embeddings.
    ec_labels : sequence of str, length ``B``
        EC number per protein. Truncated to ``ec_digit_level`` for grouping.
    margin : float
        Triplet margin. Default 0.2.
    ec_digit_level : int
        EC digit level used for grouping positives/negatives. Default 3
        (e.g. ``2.7.11`` from ``2.7.11.1``).

    Returns
    -------
    Scalar ``Tensor``. Returns a differentiable zero if the batch
    contains no valid triplet (e.g. all samples share the same EC).
    """
    if embeddings.dim() != 2:
        raise ValueError(
            f"embeddings must be [B, D], got shape {tuple(embeddings.shape)}"
        )
    batch_size = embeddings.shape[0]
    if len(ec_labels) != batch_size:
        raise ValueError(
            f"ec_labels length {len(ec_labels)} does not match batch size {batch_size}"
        )

    # Early exit: no triplets possible with fewer than 2 samples.
    if batch_size < 2:
        return (embeddings * 0.0).sum()

    # Cosine distance matrix: 1 - U @ U.T for unit-norm U.
    # Even if embeddings are not perfectly unit-norm we still use this as a
    # monotone distance; the model's F.normalize in ForgeASModel ensures
    # they are in practice.
    sim = embeddings @ embeddings.t()
    distance = 1.0 - sim  # [B, B], diagonal ≈ 0

    # Group labels at the configured level.
    grouped = [ec_at_level(label, ec_digit_level) for label in ec_labels]
    # Build a [B, B] bool matrix where entry (i, j) is True iff they share EC.
    label_eq = torch.tensor(
        [[gi == gj for gj in grouped] for gi in grouped],
        dtype=torch.bool,
        device=embeddings.device,
    )
    eye = torch.eye(batch_size, dtype=torch.bool, device=embeddings.device)

    same_class = label_eq & ~eye       # same EC, not self
    diff_class = ~label_eq              # different EC

    # Hardest positive per row: largest distance among same-class samples.
    # If a row has no same-class samples, mark it invalid and skip.
    has_pos = same_class.any(dim=-1)
    has_neg = diff_class.any(dim=-1)
    valid = has_pos & has_neg
    if not valid.any():
        return (embeddings * 0.0).sum()

    # For hardest positive: mask out non-same-class by setting their distance
    # to -infinity, then take max.
    pos_scores = distance.masked_fill(~same_class, float("-inf"))
    hardest_pos_dist = pos_scores.max(dim=-1).values  # [B]

    # For hardest negative: mask out non-different-class by setting distance
    # to +infinity, then take min.
    neg_scores = distance.masked_fill(~diff_class, float("inf"))
    hardest_neg_dist = neg_scores.min(dim=-1).values  # [B]

    per_anchor_loss = F.relu(hardest_pos_dist - hardest_neg_dist + margin)  # [B]
    per_anchor_loss = per_anchor_loss[valid]
    return per_anchor_loss.mean()


# ---------------------------------------------------------------------------
# Head C — masked-LM cross-entropy
# ---------------------------------------------------------------------------

def masked_lm_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Cross-entropy loss for the masked-AA reconstruction head.

    Parameters
    ----------
    logits : Tensor ``[L, num_aa]``
        Per-residue AA logits from :attr:`ForgeASOutput.mlm_logits`.
    targets : Tensor ``[L]`` long
        Ground-truth AA indices (0..num_aa-1). Non-standard residues
        should be encoded as a special "ignore" index ``< 0``; such
        positions are excluded from the loss regardless of ``mask``.
    mask : Tensor ``[L]`` bool or None
        If provided, only residues marked ``True`` contribute to the
        loss. Typically produced by :func:`sample_mlm_mask`. If ``None``,
        the loss is computed over every position with a non-negative
        target.

    Returns
    -------
    Scalar ``Tensor``. Returns a differentiable zero if no positions
    remain after masking.
    """
    if logits.dim() != 2:
        raise ValueError(
            f"logits must be [L, num_aa], got shape {tuple(logits.shape)}"
        )
    if targets.shape != (logits.shape[0],):
        raise ValueError(
            f"targets {tuple(targets.shape)} must match [L]={logits.shape[0]}"
        )

    valid = targets >= 0
    if mask is not None:
        if mask.shape != targets.shape:
            raise ValueError(
                f"mask {tuple(mask.shape)} must match [L]={logits.shape[0]}"
            )
        valid = valid & mask

    if not valid.any():
        return (logits * 0.0).sum()

    sel_logits = logits[valid]
    sel_targets = targets[valid].long()
    return F.cross_entropy(sel_logits, sel_targets)


def sample_mlm_mask(
    length: int,
    prob: float = DEFAULT_MLM_MASK_PROB,
    *,
    generator: Optional[torch.Generator] = None,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Return a ``[length]`` bool mask with each position True w.p. ``prob``.

    Guarantees at least one True entry when ``length > 0`` and ``prob > 0``
    by sampling one extra position if the Bernoulli draw comes back empty.
    This avoids degenerate all-False masks that would zero out the loss
    early in training (before the model has learned anything).
    """
    if prob <= 0:
        return torch.zeros(length, dtype=torch.bool, device=device)
    if length == 0:
        return torch.zeros(0, dtype=torch.bool, device=device)

    probs = torch.full((length,), prob, device=device)
    draw = torch.bernoulli(probs, generator=generator).to(torch.bool)
    if not draw.any():
        # Force at least one position to be masked.
        idx = torch.randint(
            low=0, high=length, size=(1,), generator=generator, device=device
        )
        draw[idx] = True
    return draw


# ---------------------------------------------------------------------------
# Helper: encode an AA sequence to target indices for the MLM head
# ---------------------------------------------------------------------------

def sequence_to_mlm_targets(
    sequence: str,
    aa_alphabet: str = "ACDEFGHIKLMNPQRSTVWY",
) -> torch.Tensor:
    """Encode an amino-acid string as ``[L]`` long target indices.

    Non-standard residues (X, B, Z, U, O, *, gap, ...) are encoded as ``-1``
    so :func:`masked_lm_loss` excludes them regardless of the sampling mask.
    """
    aa_to_idx = {aa: i for i, aa in enumerate(aa_alphabet)}
    targets = torch.full((len(sequence),), -1, dtype=torch.long)
    for i, aa in enumerate(sequence):
        idx = aa_to_idx.get(aa.upper())
        if idx is not None:
            targets[i] = idx
    return targets
