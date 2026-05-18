"""Build EC hierarchy tensors for the autoregressive head.

Extracted from v1's ``train_enzymeforge.py:build_ec_tree`` so v2 can
import it without depending on v1's config loader or path conventions.
"""
from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)


def build_ec_tree_from_mapping(
    idx_to_ec: dict[int, str],
) -> tuple[dict[str, torch.Tensor], tuple[int, ...]]:
    """Build EC tree tensors from an ``idx_to_ec`` mapping.

    Parameters
    ----------
    idx_to_ec : dict[int, str]
        Maps each flat EC class index to its dotted EC string
        (e.g. ``{0: "1.1.1.1", 1: "2.7.11.1", ...}``).

    Returns
    -------
    ec_tree : dict
        ``child_mask_l1l2``, ``child_mask_l2l3``, ``child_mask_l3l4``
        (boolean parent→child masks) and ``full_to_levels`` (``[N, 4]``
        mapping full EC index → per-level indices).
    ec_level_sizes : tuple of 4 ints
        ``(num_L1, num_L2, num_L3, num_L4)`` unique prefixes per level.
    """
    level_sets: list[set[str]] = [set(), set(), set(), set()]
    for ec_str in idx_to_ec.values():
        parts = str(ec_str).split(".")
        for lvl in range(4):
            if lvl < len(parts):
                key = ".".join(parts[: lvl + 1])
                level_sets[lvl].add(key)

    level_maps: list[dict[str, int]] = []
    for lvl in range(4):
        sorted_keys = sorted(level_sets[lvl])
        level_maps.append({k: i for i, k in enumerate(sorted_keys)})

    ec_level_sizes = tuple(len(lm) for lm in level_maps)
    num_full = len(idx_to_ec)

    full_to_levels = torch.zeros(num_full, 4, dtype=torch.long)
    for full_idx, ec_str in idx_to_ec.items():
        parts = str(ec_str).split(".")
        for lvl in range(4):
            if lvl < len(parts):
                key = ".".join(parts[: lvl + 1])
                full_to_levels[full_idx, lvl] = level_maps[lvl].get(key, 0)

    child_mask_l1l2 = torch.zeros(
        ec_level_sizes[0], ec_level_sizes[1], dtype=torch.bool
    )
    child_mask_l2l3 = torch.zeros(
        ec_level_sizes[1], ec_level_sizes[2], dtype=torch.bool
    )
    child_mask_l3l4 = torch.zeros(
        ec_level_sizes[2], ec_level_sizes[3], dtype=torch.bool
    )

    for full_idx in range(num_full):
        l1_idx = full_to_levels[full_idx, 0].item()
        l2_idx = full_to_levels[full_idx, 1].item()
        l3_idx = full_to_levels[full_idx, 2].item()
        child_mask_l1l2[l1_idx, l2_idx] = True
        child_mask_l2l3[l2_idx, l3_idx] = True
        child_mask_l3l4[l3_idx, full_idx] = True

    ec_tree = {
        "child_mask_l1l2": child_mask_l1l2,
        "child_mask_l2l3": child_mask_l2l3,
        "child_mask_l3l4": child_mask_l3l4,
        "full_to_levels": full_to_levels,
    }

    logger.info(
        "EC tree: levels %s, masks L1→L2 %s, L2→L3 %s, L3→L4 %s",
        ec_level_sizes,
        child_mask_l1l2.shape,
        child_mask_l2l3.shape,
        child_mask_l3l4.shape,
    )
    return ec_tree, ec_level_sizes
