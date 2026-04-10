"""Regression tests for feature extraction utilities.

Covers `get_adjacency_matrix` determinism, shape, binarity, symmetry,
and NaN handling. These are the invariants the GearNet message-passing
relies on; a silent regression here would corrupt every training run.
"""
from __future__ import annotations

import torch

from enzymeforge.utils.features_extractors import get_adjacency_matrix


def test_adjacency_shape(tiny_batch, tiny_dims):
    """Adjacency matrix has shape [B, L, L]."""
    adj = get_adjacency_matrix(tiny_batch["structure"])
    assert adj.shape == (tiny_dims["batch"], tiny_dims["seq_len"], tiny_dims["seq_len"])


def test_adjacency_binary(tiny_batch):
    """Every entry is exactly 0.0 or 1.0."""
    adj = get_adjacency_matrix(tiny_batch["structure"])
    unique = torch.unique(adj)
    for v in unique:
        assert v.item() in (0.0, 1.0), f"Non-binary adjacency value: {v.item()}"


def test_adjacency_symmetric(tiny_batch):
    """Adjacency is symmetric per batch element (distances are symmetric)."""
    adj = get_adjacency_matrix(tiny_batch["structure"])
    for b in range(adj.shape[0]):
        assert torch.allclose(adj[b], adj[b].T)


def test_adjacency_deterministic(tiny_batch):
    """Same input → same output. No randomness in the adjacency pipeline."""
    a = get_adjacency_matrix(tiny_batch["structure"])
    b = get_adjacency_matrix(tiny_batch["structure"])
    assert torch.equal(a, b)


def test_adjacency_threshold_monotonic(tiny_batch):
    """Larger cutoff ⇒ same-or-more edges."""
    small = get_adjacency_matrix(tiny_batch["structure"], threshold=4.0)
    large = get_adjacency_matrix(tiny_batch["structure"], threshold=20.0)
    assert large.sum() >= small.sum()


def test_adjacency_handles_nan_rows():
    """NaN CA coordinates produce zeroed rows/columns (no NaN propagation)."""
    structure = torch.randn(1, 8, 5, 3)
    structure[0, 3, 1, :] = float("nan")  # CA of residue 3 is NaN

    adj = get_adjacency_matrix(structure)
    assert not torch.isnan(adj).any()
    assert adj[0, 3, :].sum() == 0, "NaN residue row must be all zeros"
    assert adj[0, :, 3].sum() == 0, "NaN residue column must be all zeros"


def test_cofactor_feature_shape_invariant(tiny_batch, tiny_dims):
    """Cofactor fixture matches the [B, L, 21] contract asserted elsewhere."""
    cofactor = tiny_batch["cofactor"]
    assert cofactor.shape == (
        tiny_dims["batch"],
        tiny_dims["seq_len"],
        tiny_dims["cofactor_dim"],
    )
    assert cofactor.dtype == torch.float32
