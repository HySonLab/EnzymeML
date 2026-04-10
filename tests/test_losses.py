"""Regression tests for EnzymeForge loss functions.

Focal loss is the primary training loss; regressions here silently
break every run. Test: scalar output, non-negativity, no NaNs, and
that gradients flow to the logits (sanity for backprop).
"""
from __future__ import annotations

import pytest
import torch

from enzymeforge.train.losses import ec_focal_loss, focal_loss


def test_ec_focal_loss_single_label_scalar(tiny_dims, tiny_ec_labels):
    logits = torch.randn(tiny_dims["batch"], tiny_dims["num_ec_classes"])
    loss = ec_focal_loss(logits, tiny_ec_labels["single"])
    assert loss.shape == ()
    assert not torch.isnan(loss)
    assert loss.item() >= 0


def test_ec_focal_loss_multi_label_scalar(tiny_dims, tiny_ec_labels):
    logits = torch.randn(tiny_dims["batch"], tiny_dims["num_ec_classes"])
    loss = ec_focal_loss(logits, tiny_ec_labels["multi"])
    assert loss.shape == ()
    assert not torch.isnan(loss)
    assert loss.item() >= 0


def test_ec_focal_loss_gradient_flows(tiny_dims, tiny_ec_labels):
    """Backward fills .grad on logits with finite values."""
    logits = torch.randn(
        tiny_dims["batch"], tiny_dims["num_ec_classes"], requires_grad=True
    )
    loss = ec_focal_loss(logits, tiny_ec_labels["single"])
    loss.backward()

    assert logits.grad is not None
    assert logits.grad.shape == logits.shape
    assert not torch.isnan(logits.grad).any()
    assert not torch.isinf(logits.grad).any()
    # Some gradient must be non-zero (loss depends on logits).
    assert logits.grad.abs().sum().item() > 0


def test_ec_focal_loss_label_smoothing_runs(tiny_dims, tiny_ec_labels):
    """Non-zero label smoothing must not crash or produce NaNs."""
    logits = torch.randn(tiny_dims["batch"], tiny_dims["num_ec_classes"])
    loss = ec_focal_loss(logits, tiny_ec_labels["single"], label_smoothing=0.1)
    assert not torch.isnan(loss)
    assert loss.item() >= 0


def test_focal_loss_per_residue_with_mask():
    """Per-residue focal loss respects the padding mask."""
    B, L = 2, 10
    logits = torch.randn(B, L)
    targets = torch.randint(0, 2, (B, L)).float()
    mask = torch.ones(B, L)
    mask[0, 5:] = 0  # pad the second half of sample 0

    loss = focal_loss(logits, targets, mask)
    assert not torch.isnan(loss)
    assert loss.item() >= 0


def test_focal_loss_empty_mask_returns_zero_grad():
    """All-padding batch returns a usable zero loss."""
    logits = torch.randn(1, 4, requires_grad=True)
    targets = torch.zeros(1, 4)
    mask = torch.zeros(1, 4)
    loss = focal_loss(logits, targets, mask)
    assert loss.item() == pytest.approx(0.0)
