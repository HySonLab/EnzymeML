"""Tests for :mod:`enzymeforge_v2.bridgenet_quad`."""
from __future__ import annotations

import pytest
import torch

from enzymeforge_v2.bridgenet_quad import BridgeNetQuadConcat, BridgeNetQuadGated


# ---------------------------------------------------------------------------
# BridgeNetQuadConcat
# ---------------------------------------------------------------------------


class TestBridgeNetQuadConcatBasics:
    def test_forward_shape_4_branches(self):
        bnet = BridgeNetQuadConcat(hidden_dim=32, num_branches=4)
        branches = [torch.randn(2, 10, 32) for _ in range(4)]
        out = bnet(branches)
        assert out.shape == (2, 10, 32)

    def test_forward_shape_3_branches(self):
        """The module generalizes below 4 — 3-branch still works."""
        bnet = BridgeNetQuadConcat(hidden_dim=16, num_branches=3)
        branches = [torch.randn(1, 5, 16) for _ in range(3)]
        out = bnet(branches)
        assert out.shape == (1, 5, 16)

    def test_wrong_branch_count_raises(self):
        bnet = BridgeNetQuadConcat(hidden_dim=16, num_branches=4)
        with pytest.raises(ValueError, match="Expected 4 branches"):
            bnet([torch.randn(1, 5, 16), torch.randn(1, 5, 16)])

    def test_wrong_branch_dim_raises(self):
        bnet = BridgeNetQuadConcat(hidden_dim=16, num_branches=2)
        with pytest.raises(ValueError, match="last-dim"):
            bnet([torch.randn(1, 5, 16), torch.randn(1, 5, 8)])

    def test_num_branches_zero_rejected(self):
        with pytest.raises(ValueError, match=">= 1"):
            BridgeNetQuadConcat(hidden_dim=16, num_branches=0)


class TestBridgeNetQuadConcatBackward:
    def test_gradients_reach_every_branch(self):
        bnet = BridgeNetQuadConcat(hidden_dim=8, num_branches=4)
        branches = [
            torch.randn(1, 3, 8, requires_grad=True) for _ in range(4)
        ]
        out = bnet(branches)
        out.sum().backward()
        for i, b in enumerate(branches):
            assert b.grad is not None, f"branch {i} missing grad"
            assert torch.isfinite(b.grad).all()
            assert b.grad.abs().sum() > 0

    def test_output_finite(self):
        bnet = BridgeNetQuadConcat(hidden_dim=8, num_branches=4)
        branches = [torch.randn(1, 3, 8) for _ in range(4)]
        assert torch.isfinite(bnet(branches)).all()


# ---------------------------------------------------------------------------
# BridgeNetQuadGated
# ---------------------------------------------------------------------------


class TestBridgeNetQuadGatedBasics:
    def test_forward_shape(self):
        bnet = BridgeNetQuadGated(hidden_dim=16, num_branches=4)
        branches = [torch.randn(2, 8, 16) for _ in range(4)]
        out = bnet(branches)
        assert out.shape == (2, 8, 16)

    def test_wrong_branch_count_raises(self):
        bnet = BridgeNetQuadGated(hidden_dim=16, num_branches=4)
        with pytest.raises(ValueError, match="Expected 4 branches"):
            bnet([torch.randn(1, 3, 16) for _ in range(3)])

    def test_wrong_branch_dim_raises(self):
        bnet = BridgeNetQuadGated(hidden_dim=16, num_branches=2)
        with pytest.raises(ValueError, match="last-dim"):
            bnet([torch.randn(1, 5, 16), torch.randn(1, 5, 4)])


class TestBridgeNetQuadGatedBackward:
    def test_gradients_flow_through_gates(self):
        bnet = BridgeNetQuadGated(hidden_dim=16, num_branches=4)
        branches = [
            torch.randn(1, 3, 16, requires_grad=True) for _ in range(4)
        ]
        out = bnet(branches)
        out.sum().backward()
        for b in branches:
            assert b.grad is not None
            assert torch.isfinite(b.grad).all()

    def test_gate_weights_sum_to_one_per_position(self):
        """Inspect the gate output directly to verify softmax normalization."""
        bnet = BridgeNetQuadGated(hidden_dim=16, num_branches=4)
        branches = [torch.randn(1, 5, 16) for _ in range(4)]
        # Reproduce the internal gate computation.
        concatenated = torch.cat(branches, dim=-1)
        gate_scores = bnet.gate(concatenated)
        weights = torch.softmax(gate_scores, dim=-1)
        assert weights.shape == (1, 5, 4)
        sums = weights.sum(dim=-1)
        assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)

    def test_output_finite(self):
        bnet = BridgeNetQuadGated(hidden_dim=16, num_branches=4)
        branches = [torch.randn(1, 5, 16) for _ in range(4)]
        assert torch.isfinite(bnet(branches)).all()
