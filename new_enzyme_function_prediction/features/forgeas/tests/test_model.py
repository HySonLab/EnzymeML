"""Tests for ForgeAS milestone M3 — model skeleton.

Focuses on: forward/backward correctness, output shapes and dtypes,
unit-norm invariants on the active-site embedding and EC head, optional
outputs, input validation, determinism under eval mode, and a quick
parameter-count sanity check against §4.7 of the design doc (~2.4M
trainable params).

All tests run on CPU with tiny proteins (L = 5–20) so the whole suite
finishes in well under 5 seconds.
"""
from __future__ import annotations

import pytest
import torch

from new_enzyme_function_prediction.features.forgeas.graph import (
    NODE_FEATURE_DIM,
    build_protein_graph,
)
from new_enzyme_function_prediction.features.forgeas.model import (
    DEFAULT_ACTIVE_SITE_DIM,
    DEFAULT_EC_EMBED_DIM,
    DEFAULT_ESM_DIM,
    DEFAULT_HIDDEN_DIM,
    DEFAULT_NUM_AA,
    CrossAttentionLayer,
    DualCrossAttention,
    ForgeASModel,
    ForgeASOutput,
    StructureBranch,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_linear_backbone(length: int, spacing: float = 3.8) -> torch.Tensor:
    """Tiny synthetic backbone — identical to the one used in test_graph.py."""
    coords = torch.zeros(length, 5, 3)
    for i in range(length):
        ca = torch.tensor([i * spacing, 0.0, 0.0])
        coords[i, 0] = ca + torch.tensor([-1.46, 0.0, 0.0])
        coords[i, 1] = ca
        coords[i, 2] = ca + torch.tensor([0.55, 1.40, 0.0])
        coords[i, 3] = ca + torch.tensor([1.75, 1.40, 0.2])
        coords[i, 4] = ca + torch.tensor([0.0, -1.5, 0.0])
    return coords


@pytest.fixture
def tiny_graph():
    """A 10-residue protein graph from a linear backbone."""
    seq = "ACDEFGHIKL"
    coords = _make_linear_backbone(10)
    return build_protein_graph(seq, coords)


@pytest.fixture
def tiny_esm():
    """A 10 × 1280 synthetic ESM-2 embedding."""
    torch.manual_seed(0)
    return torch.randn(10, DEFAULT_ESM_DIM)


@pytest.fixture
def model():
    """A small ForgeAS model. Same hidden_dim/num_heads as the default."""
    torch.manual_seed(0)
    return ForgeASModel()


# ---------------------------------------------------------------------------
# StructureBranch — shape + backward
# ---------------------------------------------------------------------------


class TestStructureBranch:
    def test_forward_shape(self, tiny_graph):
        branch = StructureBranch()
        out = branch(tiny_graph)
        assert out.shape == (tiny_graph.num_nodes, DEFAULT_HIDDEN_DIM)

    def test_backward_runs(self, tiny_graph):
        branch = StructureBranch()
        out = branch(tiny_graph)
        loss = out.sum()
        loss.backward()
        # At least one learnable parameter must have received a finite gradient
        grads = [
            p.grad for p in branch.parameters() if p.requires_grad and p.grad is not None
        ]
        assert any(g.abs().sum() > 0 for g in grads)
        for g in grads:
            assert torch.isfinite(g).all(), "Gradient contains NaN or Inf"

    def test_hidden_dim_must_divide_heads(self):
        with pytest.raises(ValueError, match="must be divisible"):
            StructureBranch(hidden_dim=255, num_heads=4)


# ---------------------------------------------------------------------------
# CrossAttentionLayer
# ---------------------------------------------------------------------------


class TestCrossAttentionLayer:
    def test_unbatched_shape_preserved(self):
        layer = CrossAttentionLayer(embed_dim=64, num_heads=4)
        q = torch.randn(12, 64)
        ctx = torch.randn(8, 64)
        out = layer(q, ctx)
        assert out.shape == (12, 64), "Unbatched cross-attention must preserve query shape"

    def test_batched_shape_preserved(self):
        layer = CrossAttentionLayer(embed_dim=32, num_heads=4)
        q = torch.randn(3, 10, 32)
        ctx = torch.randn(3, 15, 32)
        out = layer(q, ctx)
        assert out.shape == (3, 10, 32)

    def test_backward(self):
        layer = CrossAttentionLayer(embed_dim=32, num_heads=4)
        q = torch.randn(5, 32, requires_grad=True)
        ctx = torch.randn(5, 32)
        out = layer(q, ctx)
        out.sum().backward()
        assert q.grad is not None
        assert torch.isfinite(q.grad).all()


# ---------------------------------------------------------------------------
# DualCrossAttention
# ---------------------------------------------------------------------------


class TestDualCrossAttention:
    def test_output_shape_matches_struct_input(self):
        """DualCrossAttention output has the same shape as the struct input."""
        fusion = DualCrossAttention(embed_dim=64, num_heads=4)
        seq_feat = torch.randn(10, 64)
        struct_feat = torch.randn(10, 64)
        out = fusion(seq_feat, struct_feat)
        assert out.shape == struct_feat.shape

    def test_backward_reaches_both_branches(self):
        """Gradients flow back through both seq_feat and struct_feat."""
        fusion = DualCrossAttention(embed_dim=64, num_heads=4)
        seq_feat = torch.randn(10, 64, requires_grad=True)
        struct_feat = torch.randn(10, 64, requires_grad=True)
        out = fusion(seq_feat, struct_feat)
        out.sum().backward()
        assert seq_feat.grad is not None
        assert struct_feat.grad is not None
        assert seq_feat.grad.abs().sum() > 0
        assert struct_feat.grad.abs().sum() > 0


# ---------------------------------------------------------------------------
# ForgeASModel — full end-to-end
# ---------------------------------------------------------------------------


class TestForgeASForward:
    def test_output_types(self, model, tiny_esm, tiny_graph):
        out = model(tiny_esm, tiny_graph)
        assert isinstance(out, ForgeASOutput)
        assert isinstance(out.active_site_embed, torch.Tensor)
        assert isinstance(out.catalytic_logits, torch.Tensor)
        assert isinstance(out.catalytic_scores, torch.Tensor)
        assert isinstance(out.ec_embedding, torch.Tensor)
        assert isinstance(out.mlm_logits, torch.Tensor)

    def test_active_site_embed_shape(self, model, tiny_esm, tiny_graph):
        out = model(tiny_esm, tiny_graph)
        assert out.active_site_embed.shape == (tiny_graph.num_nodes, DEFAULT_ACTIVE_SITE_DIM)

    def test_active_site_embed_is_unit_norm(self, model, tiny_esm, tiny_graph):
        """Every residue's active-site embedding lies on the unit sphere."""
        out = model(tiny_esm, tiny_graph)
        norms = out.active_site_embed.norm(dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    def test_catalytic_scores_in_unit_interval(self, model, tiny_esm, tiny_graph):
        out = model(tiny_esm, tiny_graph)
        assert out.catalytic_scores.shape == (tiny_graph.num_nodes,)
        assert (out.catalytic_scores >= 0).all()
        assert (out.catalytic_scores <= 1).all()

    def test_catalytic_scores_match_sigmoid_of_logits(self, model, tiny_esm, tiny_graph):
        out = model(tiny_esm, tiny_graph)
        assert torch.allclose(out.catalytic_scores, torch.sigmoid(out.catalytic_logits))

    def test_ec_embedding_shape_and_unit_norm(self, model, tiny_esm, tiny_graph):
        out = model(tiny_esm, tiny_graph)
        assert out.ec_embedding.shape == (DEFAULT_EC_EMBED_DIM,)
        assert out.ec_embedding.norm().item() == pytest.approx(1.0, abs=1e-5)

    def test_mlm_logits_shape(self, model, tiny_esm, tiny_graph):
        out = model(tiny_esm, tiny_graph)
        assert out.mlm_logits.shape == (tiny_graph.num_nodes, DEFAULT_NUM_AA)

    def test_all_outputs_finite(self, model, tiny_esm, tiny_graph):
        out = model(tiny_esm, tiny_graph)
        for name, tensor in [
            ("active_site_embed", out.active_site_embed),
            ("catalytic_logits", out.catalytic_logits),
            ("catalytic_scores", out.catalytic_scores),
            ("ec_embedding", out.ec_embedding),
            ("mlm_logits", out.mlm_logits),
        ]:
            assert torch.isfinite(tensor).all(), f"{name} contains NaN or Inf"


class TestForgeASOptionalHeads:
    def test_return_ec_false(self, model, tiny_esm, tiny_graph):
        out = model(tiny_esm, tiny_graph, return_ec=False)
        assert out.ec_embedding is None

    def test_return_mlm_false(self, model, tiny_esm, tiny_graph):
        out = model(tiny_esm, tiny_graph, return_mlm=False)
        assert out.mlm_logits is None

    def test_both_false_still_produces_catalytic(self, model, tiny_esm, tiny_graph):
        out = model(tiny_esm, tiny_graph, return_ec=False, return_mlm=False)
        assert out.ec_embedding is None
        assert out.mlm_logits is None
        assert out.catalytic_logits is not None
        assert out.active_site_embed is not None


class TestForgeASValidation:
    def test_length_mismatch_raises(self, model, tiny_graph):
        bad_esm = torch.randn(tiny_graph.num_nodes + 3, DEFAULT_ESM_DIM)
        with pytest.raises(ValueError, match="must be"):
            model(bad_esm, tiny_graph)

    def test_esm_dim_mismatch_raises(self, model, tiny_graph):
        bad_esm = torch.randn(tiny_graph.num_nodes, DEFAULT_ESM_DIM + 1)
        with pytest.raises(ValueError, match="does not match"):
            model(bad_esm, tiny_graph)

    def test_wrong_dimensionality_raises(self, model, tiny_graph):
        bad_esm = torch.randn(1, tiny_graph.num_nodes, DEFAULT_ESM_DIM)  # 3D
        with pytest.raises(ValueError, match="must be"):
            model(bad_esm, tiny_graph)


class TestForgeASBackward:
    def test_backward_reaches_all_heads(self, model, tiny_esm, tiny_graph):
        """A composite loss over all three training heads produces finite gradients."""
        out = model(tiny_esm, tiny_graph, return_ec=True, return_mlm=True)
        loss = (
            out.catalytic_logits.sum()
            + out.ec_embedding.sum()
            + out.mlm_logits.sum()
        )
        loss.backward()

        grads = [
            p.grad for p in model.parameters() if p.requires_grad and p.grad is not None
        ]
        assert len(grads) > 0
        for g in grads:
            assert torch.isfinite(g).all(), "Gradient contains NaN or Inf"

    def test_backward_with_ec_only(self, model, tiny_esm, tiny_graph):
        """Backward works when only Head B is active."""
        out = model(tiny_esm, tiny_graph, return_ec=True, return_mlm=False)
        loss = out.ec_embedding.sum()
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
        assert any(g.abs().sum() > 0 for g in grads)

    def test_backward_with_catalytic_only(self, model, tiny_esm, tiny_graph):
        """Backward works when only Head A (catalytic) is active."""
        out = model(tiny_esm, tiny_graph, return_ec=False, return_mlm=False)
        loss = out.catalytic_logits.sum()
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
        assert any(g.abs().sum() > 0 for g in grads)


class TestForgeASDeterminism:
    def test_eval_mode_is_deterministic(self, tiny_esm, tiny_graph):
        """Same model, same input, eval mode → identical outputs."""
        torch.manual_seed(0)
        m1 = ForgeASModel()
        m1.eval()
        out1 = m1(tiny_esm, tiny_graph)

        # Same weights, re-run: must match exactly.
        out2 = m1(tiny_esm, tiny_graph)
        assert torch.equal(out1.active_site_embed, out2.active_site_embed)
        assert torch.equal(out1.catalytic_logits, out2.catalytic_logits)
        assert torch.equal(out1.ec_embedding, out2.ec_embedding)
        assert torch.equal(out1.mlm_logits, out2.mlm_logits)


class TestForgeASParameterBudget:
    def test_trainable_parameter_count_in_expected_range(self):
        """§4.7 of the design doc estimates ~2.4 M trainable parameters at
        default sizes (hidden=256, gat_layers=3, active_site_dim=128).

        We allow a generous ±50 % window because the doc's count is
        approximate. This test catches major drift (e.g., accidentally
        adding a 10× larger module).
        """
        model = ForgeASModel()
        n = model.num_trainable_parameters()
        lo, hi = 1_000_000, 6_000_000
        assert lo <= n <= hi, (
            f"Trainable parameter count {n:,} outside expected [{lo:,}, {hi:,}] "
            "window — check for accidental dim changes or extra layers."
        )


class TestForgeASLengthFlexibility:
    @pytest.mark.parametrize("length", [5, 10, 50])
    def test_various_lengths(self, length):
        """Model handles proteins of varying length without reshape errors."""
        torch.manual_seed(length)
        seq = "A" * length
        coords = _make_linear_backbone(length)
        graph = build_protein_graph(seq, coords)
        esm = torch.randn(length, DEFAULT_ESM_DIM)
        m = ForgeASModel()
        out = m(esm, graph)
        assert out.active_site_embed.shape == (length, DEFAULT_ACTIVE_SITE_DIM)
        assert out.catalytic_logits.shape == (length,)
        assert out.ec_embedding.shape == (DEFAULT_EC_EMBED_DIM,)
        assert out.mlm_logits.shape == (length, DEFAULT_NUM_AA)


# ---------------------------------------------------------------------------
# ForgeAS zero_structure mode (seq-only ablation)
# ---------------------------------------------------------------------------


class TestForgeASZeroStructure:
    """Tests for the ``zero_structure=True`` ablation mode.

    In this mode the GNN structure branch and DualCrossAttention fusion
    are skipped entirely — ``seq_proj(esm)`` feeds directly into
    ``embed_proj``. All output shapes and invariants must match the
    normal mode.
    """

    @pytest.fixture
    def zs_model(self):
        torch.manual_seed(0)
        return ForgeASModel(zero_structure=True)

    def test_forward_shape(self, zs_model, tiny_esm, tiny_graph):
        out = zs_model(tiny_esm, tiny_graph)
        assert out.active_site_embed.shape == (tiny_graph.num_nodes, DEFAULT_ACTIVE_SITE_DIM)
        assert out.catalytic_logits.shape == (tiny_graph.num_nodes,)
        assert out.ec_embedding.shape == (DEFAULT_EC_EMBED_DIM,)
        assert out.mlm_logits.shape == (tiny_graph.num_nodes, DEFAULT_NUM_AA)

    def test_unit_norm_preserved(self, zs_model, tiny_esm, tiny_graph):
        out = zs_model(tiny_esm, tiny_graph)
        norms = out.active_site_embed.norm(dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    def test_backward(self, zs_model, tiny_esm, tiny_graph):
        out = zs_model(tiny_esm, tiny_graph)
        loss = out.catalytic_logits.sum() + out.ec_embedding.sum() + out.mlm_logits.sum()
        loss.backward()
        grads = [p.grad for p in zs_model.parameters() if p.requires_grad and p.grad is not None]
        assert len(grads) > 0
        for g in grads:
            assert torch.isfinite(g).all(), "Gradient contains NaN or Inf"

    def test_deterministic(self, tiny_esm, tiny_graph):
        torch.manual_seed(0)
        m = ForgeASModel(zero_structure=True)
        m.eval()
        out1 = m(tiny_esm, tiny_graph)
        out2 = m(tiny_esm, tiny_graph)
        assert torch.equal(out1.active_site_embed, out2.active_site_embed)
        assert torch.equal(out1.catalytic_logits, out2.catalytic_logits)

    def test_structure_params_no_gradient(self, zs_model, tiny_esm, tiny_graph):
        """structure_branch and fusion params should receive no gradient."""
        out = zs_model(tiny_esm, tiny_graph)
        loss = out.catalytic_logits.sum()
        loss.backward()
        for name, p in zs_model.named_parameters():
            if name.startswith(("structure_branch.", "fusion.")):
                assert p.grad is None or p.grad.abs().sum() == 0, (
                    f"Parameter {name} received gradient in zero_structure mode"
                )

    def test_seq_proj_has_gradient(self, zs_model, tiny_esm, tiny_graph):
        """seq_proj must receive gradient — it's the only feature path."""
        out = zs_model(tiny_esm, tiny_graph)
        loss = out.catalytic_logits.sum()
        loss.backward()
        seq_proj_grads = [
            p.grad for name, p in zs_model.named_parameters()
            if name.startswith("seq_proj.") and p.grad is not None
        ]
        assert len(seq_proj_grads) > 0
        assert any(g.abs().sum() > 0 for g in seq_proj_grads)
