"""Tests for :mod:`enzymeforge_v2.model`."""
from __future__ import annotations

import pytest
import torch

from enzymeforge_v2.model import (
    DEFAULT_ACTIVE_SITE_DIM,
    DEFAULT_COFACTOR_DIM,
    EnzymeForgeV2Predictor,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

B, L, NUM_EC = 2, 16, 7
INPUT_DIM = 1024


@pytest.fixture
def tiny_inputs():
    torch.manual_seed(0)
    return {
        "embeddings": torch.randn(B, L, INPUT_DIM),
        "structure_feats": torch.randn(B, L, 5, 3),
        "adj_matrix": torch.eye(L).expand(B, L, L).contiguous(),
        "cofactor_feats": torch.randn(B, L, DEFAULT_COFACTOR_DIM),
        "active_site_feats": torch.randn(B, L, DEFAULT_ACTIVE_SITE_DIM),
        "mask": torch.ones(B, L, dtype=torch.bool),
    }


# ---------------------------------------------------------------------------
# Core forward
# ---------------------------------------------------------------------------


class TestForwardShapes:
    def test_all_four_modalities(self, tiny_inputs):
        torch.manual_seed(0)
        model = EnzymeForgeV2Predictor(
            input_dim=INPUT_DIM,
            num_ec_classes=NUM_EC,
            use_cofactor=True,
            use_active_site=True,
        )
        out = model(**tiny_inputs)
        assert out.shape == (B, NUM_EC)
        assert torch.isfinite(out).all()

    def test_active_site_only(self, tiny_inputs):
        """use_cofactor=False, use_active_site=True → 3 branches (seq + struct + active)."""
        torch.manual_seed(0)
        model = EnzymeForgeV2Predictor(
            input_dim=INPUT_DIM,
            num_ec_classes=NUM_EC,
            use_cofactor=False,
            use_active_site=True,
        )
        assert model.num_branches == 3
        out = model(
            embeddings=tiny_inputs["embeddings"],
            structure_feats=tiny_inputs["structure_feats"],
            adj_matrix=tiny_inputs["adj_matrix"],
            cofactor_feats=None,
            active_site_feats=tiny_inputs["active_site_feats"],
            mask=tiny_inputs["mask"],
        )
        assert out.shape == (B, NUM_EC)
        assert torch.isfinite(out).all()

    def test_cofactor_only(self, tiny_inputs):
        """use_cofactor=True, use_active_site=False → 3 branches (seq + struct + cofactor).

        This is the v1-equivalent baseline for the ablation table row 9.
        """
        torch.manual_seed(0)
        model = EnzymeForgeV2Predictor(
            input_dim=INPUT_DIM,
            num_ec_classes=NUM_EC,
            use_cofactor=True,
            use_active_site=False,
        )
        assert model.num_branches == 3
        out = model(
            embeddings=tiny_inputs["embeddings"],
            structure_feats=tiny_inputs["structure_feats"],
            adj_matrix=tiny_inputs["adj_matrix"],
            cofactor_feats=tiny_inputs["cofactor_feats"],
            active_site_feats=None,
            mask=tiny_inputs["mask"],
        )
        assert out.shape == (B, NUM_EC)

    def test_gated_bridge_shape(self, tiny_inputs):
        torch.manual_seed(0)
        model = EnzymeForgeV2Predictor(
            input_dim=INPUT_DIM,
            num_ec_classes=NUM_EC,
            bridge_type="gated",
        )
        out = model(**tiny_inputs)
        assert out.shape == (B, NUM_EC)

    def test_variable_length_input(self):
        """Model handles L=5, L=50, L=200 without reshape errors."""
        torch.manual_seed(0)
        model = EnzymeForgeV2Predictor(input_dim=INPUT_DIM, num_ec_classes=NUM_EC)
        for length in (5, 50, 200):
            out = model(
                embeddings=torch.randn(1, length, INPUT_DIM),
                structure_feats=torch.randn(1, length, 5, 3),
                adj_matrix=torch.eye(length).unsqueeze(0),
                cofactor_feats=torch.randn(1, length, DEFAULT_COFACTOR_DIM),
                active_site_feats=torch.randn(1, length, DEFAULT_ACTIVE_SITE_DIM),
                mask=torch.ones(1, length, dtype=torch.bool),
            )
            assert out.shape == (1, NUM_EC)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


class TestValidation:
    def test_both_disabled_raises(self):
        with pytest.raises(ValueError, match="at least one of"):
            EnzymeForgeV2Predictor(
                input_dim=INPUT_DIM, num_ec_classes=NUM_EC,
                use_cofactor=False, use_active_site=False,
            )

    def test_missing_cofactor_when_required(self, tiny_inputs):
        model = EnzymeForgeV2Predictor(
            input_dim=INPUT_DIM, num_ec_classes=NUM_EC,
            use_cofactor=True, use_active_site=True,
        )
        with pytest.raises(ValueError, match="cofactor_feats"):
            model(
                embeddings=tiny_inputs["embeddings"],
                structure_feats=tiny_inputs["structure_feats"],
                adj_matrix=tiny_inputs["adj_matrix"],
                cofactor_feats=None,
                active_site_feats=tiny_inputs["active_site_feats"],
                mask=tiny_inputs["mask"],
            )

    def test_missing_active_site_when_required(self, tiny_inputs):
        model = EnzymeForgeV2Predictor(
            input_dim=INPUT_DIM, num_ec_classes=NUM_EC,
            use_cofactor=True, use_active_site=True,
        )
        with pytest.raises(ValueError, match="active_site_feats"):
            model(
                embeddings=tiny_inputs["embeddings"],
                structure_feats=tiny_inputs["structure_feats"],
                adj_matrix=tiny_inputs["adj_matrix"],
                cofactor_feats=tiny_inputs["cofactor_feats"],
                active_site_feats=None,
                mask=tiny_inputs["mask"],
            )

    def test_invalid_bridge_type(self):
        with pytest.raises(ValueError, match="bridge_type"):
            EnzymeForgeV2Predictor(
                input_dim=INPUT_DIM, num_ec_classes=NUM_EC,
                bridge_type="banana",
            )


# ---------------------------------------------------------------------------
# Backward
# ---------------------------------------------------------------------------


class TestBackward:
    def test_composite_loss_backward(self, tiny_inputs):
        torch.manual_seed(0)
        model = EnzymeForgeV2Predictor(input_dim=INPUT_DIM, num_ec_classes=NUM_EC)
        logits = model(**tiny_inputs)
        target = torch.tensor([0, 3])
        loss = torch.nn.functional.cross_entropy(logits, target)
        loss.backward()

        n_grads = 0
        finite = 0
        for p in model.parameters():
            if p.grad is not None:
                n_grads += 1
                if torch.isfinite(p.grad).all():
                    finite += 1
        assert n_grads > 0
        assert finite == n_grads

    def test_gradient_flows_to_active_site_proj(self, tiny_inputs):
        """The active-site branch actually contributes to the output."""
        torch.manual_seed(0)
        model = EnzymeForgeV2Predictor(input_dim=INPUT_DIM, num_ec_classes=NUM_EC)
        out = model(**tiny_inputs)
        out.sum().backward()
        # Split projection: scalar (prob+unc) and embedding (128-d) paths
        assert model.active_site_scalar_proj is not None
        assert model.active_site_embed_proj is not None
        assert model.active_site_scalar_proj.weight.grad is not None
        assert model.active_site_scalar_proj.weight.grad.abs().sum() > 0
        assert model.active_site_embed_proj.weight.grad is not None
        assert model.active_site_embed_proj.weight.grad.abs().sum() > 0

    def test_gradient_flows_to_cofactor_proj(self, tiny_inputs):
        torch.manual_seed(0)
        model = EnzymeForgeV2Predictor(input_dim=INPUT_DIM, num_ec_classes=NUM_EC)
        out = model(**tiny_inputs)
        out.sum().backward()
        assert model.cofactor_proj is not None
        assert model.cofactor_proj.weight.grad is not None
        assert model.cofactor_proj.weight.grad.abs().sum() > 0


# ---------------------------------------------------------------------------
# Sanity: active-site modality actually affects the output
# ---------------------------------------------------------------------------


class TestActiveSiteModalityWired:
    def test_perturbing_active_site_changes_logits(self, tiny_inputs):
        """Flipping the active-site features should change the output logits.
        If not, the 4th branch is disconnected somewhere."""
        torch.manual_seed(0)
        model = EnzymeForgeV2Predictor(input_dim=INPUT_DIM, num_ec_classes=NUM_EC)
        model.eval()
        with torch.no_grad():
            out_a = model(**tiny_inputs)
            perturbed = {**tiny_inputs, "active_site_feats": tiny_inputs["active_site_feats"] + 1.0}
            out_b = model(**perturbed)
        assert not torch.allclose(out_a, out_b, atol=1e-6), (
            "Active-site modality does not affect the output — branch may be disconnected"
        )


# ---------------------------------------------------------------------------
# Parameter budget
# ---------------------------------------------------------------------------


class TestParameterBudget:
    def test_trainable_param_count_is_reasonable(self):
        model = EnzymeForgeV2Predictor(
            input_dim=INPUT_DIM, num_ec_classes=NUM_EC,
            use_cofactor=True, use_active_site=True,
        )
        n = model.num_trainable_parameters()
        # Rough ballpark: 1M-5M for the default config. Catches accidental drift.
        assert 500_000 < n < 10_000_000, f"Unexpected param count: {n:,}"

    def test_num_branches_grows_with_modalities(self):
        m4 = EnzymeForgeV2Predictor(input_dim=INPUT_DIM, num_ec_classes=NUM_EC,
                                    use_cofactor=True, use_active_site=True)
        m3a = EnzymeForgeV2Predictor(input_dim=INPUT_DIM, num_ec_classes=NUM_EC,
                                     use_cofactor=False, use_active_site=True)
        m3b = EnzymeForgeV2Predictor(input_dim=INPUT_DIM, num_ec_classes=NUM_EC,
                                     use_cofactor=True, use_active_site=False)
        assert m4.num_branches == 4
        assert m3a.num_branches == 3
        assert m3b.num_branches == 3


class TestSequenceOnly:
    """use_structure=False: the sequence-only control (J-BHI review M2a)."""

    def _model(self, **kw):
        torch.manual_seed(0)
        return EnzymeForgeV2Predictor(
            input_dim=INPUT_DIM, num_ec_classes=NUM_EC,
            use_structure=False, use_cofactor=False, use_active_site=False, **kw,
        ).eval()

    def test_single_branch_and_no_structure_params(self):
        model = self._model()
        assert model.num_branches == 1
        assert not any(
            n.startswith(("structure_proj", "struct_norm", "gearnet"))
            for n, _ in model.named_parameters()
        )

    def test_forward_shape_and_ignores_structure(self, tiny_inputs):
        model = self._model()
        kw = dict(tiny_inputs, cofactor_feats=None, active_site_feats=None)
        out = model(**kw)
        assert out.shape == (B, NUM_EC) and torch.isfinite(out).all()
        kw2 = dict(kw, structure_feats=torch.randn(B, L, 5, 3) * 100)
        assert torch.equal(out, model(**kw2))

    def test_gated_single_branch_runs(self, tiny_inputs):
        model = self._model(bridge_type="gated")
        kw = dict(tiny_inputs, cofactor_feats=None, active_site_feats=None)
        assert model(**kw).shape == (B, NUM_EC)

    def test_default_still_builds_structure_branch(self):
        model = EnzymeForgeV2Predictor(input_dim=INPUT_DIM, num_ec_classes=NUM_EC)
        assert model.use_structure and model.num_branches == 4
        assert any(n.startswith("gearnet") for n, _ in model.named_parameters())

    def test_structure_plus_seq_only_still_raises(self):
        with pytest.raises(ValueError, match="at least one of"):
            EnzymeForgeV2Predictor(
                input_dim=INPUT_DIM, num_ec_classes=NUM_EC,
                use_cofactor=False, use_active_site=False,
            )
