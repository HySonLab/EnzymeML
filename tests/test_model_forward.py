"""Regression tests: EnzymeForge model forward pass for all key variants.

Each variant must forward on a tiny batch without NaN/Inf and produce
the expected [B, num_ec_classes] output shape. This catches shape-mismatch
regressions introduced by refactors to BridgeNet, GearNet, or the classifier.
"""
from __future__ import annotations

import pytest
import torch

from enzymeforge.models import EnzymeForgePredictor
from enzymeforge.models.enzymeforge import VARIANT_PRESETS
from enzymeforge.utils.features_extractors import get_adjacency_matrix

# The plan lists baseline / enzymeforge / enhanced as core, but "enhanced" was
# renamed in the codebase. Use the first three variants in VARIANT_PRESETS that
# actually exist, with baseline and enzymeforge pinned for stability.
_AVAILABLE = set(VARIANT_PRESETS.keys())
CORE_VARIANTS = [v for v in ("baseline", "enzymeforge", "enzymeforge_v4") if v in _AVAILABLE]


@pytest.mark.parametrize("variant", CORE_VARIANTS)
def test_variant_forward_shape_and_finite(variant, tiny_batch, tiny_dims):
    """Core variants produce finite [B, C] logits on a tiny batch."""
    model = EnzymeForgePredictor(
        input_dim=tiny_dims["input_dim"],
        cofactor_dim=tiny_dims["cofactor_dim"],
        num_ec_classes=tiny_dims["num_ec_classes"],
        variant=variant,
    )
    model.eval()

    adj = get_adjacency_matrix(tiny_batch["structure"])
    with torch.no_grad():
        output = model(
            embeddings=tiny_batch["embeddings"],
            structure_feats=tiny_batch["structure"],
            adj_matrix=adj,
            cofactor_feats=tiny_batch["cofactor"],
            mask=tiny_batch["mask"],
        )

    assert output.shape == (tiny_dims["batch"], tiny_dims["num_ec_classes"]), (
        f"{variant}: expected shape ({tiny_dims['batch']}, "
        f"{tiny_dims['num_ec_classes']}), got {output.shape}"
    )
    assert not torch.isnan(output).any(), f"{variant}: output contains NaN"
    assert not torch.isinf(output).any(), f"{variant}: output contains Inf"


def test_baseline_no_cofactor_branch_trains(tiny_batch, tiny_dims):
    """Baseline is the no-cofactor variant; backward must still flow."""
    model = EnzymeForgePredictor(
        input_dim=tiny_dims["input_dim"],
        cofactor_dim=tiny_dims["cofactor_dim"],
        num_ec_classes=tiny_dims["num_ec_classes"],
        variant="baseline",
    )
    model.train()

    adj = get_adjacency_matrix(tiny_batch["structure"])
    output = model(
        embeddings=tiny_batch["embeddings"],
        structure_feats=tiny_batch["structure"],
        adj_matrix=adj,
        cofactor_feats=tiny_batch["cofactor"],
        mask=tiny_batch["mask"],
    )
    loss = output.sum()
    loss.backward()

    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert any(g is not None and g.abs().sum().item() > 0 for g in grads)


def test_enzymeforge_variant_uses_cofactor(tiny_batch, tiny_dims):
    """The enzymeforge variant should produce different logits when cofactors change."""
    model = EnzymeForgePredictor(
        input_dim=tiny_dims["input_dim"],
        cofactor_dim=tiny_dims["cofactor_dim"],
        num_ec_classes=tiny_dims["num_ec_classes"],
        variant="enzymeforge",
    )
    model.eval()

    adj = get_adjacency_matrix(tiny_batch["structure"])
    with torch.no_grad():
        out_a = model(
            embeddings=tiny_batch["embeddings"],
            structure_feats=tiny_batch["structure"],
            adj_matrix=adj,
            cofactor_feats=tiny_batch["cofactor"],
            mask=tiny_batch["mask"],
        )
        # Perturb cofactor features and re-run — logits should change.
        alt_cofactor = tiny_batch["cofactor"] + 1.0
        out_b = model(
            embeddings=tiny_batch["embeddings"],
            structure_feats=tiny_batch["structure"],
            adj_matrix=adj,
            cofactor_feats=alt_cofactor,
            mask=tiny_batch["mask"],
        )

    assert not torch.allclose(out_a, out_b), (
        "enzymeforge variant produced identical logits for different cofactors — "
        "cofactor branch may be disconnected"
    )
