"""Smoke test: exercise every VARIANT_PRESET end-to-end.

The fast suite in tests/test_model_forward.py covers baseline / enzymeforge /
enhanced. This file extends coverage to the full VARIANT_PRESETS list so any
newly-registered variant is also exercised on every test run.

Overlap with other files (focal-loss, adjacency, MechSplit, dataloader) has
been moved into test_losses.py, test_features.py, test_mechsplit.py, and
test_dataset.py respectively.
"""
from __future__ import annotations

import pytest
import torch

from enzymeforge.models import EnzymeForgePredictor
from enzymeforge.models.enzymeforge import VARIANT_PRESETS
from enzymeforge.utils.features_extractors import get_adjacency_matrix


@pytest.mark.parametrize("variant", sorted(VARIANT_PRESETS.keys()))
def test_all_variant_presets_forward(variant, tiny_batch, tiny_dims):
    """Every registered VARIANT_PRESET must forward on the tiny batch."""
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
        f"{variant}: unexpected output shape {output.shape}"
    )
    assert not torch.isnan(output).any(), f"{variant}: output contains NaN"
    assert not torch.isinf(output).any(), f"{variant}: output contains Inf"
