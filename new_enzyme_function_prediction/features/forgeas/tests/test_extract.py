"""Tests for ForgeAS milestone M6 — feature extraction pipeline.

Covers :func:`collect_scores_and_labels`, :class:`ForgeASFeatureExtractor`
(single-protein and batch modes), MC-dropout invariants, and the on-disk
cache format.

All tests use the same synthetic protein helpers as test_pretrain.py so
the full suite runs on CPU in a few seconds.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from new_enzyme_function_prediction.features.forgeas.calibration import (
    IsotonicCatalyticCalibrator,
)
from new_enzyme_function_prediction.features.forgeas.extract import (
    FEATURE_WIDTH,
    ExtractionConfig,
    ForgeASFeatureExtractor,
    collect_scores_and_labels,
)
from new_enzyme_function_prediction.features.forgeas.model import (
    DEFAULT_ACTIVE_SITE_DIM,
    DEFAULT_ESM_DIM,
    ForgeASModel,
)
from new_enzyme_function_prediction.features.forgeas.pretrain import (
    ProteinExample,
    TrainingConfig,
)


# ---------------------------------------------------------------------------
# Helpers (mirror test_pretrain helpers without sharing state across modules)
# ---------------------------------------------------------------------------

_AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"


def _linear_backbone(length: int, spacing: float = 3.8) -> torch.Tensor:
    coords = torch.zeros(length, 5, 3)
    for i in range(length):
        ca = torch.tensor([i * spacing, 0.0, 0.0])
        coords[i, 0] = ca + torch.tensor([-1.46, 0.0, 0.0])
        coords[i, 1] = ca
        coords[i, 2] = ca + torch.tensor([0.55, 1.40, 0.0])
        coords[i, 3] = ca + torch.tensor([1.75, 1.40, 0.2])
        coords[i, 4] = ca + torch.tensor([0.0, -1.5, 0.0])
    return coords


def _make_example(
    uid: str,
    sequence: str,
    catalytic_positions: list[int],
    *,
    esm_dim: int = DEFAULT_ESM_DIM,
    seed: int = 0,
) -> ProteinExample:
    length = len(sequence)
    coords = _linear_backbone(length)
    gen = torch.Generator().manual_seed(seed)
    esm = torch.randn(length, esm_dim, generator=gen)
    labels = torch.zeros(length, dtype=torch.float32)
    for pos in catalytic_positions:
        if 0 <= pos < length:
            labels[pos] = 1.0
    return ProteinExample.from_components(
        uniprot_id=uid,
        sequence=sequence,
        ec_label="1.1.1.1",
        backbone_coords=coords,
        esm_embedding=esm,
        catalytic_labels=labels,
    )


@pytest.fixture(scope="module")
def small_model() -> ForgeASModel:
    torch.manual_seed(0)
    return ForgeASModel(
        hidden_dim=64,
        active_site_dim=DEFAULT_ACTIVE_SITE_DIM,
        ec_embed_dim=16,
        num_heads=4,
        num_gat_layers=2,
        dropout=0.2,  # non-zero so MC dropout produces real variance
    )


@pytest.fixture(scope="module")
def tiny_examples() -> list[ProteinExample]:
    return [
        _make_example("P1", "ACDEFGHIKL", [3, 7], seed=1),
        _make_example("P2", "MNPQRSKLIV", [2, 8], seed=2),
        _make_example("P3", "VACDEFGHIK", [1, 5], seed=3),
    ]


@pytest.fixture(scope="module")
def fitted_calibrator() -> IsotonicCatalyticCalibrator:
    """A simple calibrator fit on synthetic score/label pairs."""
    rng = np.random.default_rng(0)
    n = 500
    raw = rng.uniform(0.0, 1.0, size=n)
    labels = (rng.uniform(size=n) < raw).astype(np.float64)  # perfectly calibrated
    cal = IsotonicCatalyticCalibrator()
    cal.fit(raw, labels)
    return cal


# ---------------------------------------------------------------------------
# collect_scores_and_labels
# ---------------------------------------------------------------------------


class TestCollectScoresAndLabels:
    def test_returns_flat_arrays(self, small_model, tiny_examples):
        scores, labels = collect_scores_and_labels(small_model, tiny_examples)
        expected_total = sum(ex.length for ex in tiny_examples)
        assert scores.shape == (expected_total,)
        assert labels.shape == (expected_total,)

    def test_empty_input(self, small_model):
        scores, labels = collect_scores_and_labels(small_model, [])
        assert scores.shape == (0,)
        assert labels.shape == (0,)

    def test_scores_in_unit_interval(self, small_model, tiny_examples):
        scores, _ = collect_scores_and_labels(small_model, tiny_examples)
        assert (scores >= 0).all()
        assert (scores <= 1).all()

    def test_labels_are_binary(self, small_model, tiny_examples):
        _, labels = collect_scores_and_labels(small_model, tiny_examples)
        assert np.all((labels == 0.0) | (labels == 1.0))

    def test_model_ends_in_eval_mode(self, small_model, tiny_examples):
        small_model.train()
        collect_scores_and_labels(small_model, tiny_examples)
        assert not small_model.training  # should be in eval mode on exit


# ---------------------------------------------------------------------------
# ForgeASFeatureExtractor — single protein
# ---------------------------------------------------------------------------


class TestFeatureExtractorSingle:
    def test_output_shape_matches_spec(self, small_model, tiny_examples, fitted_calibrator):
        ex = tiny_examples[0]
        extractor = ForgeASFeatureExtractor(
            small_model,
            calibrator=fitted_calibrator,
            config=ExtractionConfig(num_mc_passes=5),
        )
        feat = extractor.extract_features(ex)
        assert feat.shape == (ex.length, FEATURE_WIDTH)
        assert feat.dtype == torch.float32

    def test_feature_width_is_130(self):
        """Regression: §4.8 specifies L × 130."""
        assert FEATURE_WIDTH == 130

    def test_column_layout(self, small_model, tiny_examples, fitted_calibrator):
        ex = tiny_examples[0]
        extractor = ForgeASFeatureExtractor(
            small_model,
            calibrator=fitted_calibrator,
            config=ExtractionConfig(num_mc_passes=5),
        )
        feat = extractor.extract_features(ex)
        # Column 0: calibrated score in [0, 1]
        assert (feat[:, 0] >= 0).all()
        assert (feat[:, 0] <= 1).all()
        # Column 1: uncertainty, non-negative
        assert (feat[:, 1] >= 0).all()
        # Columns 2..130: unit-norm embedding per residue
        embed = feat[:, 2:]
        assert embed.shape == (ex.length, DEFAULT_ACTIVE_SITE_DIM)
        norms = embed.norm(dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)

    def test_single_pass_zero_uncertainty(self, small_model, tiny_examples):
        """num_mc_passes=1 → std of a single sample is 0 (by convention here)."""
        ex = tiny_examples[0]
        extractor = ForgeASFeatureExtractor(
            small_model,
            config=ExtractionConfig(num_mc_passes=1),
        )
        feat = extractor.extract_features(ex)
        assert (feat[:, 1] == 0).all(), "num_mc_passes=1 should yield zero uncertainty"

    def test_multi_pass_nonzero_uncertainty(self, small_model, tiny_examples):
        """With non-zero dropout, multiple passes must produce real variance."""
        ex = tiny_examples[0]
        extractor = ForgeASFeatureExtractor(
            small_model,
            config=ExtractionConfig(num_mc_passes=10),
        )
        feat = extractor.extract_features(ex)
        assert feat[:, 1].sum() > 0, (
            "10 MC passes with dropout=0.2 should produce non-zero uncertainty"
        )

    def test_num_mc_passes_less_than_one_raises(self, small_model, tiny_examples):
        extractor = ForgeASFeatureExtractor(small_model)
        with pytest.raises(ValueError, match="num_mc_passes"):
            extractor.extract_features(tiny_examples[0], num_mc_passes=0)

    def test_all_outputs_finite(self, small_model, tiny_examples, fitted_calibrator):
        extractor = ForgeASFeatureExtractor(
            small_model,
            calibrator=fitted_calibrator,
            config=ExtractionConfig(num_mc_passes=5),
        )
        feat = extractor.extract_features(tiny_examples[0])
        assert torch.isfinite(feat).all()

    def test_extraction_restores_model_mode(self, small_model, tiny_examples):
        """Extractor must leave the model in its prior train/eval mode."""
        small_model.eval()
        assert not small_model.training

        extractor = ForgeASFeatureExtractor(
            small_model,
            config=ExtractionConfig(num_mc_passes=3),
        )
        extractor.extract_features(tiny_examples[0])
        assert not small_model.training, "Model should still be in eval mode"

        small_model.train()
        extractor.extract_features(tiny_examples[0])
        assert small_model.training, "Model should still be in train mode"

    def test_no_calibrator_uses_raw_scores(self, small_model, tiny_examples):
        """Without a calibrator, column 0 should hold the raw MC-mean scores."""
        extractor = ForgeASFeatureExtractor(
            small_model,
            calibrator=None,
            config=ExtractionConfig(num_mc_passes=3),
        )
        feat = extractor.extract_features(tiny_examples[0])
        # Raw scores should still be in [0, 1] because they come from sigmoid.
        assert (feat[:, 0] >= 0).all()
        assert (feat[:, 0] <= 1).all()


# ---------------------------------------------------------------------------
# ForgeASFeatureExtractor — batch + cache
# ---------------------------------------------------------------------------


class TestFeatureExtractorCache:
    def test_extract_to_cache_writes_files(self, tmp_path, small_model, tiny_examples, fitted_calibrator):
        extractor = ForgeASFeatureExtractor(
            small_model,
            calibrator=fitted_calibrator,
            config=ExtractionConfig(num_mc_passes=3, output_dir=tmp_path),
        )
        result = extractor.extract_to_cache(tiny_examples)
        assert len(result["saved"]) == 3
        assert len(result["skipped"]) == 0
        for ex in tiny_examples:
            path = tmp_path / f"{ex.uniprot_id}.pt"
            assert path.exists()

    def test_cache_skips_existing_by_default(self, tmp_path, small_model, tiny_examples):
        extractor = ForgeASFeatureExtractor(
            small_model,
            config=ExtractionConfig(num_mc_passes=2, output_dir=tmp_path),
        )
        # First call: all saved.
        r1 = extractor.extract_to_cache(tiny_examples)
        assert len(r1["saved"]) == 3
        # Second call: all skipped.
        r2 = extractor.extract_to_cache(tiny_examples)
        assert len(r2["saved"]) == 0
        assert len(r2["skipped"]) == 3

    def test_cache_overwrite_flag(self, tmp_path, small_model, tiny_examples):
        extractor = ForgeASFeatureExtractor(
            small_model,
            config=ExtractionConfig(num_mc_passes=2, output_dir=tmp_path),
        )
        extractor.extract_to_cache(tiny_examples)
        r2 = extractor.extract_to_cache(tiny_examples, overwrite=True)
        assert len(r2["saved"]) == 3
        assert len(r2["skipped"]) == 0

    def test_cached_tensor_roundtrip(self, tmp_path, small_model, tiny_examples):
        extractor = ForgeASFeatureExtractor(
            small_model,
            config=ExtractionConfig(num_mc_passes=3, output_dir=tmp_path),
        )
        extractor.extract_to_cache(tiny_examples)
        ex0 = tiny_examples[0]
        loaded = torch.load(tmp_path / f"{ex0.uniprot_id}.pt", weights_only=True)
        assert loaded.shape == (ex0.length, FEATURE_WIDTH)
        assert loaded.dtype == torch.float32
        # Unit-norm embedding slice preserved after save/load.
        norms = loaded[:, 2:].norm(dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


class TestExtractionConfig:
    def test_defaults(self):
        config = ExtractionConfig()
        assert config.num_mc_passes == 20
        assert config.device == "cpu"
        assert config.overwrite is False
        assert str(config.output_dir).endswith("forgeas_features")
