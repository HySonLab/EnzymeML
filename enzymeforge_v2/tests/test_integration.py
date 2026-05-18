"""Integration test: ForgeAS pretrain → extract → V2Dataset load.

Verifies the full pipeline on synthetic data:
1. Build synthetic ProteinExample objects
2. Train ForgeAS for a few steps
3. Fit the isotonic calibrator on val scores
4. Extract [L, 130] features to a cache directory
5. Load features into EnzymeForgeV2Dataset
6. Verify shapes match the v2 model's expectations
"""
from __future__ import annotations

from pathlib import Path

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
from new_enzyme_function_prediction.features.forgeas.model import ForgeASModel
from new_enzyme_function_prediction.features.forgeas.pretrain import (
    ForgeASTrainer,
    ProteinExample,
    TrainingConfig,
)
from enzymeforge_v2.data_loader import (
    EnzymeForgeV2Dataset,
    V2Record,
    enzymeforge_v2_collate,
)


def _synth_example(
    uid: str, length: int, ec: str, *, seed: int = 0
) -> ProteinExample:
    """Build a synthetic ProteinExample with random tensors."""
    g = torch.Generator().manual_seed(seed)
    coords = torch.randn(length, 5, 3, generator=g)
    esm = torch.randn(length, 1280, generator=g)
    cat_labels = torch.zeros(length)
    cat_labels[0] = 1.0  # at least one positive
    return ProteinExample.from_components(
        uniprot_id=uid,
        sequence="A" * length,
        ec_label=ec,
        backbone_coords=coords,
        esm_embedding=esm,
        catalytic_labels=cat_labels,
    )


class TestForgeASToV2Integration:
    """End-to-end pipeline: pretrain → calibrate → extract → v2 dataset."""

    @pytest.fixture
    def examples(self):
        return [
            _synth_example("P001", 10, "2.7.1.1", seed=1),
            _synth_example("P002", 12, "2.7.1.1", seed=2),
            _synth_example("P003", 8, "3.1.1.1", seed=3),
            _synth_example("P004", 15, "3.1.1.1", seed=4),
            _synth_example("P005", 11, "1.1.1.1", seed=5),
        ]

    def test_full_pipeline(self, examples, tmp_path):
        """Train ForgeAS → calibrate → extract → load in V2Dataset."""
        config = TrainingConfig(epochs=2, virtual_batch_size=3, lr=1e-3)
        model = config.new_model()
        trainer = ForgeASTrainer(model, config, total_steps=4)

        # Step 1: Train for a few steps
        history = trainer.fit([examples[:3], examples[2:]], log_interval=1)
        assert len(history) == 2
        assert all(h.total > 0 for h in history)

        # Step 2: Fit calibrator on all examples (small test set)
        raw_scores, labels = collect_scores_and_labels(
            model, examples, device="cpu"
        )
        assert raw_scores.shape == labels.shape
        assert raw_scores.size > 0

        calibrator = IsotonicCatalyticCalibrator()
        cal_result = calibrator.fit(raw_scores, labels)
        assert cal_result.ece_after <= cal_result.ece_before + 0.01  # should not get worse
        assert calibrator.is_fitted

        # Save and reload calibrator
        cal_path = tmp_path / "calibrator.pkl"
        calibrator.save(cal_path)
        loaded_cal = IsotonicCatalyticCalibrator.load(cal_path)
        assert loaded_cal.is_fitted

        # Step 3: Extract features
        cache_dir = tmp_path / "features"
        extractor = ForgeASFeatureExtractor(
            model,
            calibrator=loaded_cal,
            config=ExtractionConfig(num_mc_passes=2, device="cpu", output_dir=cache_dir),
        )
        result = extractor.extract_to_cache(examples)
        assert len(result["saved"]) == 5
        assert len(result["skipped"]) == 0

        # Verify feature file shapes
        for ex in examples:
            feat_path = cache_dir / f"{ex.uniprot_id}.pt"
            assert feat_path.exists()
            feat = torch.load(feat_path, map_location="cpu", weights_only=True)
            assert feat.shape == (ex.length, FEATURE_WIDTH)
            assert feat.dtype == torch.float32
            # Column 0 should be calibrated probabilities in [0, 1]
            assert feat[:, 0].min() >= 0.0
            assert feat[:, 0].max() <= 1.0

        # Step 4: Load into V2Dataset
        v2_records = [
            V2Record(
                uniprot_id=ex.uniprot_id,
                embedding=torch.randn(ex.length, 1024),
                structure=torch.randn(ex.length, 5, 3),
                adj_matrix=torch.eye(ex.length),
                cofactor=torch.randn(ex.length, 21),
                ec_label=i % 3,
            )
            for i, ex in enumerate(examples)
        ]
        dataset = EnzymeForgeV2Dataset(
            v2_records,
            active_site_cache_dir=cache_dir,
            active_site_dim=FEATURE_WIDTH,
            missing_policy="zero",
        )
        assert len(dataset) == 5

        # Verify individual items
        for idx in range(len(dataset)):
            item = dataset[idx]
            assert item["active_site"].shape == (v2_records[idx].length, FEATURE_WIDTH)
            assert item["active_site"].dtype == torch.float32

        # Step 5: Collate a batch and check shapes
        batch_items = [dataset[i] for i in range(3)]
        batch = enzymeforge_v2_collate(batch_items)
        B = 3
        L_max = max(v2_records[i].length for i in range(3))
        assert batch["active_site"].shape == (B, L_max, FEATURE_WIDTH)
        assert batch["embedding"].shape == (B, L_max, 1024)
        assert batch["mask"].shape == (B, L_max)
        assert batch["ec_labels"].shape == (B,)

    def test_missing_features_zero_fill(self, examples, tmp_path):
        """V2Dataset returns zero-filled tensors for proteins without cached features."""
        empty_cache = tmp_path / "empty_cache"
        empty_cache.mkdir()

        v2_records = [
            V2Record(
                uniprot_id=ex.uniprot_id,
                embedding=torch.randn(ex.length, 1024),
                structure=torch.randn(ex.length, 5, 3),
                adj_matrix=torch.eye(ex.length),
                cofactor=torch.randn(ex.length, 21),
                ec_label=0,
            )
            for ex in examples
        ]
        dataset = EnzymeForgeV2Dataset(
            v2_records,
            active_site_cache_dir=empty_cache,
            active_site_dim=FEATURE_WIDTH,
            missing_policy="zero",
        )
        item = dataset[0]
        assert item["active_site"].shape == (v2_records[0].length, FEATURE_WIDTH)
        assert (item["active_site"] == 0).all()
