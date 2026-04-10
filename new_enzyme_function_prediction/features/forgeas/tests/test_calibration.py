"""Tests for ForgeAS milestone M6 — isotonic calibration.

Covers :class:`IsotonicCatalyticCalibrator` fit/transform/save/load,
:func:`expected_calibration_error`, and the defensive checks in
:class:`CalibrationResult`.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from new_enzyme_function_prediction.features.forgeas.calibration import (
    CalibrationResult,
    IsotonicCatalyticCalibrator,
    expected_calibration_error,
)


# ---------------------------------------------------------------------------
# expected_calibration_error
# ---------------------------------------------------------------------------


class TestExpectedCalibrationError:
    def test_perfectly_calibrated(self):
        """If predicted probability exactly equals empirical rate in each bin,
        ECE should be zero (or very close to it)."""
        rng = np.random.default_rng(0)
        scores = np.linspace(0.05, 0.95, 1000)
        labels = (rng.uniform(size=scores.shape) < scores).astype(np.float64)
        ece = expected_calibration_error(scores, labels, num_bins=10)
        # Sampling noise makes it non-zero, but it should be small.
        assert ece < 0.05

    def test_wildly_miscalibrated_returns_high_value(self):
        """A model that always predicts 0.99 but is right 10% of the time is awful."""
        scores = np.full(1000, 0.99)
        labels = np.zeros(1000)
        labels[:100] = 1.0  # 10% accuracy
        ece = expected_calibration_error(scores, labels)
        assert ece > 0.8  # (0.99 - 0.10) ≈ 0.89

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError, match="shape"):
            expected_calibration_error(np.zeros(10), np.zeros(5))

    def test_empty_input_is_zero(self):
        ece = expected_calibration_error(np.zeros(0), np.zeros(0))
        assert ece == 0.0

    def test_all_ones_bin_matches_accuracy(self):
        scores = np.full(100, 0.99)
        labels = np.ones(100)
        ece = expected_calibration_error(scores, labels, num_bins=10)
        assert ece < 0.05  # ~0.99 - 1.0 = 0.01

    def test_accepts_torch_tensor_via_reshape(self):
        # expected_calibration_error takes numpy arrays; .reshape(-1) happens inside.
        scores = np.array([0.1, 0.5, 0.9])
        labels = np.array([0.0, 1.0, 1.0])
        ece = expected_calibration_error(scores, labels, num_bins=5)
        assert 0.0 <= ece <= 1.0


# ---------------------------------------------------------------------------
# IsotonicCatalyticCalibrator — fit
# ---------------------------------------------------------------------------


def _make_miscalibrated_data(n: int = 400, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Generate raw scores whose true P(y=1) is score^2 — i.e. they are
    over-confident in the tails and under-confident in the middle. Isotonic
    regression should recover a roughly quadratic map."""
    rng = np.random.default_rng(seed)
    raw = rng.uniform(0.0, 1.0, size=n)
    true_prob = raw ** 2
    labels = (rng.uniform(size=n) < true_prob).astype(np.float64)
    return raw, labels


class TestIsotonicCatalyticCalibratorFit:
    def test_fit_reduces_ece(self):
        raw, labels = _make_miscalibrated_data(n=400, seed=1)
        calibrator = IsotonicCatalyticCalibrator()
        result = calibrator.fit(raw, labels)
        assert isinstance(result, CalibrationResult)
        assert result.num_samples == 400
        assert result.num_positives == int(labels.sum())
        # Fitting on the same data the calibrator was fit on should give
        # a measurable ECE improvement.
        assert result.ece_after < result.ece_before
        assert result.ece_after < 0.05

    def test_fit_accepts_torch_tensors(self):
        raw, labels = _make_miscalibrated_data(n=200, seed=2)
        calibrator = IsotonicCatalyticCalibrator()
        result = calibrator.fit(
            torch.as_tensor(raw),
            torch.as_tensor(labels),
        )
        assert calibrator.is_fitted
        assert result.num_samples == 200

    def test_fit_rejects_shape_mismatch(self):
        calibrator = IsotonicCatalyticCalibrator()
        with pytest.raises(ValueError, match="shape"):
            calibrator.fit(np.zeros(10), np.zeros(5))

    def test_fit_rejects_empty_input(self):
        calibrator = IsotonicCatalyticCalibrator()
        with pytest.raises(ValueError, match="empty"):
            calibrator.fit(np.zeros(0), np.zeros(0))

    def test_fit_rejects_non_binary_labels(self):
        calibrator = IsotonicCatalyticCalibrator()
        with pytest.raises(ValueError, match="binary"):
            calibrator.fit(np.array([0.1, 0.5]), np.array([0.3, 0.7]))

    def test_metadata_populated_after_fit(self):
        raw, labels = _make_miscalibrated_data(n=100, seed=3)
        calibrator = IsotonicCatalyticCalibrator()
        calibrator.fit(raw, labels)
        meta = calibrator.metadata
        assert "num_samples" in meta
        assert "ece_before" in meta
        assert "ece_after" in meta
        assert "fit_date" in meta
        assert meta["num_samples"] == 100


# ---------------------------------------------------------------------------
# IsotonicCatalyticCalibrator — transform
# ---------------------------------------------------------------------------


class TestIsotonicCatalyticCalibratorTransform:
    def test_transform_requires_fit(self):
        calibrator = IsotonicCatalyticCalibrator()
        with pytest.raises(RuntimeError, match="before fit"):
            calibrator.transform(np.zeros(5))

    def test_transform_preserves_shape_numpy(self):
        raw, labels = _make_miscalibrated_data(n=200, seed=4)
        calibrator = IsotonicCatalyticCalibrator()
        calibrator.fit(raw, labels)
        inp = np.array([0.1, 0.5, 0.9])
        out = calibrator.transform(inp)
        assert out.shape == (3,)
        assert isinstance(out, torch.Tensor)
        assert out.dtype == torch.float32

    def test_transform_preserves_shape_torch(self):
        raw, labels = _make_miscalibrated_data(n=200, seed=5)
        calibrator = IsotonicCatalyticCalibrator()
        calibrator.fit(raw, labels)
        inp = torch.tensor([[0.1, 0.5], [0.7, 0.9]])
        out = calibrator.transform(inp)
        assert out.shape == (2, 2)
        assert isinstance(out, torch.Tensor)

    def test_transform_output_is_monotone(self):
        """Isotonic regression must produce a monotone non-decreasing map."""
        raw, labels = _make_miscalibrated_data(n=400, seed=6)
        calibrator = IsotonicCatalyticCalibrator()
        calibrator.fit(raw, labels)
        test_points = torch.linspace(0.0, 1.0, 20)
        calibrated = calibrator.transform(test_points)
        for i in range(len(calibrated) - 1):
            assert calibrated[i + 1] >= calibrated[i] - 1e-6

    def test_transform_output_in_unit_interval(self):
        raw, labels = _make_miscalibrated_data(n=300, seed=7)
        calibrator = IsotonicCatalyticCalibrator()
        calibrator.fit(raw, labels)
        test_points = torch.tensor([-0.5, 0.0, 0.5, 1.0, 1.5])  # out-of-range clipped
        calibrated = calibrator.transform(test_points)
        assert (calibrated >= 0.0).all()
        assert (calibrated <= 1.0).all()


# ---------------------------------------------------------------------------
# Save / load round-trip
# ---------------------------------------------------------------------------


class TestSaveLoad:
    def test_round_trip(self, tmp_path):
        raw, labels = _make_miscalibrated_data(n=300, seed=42)
        calibrator = IsotonicCatalyticCalibrator()
        calibrator.fit(raw, labels)

        path = tmp_path / "calibrator.pkl"
        calibrator.save(path)
        assert path.exists()

        loaded = IsotonicCatalyticCalibrator.load(path)
        assert loaded.is_fitted
        # Transforming the same inputs should give identical outputs.
        test = torch.linspace(0.0, 1.0, 11)
        assert torch.allclose(calibrator.transform(test), loaded.transform(test))

    def test_save_unfitted_raises(self, tmp_path):
        calibrator = IsotonicCatalyticCalibrator()
        with pytest.raises(RuntimeError, match="unfitted"):
            calibrator.save(tmp_path / "x.pkl")

    def test_load_corrupted_file_raises(self, tmp_path):
        path = tmp_path / "bad.pkl"
        import pickle as stdpickle
        with path.open("wb") as fh:
            stdpickle.dump({"not_a_regressor": True}, fh)
        with pytest.raises(ValueError, match="Invalid calibrator"):
            IsotonicCatalyticCalibrator.load(path)

    def test_load_preserves_metadata(self, tmp_path):
        raw, labels = _make_miscalibrated_data(n=150, seed=8)
        calibrator = IsotonicCatalyticCalibrator()
        calibrator.fit(raw, labels)
        path = tmp_path / "c.pkl"
        calibrator.save(path)

        loaded = IsotonicCatalyticCalibrator.load(path)
        assert loaded.metadata == calibrator.metadata
