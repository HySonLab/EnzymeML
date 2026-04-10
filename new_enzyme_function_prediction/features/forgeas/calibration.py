"""Isotonic calibration for ForgeAS catalytic-residue scores (milestone M6).

Per ``new_enzyme_function_prediction/docs/forgeas_design.md`` §6.2, the
raw Head A sigmoid scores are not well-calibrated out of the box —
ensemble-like regularizers (MC dropout + multi-task training) tend to
make the tails under-confident. We fit an ``IsotonicRegression`` on a
held-out validation split where we have both raw ForgeAS scores and true
catalytic labels from M-CSA / UniProt, then save the fitted monotone map
alongside the model checkpoint.

**Fairness reminder**: the raw (M-CSA / UniProt) catalytic labels are
used here for training-time calibration only. At inference (see
``extract.py``) we load the fitted calibrator and transform raw scores
into calibrated probabilities without ever consulting the labels. This
is the only place curated annotations touch the pipeline after M1's
leakage filter — and it happens at training time, so it is transfer
learning rather than label leakage under the standard defined in §2.

## API

- :class:`IsotonicCatalyticCalibrator` — wraps
  ``sklearn.isotonic.IsotonicRegression`` with save/load + metadata.
- :class:`CalibrationResult` — returned by ``fit`` with before/after ECE
  and sample counts for logging.
- :func:`expected_calibration_error` — binned ECE metric used by
  :class:`IsotonicCatalyticCalibrator.fit` and in tests.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.isotonic import IsotonicRegression


# ---------------------------------------------------------------------------
# ECE
# ---------------------------------------------------------------------------

def expected_calibration_error(
    scores: np.ndarray,
    labels: np.ndarray,
    *,
    num_bins: int = 10,
) -> float:
    """Binned expected calibration error (ECE).

    Partitions the interval [0, 1] into ``num_bins`` equally-spaced bins.
    For each non-empty bin, computes the absolute gap between the mean
    predicted probability and the empirical positive rate; returns the
    size-weighted average.

    Parameters
    ----------
    scores : 1-D array of predicted probabilities in [0, 1].
    labels : 1-D binary ground-truth array matching ``scores``.
    num_bins : Number of equal-width bins. Default 10.

    Returns
    -------
    float in [0, 1]. ``0.0`` means perfectly calibrated.
    """
    scores = np.asarray(scores).reshape(-1)
    labels = np.asarray(labels).reshape(-1)
    if scores.shape != labels.shape:
        raise ValueError(
            f"scores shape {scores.shape} does not match labels shape {labels.shape}"
        )
    if scores.size == 0:
        return 0.0

    edges = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    total = scores.size
    for i in range(num_bins):
        if i < num_bins - 1:
            in_bin = (scores >= edges[i]) & (scores < edges[i + 1])
        else:
            # Include the right edge in the last bin.
            in_bin = (scores >= edges[i]) & (scores <= edges[i + 1])
        count = int(in_bin.sum())
        if count == 0:
            continue
        bin_conf = float(scores[in_bin].mean())
        bin_acc = float(labels[in_bin].mean())
        ece += (count / total) * abs(bin_conf - bin_acc)
    return float(ece)


# ---------------------------------------------------------------------------
# CalibrationResult
# ---------------------------------------------------------------------------

@dataclass
class CalibrationResult:
    """Diagnostic return value of :meth:`IsotonicCatalyticCalibrator.fit`."""

    num_samples: int
    num_positives: int
    ece_before: float
    ece_after: float
    fit_date: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_samples": self.num_samples,
            "num_positives": self.num_positives,
            "ece_before": self.ece_before,
            "ece_after": self.ece_after,
            "fit_date": self.fit_date,
        }


# ---------------------------------------------------------------------------
# IsotonicCatalyticCalibrator
# ---------------------------------------------------------------------------

class IsotonicCatalyticCalibrator:
    """Monotone calibration of ForgeAS Head A scores via isotonic regression.

    Usage::

        raw_scores, labels = collect_scores_and_labels(val_examples)
        calibrator = IsotonicCatalyticCalibrator()
        result = calibrator.fit(raw_scores, labels)
        calibrator.save("checkpoints/forgeas/calibrator.pkl")

    Later, during feature extraction::

        calibrator = IsotonicCatalyticCalibrator.load("checkpoints/forgeas/calibrator.pkl")
        calibrated = calibrator.transform(model_output_scores)

    The wrapper stores a timestamp and sample-count metadata so that
    checkpoints carry an audit trail of "which validation set was this
    calibrator fit on and when".
    """

    def __init__(self) -> None:
        self._regressor: IsotonicRegression | None = None
        self._metadata: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    @property
    def is_fitted(self) -> bool:
        return self._regressor is not None

    @property
    def metadata(self) -> dict[str, Any]:
        return dict(self._metadata)

    def fit(
        self,
        raw_scores: np.ndarray | torch.Tensor,
        labels: np.ndarray | torch.Tensor,
    ) -> CalibrationResult:
        """Fit the isotonic regression on ``(raw_scores, labels)`` pairs.

        Parameters
        ----------
        raw_scores : 1-D array-like of predicted probabilities in [0, 1].
            Sigmoid outputs of ``ForgeASOutput.catalytic_logits``.
        labels : 1-D binary array (0.0 or 1.0) of ground-truth catalytic labels
            from M-CSA / UniProt.

        Returns
        -------
        :class:`CalibrationResult` with before/after ECE and sample counts.

        Raises
        ------
        ValueError
            If shapes mismatch, inputs are empty, or labels are not binary.
        """
        scores_np = _as_1d_numpy(raw_scores)
        labels_np = _as_1d_numpy(labels)

        if scores_np.shape != labels_np.shape:
            raise ValueError(
                f"scores shape {scores_np.shape} does not match labels shape {labels_np.shape}"
            )
        if scores_np.size == 0:
            raise ValueError("Cannot fit calibrator on empty input")

        # Normalize label dtype and check binary.
        labels_np = labels_np.astype(np.float64)
        if not np.all((labels_np == 0.0) | (labels_np == 1.0)):
            raise ValueError(
                "Calibration labels must be binary (0.0 or 1.0); "
                f"got unique values {np.unique(labels_np)[:5]!r}"
            )

        ece_before = expected_calibration_error(scores_np, labels_np)

        reg = IsotonicRegression(
            out_of_bounds="clip",
            y_min=0.0,
            y_max=1.0,
            increasing=True,
        )
        reg.fit(scores_np, labels_np)
        calibrated = reg.transform(scores_np)
        ece_after = expected_calibration_error(calibrated, labels_np)

        self._regressor = reg

        num_samples = int(scores_np.size)
        num_positives = int(labels_np.sum())
        result = CalibrationResult(
            num_samples=num_samples,
            num_positives=num_positives,
            ece_before=ece_before,
            ece_after=ece_after,
        )
        self._metadata = result.to_dict()
        return result

    def transform(
        self,
        raw_scores: np.ndarray | torch.Tensor,
    ) -> torch.Tensor:
        """Apply the fitted monotone map to an array of raw scores.

        Accepts either a numpy array or a torch tensor; always returns a
        ``torch.Tensor`` for convenient downstream use inside the feature
        extraction pipeline. Input shape is preserved.
        """
        if self._regressor is None:
            raise RuntimeError(
                "IsotonicCatalyticCalibrator.transform called before fit()"
            )

        if isinstance(raw_scores, torch.Tensor):
            original_shape = raw_scores.shape
            flat = raw_scores.detach().cpu().numpy().reshape(-1)
        else:
            raw_scores = np.asarray(raw_scores)
            original_shape = raw_scores.shape
            flat = raw_scores.reshape(-1)

        calibrated_flat = self._regressor.transform(flat)
        out = torch.as_tensor(calibrated_flat, dtype=torch.float32)
        return out.reshape(original_shape)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Pickle the fitted regressor + metadata to disk."""
        if self._regressor is None:
            raise RuntimeError("Cannot save an unfitted calibrator")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            pickle.dump(
                {
                    "regressor": self._regressor,
                    "metadata": self._metadata,
                    "version": 1,
                },
                fh,
            )

    @classmethod
    def load(cls, path: str | Path) -> IsotonicCatalyticCalibrator:
        path = Path(path)
        with path.open("rb") as fh:
            data = pickle.load(fh)
        if not isinstance(data, dict) or "regressor" not in data:
            raise ValueError(
                f"Invalid calibrator file {path}: missing 'regressor' key"
            )
        inst = cls()
        inst._regressor = data["regressor"]
        inst._metadata = data.get("metadata", {})
        return inst


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _as_1d_numpy(x: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        arr = x.detach().cpu().numpy()
    else:
        arr = np.asarray(x)
    return arr.reshape(-1).astype(np.float64)
