"""AUROC must agree with scikit-learn, including under tied scores.

Regression guard for the tie-handling bug: the original ``_macro_auroc``
integrated the ROC curve over descending-sorted scores with no tie
correction, which inflated AUROC on rows whose masked softmax produces many
exactly-equal probabilities (the autoregressive head). On real NEW-392
predictions for ``gated_ar_forgeas`` that was 0.9497 vs sklearn's 0.9436.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch
from sklearn.metrics import roc_auc_score

from enzymeforge_v2.train import _average_ranks, _macro_auroc


def sklearn_macro_auroc(probs: torch.Tensor, targets: torch.Tensor) -> float:
    """Reference: macro OvR AUROC over the classes present in ``targets``."""
    p = probs.numpy().astype(np.float64)
    t = targets.numpy()
    n, num_classes = p.shape
    onehot = np.zeros((n, num_classes))
    onehot[np.arange(n), t] = 1
    present = onehot.sum(axis=0) > 0
    return float(
        roc_auc_score(onehot[:, present], p[:, present], average="macro")
    )


def test_average_ranks_matches_scipy_convention():
    # 1 and 1 tie for ranks 1,2 -> 1.5; the three 3s tie for ranks 4,5,6 -> 5
    scores = torch.tensor([1.0, 1.0, 2.0, 3.0, 3.0, 3.0])
    expected = torch.tensor([1.5, 1.5, 3.0, 5.0, 5.0, 5.0], dtype=torch.float64)
    assert torch.allclose(_average_ranks(scores), expected)


def test_average_ranks_no_ties_is_ordinal():
    scores = torch.tensor([0.3, 0.1, 0.9, 0.5])
    expected = torch.tensor([2.0, 1.0, 4.0, 3.0], dtype=torch.float64)
    assert torch.allclose(_average_ranks(scores), expected)


def test_macro_auroc_matches_sklearn_without_ties():
    torch.manual_seed(0)
    logits = torch.randn(64, 5)
    probs = torch.softmax(logits, dim=-1)
    targets = torch.randint(0, 5, (64,))
    assert _macro_auroc(probs, targets) == pytest.approx(
        sklearn_macro_auroc(probs, targets), abs=1e-9
    )


def test_macro_auroc_matches_sklearn_with_heavy_ties():
    """The case the old implementation got wrong."""
    torch.manual_seed(1)
    probs = torch.softmax(torch.randn(80, 6), dim=-1)
    # Mimic a masked AR softmax: flatten most of the mass to exact ties.
    probs[:, 3:] = 0.0
    probs[:40, 1] = probs[0, 1]
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    targets = torch.randint(0, 6, (80,))
    assert _macro_auroc(probs, targets) == pytest.approx(
        sklearn_macro_auroc(probs, targets), abs=1e-9
    )


def test_macro_auroc_all_tied_is_one_half():
    """No information: every score identical -> AUROC 0.5, not 0 or 1."""
    probs = torch.full((20, 3), 1 / 3)
    targets = torch.randint(0, 3, (20,))
    assert _macro_auroc(probs, targets) == pytest.approx(0.5, abs=1e-12)


def test_macro_auroc_perfect_separation():
    probs = torch.tensor([[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9]])
    targets = torch.tensor([0, 0, 1, 1])
    assert _macro_auroc(probs, targets) == pytest.approx(1.0, abs=1e-12)


def test_macro_auroc_skips_classes_absent_from_targets():
    """A class with no positives has no defined AUROC and must not count."""
    probs = torch.tensor([[0.7, 0.2, 0.1], [0.2, 0.7, 0.1], [0.4, 0.5, 0.1]])
    targets = torch.tensor([0, 1, 1])  # class 2 never appears
    assert _macro_auroc(probs, targets) == pytest.approx(
        sklearn_macro_auroc(probs, targets), abs=1e-9
    )


def test_macro_auroc_empty_returns_zero():
    assert _macro_auroc(torch.zeros(0, 3), torch.zeros(0, dtype=torch.long)) == 0.0
