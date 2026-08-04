"""Pin our metric estimators to scikit-learn.

The absence of exactly these tests is why EnzymeForge shipped two metrics that
disagreed with the baselines it was compared against: macro F1 averaged over a
different label set, and a tie-unaware AUROC. Both bugs are silent — the code
runs, returns a plausible number, and only a side-by-side comparison exposes it.

The AUROC tests deliberately include heavy ties, because that is the regime the
autoregressive head produces (it masks non-children of the argmax-L3 node to
-6e4, so ~98% of the softmax underflows to exactly 0.0).
"""
from __future__ import annotations

import numpy as np
import pytest
import torch
from sklearn.metrics import f1_score, roc_auc_score

from enzymeforge_v2.train import _average_ranks, _macro_auroc, _macro_f1_from_labels


def _rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


# ---------------------------------------------------------------------------
# macro F1
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(5))
def test_macro_f1_union_matches_sklearn_default(seed: int) -> None:
    r = _rng(seed)
    y = r.integers(0, 12, size=200)
    p = r.integers(0, 12, size=200)
    ours = _macro_f1_from_labels(torch.tensor(p), torch.tensor(y))
    theirs = f1_score(y, p, average="macro", zero_division=0)
    assert ours == pytest.approx(theirs, abs=1e-12)


@pytest.mark.parametrize("seed", range(5))
def test_macro_f1_targets_matches_sklearn_with_explicit_labels(seed: int) -> None:
    r = _rng(seed)
    y = r.integers(0, 12, size=200)
    p = r.integers(0, 20, size=200)          # predicts classes absent from y
    ours = _macro_f1_from_labels(torch.tensor(p), torch.tensor(y),
                                 average_over="targets")
    theirs = f1_score(y, p, average="macro", labels=np.unique(y), zero_division=0)
    assert ours == pytest.approx(theirs, abs=1e-12)


def test_ghost_class_predictions_are_penalised_by_default() -> None:
    """A model that scatters false positives onto absent classes must score worse.

    This is the exact failure the old default hid: on the standard split 34% of
    predictions landed on classes absent from the test set and cost nothing.
    """
    y = np.array([0, 0, 1, 1, 2, 2])
    clean = np.array([0, 0, 1, 1, 2, 2])
    ghosted = np.array([0, 99, 1, 98, 2, 97])   # half the predictions are ghosts
    f1_clean = _macro_f1_from_labels(torch.tensor(clean), torch.tensor(y))
    f1_ghost = _macro_f1_from_labels(torch.tensor(ghosted), torch.tensor(y))
    assert f1_clean > f1_ghost
    # under the lenient convention the ghosts are invisible, which is the bug
    lenient = _macro_f1_from_labels(torch.tensor(ghosted), torch.tensor(y),
                                    average_over="targets")
    assert lenient > f1_ghost


def test_macro_f1_rejects_unknown_averaging_set() -> None:
    with pytest.raises(ValueError, match="average_over"):
        _macro_f1_from_labels(torch.tensor([0]), torch.tensor([0]),
                              average_over="everything")


# ---------------------------------------------------------------------------
# AUROC
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(5))
def test_macro_auroc_matches_sklearn_continuous_scores(seed: int) -> None:
    r = _rng(seed)
    n, c = 300, 6
    y = r.integers(0, c, size=n)
    probs = r.random((n, c))
    ours = _macro_auroc(torch.tensor(probs), torch.tensor(y))
    theirs = np.mean([roc_auc_score((y == k).astype(int), probs[:, k])
                      for k in np.unique(y)])
    assert ours == pytest.approx(theirs, abs=1e-12)


@pytest.mark.parametrize("zero_frac", [0.5, 0.9, 0.98])
def test_macro_auroc_matches_sklearn_with_heavy_ties(zero_frac: float) -> None:
    """The AR-head regime: most of the score matrix is exactly 0.0."""
    r = _rng(7)
    n, c = 400, 8
    y = r.integers(0, c, size=n)
    probs = r.random((n, c))
    probs[r.random((n, c)) < zero_frac] = 0.0
    ours = _macro_auroc(torch.tensor(probs), torch.tensor(y))
    theirs = np.mean([roc_auc_score((y == k).astype(int), probs[:, k])
                      for k in np.unique(y)])
    assert ours == pytest.approx(theirs, abs=1e-12)


def test_all_scores_tied_gives_exactly_half() -> None:
    """No signal must score 0.5, not whatever argsort produced."""
    y = np.array([0, 0, 1, 1, 1, 1])
    probs = np.zeros((6, 2))
    assert _macro_auroc(torch.tensor(probs), torch.tensor(y)) == pytest.approx(0.5)


def test_macro_auroc_is_invariant_to_input_order() -> None:
    """The property the old trapezoid estimator violated."""
    r = _rng(3)
    n, c = 200, 5
    y = r.integers(0, c, size=n)
    probs = r.random((n, c))
    probs[r.random((n, c)) < 0.95] = 0.0     # force large tie blocks
    base = _macro_auroc(torch.tensor(probs), torch.tensor(y))
    for shuffle_seed in range(5):
        perm = _rng(shuffle_seed).permutation(n)
        shuffled = _macro_auroc(torch.tensor(probs[perm]), torch.tensor(y[perm]))
        assert shuffled == pytest.approx(base, abs=1e-12)


def test_macro_auroc_is_invariant_to_monotone_rescaling() -> None:
    r = _rng(11)
    y = r.integers(0, 4, size=150)
    probs = r.random((150, 4))
    base = _macro_auroc(torch.tensor(probs), torch.tensor(y))
    scaled = _macro_auroc(torch.tensor(probs * 3.0 + 1.0), torch.tensor(y))
    assert scaled == pytest.approx(base, abs=1e-12)


def test_average_ranks_matches_scipy_style_midranks() -> None:
    s = torch.tensor([0.0, 0.0, 0.0, 1.0, 2.0, 2.0], dtype=torch.float64)
    # three-way tie at rank 1,2,3 -> 2.0 each; 1.0 -> rank 4; two-way tie -> 5.5
    expected = torch.tensor([2.0, 2.0, 2.0, 4.0, 5.5, 5.5], dtype=torch.float64)
    assert torch.allclose(_average_ranks(s), expected)
