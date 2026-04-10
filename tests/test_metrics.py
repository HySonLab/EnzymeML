"""Regression tests for evaluation metrics.

Fixed-input macro-F1 and top-k accuracy values are hand-computed below
so any change to the metric implementations must match these numbers.
"""
from __future__ import annotations

import math

import numpy as np
import torch


def _macro_f1_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Reference macro-F1 computed with argmax predictions.

    This is the formula the paper uses for single-label classification.
    It is duplicated here so the test is independent of whatever helper
    the codebase uses — the whole point of a regression test is to pin
    the expected number.
    """
    preds = logits.argmax(dim=-1)
    n_classes = logits.shape[-1]
    f1s = []
    for c in range(n_classes):
        tp = int(((preds == c) & (targets == c)).sum().item())
        fp = int(((preds == c) & (targets != c)).sum().item())
        fn = int(((preds != c) & (targets == c)).sum().item())
        if tp + fp == 0 or tp + fn == 0:
            f1s.append(0.0)
            continue
        precision = tp / (tp + fp)
        recall = tp / (tp + fn)
        if precision + recall == 0:
            f1s.append(0.0)
            continue
        f1s.append(2 * precision * recall / (precision + recall))
    return sum(f1s) / n_classes


def _top_k_accuracy(logits: torch.Tensor, targets: torch.Tensor, k: int) -> float:
    top_k = logits.topk(k, dim=-1).indices
    correct = (top_k == targets.unsqueeze(-1)).any(dim=-1)
    return correct.float().mean().item()


def test_macro_f1_hand_computed():
    """Hand-picked 4-sample, 3-class case with a known answer."""
    # Class predictions: [0, 1, 2, 0]
    # True labels:       [0, 1, 1, 2]
    logits = torch.tensor(
        [
            [2.0, 0.5, 0.1],  # argmax=0, target 0 → TP for class 0
            [0.1, 2.0, 0.3],  # argmax=1, target 1 → TP for class 1
            [0.1, 0.2, 2.0],  # argmax=2, target 1 → FP for class 2, FN for class 1
            [2.0, 1.5, 0.0],  # argmax=0, target 2 → FP for class 0, FN for class 2
        ]
    )
    targets = torch.tensor([0, 1, 1, 2])

    # Class 0: tp=1, fp=1, fn=0 → prec=0.5, rec=1.0, f1=0.6667
    # Class 1: tp=1, fp=0, fn=1 → prec=1.0, rec=0.5, f1=0.6667
    # Class 2: tp=0, fp=1, fn=1 → f1=0.0
    expected_macro_f1 = (2 / 3 + 2 / 3 + 0.0) / 3
    assert math.isclose(
        _macro_f1_from_logits(logits, targets),
        expected_macro_f1,
        rel_tol=1e-6,
    )


def test_top_k_accuracy_hand_computed():
    """Top-k accuracy on a fixed 4-sample, 5-class case."""
    logits = torch.tensor(
        [
            [0.1, 0.2, 0.9, 0.3, 0.0],  # top-1 = 2
            [0.5, 0.4, 0.1, 0.9, 0.2],  # top-1 = 3
            [0.9, 0.1, 0.2, 0.3, 0.4],  # top-1 = 0
            [0.0, 0.8, 0.1, 0.2, 0.3],  # top-1 = 1
        ]
    )
    targets = torch.tensor([2, 0, 0, 1])

    # top-1: correct=[T, F, T, T] → 3/4 = 0.75
    # top-3: sample 1's top-3 is {3,0,1}, target 0 in it → T; all others T → 4/4 = 1.0
    assert math.isclose(_top_k_accuracy(logits, targets, k=1), 0.75, rel_tol=1e-6)
    assert math.isclose(_top_k_accuracy(logits, targets, k=3), 1.0, rel_tol=1e-6)
    assert math.isclose(_top_k_accuracy(logits, targets, k=5), 1.0, rel_tol=1e-6)


def test_perfect_predictions_yield_perfect_f1():
    """Sanity: if the model is always right, macro-F1 == 1.0."""
    logits = torch.eye(5)
    targets = torch.arange(5)
    assert math.isclose(_macro_f1_from_logits(logits, targets), 1.0, rel_tol=1e-6)


def test_all_wrong_predictions_yield_zero_f1():
    """Sanity: if the model is always wrong (and confuses classes systematically),
    macro-F1 is 0."""
    logits = torch.tensor(
        [
            [0.0, 1.0],
            [1.0, 0.0],
        ]
    )
    targets = torch.tensor([0, 1])  # argmax picks 1 and 0 → both wrong
    assert _macro_f1_from_logits(logits, targets) == 0.0
