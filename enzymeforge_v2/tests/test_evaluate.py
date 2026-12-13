"""Tests for :func:`enzymeforge_v2.train.evaluate_on_loader`.

Covers the evaluation helper added by M8: runs a trained model on a
synthetic DataLoader and checks that the returned :class:`EvalMetrics`
has the expected shape, value ranges, and behaviour for edge cases
(empty loader, perfect predictions, random init).
"""
from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from enzymeforge_v2.data_loader import (
    V2Record,
    EnzymeForgeV2Dataset,
    enzymeforge_v2_collate,
)
from enzymeforge_v2.model import DEFAULT_ACTIVE_SITE_DIM, EnzymeForgeV2Predictor
from enzymeforge_v2.train import EvalMetrics, evaluate_on_loader


def _make_record(
    uid: str,
    length: int,
    *,
    ec_label: int,
    input_dim: int = 1024,
    cofactor_dim: int = 21,
    seed: int = 0,
) -> V2Record:
    g = torch.Generator().manual_seed(seed)
    return V2Record(
        uniprot_id=uid,
        embedding=torch.randn(length, input_dim, generator=g),
        structure=torch.randn(length, 5, 3, generator=g),
        adj_matrix=torch.eye(length),
        cofactor=torch.randn(length, cofactor_dim, generator=g),
        ec_label=ec_label,
    )


def _make_loader(records, tmp_path, batch_size=2):
    dataset = EnzymeForgeV2Dataset(records, active_site_cache_dir=tmp_path)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=enzymeforge_v2_collate,
    )


class TestEvalMetricsDataclass:
    def test_to_dict(self):
        m = EvalMetrics(num_samples=10, accuracy=0.7, macro_f1=0.6,
                        f1_max=0.65, top_1=0.7, top_3=0.8, top_5=0.9)
        d = m.to_dict()
        assert d["num_samples"] == 10
        assert d["macro_f1"] == 0.6
        assert d["f1_max"] == 0.65
        assert d["top_5"] == 0.9


class TestEvaluateOnLoader:
    def test_empty_loader_returns_zero_metrics(self, tmp_path):
        """An empty DataLoader yields zero metrics without crashing."""
        torch.manual_seed(0)
        model = EnzymeForgeV2Predictor(input_dim=1024, num_ec_classes=5)
        loader = _make_loader([], tmp_path)
        metrics = evaluate_on_loader(model, loader)
        assert metrics.num_samples == 0
        assert metrics.macro_f1 == 0.0

    def test_shape_and_types(self, tmp_path):
        """Basic invariants: metrics are floats in [0, 1], num_samples is int."""
        torch.manual_seed(0)
        records = [
            _make_record(f"P{i}", 8, ec_label=i % 3, seed=i) for i in range(6)
        ]
        loader = _make_loader(records, tmp_path, batch_size=2)
        model = EnzymeForgeV2Predictor(input_dim=1024, num_ec_classes=3)
        metrics = evaluate_on_loader(model, loader)

        assert isinstance(metrics.num_samples, int)
        assert metrics.num_samples == 6
        for field in ("accuracy", "macro_f1", "top_1", "top_3", "top_5"):
            value = getattr(metrics, field)
            assert 0.0 <= value <= 1.0, f"{field} = {value} out of [0, 1]"

    def test_top_k_monotonic(self, tmp_path):
        """top_1 ≤ top_3 ≤ top_5 always — by definition."""
        torch.manual_seed(0)
        records = [
            _make_record(f"P{i}", 6, ec_label=i % 5, seed=i) for i in range(10)
        ]
        loader = _make_loader(records, tmp_path)
        model = EnzymeForgeV2Predictor(input_dim=1024, num_ec_classes=5)
        metrics = evaluate_on_loader(model, loader)
        assert metrics.top_1 <= metrics.top_3 <= metrics.top_5

    def test_top_k_with_few_classes(self, tmp_path):
        """With only 2 classes, top_3 and top_5 collapse to top_2 = accuracy."""
        torch.manual_seed(0)
        records = [
            _make_record(f"P{i}", 6, ec_label=i % 2, seed=i) for i in range(8)
        ]
        loader = _make_loader(records, tmp_path)
        model = EnzymeForgeV2Predictor(input_dim=1024, num_ec_classes=2)
        metrics = evaluate_on_loader(model, loader)
        # With 2 classes, top-3 and top-5 both saturate at 1.0
        assert metrics.top_3 == 1.0
        assert metrics.top_5 == 1.0

    def test_respects_use_flags(self, tmp_path):
        """When use_cofactor=False, the model is called with None cofactors."""
        torch.manual_seed(0)
        records = [
            _make_record(f"P{i}", 5, ec_label=i, seed=i) for i in range(3)
        ]
        loader = _make_loader(records, tmp_path)
        model = EnzymeForgeV2Predictor(
            input_dim=1024, num_ec_classes=3,
            use_cofactor=False, use_active_site=True,
        )
        # Must not raise "cofactor_feats is required when use_cofactor=True"
        metrics = evaluate_on_loader(
            model, loader, use_cofactor=False, use_active_site=True,
        )
        assert metrics.num_samples == 3


class TestPredictionsOut:
    def test_predictions_match_metrics_and_order(self, tmp_path):
        records = [_make_record(f"P{i}", 6 + i, ec_label=i % 3, seed=i) for i in range(5)]
        loader = _make_loader(records, tmp_path)
        torch.manual_seed(0)
        model = EnzymeForgeV2Predictor(input_dim=1024, num_ec_classes=3)
        out: dict = {}
        metrics = evaluate_on_loader(model, loader, predictions_out=out)
        assert out["uniprot_ids"] == [r.uniprot_id for r in records]
        assert list(out["targets"]) == [r.ec_label for r in records]
        assert len(out["preds"]) == 5
        acc = float((out["preds"] == out["targets"]).mean())
        assert abs(acc - metrics.accuracy) < 1e-6  # metric is float32

    def test_default_leaves_nothing(self, tmp_path):
        records = [_make_record("P0", 6, ec_label=0)]
        model = EnzymeForgeV2Predictor(input_dim=1024, num_ec_classes=3)
        m1 = evaluate_on_loader(model, _make_loader(records, tmp_path))
        assert m1.num_samples == 1
