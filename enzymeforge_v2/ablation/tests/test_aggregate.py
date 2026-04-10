"""Tests for :mod:`enzymeforge_v2.ablation.aggregate`."""
from __future__ import annotations

import json

import pytest

from enzymeforge_v2.ablation.aggregate import (
    aggregate_sweep,
    compute_deltas,
    load_row_metrics,
    sweep_summary,
)
from enzymeforge_v2.ablation.rows import ROWS


def _write_metrics(row_dir, *, mechsplit_f1, standard_f1, num_train=100, num_classes=7):
    """Write a minimal metrics.json at ``row_dir/metrics.json``."""
    row_dir.mkdir(parents=True, exist_ok=True)
    metrics = {
        "row_name": row_dir.name,
        "row_index": 0,
        "num_train_records": num_train,
        "num_ec_classes": num_classes,
        "eval": {
            "mechsplit": {
                "num_samples": 50,
                "accuracy": mechsplit_f1,
                "macro_f1": mechsplit_f1,
                "top_1": mechsplit_f1,
                "top_3": min(1.0, mechsplit_f1 + 0.1),
                "top_5": min(1.0, mechsplit_f1 + 0.2),
            },
            "standard": {
                "num_samples": 50,
                "accuracy": standard_f1,
                "macro_f1": standard_f1,
                "top_1": standard_f1,
                "top_3": min(1.0, standard_f1 + 0.1),
                "top_5": min(1.0, standard_f1 + 0.2),
            },
        },
    }
    (row_dir / "metrics.json").write_text(json.dumps(metrics))


# ---------------------------------------------------------------------------
# load_row_metrics
# ---------------------------------------------------------------------------


class TestLoadRowMetrics:
    def test_returns_none_when_missing(self, tmp_path):
        assert load_row_metrics(tmp_path / "nonexistent") is None

    def test_returns_dict_when_present(self, tmp_path):
        row_dir = tmp_path / "some_row"
        _write_metrics(row_dir, mechsplit_f1=0.60, standard_f1=0.80)
        loaded = load_row_metrics(row_dir)
        assert loaded is not None
        assert loaded["row_name"] == "some_row"
        assert loaded["eval"]["mechsplit"]["macro_f1"] == 0.60

    def test_returns_none_on_invalid_json(self, tmp_path):
        row_dir = tmp_path / "bad_row"
        row_dir.mkdir()
        (row_dir / "metrics.json").write_text("not valid json {{{")
        assert load_row_metrics(row_dir) is None


# ---------------------------------------------------------------------------
# aggregate_sweep
# ---------------------------------------------------------------------------


class TestAggregateSweep:
    def test_empty_sweep_dir_returns_all_nones(self, tmp_path):
        results = aggregate_sweep(tmp_path)
        assert len(results) == len(ROWS)
        assert all(v is None for v in results.values())
        assert set(results.keys()) == {row.name for row in ROWS}

    def test_partial_sweep(self, tmp_path):
        """Only baseline + headline have results; the rest should be None."""
        _write_metrics(tmp_path / "baseline_no_forgeas",
                       mechsplit_f1=0.52, standard_f1=0.78)
        _write_metrics(tmp_path / "forgeas_full_frozen",
                       mechsplit_f1=0.61, standard_f1=0.82)

        results = aggregate_sweep(tmp_path)
        assert results["baseline_no_forgeas"] is not None
        assert results["forgeas_full_frozen"] is not None
        assert results["forgeas_scalar_only"] is None
        assert results["squidly_only"] is None

    def test_full_sweep(self, tmp_path):
        """Every row has results → no None values."""
        for row in ROWS:
            _write_metrics(
                tmp_path / row.name,
                mechsplit_f1=0.5 + row.index * 0.01,
                standard_f1=0.75 + row.index * 0.01,
            )
        results = aggregate_sweep(tmp_path)
        assert all(v is not None for v in results.values())


# ---------------------------------------------------------------------------
# compute_deltas
# ---------------------------------------------------------------------------


class TestComputeDeltas:
    def test_missing_baseline_returns_all_nones(self, tmp_path):
        _write_metrics(tmp_path / "forgeas_full_frozen",
                       mechsplit_f1=0.61, standard_f1=0.82)
        results = aggregate_sweep(tmp_path)
        deltas = compute_deltas(results)
        assert all(v is None for v in deltas.values())

    def test_delta_vs_baseline(self, tmp_path):
        _write_metrics(tmp_path / "baseline_no_forgeas",
                       mechsplit_f1=0.50, standard_f1=0.75)
        _write_metrics(tmp_path / "forgeas_full_frozen",
                       mechsplit_f1=0.60, standard_f1=0.82)

        results = aggregate_sweep(tmp_path)
        deltas = compute_deltas(results, split="mechsplit")
        assert deltas["baseline_no_forgeas"] == pytest.approx(0.0)
        assert deltas["forgeas_full_frozen"] == pytest.approx(0.10)
        # Pending rows stay None
        assert deltas["squidly_only"] is None

    def test_standard_split_deltas(self, tmp_path):
        _write_metrics(tmp_path / "baseline_no_forgeas",
                       mechsplit_f1=0.50, standard_f1=0.75)
        _write_metrics(tmp_path / "forgeas_full_frozen",
                       mechsplit_f1=0.60, standard_f1=0.82)

        results = aggregate_sweep(tmp_path)
        deltas = compute_deltas(results, split="standard")
        assert deltas["forgeas_full_frozen"] == pytest.approx(0.07)


# ---------------------------------------------------------------------------
# sweep_summary
# ---------------------------------------------------------------------------


class TestSweepSummary:
    def test_empty(self, tmp_path):
        summary = sweep_summary(tmp_path)
        assert summary["num_rows"] == len(ROWS)
        assert all(r["status"] == "pending" for r in summary["rows"])

    def test_partial(self, tmp_path):
        _write_metrics(tmp_path / "baseline_no_forgeas",
                       mechsplit_f1=0.52, standard_f1=0.78)
        summary = sweep_summary(tmp_path)
        by_name = {r["name"]: r for r in summary["rows"]}
        assert by_name["baseline_no_forgeas"]["status"] == "done"
        assert by_name["baseline_no_forgeas"]["mechsplit_f1"] == 0.52
        assert by_name["baseline_no_forgeas"]["standard_f1"] == 0.78
        assert by_name["forgeas_full_frozen"]["status"] == "pending"
