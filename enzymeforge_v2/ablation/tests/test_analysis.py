"""Tests for :mod:`enzymeforge_v2.ablation.analysis`."""
from __future__ import annotations

import csv
import json

from enzymeforge_v2.ablation.aggregate import aggregate_sweep
from enzymeforge_v2.ablation.analysis import (
    render_markdown_report,
    render_markdown_table,
    write_csv,
)
from enzymeforge_v2.ablation.rows import ROWS


def _write_metrics(row_dir, *, mechsplit_f1, standard_f1):
    row_dir.mkdir(parents=True, exist_ok=True)
    metrics = {
        "row_name": row_dir.name,
        "row_index": 0,
        "num_train_records": 100,
        "num_ec_classes": 7,
        "eval": {
            "mechsplit": {
                "num_samples": 50,
                "accuracy": mechsplit_f1,
                "macro_f1": mechsplit_f1,
                "top_1": mechsplit_f1,
                "top_3": mechsplit_f1,
                "top_5": mechsplit_f1,
            },
            "standard": {
                "num_samples": 50,
                "accuracy": standard_f1,
                "macro_f1": standard_f1,
                "top_1": standard_f1,
                "top_3": standard_f1,
                "top_5": standard_f1,
            },
        },
    }
    (row_dir / "metrics.json").write_text(json.dumps(metrics))


# ---------------------------------------------------------------------------
# Markdown table
# ---------------------------------------------------------------------------


class TestRenderMarkdownTable:
    def test_empty_results_contain_dash(self, tmp_path):
        """With no results, every F1 cell is a dash."""
        results = aggregate_sweep(tmp_path)
        table = render_markdown_table(results)
        assert "—" in table
        # Header present
        assert "MechSplit F1" in table
        assert "Standard F1" in table

    def test_table_has_one_row_per_ablation(self, tmp_path):
        results = aggregate_sweep(tmp_path)
        table = render_markdown_table(results)
        body_lines = [
            line for line in table.split("\n")
            if line.startswith("| ") and not line.startswith("| #")
               and not line.startswith("|---")
        ]
        assert len(body_lines) == len(ROWS)

    def test_baseline_has_zero_delta(self, tmp_path):
        _write_metrics(tmp_path / "baseline_no_forgeas",
                       mechsplit_f1=0.52, standard_f1=0.78)
        _write_metrics(tmp_path / "forgeas_full_frozen",
                       mechsplit_f1=0.60, standard_f1=0.82)
        results = aggregate_sweep(tmp_path)
        table = render_markdown_table(results)
        # Baseline row should show +0.0000 delta
        baseline_line = next(
            line for line in table.split("\n")
            if "baseline_no_forgeas" in line
        )
        assert "+0.0000" in baseline_line

    def test_positive_delta_has_plus_sign(self, tmp_path):
        _write_metrics(tmp_path / "baseline_no_forgeas",
                       mechsplit_f1=0.52, standard_f1=0.78)
        _write_metrics(tmp_path / "forgeas_full_frozen",
                       mechsplit_f1=0.62, standard_f1=0.85)
        results = aggregate_sweep(tmp_path)
        table = render_markdown_table(results)
        headline_line = next(
            line for line in table.split("\n")
            if "forgeas_full_frozen" in line
        )
        # Δ on MechSplit = +0.10
        assert "+0.1000" in headline_line

    def test_done_and_pending_status(self, tmp_path):
        _write_metrics(tmp_path / "baseline_no_forgeas",
                       mechsplit_f1=0.52, standard_f1=0.78)
        results = aggregate_sweep(tmp_path)
        table = render_markdown_table(results)
        assert " done " in table
        assert " pending " in table


class TestMarkdownReport:
    def test_report_has_header_and_table_and_notes(self, tmp_path):
        results = aggregate_sweep(tmp_path)
        report = render_markdown_report(results, sweep_dir=tmp_path)
        assert "# ForgeAS v2 Ablation Sweep" in report
        assert "## Results" in report
        assert "## Per-row status" in report
        # Every row mentioned in the per-row notes
        for row in ROWS:
            assert row.name in report

    def test_disabled_rows_marked(self, tmp_path):
        results = aggregate_sweep(tmp_path)
        report = render_markdown_report(results, sweep_dir=tmp_path)
        assert "enabled=False" in report


# ---------------------------------------------------------------------------
# CSV writer
# ---------------------------------------------------------------------------


class TestWriteCSV:
    def test_csv_has_header_and_row_per_ablation(self, tmp_path):
        results = aggregate_sweep(tmp_path)
        csv_path = tmp_path / "out.csv"
        write_csv(results, csv_path)
        assert csv_path.exists()

        with csv_path.open() as fh:
            reader = csv.reader(fh)
            rows = list(reader)
        # Header + one per ablation row
        assert len(rows) == len(ROWS) + 1
        assert "row_name" in rows[0]
        assert "mechsplit_macro_f1" in rows[0]

    def test_csv_values_for_populated_rows(self, tmp_path):
        _write_metrics(tmp_path / "baseline_no_forgeas",
                       mechsplit_f1=0.52, standard_f1=0.78)
        _write_metrics(tmp_path / "forgeas_full_frozen",
                       mechsplit_f1=0.60, standard_f1=0.82)
        results = aggregate_sweep(tmp_path)
        csv_path = tmp_path / "out.csv"
        write_csv(results, csv_path)

        with csv_path.open() as fh:
            reader = csv.DictReader(fh)
            by_name = {r["row_name"]: r for r in reader}

        assert float(by_name["baseline_no_forgeas"]["mechsplit_macro_f1"]) == 0.52
        assert float(by_name["forgeas_full_frozen"]["mechsplit_macro_f1"]) == 0.60
        assert by_name["squidly_only"]["mechsplit_macro_f1"] == ""  # None → empty

    def test_csv_delta_column(self, tmp_path):
        _write_metrics(tmp_path / "baseline_no_forgeas",
                       mechsplit_f1=0.50, standard_f1=0.75)
        _write_metrics(tmp_path / "forgeas_full_frozen",
                       mechsplit_f1=0.60, standard_f1=0.82)
        results = aggregate_sweep(tmp_path)
        csv_path = tmp_path / "out.csv"
        write_csv(results, csv_path)

        with csv_path.open() as fh:
            by_name = {r["row_name"]: r for r in csv.DictReader(fh)}

        assert abs(float(by_name["forgeas_full_frozen"]["mechsplit_delta"]) - 0.10) < 1e-6
