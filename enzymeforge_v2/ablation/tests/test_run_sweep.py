"""Tests for :mod:`enzymeforge_v2.ablation.run_sweep`.

Heavy training paths are not exercised here — those live in the dry-run
path + the artifact-checking path. The actual training + evaluation
plumbing is covered by the M5 and M7 test suites.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from enzymeforge_v2.ablation.rows import get_row_by_name
from enzymeforge_v2.ablation.run_sweep import (
    ARTIFACT_PATHS,
    SweepConfig,
    check_row_artifacts,
    resolve_artifact_path,
    run_single_row,
)
from enzymeforge_v2.train import V2TrainingConfig


# ---------------------------------------------------------------------------
# Artifact resolution
# ---------------------------------------------------------------------------


class TestArtifactPaths:
    def test_every_artifact_has_a_known_path(self):
        """Every artifact name referenced by any row must be in ARTIFACT_PATHS."""
        from enzymeforge_v2.ablation.rows import ROWS

        referenced: set[str] = set()
        for row in ROWS:
            referenced.update(row.required_artifacts)

        missing = referenced - set(ARTIFACT_PATHS)
        assert not missing, (
            f"Row definitions reference artifacts not in ARTIFACT_PATHS: {missing}"
        )

    def test_resolve_absolute(self, tmp_path):
        path = resolve_artifact_path(tmp_path, "esm_cache")
        assert path.is_absolute()
        assert str(path).endswith("data/generated/esm2_650m_pt")

    def test_resolve_unknown_raises(self):
        with pytest.raises(KeyError, match="Unknown artifact"):
            resolve_artifact_path(Path("/nowhere"), "does_not_exist")


# ---------------------------------------------------------------------------
# check_row_artifacts
# ---------------------------------------------------------------------------


class TestCheckRowArtifacts:
    def test_baseline_row_has_no_requirements(self, tmp_path):
        row = get_row_by_name("baseline_no_forgeas")
        ok, missing = check_row_artifacts(row, tmp_path)
        assert ok is True
        assert missing == []

    def test_headline_row_missing_all_artifacts(self, tmp_path):
        row = get_row_by_name("forgeas_full_frozen")
        ok, missing = check_row_artifacts(row, tmp_path)
        assert ok is False
        assert len(missing) == len(row.required_artifacts)
        for entry in missing:
            assert " → " in entry  # formatted as "<name> → <path>"

    def test_partially_present_artifacts(self, tmp_path):
        # Create only the ESM cache dir
        (tmp_path / "data" / "generated" / "esm2_650m_pt").mkdir(parents=True)
        row = get_row_by_name("forgeas_full_frozen")
        ok, missing = check_row_artifacts(row, tmp_path)
        assert ok is False
        # ESM cache should not be in the missing list
        assert not any("esm_cache" in m for m in missing)
        # forgeas_features should be missing
        assert any("forgeas_features" in m for m in missing)


# ---------------------------------------------------------------------------
# run_single_row — dry run + skip paths
# ---------------------------------------------------------------------------


def _mk_sweep_config(tmp_path, **overrides) -> SweepConfig:
    """Build a SweepConfig that points at a tmp dir — no real data needed."""
    return SweepConfig(
        project_root=tmp_path,
        output_dir=tmp_path / "results",
        clean_records_pkl=tmp_path / "clean_records.pkl",
        structures_pkl=tmp_path / "structures.pkl",
        cofactors_pkl=tmp_path / "cofactors.pkl",
        embeddings_pt_dir=tmp_path / "embeddings_pt",
        **overrides,
    )


class TestDryRun:
    def test_baseline_dry_run(self, tmp_path):
        sweep_config = _mk_sweep_config(tmp_path, dry_run=True)
        base_training_config = V2TrainingConfig()
        row = get_row_by_name("baseline_no_forgeas")

        summary = run_single_row(
            row, sweep_config, base_training_config=base_training_config,
        )
        assert summary["status"] == "dry_run"
        assert summary["name"] == "baseline_no_forgeas"
        assert "overrides" in summary
        assert summary["duration_sec"] >= 0

    def test_headline_dry_run_passes_artifact_check_if_artifacts_exist(self, tmp_path):
        """Dry run still requires artifacts to pass the existence check."""
        # Create all the required dummy artifact files.
        for name in get_row_by_name("forgeas_full_frozen").required_artifacts:
            path = resolve_artifact_path(tmp_path, name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()

        sweep_config = _mk_sweep_config(tmp_path, dry_run=True)
        summary = run_single_row(
            get_row_by_name("forgeas_full_frozen"),
            sweep_config,
            base_training_config=V2TrainingConfig(),
        )
        assert summary["status"] == "dry_run"

    def test_dry_run_creates_row_output_dir(self, tmp_path):
        sweep_config = _mk_sweep_config(tmp_path, dry_run=True)
        run_single_row(
            get_row_by_name("baseline_no_forgeas"),
            sweep_config,
            base_training_config=V2TrainingConfig(),
        )
        assert (sweep_config.output_dir / "baseline_no_forgeas").exists()


class TestSkipDisabled:
    def test_disabled_row_skipped_by_default(self, tmp_path):
        sweep_config = _mk_sweep_config(tmp_path, dry_run=True, run_disabled=False)
        summary = run_single_row(
            get_row_by_name("squidly_only"),
            sweep_config,
            base_training_config=V2TrainingConfig(),
        )
        assert summary["status"] == "skipped_disabled"

    def test_disabled_row_runs_with_flag(self, tmp_path):
        """With run_disabled=True, the disabled row proceeds to the artifact check
        (and is then skipped because the artifact doesn't exist in the tmp dir)."""
        sweep_config = _mk_sweep_config(tmp_path, dry_run=True, run_disabled=True)
        summary = run_single_row(
            get_row_by_name("squidly_only"),
            sweep_config,
            base_training_config=V2TrainingConfig(),
        )
        assert summary["status"] == "skipped_missing_artifacts"


class TestSkipMissingArtifacts:
    def test_headline_row_skipped_when_artifacts_missing(self, tmp_path):
        sweep_config = _mk_sweep_config(tmp_path, dry_run=True)
        summary = run_single_row(
            get_row_by_name("forgeas_full_frozen"),
            sweep_config,
            base_training_config=V2TrainingConfig(),
        )
        assert summary["status"] == "skipped_missing_artifacts"
        assert "missing_artifacts" in summary
        assert len(summary["missing_artifacts"]) > 0


class TestOverrideApplication:
    def test_overrides_applied_in_dry_run(self, tmp_path):
        sweep_config = _mk_sweep_config(tmp_path, dry_run=True)
        summary = run_single_row(
            get_row_by_name("baseline_no_forgeas"),
            sweep_config,
            base_training_config=V2TrainingConfig(),
        )
        assert summary["overrides"]["use_active_site"] is False
        assert summary["overrides"]["use_cofactor"] is True
