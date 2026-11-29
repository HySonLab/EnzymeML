"""Tests for :mod:`enzymeforge_v2.ablation.rows`."""
from __future__ import annotations

import pytest

from enzymeforge_v2.ablation.rows import (
    ROWS,
    AblationRow,
    enabled_rows,
    get_row_by_name,
    row_count,
)


class TestRowsList:
    def test_expected_row_count(self):
        """Baseline design-doc rows + v2/gated/mechcon/EDL/diffusion/GraphEC-GNN/two-phase
        + sigmoid-gating, GearNet-layer, leakage-control, cofactor-ablation,
        seq-only and cofactor input-control variants = 42 rows (index 0 through 41)."""
        assert row_count() == 42

    def test_row_indices_are_sequential(self):
        indices = [r.index for r in ROWS]
        assert indices == list(range(len(ROWS)))

    def test_row_names_are_unique(self):
        names = [r.name for r in ROWS]
        assert len(set(names)) == len(names)

    def test_row_names_are_snake_case(self):
        import re
        pattern = re.compile(r"^[a-z][a-z0-9_]*$")
        for row in ROWS:
            assert pattern.match(row.name), f"row name {row.name!r} is not snake_case"


class TestBaselineRow:
    def test_baseline_present(self):
        row = get_row_by_name("baseline_no_forgeas")
        assert row.index == 0
        assert row.v2_config_overrides["use_active_site"] is False
        assert row.v2_config_overrides["use_cofactor"] is True
        assert row.enabled is True
        assert row.required_artifacts == []


class TestHeadlineRow:
    def test_forgeas_full_frozen_present(self):
        row = get_row_by_name("forgeas_full_frozen")
        assert row.index == 10
        assert row.v2_config_overrides["use_active_site"] is True
        assert row.v2_config_overrides["use_cofactor"] is True
        assert "forgeas_features" in row.required_artifacts
        assert row.enabled is True


class TestDisabledRows:
    def test_published_baselines_disabled(self):
        """Squidly / GraphEC / SCREEN rows need external tools; disabled by default."""
        for name in ("squidly_only", "graphec_only", "screen_only"):
            assert not get_row_by_name(name).enabled, (
                f"Row {name} should be disabled by default (needs external tool)"
            )

    def test_architecture_ablations_disabled(self):
        """Rows that need extra ForgeAS pretraining runs are disabled by default."""
        for name in (
            "forgeas_seq_only", "forgeas_struct_only",
            "forgeas_no_ec_loss", "forgeas_no_mlm",
        ):
            assert not get_row_by_name(name).enabled

    def test_joint_training_disabled(self):
        """Mode 2 joint training is a stretch goal; disabled by default."""
        assert not get_row_by_name("forgeas_full_joint").enabled

    def test_paper_essential_rows_enabled(self):
        """Paper-essential rows (0, 10, 12, 13) are enabled by default."""
        for name in (
            "baseline_no_forgeas",
            "forgeas_full_frozen",
            "ar_baseline",
            "ar_forgeas",
        ):
            assert get_row_by_name(name).enabled, f"Row {name} should be enabled"


class TestEnabledRows:
    def test_enabled_subset_size(self):
        """Default enabled set: indices 0, 9, 10, 12-14, 16, 18-26, 30-36."""
        names = [r.name for r in enabled_rows()]
        assert set(names) == {
            "baseline_no_forgeas",
            "forgeas_scalar_only",
            "forgeas_full_frozen",
            "ar_baseline",
            "ar_forgeas",
            "mechcon_forgeas",
            "stage2_forgeas",
            "gated_baseline",
            "gated_forgeas",
            "gated_ar_baseline",
            "gated_ar_forgeas",
            "ar_scalar_forgeas",
            "mechcon_low_weight",
            "edl_forgeas",
            "edl_baseline",
            "diffusion_forgeas",
            "sigmoid_forgeas",
            "sigmoid_baseline",
            "sigmoid_ar_forgeas",
            "gearnet_2layer",
            "gearnet_3layer",
            "ar_scalar_forgeas_noleak",
            "ar_scalar_forgeas_randctrl",
        }


class TestLookupHelpers:
    def test_get_row_by_name_raises_on_missing(self):
        with pytest.raises(KeyError, match="No ablation row named"):
            get_row_by_name("does_not_exist")

    def test_get_row_returns_correct_type(self):
        assert isinstance(get_row_by_name("baseline_no_forgeas"), AblationRow)


class TestRequiredArtifactsConsistency:
    def test_forgeas_rows_require_esm_cache(self):
        """Any row that uses ForgeAS features needs the ESM cache."""
        for row in ROWS:
            if row.name.startswith("forgeas_"):
                assert "esm_cache" in row.required_artifacts, (
                    f"row {row.name} missing esm_cache requirement"
                )

    def test_row_with_cache_subdir_declares_feature_artifact(self):
        """If a row points at an active-site cache, that cache dir must be in
        required_artifacts."""
        for row in ROWS:
            if row.active_site_cache_subdir is None:
                continue
            # cache subdir names map 1:1 to the artifact keys we use.
            assert any(
                row.active_site_cache_subdir in art
                or art in row.active_site_cache_subdir
                for art in row.required_artifacts
            ), (
                f"row {row.name} uses cache subdir {row.active_site_cache_subdir!r} "
                f"but no matching artifact in required_artifacts={row.required_artifacts}"
            )
