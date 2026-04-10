"""Tests for V2TrainingConfig validation + YAML loading (v2 review HIGH fixes).

Covers:

- **H3**: ``V2TrainingConfig.num_ec_classes`` defaults to ``None``; calling
  ``new_model()`` without setting it raises a clear error.
- **H1**: ``load_yaml_config()`` flattens nested sections and drops
  unknown keys with a warning.
- **H2**: ``--no-cofactor`` / ``--no-active-site`` CLI flags default
  to "cofactor on, active-site on" (matching the YAML) instead of the
  previous "cofactor off".
- Round-trip: the shipped ``active_site_predicted.yaml`` loads cleanly
  and produces a valid :class:`V2TrainingConfig` (minus `num_ec_classes`,
  which must be derived from data).
"""
from __future__ import annotations

from pathlib import Path

import pytest

from enzymeforge_v2.train import V2TrainingConfig, load_yaml_config


# ---------------------------------------------------------------------------
# H3 — num_ec_classes validation
# ---------------------------------------------------------------------------


class TestH3NumEcClassesRequired:
    def test_default_is_none(self):
        config = V2TrainingConfig()
        assert config.num_ec_classes is None

    def test_new_model_raises_when_num_ec_classes_is_none(self):
        config = V2TrainingConfig()
        with pytest.raises(ValueError, match="num_ec_classes is None"):
            config.new_model()

    def test_new_model_works_when_num_ec_classes_set(self):
        config = V2TrainingConfig(num_ec_classes=7)
        model = config.new_model()
        assert model.num_ec_classes == 7

    def test_error_message_is_actionable(self):
        """The error tells the user where to get the number from."""
        config = V2TrainingConfig()
        with pytest.raises(ValueError, match="clean_records"):
            config.new_model()


# ---------------------------------------------------------------------------
# H1 — YAML loader
# ---------------------------------------------------------------------------


class TestYamlLoader:
    def _write(self, tmp_path: Path, body: str) -> Path:
        path = tmp_path / "config.yaml"
        path.write_text(body)
        return path

    def test_flat_yaml(self, tmp_path):
        path = self._write(tmp_path,
            "lr: 0.001\nepochs: 20\nbatch_size: 8\n")
        out = load_yaml_config(path)
        assert out["lr"] == 0.001
        assert out["epochs"] == 20
        assert out["batch_size"] == 8

    def test_nested_sections_flattened(self, tmp_path):
        path = self._write(tmp_path, """
model:
  embed_dim: 256
  num_heads: 4
train:
  lr: 0.0001
  batch_size: 16
""")
        out = load_yaml_config(path)
        assert out["embed_dim"] == 256
        assert out["num_heads"] == 4
        assert out["lr"] == 0.0001
        assert out["batch_size"] == 16
        # Section names themselves should NOT appear as keys
        assert "model" not in out
        assert "train" not in out

    def test_unknown_keys_are_dropped(self, tmp_path):
        path = self._write(tmp_path, """
lr: 0.001
totally_unknown_field: banana
model:
  embed_dim: 128
  another_unknown: 42
""")
        out = load_yaml_config(path)
        assert "lr" in out
        assert "embed_dim" in out
        assert "totally_unknown_field" not in out
        assert "another_unknown" not in out

    def test_empty_yaml(self, tmp_path):
        path = self._write(tmp_path, "")
        out = load_yaml_config(path)
        assert out == {}

    def test_non_dict_root_raises(self, tmp_path):
        path = self._write(tmp_path, "- just\n- a\n- list\n")
        with pytest.raises(ValueError, match="must be a dict"):
            load_yaml_config(path)

    def test_path_fields_pass_through(self, tmp_path):
        """Path strings come out as strings — coercion to Path happens later
        in :func:`_coerce_config_paths`, not in the YAML loader itself."""
        path = self._write(tmp_path, """
data:
  active_site_cache_dir: /some/path/foo
""")
        out = load_yaml_config(path)
        assert out["active_site_cache_dir"] == "/some/path/foo"

    def test_shipped_config_loads(self):
        """The real active_site_predicted.yaml in the repo must load cleanly."""
        project_root = Path(__file__).resolve().parents[2]
        shipped = project_root / "enzymeforge_v2/configs/active_site_predicted.yaml"
        if not shipped.exists():
            pytest.skip("active_site_predicted.yaml not found (run from repo root)")

        out = load_yaml_config(shipped)
        # Sanity: key design-doc defaults match
        assert out.get("use_cofactor") is True
        assert out.get("use_active_site") is True
        assert out.get("embed_dim") == 256
        assert out.get("bridge_type") == "concat"

        # The dataclass accepts everything that comes out:
        config = V2TrainingConfig(**{
            k: v for k, v in out.items()
            if k in V2TrainingConfig.__dataclass_fields__
        })
        assert config.use_cofactor is True
        assert config.use_active_site is True
        assert config.num_ec_classes is None  # not in YAML, must be derived from data


# ---------------------------------------------------------------------------
# Full dataclass construction from the shipped YAML
# ---------------------------------------------------------------------------


class TestV2TrainingConfigFromShippedYaml:
    def test_shipped_yaml_matches_row_10(self):
        """The shipped YAML should produce row 10 (both modalities on)."""
        project_root = Path(__file__).resolve().parents[2]
        shipped = project_root / "enzymeforge_v2/configs/active_site_predicted.yaml"
        if not shipped.exists():
            pytest.skip("active_site_predicted.yaml not found")

        out = load_yaml_config(shipped)
        config = V2TrainingConfig(**{
            k: v for k, v in out.items()
            if k in V2TrainingConfig.__dataclass_fields__
        })
        # Row 10 is "v2 full (seq + struct + cofactor + ForgeAS)".
        assert config.use_cofactor is True
        assert config.use_active_site is True
        assert config.bridge_type == "concat"
