"""Tests verifying split ID files have the expected EC overlap properties.

These tests require the processed data pickles to be present on disk.
They are skipped (not failed) if the data is missing.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
IDS_DIR = PROJECT_ROOT / "enzymeforge_v2" / "ablation" / "ids"
CLEAN_RECORDS = PROJECT_ROOT / "data" / "enzymeforge" / "processed" / "clean_records.pkl"

needs_data = pytest.mark.skipif(
    not CLEAN_RECORDS.exists(),
    reason="clean_records.pkl not available",
)


def _load_ids(path: Path) -> set[str]:
    if not path.exists():
        pytest.skip(f"{path.name} not found")
    return {line.strip() for line in path.read_text().splitlines() if line.strip()}


def _id_to_ec() -> dict[str, str]:
    with open(CLEAN_RECORDS, "rb") as f:
        records = pickle.load(f)
    return {r["entry"]: r["ec"] for r in records}


@needs_data
class TestMechSplitIntegrity:
    """MechSplit train/test must have zero EC overlap."""

    def test_zero_ec_overlap(self):
        mapping = _id_to_ec()
        train_ids = _load_ids(IDS_DIR / "train_mechsplit.txt")
        test_ids = _load_ids(IDS_DIR / "mechsplit.txt")

        train_ecs = {mapping[uid] for uid in train_ids if uid in mapping}
        test_ecs = {mapping[uid] for uid in test_ids if uid in mapping}
        overlap = train_ecs & test_ecs

        assert len(overlap) == 0, (
            f"MechSplit train/test have {len(overlap)} overlapping ECs: "
            f"{sorted(overlap)[:10]}..."
        )

    def test_no_id_overlap(self):
        train_ids = _load_ids(IDS_DIR / "train_mechsplit.txt")
        test_ids = _load_ids(IDS_DIR / "mechsplit.txt")
        assert len(train_ids & test_ids) == 0

    def test_reasonable_sizes(self):
        train_ids = _load_ids(IDS_DIR / "train_mechsplit.txt")
        test_ids = _load_ids(IDS_DIR / "mechsplit.txt")
        # Original mechsplit: 28335 train, 6309 test
        # After filtering for embeddings: ~26k train, 6309 test
        assert len(train_ids) > 20000
        assert len(test_ids) > 5000


@needs_data
class TestStandardSplitIntegrity:
    """Standard split should have EC overlap (shared EC benchmark)."""

    def test_has_ec_overlap(self):
        mapping = _id_to_ec()
        train_ids = _load_ids(IDS_DIR / "train_standard.txt")
        test_ids = _load_ids(IDS_DIR / "standard.txt")

        train_ecs = {mapping[uid] for uid in train_ids if uid in mapping}
        test_ecs = {mapping[uid] for uid in test_ids if uid in mapping}
        overlap = train_ecs & test_ecs

        # Standard split should have significant EC overlap
        assert len(overlap) > 50, (
            f"Standard split should have EC overlap but found only {len(overlap)}"
        )
