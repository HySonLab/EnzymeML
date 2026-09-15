"""Tests verifying the splits have the EC overlap properties the paper claims.

These tests require the processed data pickles to be present on disk.
They are skipped (not failed) if the data is missing.

EC labels are multi-label: ``clean_records.pkl`` stores them as a single
``;``-separated string, so one protein can carry several EC numbers. Which
convention you collapse that string with changes the answer, and all three
answers are different (measured over ``mechsplit.pkl``):

===========================  ============  ==========  ================================
convention                   test classes  recurring   used by
===========================  ============  ==========  ================================
whole ``ec`` string                   313           0  nothing
``ec.split(";")[0]``                  222          17  the training label map
union of every EC                     293          37  the paper, and the tests below
===========================  ============  ==========  ================================

These tests assert the union convention, because that is what the paper
reports (supplementary.tex: "293 EC classes, of which 256 are entirely
unseen") and what ``scripts/validate_mechsplit_artifact.py`` checks. An
earlier version of this file compared whole ``ec`` strings and asserted the
overlap was *zero*, which passed only because ``"2.7.7.18"`` and
``"2.7.7.18;3.6.1.41"`` are different strings -- it contradicted the paper
while looking green.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
IDS_DIR = PROJECT_ROOT / "enzymeforge_v2" / "ablation" / "ids"
PROCESSED = PROJECT_ROOT / "data" / "enzymeforge" / "processed"
CLEAN_RECORDS = PROCESSED / "clean_records.pkl"
MECHSPLIT_PKL = PROCESSED / "mechsplit.pkl"

# The paper's MechSplit EC-overlap figure, under the union convention.
# paper/supplementary.tex and paper/sections/methods.tex:345.
PAPER_RECURRING_ECS = 37

needs_data = pytest.mark.skipif(
    not CLEAN_RECORDS.exists(),
    reason="clean_records.pkl not available",
)


def _load_ids(path: Path) -> set[str]:
    if not path.exists():
        pytest.skip(f"{path.name} not found")
    return {line.strip() for line in path.read_text().splitlines() if line.strip()}


def _id_to_ecs() -> dict[str, set[str]]:
    """Map each UniProt accession to the SET of EC numbers it carries."""
    with open(CLEAN_RECORDS, "rb") as f:
        records = pickle.load(f)
    return {
        r["entry"]: {e.strip() for e in str(r["ec"]).split(";") if e.strip()}
        for r in records
    }


def _ec_union(mapping: dict[str, set[str]], ids) -> set[str]:
    return set().union(*(mapping[uid] for uid in ids if uid in mapping))


def _mechsplit_partition() -> tuple[list[str], list[str]]:
    """The shipped artifact's own train/test entries.

    Deliberately NOT the ``ids/*.txt`` lists: those are the mechanism-disjoint
    partition intersected with the 30%-identity filter, so their union-convention
    overlap is a different number than the one the paper quotes.
    """
    if not MECHSPLIT_PKL.exists():
        pytest.skip("mechsplit.pkl not available")
    with open(MECHSPLIT_PKL, "rb") as f:
        d = pickle.load(f)
    return list(d["train_entries"]), list(d["test_entries"])


@needs_data
class TestMechSplitIntegrity:
    """MechSplit train/test EC overlap must match what the paper reports."""

    def test_ec_overlap_matches_paper(self):
        """The 37-of-293 figure, re-derived from mechsplit.pkl.

        MechSplit clusters by catalytic mechanism, not by EC, so a shared EC
        across the split is expected rather than a bug -- the paper says so
        (methods.tex:345, "only 37 of 293 test ECs overlap with training").
        What must hold is that the artifact still agrees with that number.
        """
        mapping = _id_to_ecs()
        train_entries, test_entries = _mechsplit_partition()

        train_ecs = _ec_union(mapping, train_entries)
        test_ecs = _ec_union(mapping, test_entries)
        overlap = train_ecs & test_ecs

        assert len(overlap) == PAPER_RECURRING_ECS, (
            f"MechSplit train/test share {len(overlap)} ECs, but the paper "
            f"reports {PAPER_RECURRING_ECS}: {sorted(overlap)[:10]}..."
        )

    def test_no_id_overlap(self):
        train_ids = _load_ids(IDS_DIR / "train_mechsplit.txt")
        test_ids = _load_ids(IDS_DIR / "mechsplit.txt")
        assert len(train_ids & test_ids) == 0

    def test_reasonable_sizes(self):
        train_ids = _load_ids(IDS_DIR / "train_mechsplit.txt")
        test_ids = _load_ids(IDS_DIR / "mechsplit.txt")
        # mechsplit.pkl holds 28,335 train / 6,309 test. The shipped training
        # ID list is that partition intersected with the 30%-identity-filtered
        # set (data/generated/forgeas_training/train_filtered.fasta), i.e.
        # 25,923 -- the 2,412 difference is removed by the homology filter at
        # ID-list construction, NOT dropped at load time for missing features.
        # See paper/sections/methods.tex:246-253.
        assert len(train_ids) > 20000
        assert len(test_ids) > 5000


@needs_data
class TestStandardSplitIntegrity:
    """Standard split should have EC overlap (shared EC benchmark)."""

    def test_has_ec_overlap(self):
        mapping = _id_to_ecs()
        train_ids = _load_ids(IDS_DIR / "train_standard.txt")
        test_ids = _load_ids(IDS_DIR / "standard.txt")

        overlap = _ec_union(mapping, train_ids) & _ec_union(mapping, test_ids)

        # Standard split should have significant EC overlap
        assert len(overlap) > 50, (
            f"Standard split should have EC overlap but found only {len(overlap)}"
        )
