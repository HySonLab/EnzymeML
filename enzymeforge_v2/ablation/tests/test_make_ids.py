"""Tests for :mod:`enzymeforge_v2.ablation.make_ids`."""
from __future__ import annotations

import pickle

import pytest

from enzymeforge_v2.ablation.make_ids import (
    build_all_id_lists,
    ids_from_clean_records_splits,
    ids_from_fasta_text,
    ids_from_mechsplit,
    write_ids,
)


# ---------------------------------------------------------------------------
# ids_from_fasta_text
# ---------------------------------------------------------------------------


class TestFastaParsing:
    def test_basic_fasta(self):
        text = ">P12345\nACDEFG\n>Q54321\nMLKJIH\n"
        assert ids_from_fasta_text(text) == ["P12345", "Q54321"]

    def test_ignores_sequence_lines(self):
        text = "ACDEFG\n>P11111\n>P22222\nGHIKLM\n"
        assert ids_from_fasta_text(text) == ["P11111", "P22222"]

    def test_strips_description(self):
        text = ">P12345 Some enzyme description\nACDEFG\n"
        assert ids_from_fasta_text(text) == ["P12345"]

    def test_deduplicates_in_order(self):
        text = ">P1\nAAA\n>P2\nCCC\n>P1\nGGG\n"
        assert ids_from_fasta_text(text) == ["P1", "P2"]

    def test_empty_fasta(self):
        assert ids_from_fasta_text("") == []

    def test_empty_header_skipped(self):
        text = ">\n>P1\nAAA\n"
        assert ids_from_fasta_text(text) == ["P1"]


# ---------------------------------------------------------------------------
# ids_from_mechsplit
# ---------------------------------------------------------------------------


class TestMechsplitParsing:
    def test_dict_format(self):
        ms = {"test_entries": ["P1", "P2", "P3"], "train_entries": ["X"], "stats": {}}
        assert ids_from_mechsplit(ms) == ["P1", "P2", "P3"]

    def test_list_format_backward_compat(self):
        assert ids_from_mechsplit(["P1", "P2"]) == ["P1", "P2"]

    def test_dict_missing_key(self):
        assert ids_from_mechsplit({"train_entries": ["X"]}) == []

    def test_deduplicates(self):
        ms = {"test_entries": ["P1", "P2", "P1", "P3"]}
        assert ids_from_mechsplit(ms) == ["P1", "P2", "P3"]

    def test_drops_non_strings(self):
        ms = {"test_entries": ["P1", 123, None, "P2"]}
        assert ids_from_mechsplit(ms) == ["P1", "P2"]


# ---------------------------------------------------------------------------
# ids_from_clean_records_splits
# ---------------------------------------------------------------------------


class TestCleanRecordsParsing:
    def test_filters_by_split_tag(self):
        records = [
            {"entry": "P1", "split": "new392", "ec": "1.1.1.1"},
            {"entry": "P2", "split": "price149", "ec": "2.2.2.2"},
            {"entry": "P3", "split": "train", "ec": "3.3.3.3"},
            {"entry": "P4", "split": "new392", "ec": "4.4.4.4"},
        ]
        ids = ids_from_clean_records_splits(records)
        assert ids == ["P1", "P2", "P4"]

    def test_custom_splits(self):
        records = [
            {"entry": "P1", "split": "foo"},
            {"entry": "P2", "split": "bar"},
            {"entry": "P3", "split": "baz"},
        ]
        assert ids_from_clean_records_splits(records, splits=("foo", "bar")) == ["P1", "P2"]

    def test_missing_entry_skipped(self):
        records = [{"split": "new392"}, {"entry": "P1", "split": "new392"}]
        assert ids_from_clean_records_splits(records) == ["P1"]

    def test_non_dict_skipped(self):
        records = ["not a dict", {"entry": "P1", "split": "new392"}]
        assert ids_from_clean_records_splits(records) == ["P1"]

    def test_preserves_enumeration_order(self):
        records = [
            {"entry": "Z", "split": "new392"},
            {"entry": "A", "split": "new392"},
            {"entry": "M", "split": "new392"},
        ]
        assert ids_from_clean_records_splits(records) == ["Z", "A", "M"]

    def test_deduplicates(self):
        records = [
            {"entry": "P1", "split": "new392"},
            {"entry": "P1", "split": "price149"},
        ]
        assert ids_from_clean_records_splits(records) == ["P1"]


# ---------------------------------------------------------------------------
# write_ids
# ---------------------------------------------------------------------------


class TestWriteIds:
    def test_basic_write(self, tmp_path):
        out = tmp_path / "ids.txt"
        write_ids(["P1", "P2", "P3"], out)
        assert out.read_text() == "P1\nP2\nP3\n"

    def test_empty(self, tmp_path):
        out = tmp_path / "empty.txt"
        write_ids([], out)
        assert out.read_text() == ""

    def test_creates_parent_dir(self, tmp_path):
        out = tmp_path / "deep" / "nested" / "ids.txt"
        write_ids(["X"], out)
        assert out.exists()
        assert out.read_text() == "X\n"


# ---------------------------------------------------------------------------
# Top-level driver — build_all_id_lists
# ---------------------------------------------------------------------------


class TestBuildAllIdLists:
    def _setup(self, tmp_path):
        fasta_path = tmp_path / "train_filtered.fasta"
        fasta_path.write_text(">P_TRAIN_A\nAAAA\n>P_TRAIN_B\nCCCC\n>P_TRAIN_C\nGGGG\n")

        mechsplit_path = tmp_path / "mechsplit.pkl"
        with mechsplit_path.open("wb") as fh:
            pickle.dump(
                {"test_entries": ["P_MECH_1", "P_MECH_2"], "train_entries": []},
                fh,
            )

        clean_records_path = tmp_path / "clean_records.pkl"
        with clean_records_path.open("wb") as fh:
            pickle.dump(
                [
                    {"entry": "P_NEW_1", "split": "new392", "ec": "1.1.1.1"},
                    {"entry": "P_NEW_2", "split": "new392", "ec": "1.1.1.2"},
                    {"entry": "P_PRI_1", "split": "price149", "ec": "2.2.2.1"},
                    {"entry": "P_TRAIN_A", "split": "train", "ec": "3.3.3.1"},
                ],
                fh,
            )

        output_dir = tmp_path / "ids"
        return fasta_path, mechsplit_path, clean_records_path, output_dir

    def test_writes_three_files(self, tmp_path):
        fasta, mech, clean, out = self._setup(tmp_path)
        counts = build_all_id_lists(
            filtered_fasta=fasta,
            mechsplit_pkl=mech,
            clean_records_pkl=clean,
            output_dir=out,
        )
        assert (out / "train.txt").exists()
        assert (out / "mechsplit.txt").exists()
        assert (out / "standard.txt").exists()
        assert counts == {"train": 3, "mechsplit": 2, "standard": 3}

    def test_train_content(self, tmp_path):
        fasta, mech, clean, out = self._setup(tmp_path)
        build_all_id_lists(
            filtered_fasta=fasta, mechsplit_pkl=mech,
            clean_records_pkl=clean, output_dir=out,
        )
        ids = (out / "train.txt").read_text().strip().split("\n")
        assert ids == ["P_TRAIN_A", "P_TRAIN_B", "P_TRAIN_C"]

    def test_mechsplit_content(self, tmp_path):
        fasta, mech, clean, out = self._setup(tmp_path)
        build_all_id_lists(
            filtered_fasta=fasta, mechsplit_pkl=mech,
            clean_records_pkl=clean, output_dir=out,
        )
        ids = (out / "mechsplit.txt").read_text().strip().split("\n")
        assert ids == ["P_MECH_1", "P_MECH_2"]

    def test_standard_content(self, tmp_path):
        fasta, mech, clean, out = self._setup(tmp_path)
        build_all_id_lists(
            filtered_fasta=fasta, mechsplit_pkl=mech,
            clean_records_pkl=clean, output_dir=out,
        )
        ids = (out / "standard.txt").read_text().strip().split("\n")
        assert ids == ["P_NEW_1", "P_NEW_2", "P_PRI_1"]

    def test_missing_fasta_raises(self, tmp_path):
        _, mech, clean, out = self._setup(tmp_path)
        with pytest.raises(FileNotFoundError, match="filtered FASTA"):
            build_all_id_lists(
                filtered_fasta=tmp_path / "missing.fasta",
                mechsplit_pkl=mech,
                clean_records_pkl=clean,
                output_dir=out,
            )

    def test_missing_mechsplit_raises(self, tmp_path):
        fasta, _, clean, out = self._setup(tmp_path)
        with pytest.raises(FileNotFoundError, match="MechSplit"):
            build_all_id_lists(
                filtered_fasta=fasta,
                mechsplit_pkl=tmp_path / "missing.pkl",
                clean_records_pkl=clean,
                output_dir=out,
            )

    def test_missing_clean_records_raises(self, tmp_path):
        fasta, mech, _, out = self._setup(tmp_path)
        with pytest.raises(FileNotFoundError, match="clean_records"):
            build_all_id_lists(
                filtered_fasta=fasta,
                mechsplit_pkl=mech,
                clean_records_pkl=tmp_path / "missing.pkl",
                output_dir=out,
            )
