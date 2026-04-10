"""Tests for ForgeAS milestone M1 — leakage filter + FASTA builders.

The core filter logic is exercised with a mocked MMseqs runner, so these
tests run in <100 ms and do not require MMseqs2 to be installed. One
optional integration test (marked ``@pytest.mark.slow``) invokes real
MMseqs2 if it is on PATH.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from new_enzyme_function_prediction.features.forgeas.data import (
    DEFAULT_COVERAGE,
    DEFAULT_COV_MODE,
    DEFAULT_MIN_SEQ_ID,
    FilterManifest,
    MMseqsHit,
    build_candidate_fasta_from_pickles,
    build_test_fasta_from_pickles,
    filter_training_candidates,
    read_fasta,
    run_mmseqs_easy_search,
    write_fasta,
    write_manifest,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def tiny_candidates() -> dict[str, str]:
    """Four synthetic training candidates with distinct sequences."""
    return {
        "CAND_A": "MKTIIALSYIFCLVFA" * 3,
        "CAND_B": "GGGGGGGGGGGGGGGG" * 3,
        "CAND_C": "DEADCATSDRUMROLLQWERTY",
        "CAND_D": "YYYYYYYYYYYYYYYY" * 2,
    }


@pytest.fixture
def tiny_tests() -> dict[str, str]:
    """Two synthetic test proteins."""
    return {
        "TEST_1": "MKTIIALSYIFCLVFA" * 3,  # identical to CAND_A
        "TEST_2": "NONSENSEFILLER" * 3,
    }


@pytest.fixture
def tiny_fastas(tmp_path, tiny_candidates, tiny_tests):
    """Write the tiny candidate and test FASTAs to a temp dir."""
    cand_path = tmp_path / "candidates.fasta"
    test_path = tmp_path / "test.fasta"
    write_fasta(tiny_candidates, cand_path)
    write_fasta(tiny_tests, test_path)
    return cand_path, test_path


# ---------------------------------------------------------------------------
# FASTA I/O
# ---------------------------------------------------------------------------

class TestFastaIO:
    def test_round_trip(self, tmp_path, tiny_candidates):
        """write_fasta then read_fasta returns the same dict."""
        path = tmp_path / "rt.fasta"
        write_fasta(tiny_candidates, path)
        loaded = read_fasta(path)
        assert loaded == tiny_candidates

    def test_write_fasta_creates_parent_dir(self, tmp_path, tiny_candidates):
        """write_fasta auto-creates the parent directory."""
        nested = tmp_path / "a" / "b" / "c" / "out.fasta"
        assert not nested.parent.exists()
        write_fasta(tiny_candidates, nested)
        assert nested.exists()
        assert read_fasta(nested) == tiny_candidates

    def test_duplicate_id_raises(self, tmp_path):
        """Duplicate FASTA ids raise ValueError on read."""
        path = tmp_path / "dup.fasta"
        path.write_text(">X\nAAA\n>X\nBBB\n")
        with pytest.raises(ValueError, match="Duplicate FASTA id"):
            read_fasta(path)

    def test_empty_fasta_round_trip(self, tmp_path):
        """An empty records dict writes an empty file that reads back empty."""
        path = tmp_path / "empty.fasta"
        write_fasta({}, path)
        assert path.exists()
        assert read_fasta(path) == {}

    def test_line_wrapping(self, tmp_path):
        """Sequences are wrapped at the requested width."""
        path = tmp_path / "wrap.fasta"
        write_fasta({"X": "A" * 125}, path, line_width=50)
        content = path.read_text()
        lines = [line for line in content.split("\n") if line and not line.startswith(">")]
        # 125 = 50 + 50 + 25 → 3 lines
        assert lines == ["A" * 50, "A" * 50, "A" * 25]

    def test_preserves_insertion_order(self, tmp_path):
        """The FASTA is written in the order of the input dict."""
        path = tmp_path / "order.fasta"
        records = {"ZZ": "AAA", "MM": "CCC", "AA": "GGG"}
        write_fasta(records, path)
        loaded = read_fasta(path)
        assert list(loaded.keys()) == ["ZZ", "MM", "AA"]


# ---------------------------------------------------------------------------
# Leakage filter — core logic with mocked MMseqs
# ---------------------------------------------------------------------------

def _stub_runner_no_hits(*args, **kwargs) -> list[MMseqsHit]:
    """Mock MMseqs runner that returns zero hits."""
    return []


def _stub_runner_factory(hits: list[MMseqsHit]):
    """Return a mock runner that emits the given hits regardless of inputs."""
    def runner(*args, **kwargs) -> list[MMseqsHit]:
        return list(hits)
    return runner


class TestFilterCore:
    def test_no_hits_retains_all(self, tiny_fastas, tiny_candidates):
        """If MMseqs returns no hits, all candidates are retained."""
        cand_fasta, test_fasta = tiny_fastas
        filtered, removed, manifest = filter_training_candidates(
            cand_fasta, test_fasta, mmseqs_runner=_stub_runner_no_hits,
        )
        assert filtered == tiny_candidates
        assert removed == set()
        assert manifest.removed_count == 0
        assert manifest.retained_count == len(tiny_candidates)

    def test_single_hit_removes_only_that_candidate(self, tiny_fastas, tiny_candidates):
        """One hit → that one candidate removed, all others retained."""
        cand_fasta, test_fasta = tiny_fastas
        hits = [
            MMseqsHit(query="CAND_A", target="TEST_1", fident=1.0, alnlen=48,
                      evalue=1e-30, bits=100.0),
        ]
        filtered, removed, manifest = filter_training_candidates(
            cand_fasta, test_fasta, mmseqs_runner=_stub_runner_factory(hits),
        )
        assert removed == {"CAND_A"}
        assert set(filtered.keys()) == {"CAND_B", "CAND_C", "CAND_D"}
        assert manifest.removed_count == 1
        assert manifest.retained_count == 3

    def test_multiple_hits_on_same_candidate_count_once(self, tiny_fastas):
        """A candidate with multiple target hits is still removed only once."""
        cand_fasta, test_fasta = tiny_fastas
        hits = [
            MMseqsHit(query="CAND_B", target="TEST_1", fident=0.95, alnlen=40,
                      evalue=1e-20, bits=80.0),
            MMseqsHit(query="CAND_B", target="TEST_2", fident=0.90, alnlen=35,
                      evalue=1e-18, bits=70.0),
        ]
        filtered, removed, _ = filter_training_candidates(
            cand_fasta, test_fasta, mmseqs_runner=_stub_runner_factory(hits),
        )
        assert removed == {"CAND_B"}
        assert "CAND_B" not in filtered
        assert len(filtered) == 3

    def test_all_candidates_hit_removes_all(self, tiny_fastas, tiny_candidates):
        """If every candidate hits something, the filtered set is empty."""
        cand_fasta, test_fasta = tiny_fastas
        hits = [
            MMseqsHit(query=c, target="TEST_1", fident=0.99, alnlen=10,
                      evalue=1e-10, bits=50.0)
            for c in tiny_candidates
        ]
        filtered, removed, manifest = filter_training_candidates(
            cand_fasta, test_fasta, mmseqs_runner=_stub_runner_factory(hits),
        )
        assert filtered == {}
        assert removed == set(tiny_candidates.keys())
        assert manifest.retained_count == 0
        assert manifest.removed_count == len(tiny_candidates)

    def test_filter_is_deterministic(self, tiny_fastas):
        """Same inputs + same mock hits → identical outputs."""
        cand_fasta, test_fasta = tiny_fastas
        hits = [
            MMseqsHit(query="CAND_C", target="TEST_2", fident=0.50, alnlen=20,
                      evalue=1e-5, bits=30.0),
        ]
        runner = _stub_runner_factory(hits)
        filtered_1, removed_1, _ = filter_training_candidates(
            cand_fasta, test_fasta, mmseqs_runner=runner,
        )
        filtered_2, removed_2, _ = filter_training_candidates(
            cand_fasta, test_fasta, mmseqs_runner=runner,
        )
        assert filtered_1 == filtered_2
        assert removed_1 == removed_2

    def test_hit_below_threshold_is_ignored(self, tiny_fastas, tiny_candidates):
        """Defensive guard: a hit whose fident < min_seq_id is ignored.

        MMseqs2 already filters by --min-seq-id, but we double-check in
        Python to catch flag drift or custom runners that return extra hits.
        """
        cand_fasta, test_fasta = tiny_fastas
        hits = [
            MMseqsHit(query="CAND_A", target="TEST_1", fident=0.10, alnlen=5,
                      evalue=1.0, bits=5.0),
        ]
        filtered, removed, _ = filter_training_candidates(
            cand_fasta, test_fasta,
            min_seq_id=0.30,  # 0.10 < 0.30 → hit should be ignored
            mmseqs_runner=_stub_runner_factory(hits),
        )
        assert removed == set()
        assert filtered == tiny_candidates

    def test_missing_candidate_fasta_raises(self, tmp_path, tiny_tests):
        """Helpful error if the candidate FASTA does not exist."""
        test_path = tmp_path / "test.fasta"
        write_fasta(tiny_tests, test_path)
        with pytest.raises(FileNotFoundError, match="candidate FASTA"):
            filter_training_candidates(
                tmp_path / "missing.fasta",
                test_path,
                mmseqs_runner=_stub_runner_no_hits,
            )

    def test_missing_test_fasta_raises(self, tmp_path, tiny_candidates):
        """Helpful error if the test FASTA does not exist."""
        cand_path = tmp_path / "cand.fasta"
        write_fasta(tiny_candidates, cand_path)
        with pytest.raises(FileNotFoundError, match="test FASTA"):
            filter_training_candidates(
                cand_path,
                tmp_path / "missing.fasta",
                mmseqs_runner=_stub_runner_no_hits,
            )


# ---------------------------------------------------------------------------
# Manifest schema
# ---------------------------------------------------------------------------

class TestManifest:
    def test_manifest_fields_present(self, tiny_fastas):
        """Every documented field appears in the manifest dict."""
        cand_fasta, test_fasta = tiny_fastas
        _, _, manifest = filter_training_candidates(
            cand_fasta, test_fasta, mmseqs_runner=_stub_runner_no_hits,
            test_sources=["unit_test"], candidate_source="unit_test_candidates",
        )
        m = manifest.to_dict()
        expected_keys = {
            "filter_date", "mmseqs_version", "min_seq_id", "coverage", "cov_mode",
            "candidate_count", "test_count", "removed_count", "retained_count",
            "test_sources", "candidate_source", "arg_hash", "mmseqs_args",
        }
        assert set(m.keys()) == expected_keys

    def test_manifest_counts_consistent(self, tiny_fastas):
        """removed + retained == candidate_count."""
        cand_fasta, test_fasta = tiny_fastas
        hits = [
            MMseqsHit("CAND_A", "TEST_1", 0.99, 48, 1e-30, 100.0),
            MMseqsHit("CAND_D", "TEST_2", 0.99, 32, 1e-20, 80.0),
        ]
        _, _, manifest = filter_training_candidates(
            cand_fasta, test_fasta, mmseqs_runner=_stub_runner_factory(hits),
        )
        assert manifest.removed_count + manifest.retained_count == manifest.candidate_count
        assert manifest.removed_count == 2

    def test_manifest_defaults_match_design_doc(self, tiny_fastas):
        """Default thresholds must match forgeas_design.md §5.2."""
        assert DEFAULT_MIN_SEQ_ID == 0.30
        assert DEFAULT_COVERAGE == 0.5
        assert DEFAULT_COV_MODE == 0

        cand_fasta, test_fasta = tiny_fastas
        _, _, manifest = filter_training_candidates(
            cand_fasta, test_fasta, mmseqs_runner=_stub_runner_no_hits,
        )
        assert manifest.min_seq_id == 0.30
        assert manifest.coverage == 0.5
        assert manifest.cov_mode == 0

    def test_manifest_serializes_to_json(self, tmp_path, tiny_fastas):
        """write_manifest produces valid, re-parseable JSON."""
        cand_fasta, test_fasta = tiny_fastas
        _, _, manifest = filter_training_candidates(
            cand_fasta, test_fasta, mmseqs_runner=_stub_runner_no_hits,
        )
        path = tmp_path / "manifest.json"
        write_manifest(manifest, path)
        assert path.exists()
        loaded = json.loads(path.read_text())
        assert loaded["min_seq_id"] == 0.30
        assert loaded["candidate_count"] == 4

    def test_arg_hash_is_stable_for_same_inputs(self, tiny_fastas):
        """arg_hash only changes when inputs or thresholds change."""
        cand_fasta, test_fasta = tiny_fastas
        _, _, m1 = filter_training_candidates(
            cand_fasta, test_fasta, mmseqs_runner=_stub_runner_no_hits,
        )
        _, _, m2 = filter_training_candidates(
            cand_fasta, test_fasta, mmseqs_runner=_stub_runner_no_hits,
        )
        assert m1.arg_hash == m2.arg_hash

    def test_arg_hash_changes_with_threshold(self, tiny_fastas):
        """Changing min_seq_id produces a different arg_hash."""
        cand_fasta, test_fasta = tiny_fastas
        _, _, m1 = filter_training_candidates(
            cand_fasta, test_fasta, min_seq_id=0.30,
            mmseqs_runner=_stub_runner_no_hits,
        )
        _, _, m2 = filter_training_candidates(
            cand_fasta, test_fasta, min_seq_id=0.50,
            mmseqs_runner=_stub_runner_no_hits,
        )
        assert m1.arg_hash != m2.arg_hash


# ---------------------------------------------------------------------------
# Pickle builders (use small synthetic pickles, not the real data)
# ---------------------------------------------------------------------------

class TestFastaBuilders:
    def test_build_test_fasta_combines_all_three_sources(self, tmp_path):
        """Test FASTA should include new392 + price149 + mechsplit test entries."""
        import pickle

        records = [
            {"entry": "P_NEW_1", "sequence": "AAA", "split": "new392", "ec": "1.1.1.1"},
            {"entry": "P_NEW_2", "sequence": "CCC", "split": "new392", "ec": "1.1.1.2"},
            {"entry": "P_PRI_1", "sequence": "GGG", "split": "price149", "ec": "2.2.2.1"},
            {"entry": "P_TRAIN_1", "sequence": "TTT", "split": "train", "ec": "3.3.3.1"},
            {"entry": "P_MECH_1", "sequence": "YYY", "split": "train", "ec": "4.4.4.1"},
        ]
        mechsplit = {
            "train_entries": ["P_TRAIN_1"],
            "test_entries": ["P_MECH_1"],
            "num_clusters": 1,
            "stats": {},
        }

        rec_path = tmp_path / "records.pkl"
        ms_path = tmp_path / "mechsplit.pkl"
        out_path = tmp_path / "test.fasta"

        with open(rec_path, "wb") as fh:
            pickle.dump(records, fh)
        with open(ms_path, "wb") as fh:
            pickle.dump(mechsplit, fh)

        total, counts = build_test_fasta_from_pickles(rec_path, ms_path, out_path)

        assert total == 4
        assert counts == {"new392": 2, "price149": 1, "mechsplit": 1}

        loaded = read_fasta(out_path)
        assert set(loaded.keys()) == {"P_NEW_1", "P_NEW_2", "P_PRI_1", "P_MECH_1"}
        assert "P_TRAIN_1" not in loaded  # train split must not leak into test FASTA

    def test_build_test_fasta_deduplicates(self, tmp_path):
        """A protein that appears in multiple test sources is written once."""
        import pickle

        records = [
            {"entry": "DUP", "sequence": "AAA", "split": "new392", "ec": "1.1.1.1"},
        ]
        mechsplit = {"train_entries": [], "test_entries": ["DUP"], "num_clusters": 0, "stats": {}}

        rec_path = tmp_path / "records.pkl"
        ms_path = tmp_path / "mechsplit.pkl"
        out_path = tmp_path / "test.fasta"

        with open(rec_path, "wb") as fh:
            pickle.dump(records, fh)
        with open(ms_path, "wb") as fh:
            pickle.dump(mechsplit, fh)

        total, counts = build_test_fasta_from_pickles(rec_path, ms_path, out_path)
        assert total == 1
        assert counts["new392"] == 1
        assert counts["mechsplit"] == 0  # second occurrence skipped as duplicate

    def test_build_candidate_fasta_union_and_exclusion(self, tmp_path):
        """Candidate pool is the union of M-CSA mapping + UniProt active sites,
        minus the excluded test IDs, limited to proteins with known sequences."""
        import pickle

        records = [
            {"entry": "P_A", "sequence": "AAAA", "split": "train", "ec": "1.1.1.1"},
            {"entry": "P_B", "sequence": "BBBB", "split": "train", "ec": "1.1.1.2"},
            {"entry": "P_C", "sequence": "CCCC", "split": "train", "ec": "1.1.1.3"},
            {"entry": "P_TEST", "sequence": "TTTT", "split": "new392", "ec": "9.9.9.9"},
            # P_NO_SEQ intentionally absent from records → must be counted as missing
        ]
        mcsa_mapping = {
            "P_A": {"ec": "1.1.1.1"},
            "P_B": {"ec": "1.1.1.2"},
            "P_NO_SEQ": {"ec": "1.1.1.9"},  # in mapping but not in records
        }
        uniprot_active = {
            "P_B": [{"start": 10, "end": 10, "description": "active"}],
            "P_C": [{"start": 20, "end": 20, "description": "active"}],
            "P_TEST": [{"start": 5, "end": 5, "description": "active"}],  # should be excluded
        }

        rec_path = tmp_path / "records.pkl"
        map_path = tmp_path / "mapping.pkl"
        active_path = tmp_path / "active.pkl"
        out_path = tmp_path / "candidates.fasta"

        for obj, p in [(records, rec_path), (mcsa_mapping, map_path),
                       (uniprot_active, active_path)]:
            with open(p, "wb") as fh:
                pickle.dump(obj, fh)

        total, counts = build_candidate_fasta_from_pickles(
            rec_path, map_path, active_path, out_path,
            exclude_test_ids={"P_TEST"},
        )

        assert total == 3
        # Union = {P_A, P_B, P_NO_SEQ} (from mcsa_mapping)
        #       ∪ {P_B, P_C, P_TEST}   (from uniprot_active)
        #       = {P_A, P_B, P_C, P_NO_SEQ, P_TEST}  → 5
        assert counts["union"] == 5
        assert counts["excluded_as_test"] == 1  # P_TEST
        assert counts["missing_sequence"] == 1  # P_NO_SEQ
        assert counts["with_sequence"] == 3  # P_A, P_B, P_C

        loaded = read_fasta(out_path)
        assert set(loaded.keys()) == {"P_A", "P_B", "P_C"}


# ---------------------------------------------------------------------------
# Integration test with real MMseqs2 (slow, optional)
# ---------------------------------------------------------------------------

MMSEQS_AVAILABLE = shutil.which("mmseqs") is not None


@pytest.mark.slow
@pytest.mark.skipif(not MMSEQS_AVAILABLE, reason="mmseqs not installed on PATH")
class TestMMseqsIntegration:
    """Integration tests that invoke real MMseqs2. Marked @slow so they are
    excluded from the fast CI suite.
    """

    def _write_protein_fastas(self, tmp_path):
        # Two real-ish protein sequences, one is a near-duplicate of the other
        # (should hit at 30% identity), one is unrelated.
        test_seq = (
            "MKTIIALSYIFCLVFADYKDDDDKAMPLSDSPSTQSSMVSYYNHIYPLEQWRRLQAVTEMSLSDRG"
            "RLLYEDCRSAVGREGELENTEMPGWPDVIHCEADVGARAIAAGMFLKNK"
        )
        near_dup = test_seq[:60] + "GPAEM" + test_seq[65:]  # >90% identity
        unrelated = (
            "MANPEDRTYIVKMKEKFELEWQSKRRKYWSYKPKHVTNRAFAALSLANDPNFSLHDTKVRDGQIPDW"
        )

        cand_fasta = tmp_path / "c.fasta"
        test_fasta = tmp_path / "t.fasta"
        write_fasta({"NEAR_DUP": near_dup, "UNRELATED": unrelated}, cand_fasta)
        write_fasta({"TEST": test_seq}, test_fasta)
        return cand_fasta, test_fasta

    def test_real_mmseqs_removes_near_duplicate(self, tmp_path):
        """A near-duplicate candidate (>30% identity) must be filtered out."""
        cand_fasta, test_fasta = self._write_protein_fastas(tmp_path)
        filtered, removed, manifest = filter_training_candidates(
            cand_fasta, test_fasta,
            min_seq_id=0.30, coverage=0.5,
            tmp_dir=tmp_path / "mmseqs_work",
        )
        assert "NEAR_DUP" in removed, (
            "Near-duplicate candidate should have been flagged by MMseqs2. "
            f"Hits returned: {manifest}"
        )
        assert "UNRELATED" in filtered, (
            "Unrelated candidate should have been retained."
        )
        assert manifest.mmseqs_version != "unknown"
