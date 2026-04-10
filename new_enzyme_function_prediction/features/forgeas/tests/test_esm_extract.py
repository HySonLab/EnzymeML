"""Tests for :mod:`new_enzyme_function_prediction.features.forgeas.esm_extract`.

All tests use an **injected synthetic model runner** — no ESM-2 weights
are loaded, no HuggingFace downloads happen, and the suite runs in
under a second.
"""
from __future__ import annotations

import torch

from new_enzyme_function_prediction.features.forgeas.esm_extract import (
    DEFAULT_ESM_DIM,
    ExtractionConfig,
    extract_esm_to_cache,
    read_fasta,
)


# ---------------------------------------------------------------------------
# Synthetic runner — returns deterministic dummy embeddings per sequence
# ---------------------------------------------------------------------------

def _synthetic_runner(
    sequences: list[str], *, dim: int = DEFAULT_ESM_DIM,
) -> list[torch.Tensor]:
    """Produce a ``[L, dim]`` tensor for each input sequence.

    The embeddings are deterministic (fill pattern is the string's hash
    plus per-residue offsets) so tests can assert exact values after
    save/load round-trips.
    """
    out: list[torch.Tensor] = []
    for seq in sequences:
        length = len(seq)
        base = abs(hash(seq)) % 997 / 997.0
        t = torch.full((length, dim), base, dtype=torch.float32)
        for i in range(length):
            t[i, 0] = float(i) / max(length, 1)
        out.append(t)
    return out


# ---------------------------------------------------------------------------
# read_fasta
# ---------------------------------------------------------------------------


class TestReadFasta:
    def test_basic(self, tmp_path):
        path = tmp_path / "x.fasta"
        path.write_text(">P1\nACDEF\n>P2\nGHIKL\n")
        pairs = read_fasta(path)
        assert pairs == [("P1", "ACDEF"), ("P2", "GHIKL")]

    def test_multi_line_sequence(self, tmp_path):
        path = tmp_path / "x.fasta"
        path.write_text(">P1\nACD\nEFG\nHIK\n>P2\nLMN\n")
        pairs = read_fasta(path)
        assert pairs == [("P1", "ACDEFGHIK"), ("P2", "LMN")]

    def test_strips_description_from_header(self, tmp_path):
        path = tmp_path / "x.fasta"
        path.write_text(">P1 some enzyme description\nACDEF\n")
        assert read_fasta(path) == [("P1", "ACDEF")]

    def test_handles_blank_lines(self, tmp_path):
        path = tmp_path / "x.fasta"
        path.write_text("\n>P1\n\nACDEF\n\n")
        assert read_fasta(path) == [("P1", "ACDEF")]

    def test_empty_file(self, tmp_path):
        path = tmp_path / "x.fasta"
        path.write_text("")
        assert read_fasta(path) == []


# ---------------------------------------------------------------------------
# extract_esm_to_cache — synthetic runner
# ---------------------------------------------------------------------------


class TestExtractSingleBatch:
    def test_writes_one_file_per_protein(self, tmp_path):
        config = ExtractionConfig(
            fasta=tmp_path / "unused.fasta",
            output_dir=tmp_path / "cache",
            batch_size=4,
        )
        proteins = [("P_A", "ACDEF"), ("P_B", "GHIK"), ("P_C", "LMNPQ")]
        result = extract_esm_to_cache(
            proteins, config, model_runner=_synthetic_runner,
        )
        assert result["saved"] == ["P_A", "P_B", "P_C"]
        assert result["skipped"] == []
        assert result["failed"] == []
        for uid in ("P_A", "P_B", "P_C"):
            assert (tmp_path / "cache" / f"{uid}.pt").exists()

    def test_cached_tensor_shape(self, tmp_path):
        config = ExtractionConfig(
            fasta=tmp_path / "unused.fasta",
            output_dir=tmp_path / "cache",
            batch_size=4,
        )
        proteins = [("P_A", "A" * 10), ("P_B", "C" * 20)]
        extract_esm_to_cache(proteins, config, model_runner=_synthetic_runner)

        a = torch.load(tmp_path / "cache" / "P_A.pt", weights_only=True)
        b = torch.load(tmp_path / "cache" / "P_B.pt", weights_only=True)
        assert a.shape == (10, DEFAULT_ESM_DIM)
        assert b.shape == (20, DEFAULT_ESM_DIM)
        assert a.dtype == torch.float32
        assert b.dtype == torch.float32

    def test_cached_tensor_is_deterministic(self, tmp_path):
        config = ExtractionConfig(
            fasta=tmp_path / "unused.fasta",
            output_dir=tmp_path / "cache",
            batch_size=4,
        )
        proteins = [("P_A", "ACDEF")]
        extract_esm_to_cache(proteins, config, model_runner=_synthetic_runner)
        loaded_1 = torch.load(tmp_path / "cache" / "P_A.pt", weights_only=True)

        # Re-run with overwrite → should produce identical tensor.
        config.overwrite = True
        extract_esm_to_cache(proteins, config, model_runner=_synthetic_runner)
        loaded_2 = torch.load(tmp_path / "cache" / "P_A.pt", weights_only=True)

        assert torch.equal(loaded_1, loaded_2)


class TestBatching:
    def test_batch_size_1(self, tmp_path):
        config = ExtractionConfig(
            fasta=tmp_path / "unused.fasta",
            output_dir=tmp_path / "cache",
            batch_size=1,
        )
        proteins = [("P_A", "AAA"), ("P_B", "CCC"), ("P_C", "GGG")]
        call_count = {"n": 0}

        def counting_runner(seqs):
            call_count["n"] += 1
            return _synthetic_runner(seqs)

        extract_esm_to_cache(proteins, config, model_runner=counting_runner)
        assert call_count["n"] == 3  # one call per protein

    def test_batch_size_10(self, tmp_path):
        config = ExtractionConfig(
            fasta=tmp_path / "unused.fasta",
            output_dir=tmp_path / "cache",
            batch_size=10,
        )
        proteins = [(f"P_{i}", "A" * 5) for i in range(25)]
        call_count = {"n": 0}

        def counting_runner(seqs):
            call_count["n"] += 1
            return _synthetic_runner(seqs)

        extract_esm_to_cache(proteins, config, model_runner=counting_runner)
        # 25 proteins in batches of 10 = 3 calls (10 + 10 + 5)
        assert call_count["n"] == 3


class TestSkipExisting:
    def test_existing_files_skipped_by_default(self, tmp_path):
        cache_dir = tmp_path / "cache"
        cache_dir.mkdir()
        # Pre-populate P_A.pt
        torch.save(torch.zeros(5, DEFAULT_ESM_DIM), cache_dir / "P_A.pt")

        config = ExtractionConfig(
            fasta=tmp_path / "unused.fasta",
            output_dir=cache_dir,
            batch_size=4,
        )
        proteins = [("P_A", "ACDEF"), ("P_B", "GHIK")]
        result = extract_esm_to_cache(
            proteins, config, model_runner=_synthetic_runner,
        )
        assert "P_A" in result["skipped"]
        assert "P_B" in result["saved"]

    def test_overwrite_flag_respects_existing(self, tmp_path):
        cache_dir = tmp_path / "cache"
        cache_dir.mkdir()
        torch.save(torch.zeros(5, DEFAULT_ESM_DIM), cache_dir / "P_A.pt")

        config = ExtractionConfig(
            fasta=tmp_path / "unused.fasta",
            output_dir=cache_dir,
            batch_size=4,
            overwrite=True,
        )
        proteins = [("P_A", "ACDEF")]
        result = extract_esm_to_cache(
            proteins, config, model_runner=_synthetic_runner,
        )
        assert "P_A" in result["saved"]
        assert "P_A" not in result["skipped"]

        # The tensor should no longer be all zeros (synthetic runner writes non-zero).
        reloaded = torch.load(cache_dir / "P_A.pt", weights_only=True)
        assert reloaded.abs().sum().item() > 0


class TestFailureHandling:
    def test_runner_exception_is_caught(self, tmp_path):
        config = ExtractionConfig(
            fasta=tmp_path / "unused.fasta",
            output_dir=tmp_path / "cache",
            batch_size=2,
        )

        def bad_runner(seqs):
            raise RuntimeError("synthetic failure")

        proteins = [("P_A", "AAA"), ("P_B", "CCC"), ("P_C", "GGG")]
        result = extract_esm_to_cache(proteins, config, model_runner=bad_runner)
        assert result["saved"] == []
        assert set(result["failed"]) == {"P_A", "P_B", "P_C"}

    def test_runner_wrong_count_is_failure(self, tmp_path):
        """If the runner returns fewer tensors than inputs, the batch fails."""
        config = ExtractionConfig(
            fasta=tmp_path / "unused.fasta",
            output_dir=tmp_path / "cache",
            batch_size=3,
        )

        def short_runner(seqs):
            # Return one fewer tensor than inputs.
            return _synthetic_runner(seqs[:-1])

        proteins = [("P_A", "AAA"), ("P_B", "CCC"), ("P_C", "GGG")]
        result = extract_esm_to_cache(proteins, config, model_runner=short_runner)
        assert "P_A" in result["failed"]
        assert "P_B" in result["failed"]
        assert "P_C" in result["failed"]


class TestEmptyInput:
    def test_empty_protein_list_is_no_op(self, tmp_path):
        config = ExtractionConfig(
            fasta=tmp_path / "unused.fasta",
            output_dir=tmp_path / "cache",
            batch_size=4,
        )
        result = extract_esm_to_cache([], config, model_runner=_synthetic_runner)
        assert result == {"saved": [], "skipped": [], "failed": []}
