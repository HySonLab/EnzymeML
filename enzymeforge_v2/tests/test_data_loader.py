"""Tests for :mod:`enzymeforge_v2.data_loader`."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from enzymeforge_v2.data_loader import (
    DEFAULT_ACTIVE_SITE_DIM,
    EnzymeForgeV2Dataset,
    V2Record,
    enzymeforge_v2_collate,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_record(
    uid: str,
    length: int,
    *,
    input_dim: int = 1024,
    cofactor_dim: int = 21,
    ec_label: int = 0,
    seed: int = 0,
    sequence: str | None = None,
    pdb_seq: str | None = None,
) -> V2Record:
    g = torch.Generator().manual_seed(seed)
    return V2Record(
        uniprot_id=uid,
        embedding=torch.randn(length, input_dim, generator=g),
        structure=torch.randn(length, 5, 3, generator=g),
        adj_matrix=torch.eye(length),
        cofactor=torch.randn(length, cofactor_dim, generator=g),
        ec_label=ec_label,
        sequence=sequence,
        pdb_seq=pdb_seq,
    )


def _make_lazy_record(
    uid: str,
    *,
    struct_length: int,
    emb_path: Path,
    input_dim: int = 1024,
    cofactor_dim: int = 21,
    ec_label: int = 0,
    seed: int = 0,
    sequence: str | None = None,
    pdb_seq: str | None = None,
) -> V2Record:
    """Create a V2Record with lazy embedding (loaded from *emb_path*)."""
    g = torch.Generator().manual_seed(seed)
    return V2Record(
        uniprot_id=uid,
        structure=torch.randn(struct_length, 5, 3, generator=g),
        cofactor=torch.randn(struct_length, cofactor_dim, generator=g),
        ec_label=ec_label,
        embedding_path=Path(emb_path),
        seq_length=struct_length,
        sequence=sequence,
        pdb_seq=pdb_seq,
    )


# ---------------------------------------------------------------------------
# V2Record
# ---------------------------------------------------------------------------


class TestV2Record:
    def test_length_property(self):
        rec = _make_record("P1", 15)
        assert rec.length == 15

    def test_all_fields_present(self):
        rec = _make_record("P2", 10)
        assert rec.uniprot_id == "P2"
        assert rec.embedding.shape == (10, 1024)
        assert rec.structure.shape == (10, 5, 3)
        assert rec.adj_matrix.shape == (10, 10)
        assert rec.cofactor.shape == (10, 21)
        assert rec.ec_label == 0


# ---------------------------------------------------------------------------
# EnzymeForgeV2Dataset — cache lookup
# ---------------------------------------------------------------------------


class TestDatasetCacheLookup:
    def test_dataset_length_matches_records(self, tmp_path):
        records = [_make_record(f"P{i}", 10, seed=i) for i in range(3)]
        ds = EnzymeForgeV2Dataset(records, active_site_cache_dir=tmp_path)
        assert len(ds) == 3

    def test_zero_fallback_when_cache_missing(self, tmp_path):
        records = [_make_record("NO_CACHE", 10)]
        ds = EnzymeForgeV2Dataset(
            records, active_site_cache_dir=tmp_path, missing_policy="zero",
        )
        item = ds[0]
        assert item["active_site"].shape == (10, DEFAULT_ACTIVE_SITE_DIM)
        assert item["active_site"].sum() == 0.0

    def test_skip_policy_drops_missing(self, tmp_path):
        # Create a cache file for P1 only.
        torch.save(torch.randn(10, DEFAULT_ACTIVE_SITE_DIM), tmp_path / "P1.pt")
        records = [_make_record("P1", 10), _make_record("P2", 10)]
        ds = EnzymeForgeV2Dataset(
            records, active_site_cache_dir=tmp_path, missing_policy="skip",
        )
        assert len(ds) == 1
        assert ds[0]["uniprot_id"] == "P1"

    def test_invalid_missing_policy_raises(self, tmp_path):
        with pytest.raises(ValueError, match="missing_policy"):
            EnzymeForgeV2Dataset(
                [_make_record("P1", 5)],
                active_site_cache_dir=tmp_path,
                missing_policy="bogus",
            )

    def test_cached_tensor_is_loaded_as_is_when_length_matches(self, tmp_path):
        cached = torch.randn(10, DEFAULT_ACTIVE_SITE_DIM)
        torch.save(cached, tmp_path / "P_A.pt")
        records = [_make_record("P_A", 10)]
        ds = EnzymeForgeV2Dataset(records, active_site_cache_dir=tmp_path)
        item = ds[0]
        assert torch.allclose(item["active_site"], cached)

    def test_cache_trimmed_when_too_long(self, tmp_path):
        cached = torch.randn(20, DEFAULT_ACTIVE_SITE_DIM)
        torch.save(cached, tmp_path / "P_B.pt")
        records = [_make_record("P_B", 10)]
        ds = EnzymeForgeV2Dataset(records, active_site_cache_dir=tmp_path)
        item = ds[0]
        assert item["active_site"].shape == (10, DEFAULT_ACTIVE_SITE_DIM)
        assert torch.allclose(item["active_site"], cached[:10])

    def test_cache_padded_when_too_short(self, tmp_path):
        cached = torch.randn(5, DEFAULT_ACTIVE_SITE_DIM)
        torch.save(cached, tmp_path / "P_C.pt")
        records = [_make_record("P_C", 10)]
        ds = EnzymeForgeV2Dataset(records, active_site_cache_dir=tmp_path)
        item = ds[0]
        assert item["active_site"].shape == (10, DEFAULT_ACTIVE_SITE_DIM)
        # First 5 rows preserved, last 5 should be zero.
        assert torch.allclose(item["active_site"][:5], cached)
        assert item["active_site"][5:].sum() == 0

    def test_wrong_feature_dim_raises(self, tmp_path):
        torch.save(torch.randn(10, 50), tmp_path / "P_D.pt")  # wrong dim
        records = [_make_record("P_D", 10)]
        ds = EnzymeForgeV2Dataset(records, active_site_cache_dir=tmp_path)
        with pytest.raises(ValueError, match="feature dim"):
            _ = ds[0]

    def test_wrong_tensor_dimensionality_raises(self, tmp_path):
        torch.save(torch.randn(10), tmp_path / "P_E.pt")  # 1-D instead of 2-D
        records = [_make_record("P_E", 10)]
        ds = EnzymeForgeV2Dataset(records, active_site_cache_dir=tmp_path)
        with pytest.raises(ValueError, match="shape"):
            _ = ds[0]


# ---------------------------------------------------------------------------
# Collate
# ---------------------------------------------------------------------------


class TestCollateFunction:
    def _build_batch(self, tmp_path, lengths, *, has_cache=False):
        records = [
            _make_record(f"P{i}", length, seed=i)
            for i, length in enumerate(lengths)
        ]
        if has_cache:
            for i, length in enumerate(lengths):
                torch.save(
                    torch.randn(length, DEFAULT_ACTIVE_SITE_DIM),
                    tmp_path / f"P{i}.pt",
                )
        ds = EnzymeForgeV2Dataset(records, active_site_cache_dir=tmp_path)
        return [ds[i] for i in range(len(records))]

    def test_collate_same_length(self, tmp_path):
        batch = self._build_batch(tmp_path, lengths=[10, 10, 10], has_cache=True)
        collated = enzymeforge_v2_collate(batch)
        assert collated["embedding"].shape == (3, 10, 1024)
        assert collated["mask"].shape == (3, 10)
        assert collated["mask"].all()

    def test_collate_padding(self, tmp_path):
        batch = self._build_batch(tmp_path, lengths=[5, 10, 7])
        collated = enzymeforge_v2_collate(batch)
        assert collated["embedding"].shape == (3, 10, 1024)
        # Mask: each row should have its real-length positions True.
        assert collated["mask"][0, :5].all() and not collated["mask"][0, 5:].any()
        assert collated["mask"][1].all()
        assert collated["mask"][2, :7].all() and not collated["mask"][2, 7:].any()

    def test_collate_adj_matrix_padding(self, tmp_path):
        batch = self._build_batch(tmp_path, lengths=[3, 5])
        collated = enzymeforge_v2_collate(batch)
        assert collated["adj_matrix"].shape == (2, 5, 5)
        # The first protein's 3x3 adj should be embedded in the top-left.
        assert collated["adj_matrix"][0, :3, :3].allclose(torch.eye(3))
        # Padding rows/cols are zero.
        assert collated["adj_matrix"][0, 3:].sum() == 0
        assert collated["adj_matrix"][0, :, 3:].sum() == 0

    def test_collate_active_site_padding(self, tmp_path):
        batch = self._build_batch(tmp_path, lengths=[4, 8])
        collated = enzymeforge_v2_collate(batch)
        assert collated["active_site"].shape == (2, 8, DEFAULT_ACTIVE_SITE_DIM)

    def test_collate_keeps_uniprot_ids(self, tmp_path):
        batch = self._build_batch(tmp_path, lengths=[3, 3])
        collated = enzymeforge_v2_collate(batch)
        assert collated["uniprot_ids"] == ["P0", "P1"]

    def test_collate_labels_are_long(self, tmp_path):
        batch = self._build_batch(tmp_path, lengths=[3, 3])
        for i, item in enumerate(batch):
            item["ec_label"] = i * 2
        collated = enzymeforge_v2_collate(batch)
        assert collated["ec_labels"].dtype == torch.long
        assert collated["ec_labels"].tolist() == [0, 2]

    def test_collate_empty_batch_raises(self):
        with pytest.raises(ValueError, match="empty"):
            enzymeforge_v2_collate([])


# ---------------------------------------------------------------------------
# End-to-end: dataset + collate + model forward
# ---------------------------------------------------------------------------


class TestDatasetToModelPipeline:
    def test_dataset_to_collate_to_model(self, tmp_path):
        """Feed a collated batch into EnzymeForgeV2Predictor and verify shapes."""
        from enzymeforge_v2.model import EnzymeForgeV2Predictor

        records = [
            _make_record("P0", 12, seed=1),
            _make_record("P1", 8, seed=2),
        ]
        ds = EnzymeForgeV2Dataset(records, active_site_cache_dir=tmp_path)
        collated = enzymeforge_v2_collate([ds[0], ds[1]])

        torch.manual_seed(0)
        model = EnzymeForgeV2Predictor(input_dim=1024, num_ec_classes=7)
        logits = model(
            embeddings=collated["embedding"],
            structure_feats=collated["structure"],
            adj_matrix=collated["adj_matrix"],
            cofactor_feats=collated["cofactor"],
            active_site_feats=collated["active_site"],
            mask=collated["mask"],
        )
        assert logits.shape == (2, 7)
        assert torch.isfinite(logits).all()


# ---------------------------------------------------------------------------
# Embedding alignment
# ---------------------------------------------------------------------------


class TestEmbeddingAlignment:
    """Tests for sequence-aware alignment in V2Record.load_embedding."""

    def test_embedding_aligned_with_pdb_seq_substring(self, tmp_path):
        """When pdb_seq is a substring of the full sequence, the correct
        residue slice of the embedding should be extracted."""
        # Full UniProt sequence = 20 residues; PDB covers residues 5..15 (10 aa)
        full_seq = "AAAAAMKLVDEYGHTAAAAA"  # len 20
        pdb_seq = "MKLVDEYGHT"  # len 10, starts at offset 5

        input_dim = 64
        emb = torch.arange(20 * input_dim, dtype=torch.float32).reshape(20, input_dim)
        emb_path = tmp_path / "P_ALIGN.pt"
        torch.save(emb, emb_path)

        rec = _make_lazy_record(
            "P_ALIGN",
            struct_length=10,
            emb_path=emb_path,
            input_dim=input_dim,
            sequence=full_seq,
            pdb_seq=pdb_seq,
        )
        loaded = rec.load_embedding()
        assert loaded.shape == (10, input_dim)
        # Should be residues 5..14 of the original embedding
        expected = emb[5:15]
        assert torch.allclose(loaded, expected)

    def test_embedding_alignment_fallback_to_resize(self, tmp_path):
        """When sequences are available but no substring match exists,
        fall back to trim/pad."""
        full_seq = "ACDEFGHIKLMNPQRSTVWY"  # len 20, no shared substring
        pdb_seq = "ZZZZZZZZZ"  # len 9, not a substring

        input_dim = 64
        emb = torch.randn(20, input_dim)
        emb_path = tmp_path / "P_FALL.pt"
        torch.save(emb, emb_path)

        rec = _make_lazy_record(
            "P_FALL",
            struct_length=9,
            emb_path=emb_path,
            input_dim=input_dim,
            sequence=full_seq,
            pdb_seq=pdb_seq,
        )
        loaded = rec.load_embedding()
        assert loaded.shape == (9, input_dim)
        # Fallback: align_embedding_to_structure truncates when no match
        assert torch.allclose(loaded, emb[:9])

    def test_record_without_sequences_uses_trim_pad(self, tmp_path):
        """When sequence/pdb_seq are None (backward compat), naive
        trim/pad is used."""
        input_dim = 64
        emb = torch.randn(20, input_dim)
        emb_path = tmp_path / "P_NOALIGN.pt"
        torch.save(emb, emb_path)

        rec = _make_lazy_record(
            "P_NOALIGN",
            struct_length=10,
            emb_path=emb_path,
            input_dim=input_dim,
            # sequence and pdb_seq default to None
        )
        loaded = rec.load_embedding()
        assert loaded.shape == (10, input_dim)
        # Should simply truncate to first 10 rows
        assert torch.allclose(loaded, emb[:10])

    def test_short_embedding_padded(self, tmp_path):
        """When embedding is shorter than structure, zero-pad."""
        input_dim = 64
        emb = torch.randn(5, input_dim)
        emb_path = tmp_path / "P_SHORT.pt"
        torch.save(emb, emb_path)

        rec = _make_lazy_record(
            "P_SHORT",
            struct_length=10,
            emb_path=emb_path,
            input_dim=input_dim,
        )
        loaded = rec.load_embedding()
        assert loaded.shape == (10, input_dim)
        assert torch.allclose(loaded[:5], emb)
        assert loaded[5:].sum() == 0.0
