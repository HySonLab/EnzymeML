"""EnzymeForge v2 dataset that adds the ForgeAS active-site feature.

The v2 dataset is deliberately **self-contained** rather than subclassing
``enzymeforge.train.data_loader_ec.EnzymeForgeDataset``, which has ~800
LOC of v1-specific logic (lazy ESM caches, mixup augmentation, EC
smoothing, mechsplit-expanded splits) that would drag us into v1
internals. Instead, this module:

1. Defines :class:`V2Record` — the minimum per-protein payload the v2
   model needs.
2. Takes a list of :class:`V2Record` instances as input to
   :class:`EnzymeForgeV2Dataset`.
3. Lazily loads the ForgeAS ``[L, 130]`` feature tensor from
   ``active_site_cache_dir`` per protein, with length alignment and a
   configurable missing-cache policy (``"zero"`` or ``"skip"``).
4. Provides :func:`enzymeforge_v2_collate` that pads variable-length
   proteins to the batch maximum and produces the exact dict shape
   :meth:`EnzymeForgeV2Predictor.forward` expects.

The actual loading of v1 pickles → :class:`V2Record` instances lives in
:func:`build_records_from_pickles` below. Callers who already have their
data in memory (tests, custom experiments) can skip that and pass a
list of :class:`V2Record` directly.
"""
from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

import torch
from torch.utils.data import Dataset

from enzymeforge_v2.packed_store import load_tensor, tensor_exists

logger = logging.getLogger(__name__)


DEFAULT_ACTIVE_SITE_DIM = 130


# ---------------------------------------------------------------------------
# Record schema
# ---------------------------------------------------------------------------

@dataclass
class V2Record:
    """Minimal per-protein payload for EnzymeForge v2 training / inference.

    Supports two modes:

    1. **Eager** — all tensors supplied at construction. Used by tests and
       small in-memory experiments.
    2. **Lazy** — ``embedding`` and ``adj_matrix`` are ``None`` at
       construction; ``embedding_path`` holds the on-disk path and
       :meth:`load_embedding` / :meth:`compute_adj_matrix` hydrate them
       on demand. This prevents the 36 k × ``[L, input_dim]`` + dense
       ``[L, L]`` adjacency matrices from residing in RAM simultaneously
       (the old eager path needed ~80+ GB, well past the 64 GB Slurm cap).

    ``structure`` and ``cofactor`` stay in-memory even in lazy mode — they
    total ~2 GB for 36 k proteins and are needed at every ``__getitem__``.

    Attributes
    ----------
    uniprot_id : str
        UniProt accession used as the key for the active-site cache lookup.
    structure : Tensor ``[L, 5, 3]``
        Backbone atom coordinates.
    cofactor : Tensor ``[L, cofactor_dim]``
        Per-residue AlphaFill cofactor features.
    ec_label : int
        Ground-truth EC class index for this protein.
    embedding : Tensor ``[L, input_dim]`` or None
        Sequence embeddings. ``None`` in lazy mode.
    adj_matrix : Tensor ``[L, L]`` or None
        Residue adjacency. ``None`` in lazy mode (computed on the fly).
    embedding_path : Path or None
        On-disk ``{uniprot_id}.pt`` tensor for lazy loading.
    seq_length : int or None
        Pre-computed residue count. Required in lazy mode (no embedding
        to read ``shape[0]`` from).
    """

    uniprot_id: str
    structure: torch.Tensor
    cofactor: torch.Tensor
    ec_label: int
    embedding: Optional[torch.Tensor] = None
    adj_matrix: Optional[torch.Tensor] = None
    embedding_path: Optional[Path] = None
    seq_length: Optional[int] = None
    sequence: Optional[str] = None      # full UniProt canonical sequence
    pdb_seq: Optional[str] = None       # PDB-resolved sequence

    @property
    def length(self) -> int:
        if self.seq_length is not None:
            return self.seq_length
        if self.embedding is not None:
            return int(self.embedding.shape[0])
        return int(self.structure.shape[0])

    def load_embedding(self) -> torch.Tensor:
        """Return the ``[L, input_dim]`` embedding, loading from disk if needed.

        When ``sequence`` and ``pdb_seq`` are available and the raw embedding
        length differs from the structure length, uses substring matching
        (via ``align_embedding_to_structure``) to extract the correct residue
        slice.  Falls back to naive trim/pad when no substring match is found
        or when sequences are unavailable.
        """
        if self.embedding is not None:
            return self.embedding
        if self.embedding_path is None:
            raise ValueError(f"V2Record {self.uniprot_id}: no embedding or embedding_path")
        emb = load_tensor(self.embedding_path)
        L = self.length
        if emb.shape[0] != L and self.sequence and self.pdb_seq:
            from enzymeforge.utils.features_extractors import align_embedding_to_structure
            emb = align_embedding_to_structure(emb, self.sequence, self.pdb_seq)
        # Defensive fallback: trim/pad if alignment didn't resolve length
        if emb.shape[0] != L:
            emb = _resize_features(emb, L)
        return emb.to(torch.float32)

    def compute_adj_matrix(self) -> torch.Tensor:
        """Return the ``[L, L]`` adjacency, computing from structure if needed."""
        if self.adj_matrix is not None:
            return self.adj_matrix
        from enzymeforge.utils.features_extractors import get_adjacency_matrix
        return get_adjacency_matrix(self.structure.unsqueeze(0))[0]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _resize_features(features: torch.Tensor, target_len: int) -> torch.Tensor:
    """Resize feature tensor to *target_len* by truncating or zero-padding.

    Args:
        features: Tensor ``[L_orig, D]``.
        target_len: Desired first dimension.

    Returns:
        New tensor ``[target_len, D]``. Never mutates the input.
    """
    current_len = features.shape[0]
    if current_len == target_len:
        return features.clone()
    if current_len > target_len:
        return features[:target_len].clone()
    padding = torch.zeros(
        target_len - current_len, features.shape[1],
        dtype=features.dtype,
    )
    return torch.cat([features, padding], dim=0)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class EnzymeForgeV2Dataset(Dataset):
    """PyTorch dataset that attaches a ForgeAS ``[L, 130]`` feature to each protein.

    Parameters
    ----------
    records : list of V2Record
        Pre-built per-protein payloads. See
        :func:`build_records_from_pickles` for a helper that assembles
        these from the existing v1 processed pickles.
    active_site_cache_dir : Path
        Directory containing ``{uniprot_id}.pt`` files produced by the
        ForgeAS M6 extractor. Each file is a ``[L, active_site_dim]``
        float tensor.
    active_site_dim : int
        Expected last-dim of the cache tensors. Default 130 (matches
        ``forgeas.extract.FEATURE_WIDTH``).
    missing_policy : {"zero", "skip"}
        Behavior when a cache file is absent:

        - ``"zero"``: substitute an all-zeros ``[L, active_site_dim]``
          tensor and keep the protein in the dataset. Downstream BridgeNet
          sees a neutral feature but the cross-attention and pooling
          still run on the other modalities. This is the default — it
          lets the dataset work on proteins for which ForgeAS extraction
          has not yet been run (useful during development).
        - ``"skip"``: drop proteins without a cache file at construction
          time. Produces a shorter dataset but guarantees every item has
          a real ForgeAS feature.

    Notes
    -----
    Length alignment: the cache tensor may not match the record's length
    exactly if the feature extraction was done on a different residue
    indexing (e.g. UniProt canonical vs PDB-resolved). The dataset trims
    or zero-pads to match ``record.length``. A warning is logged on
    mismatch.
    """

    def __init__(
        self,
        records: list[V2Record],
        active_site_cache_dir: str | Path,
        *,
        active_site_dim: int = DEFAULT_ACTIVE_SITE_DIM,
        missing_policy: str = "zero",
        expected_input_dim: Optional[int] = None,
    ) -> None:
        if missing_policy not in ("zero", "skip"):
            raise ValueError(
                f"missing_policy must be 'zero' or 'skip', got {missing_policy!r}"
            )
        self.cache_dir = Path(active_site_cache_dir)
        self.active_site_dim = active_site_dim
        self.missing_policy = missing_policy
        self.expected_input_dim = expected_input_dim

        if missing_policy == "skip":
            self.records = [
                r for r in records
                if tensor_exists(self.cache_dir / f"{r.uniprot_id}.pt")
            ]
            logger.info(
                "EnzymeForgeV2Dataset: %d/%d records have cached features "
                "(missing_policy=skip)",
                len(self.records), len(records),
            )
        else:
            self.records = list(records)

        # Log feature coverage stats so missing ForgeAS features are visible.
        n_total = len(self.records)
        if n_total > 0:
            n_cached = sum(
                1 for r in self.records
                if tensor_exists(self.cache_dir / f"{r.uniprot_id}.pt")
            )
            n_zero = n_total - n_cached
            pct = 100.0 * n_cached / n_total
            logger.info(
                "EnzymeForgeV2Dataset: ForgeAS feature coverage: "
                "%d/%d (%.1f%%) cached, %d will use zero-fill",
                n_cached, n_total, pct, n_zero,
            )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        record = self.records[idx]
        active_site = self._load_active_site(record)
        emb = record.load_embedding()
        # Align embedding feature dim to expected_input_dim (handles rare
        # legacy 1024d ProtTrans in an otherwise 1152d cache — 10/74k).
        if self.expected_input_dim is not None and emb.shape[-1] != self.expected_input_dim:
            aligned = torch.zeros(emb.shape[0], self.expected_input_dim, dtype=torch.float32)
            d = min(emb.shape[-1], self.expected_input_dim)
            aligned[:, :d] = emb[:, :d]
            emb = aligned
        return {
            "uniprot_id": record.uniprot_id,
            "embedding": emb,
            "structure": record.structure,
            "adj_matrix": record.compute_adj_matrix(),
            "cofactor": record.cofactor,
            "active_site": active_site,
            "ec_label": int(record.ec_label),
            "length": record.length,
        }

    # ------------------------------------------------------------------
    # Cache loading
    # ------------------------------------------------------------------

    def _load_active_site(self, record: V2Record) -> torch.Tensor:
        cache_path = self.cache_dir / f"{record.uniprot_id}.pt"
        target_length = record.length

        if not tensor_exists(cache_path):
            if self.missing_policy == "zero":
                return torch.zeros(target_length, self.active_site_dim, dtype=torch.float32)
            # "skip" is handled at construction time, so this path should not
            # be reachable — but we keep a defensive error for clarity.
            raise FileNotFoundError(
                f"Active-site cache missing for {record.uniprot_id}: {cache_path}"
            )

        tensor = load_tensor(cache_path)
        if tensor.dim() != 2:
            raise ValueError(
                f"Active-site cache for {record.uniprot_id} has shape "
                f"{tuple(tensor.shape)}, expected [L, {self.active_site_dim}]"
            )
        if tensor.shape[1] < self.active_site_dim:
            raise ValueError(
                f"Active-site cache for {record.uniprot_id} has feature dim "
                f"{tensor.shape[1]}, expected at least {self.active_site_dim}"
            )
        # Truncate extra feature columns — allows the full [L, 130] cache
        # to serve ablation rows that only need the first 2 dims (score + std).
        if tensor.shape[1] > self.active_site_dim:
            tensor = tensor[:, : self.active_site_dim]

        cache_length = int(tensor.shape[0])
        if cache_length == target_length:
            return tensor.to(torch.float32)

        # Length mismatch → align by trimming or zero-padding. Log once per
        # protein (not on every __getitem__) by checking at construction time
        # would be cleaner, but lazy-loading keeps memory low. We accept the
        # repeated log noise in exchange for simpler code.
        logger.debug(
            "Active-site cache length %d does not match record length %d for %s; "
            "aligning by %s",
            cache_length,
            target_length,
            record.uniprot_id,
            "trim" if cache_length > target_length else "zero-pad",
        )

        if cache_length > target_length:
            return tensor[:target_length].to(torch.float32)

        pad = torch.zeros(
            target_length - cache_length, self.active_site_dim, dtype=torch.float32
        )
        return torch.cat([tensor.to(torch.float32), pad], dim=0)


# ---------------------------------------------------------------------------
# Collate function
# ---------------------------------------------------------------------------

def enzymeforge_v2_collate(
    batch: list[dict[str, Any]],
) -> dict[str, torch.Tensor | list[str]]:
    """Pad variable-length proteins in a batch to the max length in the batch.

    Produces a dict with the exact tensor shapes expected by
    :meth:`EnzymeForgeV2Predictor.forward`:

    - ``embedding``   — ``[B, L_max, input_dim]``
    - ``structure``   — ``[B, L_max, 5, 3]``
    - ``adj_matrix``  — ``[B, L_max, L_max]``
    - ``cofactor``    — ``[B, L_max, cofactor_dim]``
    - ``active_site`` — ``[B, L_max, active_site_dim]``
    - ``mask``        — ``[B, L_max]`` bool (True = real residue)
    - ``ec_labels``   — ``[B]`` long
    - ``uniprot_ids`` — ``list[str]`` of length B

    Proteins shorter than ``L_max`` are zero-padded on the residue axis.
    """
    if not batch:
        raise ValueError("enzymeforge_v2_collate called with empty batch")

    batch_size = len(batch)
    lengths = [int(item["length"]) for item in batch]
    L_max = max(lengths)

    first = batch[0]
    input_dim = int(first["embedding"].shape[-1])
    cofactor_dim = int(first["cofactor"].shape[-1])
    active_site_dim = int(first["active_site"].shape[-1])

    embedding = torch.zeros(batch_size, L_max, input_dim, dtype=torch.float32)
    structure = torch.zeros(batch_size, L_max, 5, 3, dtype=torch.float32)
    adj_matrix = torch.zeros(batch_size, L_max, L_max, dtype=torch.float32)
    cofactor = torch.zeros(batch_size, L_max, cofactor_dim, dtype=torch.float32)
    active_site = torch.zeros(batch_size, L_max, active_site_dim, dtype=torch.float32)
    mask = torch.zeros(batch_size, L_max, dtype=torch.bool)
    ec_labels = torch.zeros(batch_size, dtype=torch.long)
    uniprot_ids: list[str] = []

    for i, item in enumerate(batch):
        L = int(item["length"])
        embedding[i, :L] = item["embedding"].to(torch.float32)
        structure[i, :L] = item["structure"].to(torch.float32)
        adj_matrix[i, :L, :L] = item["adj_matrix"].to(torch.float32)
        cofactor[i, :L] = item["cofactor"].to(torch.float32)
        active_site[i, :L] = item["active_site"].to(torch.float32)
        mask[i, :L] = True
        ec_labels[i] = int(item["ec_label"])
        uniprot_ids.append(str(item["uniprot_id"]))

    return {
        "embedding": embedding,
        "structure": structure,
        "adj_matrix": adj_matrix,
        "cofactor": cofactor,
        "active_site": active_site,
        "mask": mask,
        "ec_labels": ec_labels,
        "uniprot_ids": uniprot_ids,
    }


# ---------------------------------------------------------------------------
# Pickle → V2Record helper
# ---------------------------------------------------------------------------

def build_records_from_pickles(
    uniprot_ids: Iterable[str],
    *,
    clean_records_pkl: Path,
    structures_pkl: Path,
    cofactors_pkl: Path,
    embeddings_pt_dir: Path,
    ec_label_map: Optional[dict[str, int]] = None,
    expected_input_dim: Optional[int] = None,
) -> list[V2Record]:
    """Assemble :class:`V2Record` instances from the v1 processed pickles.

    This helper is intended for the real training run. Tests use
    in-memory synthetic records instead.

    Parameters
    ----------
    uniprot_ids : iterable of str
        Which proteins to load. Typically the filtered training FASTA
        from M1 (or the MechSplit test set).
    clean_records_pkl : Path
        ``data/enzymeforge/processed/clean_records.pkl`` — provides EC
        number per UniProt ID.
    structures_pkl : Path
        ``data/enzymeforge/processed/all_structures.pkl`` — provides
        ``{uniprot_id: (coords_tensor, pdb_sequence)}``.
    cofactors_pkl : Path
        ``data/enzymeforge/processed/all_cofactors.pkl`` — provides
        per-residue cofactor features.
    embeddings_pt_dir : Path
        Directory of ``{uniprot_id}.pt`` embedding tensors (lazy load).
    ec_label_map : dict or None
        ``{ec_string: class_index}`` mapping. If None, loaded from the
        EC mapping file alongside ``clean_records.pkl``.

    Returns
    -------
    list of V2Record

    Notes
    -----
    - Proteins missing from any input are silently skipped with a
      warning — matches the v1 data loader's behavior.
    - Adjacency matrices are computed on the fly via
      ``enzymeforge.utils.features_extractors.get_adjacency_matrix`` on
      each protein's CA coordinates.
    """
    with open(clean_records_pkl, "rb") as fh:
        records = pickle.load(fh)
    ec_by_uniprot = {r["entry"]: r["ec"] for r in records if "entry" in r and "ec" in r}
    seq_by_uniprot = {
        r["entry"]: r["sequence"]
        for r in records
        if "entry" in r and "sequence" in r
    }

    if ec_label_map is None:
        ec_label_map = _default_ec_label_map(ec_by_uniprot)

    with open(structures_pkl, "rb") as fh:
        structures = pickle.load(fh)
    with open(cofactors_pkl, "rb") as fh:
        cofactors = pickle.load(fh)

    embeddings_dir = Path(embeddings_pt_dir)
    out: list[V2Record] = []

    for uid in uniprot_ids:
        if uid not in structures or uid not in cofactors or uid not in ec_by_uniprot:
            logger.warning("build_records_from_pickles: skipping %s (missing input)", uid)
            continue
        emb_path = embeddings_dir / f"{uid}.pt"
        if not tensor_exists(emb_path):
            logger.warning("build_records_from_pickles: skipping %s (no embedding)", uid)
            continue

        struct_tuple = structures[uid]
        pdb_seq = None
        if isinstance(struct_tuple, tuple):
            coords, pdb_seq = struct_tuple
        else:
            coords = struct_tuple

        cofactor_feats = cofactors[uid]
        if not torch.is_tensor(cofactor_feats):
            cofactor_feats = torch.as_tensor(cofactor_feats, dtype=torch.float32)

        # Use the min of structure and cofactor lengths as the initial
        # estimate. The actual embedding length is resolved lazily in
        # load_embedding() which trims to self.length. This avoids a
        # torch.load peek on every .pt file during record construction
        # (74 k files × ~100 ms/file on NFS = 2+ hours).
        L = min(int(coords.shape[0]), int(cofactor_feats.shape[0]))
        if not torch.is_tensor(coords):
            coords = torch.as_tensor(coords, dtype=torch.float32)
        coords = coords[:L].to(torch.float32)
        coords = torch.nan_to_num(coords, nan=0.0)
        cofactor_feats = cofactor_feats[:L].to(torch.float32)

        # Adjacency is NOT precomputed here — V2Record.compute_adj_matrix()
        # builds it on the fly inside __getitem__. This saves ~23 GB of
        # dense [L, L] matrices that would otherwise sit in RAM forever.

        # Multi-label ECs (e.g. "2.7.7.18;3.6.1.41") → take first EC,
        # matching v1 convention at enzymeforge/train/data_loader_ec.py:314.
        ec_raw = ec_by_uniprot[uid]
        ec_str = ec_raw.split(";")[0].strip()
        ec_idx = ec_label_map.get(ec_str)
        if ec_idx is None:
            logger.warning(
                "build_records_from_pickles: EC %s not in label map; skipping %s",
                ec_str, uid,
            )
            continue

        out.append(
            V2Record(
                uniprot_id=uid,
                structure=coords,
                cofactor=cofactor_feats,
                ec_label=int(ec_idx),
                embedding_path=emb_path,
                seq_length=L,
                sequence=seq_by_uniprot.get(uid),
                pdb_seq=pdb_seq,
            )
        )

    logger.info("build_records_from_pickles: built %d V2Record objects", len(out))
    return out


COFACTOR_INPUT_MODES = ("normal", "zero", "shuffle")


def apply_cofactor_input_mode(
    records: list["V2Record"], mode: str, seed: int,
) -> list["V2Record"]:
    """Return records whose cofactor features are controlled for an ablation.

    ``normal`` returns ``records`` unchanged (the same list object).
    ``zero`` keeps every record's cofactor tensor shape and sets it to zero,
    so the cofactor branch keeps its parameters but receives no information.
    ``shuffle`` breaks the protein-to-cofactor link while keeping the marginal
    distribution: record ``i`` receives the cofactor matrix of record
    ``perm[i]`` (a seeded permutation over this list), truncated or zero-padded
    to record ``i``'s own residue count, because cofactor features are
    per-residue and the collate function pads by each record's own length.

    Records are copied with :func:`dataclasses.replace`; inputs are not mutated.
    """
    from dataclasses import replace as _replace

    if mode not in COFACTOR_INPUT_MODES:
        raise ValueError(
            f"cofactor_input_mode must be one of {COFACTOR_INPUT_MODES}, got {mode!r}")
    if mode == "normal":
        return records
    if mode == "zero":
        return [_replace(r, cofactor=torch.zeros_like(r.cofactor)) for r in records]
    gen = torch.Generator().manual_seed(int(seed))
    perm = torch.randperm(len(records), generator=gen).tolist()
    out = []
    for r, j in zip(records, perm):
        donor = records[j].cofactor
        new = torch.zeros_like(r.cofactor)
        n = min(int(new.shape[0]), int(donor.shape[0]))
        new[:n] = donor[:n].to(new.dtype)
        out.append(_replace(r, cofactor=new))
    return out


def _default_ec_label_map(ec_by_uniprot: dict[str, str]) -> dict[str, int]:
    """Assign a stable integer index to each unique EC string, sorted.

    Multi-label ECs (semicolon-joined) are split and only the first EC
    is used, matching the v1 convention.
    """
    unique = sorted({ec.split(";")[0].strip() for ec in ec_by_uniprot.values()})
    return {ec: i for i, ec in enumerate(unique)}
