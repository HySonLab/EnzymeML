"""ForgeAS pretraining script (milestone M5).

Wires M1 (leakage-filtered FASTA) + M2 (residue graph) + M3 (model) +
M4 (losses) into a trainable pipeline. Key design decisions:

- **Single-protein forward, virtual-batch backward.** The M3 model operates
  on one protein at a time (its ``forward`` expects ``[L, esm_dim]`` plus a
  single :class:`ProteinGraph`). To make the EC triplet loss (Head B) work
  we need multiple proteins per gradient step, so this module collects
  ``virtual_batch_size`` proteins, runs ``forward`` on each, stashes the
  per-protein outputs in memory, computes a composite loss over all of
  them (Head B uses the stacked EC embeddings), and calls ``backward``
  once over the whole virtual batch. This is equivalent to a "gradient
  accumulation of K proteins with a shared-loss step at the end".
- **ESM embeddings are loaded from a cache directory.** This module does
  not run ESM-2 — caching is the caller's responsibility. The contract is
  one ``{uniprot_id}.pt`` file per protein, each a ``[L, esm_dim]`` float
  tensor. Any file missing from the cache causes the protein to be
  skipped with a warning. See the design doc §6.1 for the rationale.
- **Catalytic labels** are built from UniProt ``ACT_SITE`` annotations
  via :class:`CatalyticLabelBuilder`. M-CSA labels can be layered on top
  later; for now UniProt alone covers ~29 k of the 36 k filtered training
  proteins, which is plenty for the overfit sanity check.

## What lives here

- :class:`TrainingConfig` — dataclass capturing every knob.
- :class:`ProteinExample` — a single training example (graph + ESM + labels + EC).
- :class:`CatalyticLabelBuilder` — builds per-residue binary catalytic labels.
- :class:`ForgeASTrainer` — wraps model + optimizer + scheduler + composite loss.
  ``virtual_batch_step`` is the atom of training: it takes a list of
  :class:`ProteinExample` and returns a dict of loss components.
- :func:`build_cosine_warmup_scheduler` — simple cosine-with-warmup LR scheduler.
- :func:`main` — CLI entry point for real training runs.

The real CLI is not exercised in the fast test suite — it needs cached
ESM embeddings, which don't exist yet. The overfit sanity check in
``tests/test_pretrain.py`` uses synthetic data and verifies that the
training loop actually drives the composite loss down.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import pickle
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

import torch
import torch.nn as nn

from new_enzyme_function_prediction.features.forgeas.graph import (
    ATOM_CA,
    ProteinGraph,
    build_protein_graph,
)
from new_enzyme_function_prediction.features.forgeas.losses import (
    DEFAULT_CATALYTIC_POS_WEIGHT,
    DEFAULT_EC_LEVEL,
    DEFAULT_HARD_NEGATIVE_FRACTION,
    DEFAULT_HARD_NEGATIVE_RADIUS,
    DEFAULT_MLM_MASK_PROB,
    DEFAULT_NEGATIVE_RATIO,
    DEFAULT_TRIPLET_MARGIN,
    catalytic_bce_loss,
    ec_triplet_loss,
    masked_lm_loss,
    sample_hard_negatives,
    sample_mlm_mask,
    sequence_to_mlm_targets,
)
from new_enzyme_function_prediction.features.forgeas.model import (
    DEFAULT_ACTIVE_SITE_DIM,
    DEFAULT_DROPOUT,
    DEFAULT_EC_EMBED_DIM,
    DEFAULT_ESM_DIM,
    DEFAULT_HIDDEN_DIM,
    DEFAULT_NUM_GAT_LAYERS,
    DEFAULT_NUM_HEADS,
    ForgeASModel,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Training config
# ---------------------------------------------------------------------------

@dataclass
class TrainingConfig:
    """Hyperparameters + file paths for ForgeAS pretraining.

    Defaults mirror §4.7 and §11.4 of the design doc. File-path fields are
    optional at construction time — the CLI populates them from argparse,
    and the overfit sanity test constructs a config without touching disk.
    """

    # ---------- Model ----------
    esm_dim: int = DEFAULT_ESM_DIM
    hidden_dim: int = DEFAULT_HIDDEN_DIM
    active_site_dim: int = DEFAULT_ACTIVE_SITE_DIM
    ec_embed_dim: int = DEFAULT_EC_EMBED_DIM
    num_heads: int = DEFAULT_NUM_HEADS
    num_gat_layers: int = DEFAULT_NUM_GAT_LAYERS
    dropout: float = DEFAULT_DROPOUT

    # ---------- Optimizer ----------
    lr: float = 1e-4
    weight_decay: float = 1e-5
    max_grad_norm: float = 1.0
    virtual_batch_size: int = 8
    epochs: int = 10
    warmup_epochs: int = 1

    # ---------- Loss weighting (§4.7) ----------
    lambda_bce: float = 1.0
    lambda_ec: float = 0.5
    lambda_mlm: float = 0.1

    # ---------- Sampling (§4.7, §5.2) ----------
    catalytic_pos_weight: float = DEFAULT_CATALYTIC_POS_WEIGHT
    negative_ratio: int = DEFAULT_NEGATIVE_RATIO
    hard_negative_fraction: float = DEFAULT_HARD_NEGATIVE_FRACTION
    hard_negative_radius: float = DEFAULT_HARD_NEGATIVE_RADIUS
    mlm_mask_prob: float = DEFAULT_MLM_MASK_PROB
    triplet_margin: float = DEFAULT_TRIPLET_MARGIN
    ec_digit_level: int = DEFAULT_EC_LEVEL

    # ---------- Paths (CLI only) ----------
    filtered_fasta: Optional[Path] = None
    esm_cache_dir: Optional[Path] = None
    structures_pkl: Optional[Path] = None
    clean_records_pkl: Optional[Path] = None
    uniprot_active_pkl: Optional[Path] = None
    mcsa_mapping_pkl: Optional[Path] = None
    mcsa_entries_pkl: Optional[Path] = None
    output_dir: Optional[Path] = None

    # ---------- Ablation ----------
    zero_structure: bool = False

    # ---------- GNN architecture (GraphEC-inspired, Exp 3) ----------
    conv_type: str = "gat"
    use_context_gate: bool = False
    use_edge_update: bool = False
    use_geometric_features: bool = False

    # ---------- Two-phase schedule (MAPred-inspired, Exp 4) ----------
    phase1_epochs: int = 0  # 0 = single-phase (default); >0 = triplet-only for N epochs

    # ---------- Misc ----------
    seed: int = 42
    log_every_n_steps: int = 10
    device: str = "cpu"

    # ---------- Derived ----------
    def new_model(self) -> ForgeASModel:
        """Instantiate a :class:`ForgeASModel` with this config's hyperparameters."""
        return ForgeASModel(
            esm_dim=self.esm_dim,
            hidden_dim=self.hidden_dim,
            active_site_dim=self.active_site_dim,
            ec_embed_dim=self.ec_embed_dim,
            num_heads=self.num_heads,
            num_gat_layers=self.num_gat_layers,
            dropout=self.dropout,
            zero_structure=self.zero_structure,
            conv_type=self.conv_type,
            use_context_gate=self.use_context_gate,
            use_edge_update=self.use_edge_update,
            use_geometric_features=self.use_geometric_features,
        )

    def get_loss_weights(self, epoch: int) -> tuple[float, float, float]:
        """Return (lambda_bce, lambda_ec, lambda_mlm) for the current epoch.

        When ``phase1_epochs > 0``, epochs before that threshold use
        triplet loss only (lambda_bce=0, lambda_mlm=0) to build a clean
        EC embedding space before introducing reconstruction objectives.
        Inspired by MAPred (Rong et al., Briefings in Bioinformatics 2025).
        """
        if self.phase1_epochs > 0 and epoch < self.phase1_epochs:
            return 0.0, self.lambda_ec, 0.0
        return self.lambda_bce, self.lambda_ec, self.lambda_mlm


# ---------------------------------------------------------------------------
# Protein example dataclass
# ---------------------------------------------------------------------------

@dataclass
class ProteinExample:
    """Single training example for ForgeAS pretraining.

    All non-ESM tensors are CPU-resident at construction. ``ForgeASTrainer``
    is responsible for moving them to the training device at step time.

    The ESM embedding can be supplied in two ways:

    1. **In-memory (``esm_embedding``)** — a ``[L, esm_dim]`` tensor is held
       on the example for its lifetime. This is the eager path used by the
       tests, where embeddings are synthetic and cheap.
    2. **Lazy (``esm_path``)** — a path to a ``{uniprot_id}.pt`` file on
       disk; the tensor is loaded on demand via :meth:`load_esm` inside the
       training step and released as soon as the forward pass is done.
       This is the real-training path — eager loading 36 k × ``[L, 1280]``
       ESM tensors would blow past the 64 GB Slurm memory cap.

    Exactly one of ``esm_embedding`` / ``esm_path`` must be provided.
    """

    uniprot_id: str
    sequence: str
    ec_label: str
    backbone_coords: torch.Tensor   # [L, 5, 3]
    catalytic_labels: torch.Tensor  # [L] float {0.0, 1.0}
    graph: Optional[ProteinGraph] = None  # eager or lazy (built on-the-fly)
    esm_embedding: Optional[torch.Tensor] = None  # [L, esm_dim], eager path
    esm_path: Optional[Path] = None               # lazy path to {uid}.pt
    use_geometric_features: bool = False           # include 9-d geo node features

    def __post_init__(self) -> None:
        if (self.esm_embedding is None) == (self.esm_path is None):
            raise ValueError(
                "ProteinExample requires exactly one of "
                "esm_embedding / esm_path to be provided"
            )

    @property
    def length(self) -> int:
        if self.graph is not None:
            return self.graph.num_nodes
        return self.backbone_coords.shape[0]

    def ensure_graph(self) -> ProteinGraph:
        """Return the ProteinGraph, building lazily from coords if needed.

        When ``graph`` is ``None`` (lazy mode), builds the graph on-the-fly
        from ``sequence`` and ``backbone_coords``. The graph is NOT cached
        on the instance — caching 36k graphs exceeds typical cgroup limits
        (~12GB for graphs alone). Each call rebuilds the graph (~5ms per
        protein), which adds ~25% wall-clock overhead vs eager mode but
        keeps RSS stable at ~5GB instead of growing to 20GB+.
        """
        if self.graph is not None:
            return self.graph
        return build_protein_graph(
            self.sequence, self.backbone_coords,
            use_geometric_features=self.use_geometric_features,
        )

    def load_esm(self) -> torch.Tensor:
        """Return the ``[L, esm_dim]`` tensor, loading from disk if needed.

        The returned tensor is truncated to :attr:`length` to stay aligned
        with the graph / backbone coords (the on-disk cache may be longer
        if the original structure was shorter than the sequence).
        """
        if self.esm_embedding is not None:
            esm = self.esm_embedding
        else:
            assert self.esm_path is not None  # enforced by __post_init__
            esm = torch.load(self.esm_path, map_location="cpu", weights_only=True)
        # Defensive truncation — build_training_examples already aligns
        # lengths, but lazy path skips that step and defers to here.
        if esm.shape[0] != self.length:
            esm = esm[: self.length]
        return esm

    @classmethod
    def from_components(
        cls,
        *,
        uniprot_id: str,
        sequence: str,
        ec_label: str,
        backbone_coords: torch.Tensor,
        catalytic_labels: torch.Tensor,
        esm_embedding: Optional[torch.Tensor] = None,
        esm_path: Optional[Path] = None,
        build_graph: bool = True,
        use_geometric_features: bool = False,
    ) -> ProteinExample:
        """Build a :class:`ProteinExample` including its :class:`ProteinGraph`.

        Exactly one of ``esm_embedding`` / ``esm_path`` must be provided.
        When ``build_graph=False``, the graph is deferred to :meth:`ensure_graph`
        (lazy mode for memory-constrained environments).
        """
        graph = build_protein_graph(
            sequence, backbone_coords,
            use_geometric_features=use_geometric_features,
        ) if build_graph else None
        return cls(
            uniprot_id=uniprot_id,
            sequence=sequence,
            ec_label=ec_label,
            backbone_coords=backbone_coords,
            catalytic_labels=catalytic_labels,
            graph=graph,
            esm_embedding=esm_embedding,
            esm_path=esm_path,
            use_geometric_features=use_geometric_features,
        )


# ---------------------------------------------------------------------------
# Catalytic label builder (UniProt ACT_SITE only for now)
# ---------------------------------------------------------------------------

class CatalyticLabelBuilder:
    """Build ``[L]`` binary catalytic labels for a protein.

    Merges two label sources per §5.1 of the design doc:

    1. **UniProt ``ACT_SITE`` annotations** — broad coverage (~15 k
       proteins), 1-indexed start/end ranges.
    2. **M-CSA direct-UniProt matches** — high-quality expert curation
       (~1 k proteins). Only entries with ``direct_uniprot_match=True``
       in ``protein_mcsa_mapping.pkl`` are used, because EC-transfer
       matches reference a *different* protein's residue numbering and
       would require sequence alignment to map correctly. EC-transfer
       support is deferred as a future extension; a warning is logged
       the first time an EC-transfer-only mapping is seen.

    Both sources treat residue positions as **1-indexed UniProt canonical
    positions**, converted to 0-indexed tensor indices. Out-of-range
    positions are clipped; an out-of-range annotation silently contributes
    nothing (matches the existing UniProt behavior).

    The label tensor is a UNION: a residue is positive if it is catalytic
    according to **either** source. M-CSA and UniProt ACT_SITE often agree
    on the same proteins, but M-CSA's single-residue entries catch
    catalytic triads that UniProt's range-based entries sometimes miss.

    Parameters
    ----------
    uniprot_active_sites : dict[str, list[dict]]
        The ``{uniprot_id: [{"start", "end", "description"}, ...]}``
        structure loaded from ``uniprot_active_sites.pkl``.
    mcsa_mapping : dict[str, dict] or None
        Optional M-CSA mapping loaded from ``protein_mcsa_mapping.pkl``.
        Format: ``{uniprot_id: {"direct_uniprot_match": bool, "mcsa_entries":
        [{"mcsa_id": int, ...}, ...]}}``. When ``None`` or empty, only
        UniProt labels are used.
    mcsa_entries : dict[str, dict] or None
        Optional M-CSA entry details loaded from ``mcsa_entries.pkl``.
        Format: ``{pdb_id: {"mcsa_id": int, "uniprot_id": str, "catalytic_residues":
        [{"resid": int, ...}, ...]}}``. Required if ``mcsa_mapping`` is
        given; ignored otherwise.

    Notes
    -----
    For ``direct_uniprot_match=True`` entries, the M-CSA ``resid`` field
    is assumed to be a 1-indexed position in the canonical UniProt sequence.
    This is a known limitation — for proteins with N-terminal signal
    peptides or propeptides removed in the mature form, PDB numbering
    (which M-CSA uses) may offset from UniProt numbering. The safety-net
    out-of-range clipping in :meth:`build` catches the most egregious
    cases silently.
    """

    def __init__(
        self,
        uniprot_active_sites: dict[str, list[dict]],
        *,
        mcsa_mapping: Optional[dict[str, dict]] = None,
        mcsa_entries: Optional[dict[str, dict]] = None,
    ) -> None:
        self._data = uniprot_active_sites
        self._mcsa_positions: dict[str, set[int]] = {}

        # Build a flat {uniprot_id: set(0-indexed positions)} index for M-CSA
        # direct matches. Skip EC-transfer matches and log a one-line summary.
        if mcsa_mapping is not None and mcsa_entries is not None:
            # Index mcsa_entries by mcsa_id for O(1) lookup (the pickle is
            # keyed by pdb_id but multiple pdb_ids can share one mcsa_id).
            entries_by_mcsa_id: dict[int, list[dict]] = {}
            for entry in mcsa_entries.values():
                mid = entry.get("mcsa_id")
                if mid is None:
                    continue
                entries_by_mcsa_id.setdefault(int(mid), []).append(entry)

            num_direct = 0
            num_ec_transfer_only = 0
            for uid, mapping in mcsa_mapping.items():
                if not isinstance(mapping, dict):
                    continue
                if not mapping.get("direct_uniprot_match", False):
                    num_ec_transfer_only += 1
                    continue
                positions: set[int] = set()
                for ref in mapping.get("mcsa_entries", []):
                    mid = ref.get("mcsa_id")
                    if mid is None:
                        continue
                    for entry in entries_by_mcsa_id.get(int(mid), []):
                        # Only trust residue positions from M-CSA entries
                        # whose canonical UniProt matches the query — this
                        # is the "direct" guarantee in the mapping.
                        if entry.get("uniprot_id") != uid:
                            continue
                        for residue in entry.get("catalytic_residues", []):
                            resid = residue.get("resid")
                            if resid is None:
                                continue
                            # 1-indexed UniProt → 0-indexed tensor position.
                            positions.add(int(resid) - 1)
                if positions:
                    self._mcsa_positions[uid] = positions
                    num_direct += 1

            logger.info(
                "CatalyticLabelBuilder: loaded M-CSA labels for %d proteins "
                "(direct matches); skipped %d EC-transfer-only mappings",
                num_direct, num_ec_transfer_only,
            )

    @classmethod
    def from_pickle(cls, path: Path | str) -> CatalyticLabelBuilder:
        """Load UniProt ACT_SITE labels only.

        Kept for backward compatibility. Prefer :meth:`from_pickles` to
        also load M-CSA direct-match labels.
        """
        with open(path, "rb") as fh:
            return cls(pickle.load(fh))

    @classmethod
    def from_pickles(
        cls,
        uniprot_active_path: Path | str,
        *,
        mcsa_mapping_path: Optional[Path | str] = None,
        mcsa_entries_path: Optional[Path | str] = None,
    ) -> CatalyticLabelBuilder:
        """Load UniProt ACT_SITE + (optional) M-CSA labels in one call.

        If only ``uniprot_active_path`` is provided, behaves identically
        to :meth:`from_pickle`. If both M-CSA paths are also provided,
        direct-match M-CSA labels are merged in.
        """
        with open(uniprot_active_path, "rb") as fh:
            uniprot_active = pickle.load(fh)

        mcsa_mapping: Optional[dict[str, dict]] = None
        mcsa_entries: Optional[dict[str, dict]] = None
        if mcsa_mapping_path is not None and mcsa_entries_path is not None:
            with open(mcsa_mapping_path, "rb") as fh:
                mcsa_mapping = pickle.load(fh)
            with open(mcsa_entries_path, "rb") as fh:
                mcsa_entries = pickle.load(fh)

        return cls(
            uniprot_active,
            mcsa_mapping=mcsa_mapping,
            mcsa_entries=mcsa_entries,
        )

    def build(self, uniprot_id: str, length: int) -> torch.Tensor:
        """Return ``[length]`` float tensor with 1.0 at catalytic positions.

        Positions come from the union of UniProt ACT_SITE ranges and M-CSA
        direct-match catalytic residues. Out-of-range annotations are
        silently clipped to the protein length.
        """
        labels = torch.zeros(length, dtype=torch.float32)

        # UniProt ACT_SITE ranges (1-indexed start/end).
        sites = self._data.get(uniprot_id, [])
        for site in sites:
            start = int(site.get("start", 0)) - 1
            end = int(site.get("end", start + 1)) - 1
            start = max(start, 0)
            end = min(end, length - 1)
            if start <= end:
                labels[start : end + 1] = 1.0

        # M-CSA direct-match per-residue positions (0-indexed via constructor).
        for pos in self._mcsa_positions.get(uniprot_id, ()):
            if 0 <= pos < length:
                labels[pos] = 1.0

        return labels


# ---------------------------------------------------------------------------
# LR scheduler
# ---------------------------------------------------------------------------

def build_cosine_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup for ``warmup_steps``, then cosine decay to 0.

    Works with PyTorch's ``LambdaLR`` — no external dependency needed.
    """
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    warmup_steps = max(warmup_steps, 0)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps + 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

@dataclass
class StepResult:
    """Per-step loss components returned by ``ForgeASTrainer.virtual_batch_step``."""

    total: float
    bce: float
    triplet: float
    mlm: float
    lr: float
    num_examples: int


class ForgeASTrainer:
    """Composes :class:`ForgeASModel`, the four losses, and an optimizer.

    Designed for the "virtual batch" workflow: one ``step()`` consumes a
    list of :class:`ProteinExample` objects, runs the model on each,
    collects the per-protein outputs, computes the composite loss with
    Head B mined over the whole batch, and calls a single backward + step.

    Parameters
    ----------
    model : ForgeASModel
        Usually built via ``config.new_model()``.
    config : TrainingConfig
        Hyperparameters + loss weights.
    total_steps : int or None
        Expected number of training steps, used for the cosine schedule.
        If ``None`` the scheduler is skipped (constant LR) — convenient for
        ad-hoc overfit tests.
    device : str or torch.device
        Device for tensor computations. Overrides ``config.device`` if
        provided.
    """

    def __init__(
        self,
        model: ForgeASModel,
        config: TrainingConfig,
        *,
        total_steps: Optional[int] = None,
        device: Optional[torch.device | str] = None,
    ) -> None:
        self.config = config
        self.device = torch.device(device or config.device)
        self.model = model.to(self.device)

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay,
        )

        self.scheduler: Optional[torch.optim.lr_scheduler.LambdaLR] = None
        if total_steps is not None and total_steps > 0:
            warmup = max(int(round(config.warmup_epochs * total_steps / max(config.epochs, 1))), 0)
            self.scheduler = build_cosine_warmup_scheduler(
                self.optimizer, total_steps=total_steps, warmup_steps=warmup
            )

        self.global_step = 0

        # Steps-per-epoch is needed for two-phase loss weight scheduling.
        # Set by main() after construction; defaults to 0 (single-phase).
        self.steps_per_epoch: int = 0

        # Dynamic loss weights — updated each step by fit() when phase
        # scheduling is active. Defaults to the static config values.
        self._current_loss_weights: tuple[float, float, float] = (
            config.lambda_bce, config.lambda_ec, config.lambda_mlm
        )

    # ------------------------------------------------------------------
    # Core training primitive
    # ------------------------------------------------------------------

    def _forward_and_losses_one(
        self,
        example: ProteinExample,
        *,
        generator: Optional[torch.Generator],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the model on one protein and return (loss_a, loss_c, ec_embedding).

        ``loss_b`` (the triplet) is computed once per virtual batch by
        :meth:`virtual_batch_step`, not here.
        """
        graph = example.ensure_graph().to(self.device)
        # ``load_esm()`` returns the in-memory tensor if the example was
        # built eagerly (tests) or lazy-loads it from disk otherwise
        # (real training). The reference goes out of scope at the end of
        # this method, so lazy-loaded tensors are freed after each protein.
        esm = example.load_esm().to(self.device)
        cat_labels = example.catalytic_labels.to(self.device)
        ca = example.backbone_coords[:, ATOM_CA, :].to(self.device)

        out = self.model(esm, graph, return_ec=True, return_mlm=True)

        # Head A — BCE with hard-negative sampling
        sampling_mask = sample_hard_negatives(
            cat_labels,
            ca,
            num_negatives_per_positive=self.config.negative_ratio,
            hard_negative_fraction=self.config.hard_negative_fraction,
            hard_negative_radius=self.config.hard_negative_radius,
            generator=generator,
        )
        loss_a = catalytic_bce_loss(
            out.catalytic_logits,
            cat_labels,
            pos_weight=self.config.catalytic_pos_weight,
            sampling_mask=sampling_mask,
        )

        # Head C — Masked-LM cross-entropy
        mlm_mask = sample_mlm_mask(
            example.length, prob=self.config.mlm_mask_prob, generator=generator, device=self.device,
        )
        targets = sequence_to_mlm_targets(example.sequence).to(self.device)
        loss_c = masked_lm_loss(out.mlm_logits, targets, mask=mlm_mask)

        return loss_a, loss_c, out.ec_embedding

    def virtual_batch_step(
        self,
        examples: list[ProteinExample],
        *,
        generator: Optional[torch.Generator] = None,
    ) -> StepResult:
        """One optimizer step over a virtual batch of ``examples``.

        Runs the model on each protein sequentially, accumulates Head A
        and Head C losses, stashes the per-protein EC embeddings, then
        computes Head B once over the whole stack. A single backward +
        optimizer step closes out the virtual batch.

        Returns a :class:`StepResult` with the per-component losses.
        """
        if not examples:
            raise ValueError("virtual_batch_step called with empty example list")

        self.model.train()
        self.optimizer.zero_grad()

        running_a: list[torch.Tensor] = []
        running_c: list[torch.Tensor] = []
        ec_embeddings: list[torch.Tensor] = []
        ec_labels: list[str] = []

        for example in examples:
            loss_a, loss_c, ec_emb = self._forward_and_losses_one(example, generator=generator)
            running_a.append(loss_a)
            running_c.append(loss_c)
            ec_embeddings.append(ec_emb)
            ec_labels.append(example.ec_label)

        mean_loss_a = torch.stack(running_a).mean()
        mean_loss_c = torch.stack(running_c).mean()

        ec_emb_batch = torch.stack(ec_embeddings, dim=0)
        loss_b = ec_triplet_loss(
            ec_emb_batch,
            ec_labels,
            margin=self.config.triplet_margin,
            ec_digit_level=self.config.ec_digit_level,
        )

        w_bce, w_ec, w_mlm = self._current_loss_weights
        total_loss = (
            w_bce * mean_loss_a
            + w_ec * loss_b
            + w_mlm * mean_loss_c
        )

        total_loss.backward()

        if self.config.max_grad_norm > 0:
            nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)

        self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()

        self.global_step += 1

        return StepResult(
            total=float(total_loss.item()),
            bce=float(mean_loss_a.item()),
            triplet=float(loss_b.item()),
            mlm=float(mean_loss_c.item()),
            lr=float(self.optimizer.param_groups[0]["lr"]),
            num_examples=len(examples),
        )

    # ------------------------------------------------------------------
    # Convenience: short training loop
    # ------------------------------------------------------------------

    def fit(
        self,
        batches: Iterable[list[ProteinExample]],
        *,
        log_interval: Optional[int] = None,
    ) -> list[StepResult]:
        """Run a plain training loop over an iterable of virtual batches.

        Used both by ``main`` (for real runs) and the test suite (for the
        synthetic overfit sanity check). Returns the full list of
        :class:`StepResult` for inspection.
        """
        interval = log_interval if log_interval is not None else self.config.log_every_n_steps
        history: list[StepResult] = []
        prev_epoch = -1
        for batch_idx, batch in enumerate(batches):
            # Update loss weights when phase scheduling is active.
            if self.steps_per_epoch > 0 and self.config.phase1_epochs > 0:
                current_epoch = self.global_step // self.steps_per_epoch
                self._current_loss_weights = self.config.get_loss_weights(current_epoch)
                if current_epoch != prev_epoch:
                    w_bce, w_ec, w_mlm = self._current_loss_weights
                    phase = 1 if current_epoch < self.config.phase1_epochs else 2
                    logger.info(
                        "Epoch %d (phase %d): lambda_bce=%.2f, lambda_ec=%.2f, lambda_mlm=%.2f",
                        current_epoch, phase, w_bce, w_ec, w_mlm,
                    )
                    prev_epoch = current_epoch

            result = self.virtual_batch_step(batch)
            history.append(result)
            if interval and interval > 0 and batch_idx % interval == 0:
                logger.info(
                    "step=%d total=%.4f bce=%.4f triplet=%.4f mlm=%.4f lr=%.2e n=%d",
                    self.global_step, result.total, result.bce, result.triplet,
                    result.mlm, result.lr, result.num_examples,
                )
        return history

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def save_checkpoint(self, path: Path | str) -> None:
        """Save model + optimizer + config to a ``.pt`` file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        ckpt = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "global_step": self.global_step,
            "config": asdict(self.config),
        }
        if self.scheduler is not None:
            ckpt["scheduler_state_dict"] = self.scheduler.state_dict()
        torch.save(ckpt, path)

    def load_checkpoint(self, path: Path | str) -> None:
        path = Path(path)
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.global_step = int(ckpt.get("global_step", 0))
        if self.scheduler is not None and "scheduler_state_dict" in ckpt:
            self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])


# ---------------------------------------------------------------------------
# CLI (minimal — real runs only)
# ---------------------------------------------------------------------------

def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m new_enzyme_function_prediction.features.forgeas.pretrain",
        description="Pretrain ForgeAS on M-CSA / UniProt catalytic residue labels.",
    )
    parser.add_argument("--filtered-fasta", type=Path, required=True,
                        help="Leakage-filtered training FASTA (M1 output).")
    parser.add_argument("--esm-cache-dir", type=Path, required=True,
                        help="Directory of {uniprot_id}.pt ESM embeddings.")
    parser.add_argument("--structures-pkl", type=Path,
                        default=Path("data/enzymeforge/processed/all_structures.pkl"))
    parser.add_argument("--clean-records-pkl", type=Path,
                        default=Path("data/enzymeforge/processed/clean_records.pkl"))
    parser.add_argument("--uniprot-active-pkl", type=Path,
                        default=Path(
                            "new_enzyme_function_prediction/data/"
                            "uniprot_active_sites/uniprot_active_sites.pkl"
                        ))
    parser.add_argument("--mcsa-mapping-pkl", type=Path,
                        default=Path(
                            "new_enzyme_function_prediction/data/"
                            "mcsa/protein_mcsa_mapping.pkl"
                        ),
                        help="Optional M-CSA mapping pickle for direct-match labels.")
    parser.add_argument("--mcsa-entries-pkl", type=Path,
                        default=Path(
                            "new_enzyme_function_prediction/data/"
                            "mcsa/mcsa_entries.pkl"
                        ),
                        help="Optional M-CSA entries pickle for residue positions.")
    parser.add_argument("--output-dir", type=Path,
                        default=Path("enzymeforge/checkpoints/forgeas"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--virtual-batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--zero-structure", action="store_true",
                        help="Skip the GNN structure branch and cross-attention (seq-only ablation).")
    # GraphEC-inspired GNN enhancements (Exp 3)
    parser.add_argument("--conv-type", default="gat", choices=["gat", "transformer"],
                        help="GNN convolution type: 'gat' (default) or 'transformer' (GraphEC-style).")
    parser.add_argument("--use-context-gate", action="store_true",
                        help="Enable GraphEC-style global context gating per GNN layer.")
    parser.add_argument("--use-edge-update", action="store_true",
                        help="Enable GraphEC-style edge update MLP per GNN layer.")
    parser.add_argument("--use-geometric-features", action="store_true",
                        help="Add 9-d geometric node features (dihedral + bond angles).")
    # MAPred-inspired two-phase schedule (Exp 4)
    parser.add_argument("--phase1-epochs", type=int, default=0,
                        help="Triplet-only epochs before enabling all losses (0=single-phase).")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser


def _build_training_examples(
    config: TrainingConfig,
    uniprot_ids: list[str],
    *,
    label_builder: CatalyticLabelBuilder,
    structures: dict,
    sequences: dict[str, str],
    ec_by_uniprot: dict[str, str],
) -> list[ProteinExample]:
    """Assemble :class:`ProteinExample` objects from on-disk artifacts.

    Skips any protein for which ESM cache, structure, sequence, or EC label
    is missing. Returns the list of successfully-built examples.
    """
    examples: list[ProteinExample] = []
    for uid in uniprot_ids:
        if uid not in structures or uid not in sequences or uid not in ec_by_uniprot:
            continue

        # Defensive unpack: older pickles stored `(coords, pdb_seq)` tuples,
        # but a future version might store bare tensors. Fall back to the
        # canonical UniProt sequence from `sequences` if no pdb_seq is
        # packaged with the coordinates.
        struct_entry = structures[uid]
        if isinstance(struct_entry, tuple) and len(struct_entry) == 2:
            coords, pdb_seq = struct_entry
        else:
            coords = struct_entry
            pdb_seq = sequences[uid]

        # Coerce to torch.Tensor — `build_protein_graph` asserts torch tensors
        # so numpy inputs would raise an unhelpful TypeError deep in the call
        # stack.
        if not torch.is_tensor(coords):
            coords = torch.as_tensor(coords, dtype=torch.float32)
        else:
            coords = coords.to(torch.float32)

        esm_path = config.esm_cache_dir / f"{uid}.pt"
        if not esm_path.exists():
            logger.warning("skipping %s: ESM cache missing (%s)", uid, esm_path)
            continue

        # Estimate ESM embedding length from file size to avoid loading
        # the full tensor. Each [L, 1280] float32 tensor uses L*1280*4
        # bytes plus ~1 KB of pickle overhead. Loading 36k full tensors
        # just for .shape[0] fills the OS page cache and OOM-kills the
        # job within the SLURM cgroup limit.
        file_bytes = esm_path.stat().st_size
        esm_length = max(1, (file_bytes - 1024) // (config.esm_dim * 4))

        length = min(len(pdb_seq), int(coords.shape[0]), esm_length)
        pdb_seq = pdb_seq[:length]
        coords = coords[:length]

        labels = label_builder.build(uid, length)
        example = ProteinExample.from_components(
            uniprot_id=uid,
            sequence=pdb_seq,
            ec_label=ec_by_uniprot[uid],
            backbone_coords=coords,
            esm_path=esm_path,
            catalytic_labels=labels,
            build_graph=False,  # lazy graph building to stay within cgroup memory
            use_geometric_features=config.use_geometric_features,
        )
        examples.append(example)
    return examples


def main(argv: Optional[list[str]] = None) -> int:
    parser = _build_cli()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )

    import random as _random
    import numpy as _np
    _random.seed(args.seed)
    _np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    config = TrainingConfig(
        filtered_fasta=args.filtered_fasta,
        esm_cache_dir=args.esm_cache_dir,
        structures_pkl=args.structures_pkl,
        clean_records_pkl=args.clean_records_pkl,
        uniprot_active_pkl=args.uniprot_active_pkl,
        mcsa_mapping_pkl=args.mcsa_mapping_pkl,
        mcsa_entries_pkl=args.mcsa_entries_pkl,
        output_dir=args.output_dir,
        epochs=args.epochs,
        virtual_batch_size=args.virtual_batch_size,
        lr=args.lr,
        device=args.device,
        seed=args.seed,
        zero_structure=args.zero_structure,
        conv_type=args.conv_type,
        use_context_gate=args.use_context_gate,
        use_edge_update=args.use_edge_update,
        use_geometric_features=args.use_geometric_features,
        phase1_epochs=args.phase1_epochs,
    )

    logger.info("Training config: %s", json.dumps({k: str(v) for k, v in asdict(config).items() if v is not None}, indent=2))

    # Load the on-disk artifacts once.
    from new_enzyme_function_prediction.features.forgeas.data import read_fasta

    logger.info("Loading FASTA: %s", config.filtered_fasta)
    sequences = read_fasta(config.filtered_fasta)

    logger.info("Loading structures: %s", config.structures_pkl)
    with open(config.structures_pkl, "rb") as fh:
        structures = pickle.load(fh)

    logger.info("Loading clean_records for EC labels: %s", config.clean_records_pkl)
    with open(config.clean_records_pkl, "rb") as fh:
        records = pickle.load(fh)
    ec_by_uniprot = {r["entry"]: r["ec"] for r in records if "entry" in r and "ec" in r}

    logger.info("Loading catalytic labels (UniProt ACT_SITE + optional M-CSA)")
    label_builder = CatalyticLabelBuilder.from_pickles(
        config.uniprot_active_pkl,
        mcsa_mapping_path=config.mcsa_mapping_pkl,
        mcsa_entries_path=config.mcsa_entries_pkl,
    )

    # Build the in-memory training examples list.
    uniprot_ids = sorted(sequences.keys())
    logger.info("Building %d training examples...", len(uniprot_ids))
    examples = _build_training_examples(
        config,
        uniprot_ids,
        label_builder=label_builder,
        structures=structures,
        sequences=sequences,
        ec_by_uniprot=ec_by_uniprot,
    )
    logger.info("Training examples built: %d usable / %d total", len(examples), len(uniprot_ids))

    if not examples:
        logger.error("No usable training examples — check ESM cache dir.")
        return 2

    # --- Train/val split for calibrator fitting (§6.2) ---
    # Hold out 10% of examples for isotonic calibration after training.
    import random as _random
    _random.seed(config.seed)
    shuffled_indices = list(range(len(examples)))
    _random.shuffle(shuffled_indices)
    n_val = max(1, int(len(examples) * 0.1))
    val_indices = set(shuffled_indices[:n_val])
    train_examples = [ex for i, ex in enumerate(examples) if i not in val_indices]
    val_examples = [ex for i, ex in enumerate(examples) if i in val_indices]
    logger.info(
        "Train/val split: %d train, %d val (for calibrator fitting)",
        len(train_examples), len(val_examples),
    )

    # Drop the heavy upstream caches now that every example has its own
    # compact view (backbone coords tensor + esm_path + graph). The
    # structures pickle is 1.7 GB and the records list another few hundred
    # MB; both are pure overhead once the examples list is populated.
    import gc
    del structures, sequences, records, ec_by_uniprot, label_builder
    gc.collect()

    # Set up the model + trainer.
    model = config.new_model()
    logger.info("Model trainable params: %d", model.num_trainable_parameters())

    # Count steps per epoch using ceiling division so the partial last batch
    # (if any) is included; `_iter_batches` yields it, so the scheduler budget
    # must match or the cosine LR hits min_lr before training finishes.
    steps_per_epoch = math.ceil(len(train_examples) / config.virtual_batch_size)
    total_steps = steps_per_epoch * config.epochs
    trainer = ForgeASTrainer(model, config, total_steps=total_steps, device=config.device)
    trainer.steps_per_epoch = steps_per_epoch

    # Simple sequential batching (random shuffling + fixed virtual-batch size).
    rng = torch.Generator().manual_seed(config.seed)

    def _iter_batches() -> Iterable[list[ProteinExample]]:
        for _ in range(config.epochs):
            perm = torch.randperm(len(train_examples), generator=rng).tolist()
            for start in range(0, len(train_examples), config.virtual_batch_size):
                chunk = [train_examples[i] for i in perm[start : start + config.virtual_batch_size]]
                if chunk:
                    yield chunk

    history = trainer.fit(_iter_batches(), log_interval=config.log_every_n_steps)

    # Persist a checkpoint + a short history JSON.
    config.output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_name = "forgeas_seq_only.pt" if config.zero_structure else "forgeas_pretrained.pt"
    ckpt_path = config.output_dir / ckpt_name
    trainer.save_checkpoint(ckpt_path)
    logger.info("Wrote checkpoint: %s", ckpt_path)

    # --- Calibrator fitting (design doc §6.2) ---
    # Collect scores on the held-out val split and fit isotonic calibration.
    from new_enzyme_function_prediction.features.forgeas.calibration import (
        IsotonicCatalyticCalibrator,
    )
    from new_enzyme_function_prediction.features.forgeas.extract import (
        collect_scores_and_labels,
    )

    logger.info("Fitting isotonic calibrator on %d val examples...", len(val_examples))
    raw_scores, labels = collect_scores_and_labels(
        model, val_examples, device=config.device,
    )
    calibrator = IsotonicCatalyticCalibrator()
    cal_result = calibrator.fit(raw_scores, labels)
    logger.info(
        "Calibrator fitted: ECE before=%.4f, after=%.4f, "
        "samples=%d, positives=%d",
        cal_result.ece_before, cal_result.ece_after,
        cal_result.num_samples, cal_result.num_positives,
    )
    calibrator_path = config.output_dir / "calibrator.pkl"
    calibrator.save(calibrator_path)
    logger.info("Wrote calibrator: %s", calibrator_path)

    hist_path = config.output_dir / "train_history.json"
    hist_path.write_text(json.dumps(
        {
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "num_steps": len(history),
            "num_train": len(train_examples),
            "num_val": len(val_examples),
            "total_loss_start": history[0].total if history else None,
            "total_loss_end": history[-1].total if history else None,
            "calibrator": cal_result.to_dict(),
            "per_step": [asdict(s) for s in history],
        },
        indent=2,
    ))
    logger.info("Wrote history: %s", hist_path)

    return 0


if __name__ == "__main__":
    sys.exit(main())
