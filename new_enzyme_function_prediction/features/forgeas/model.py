"""ForgeAS model skeleton (milestone M3).

Implements the full architecture specified in
``new_enzyme_function_prediction/docs/forgeas_design.md`` §4:

- **Sequence branch**: a linear projection over precomputed ESM-2 embeddings.
- **Structure branch**: a 3-layer GATConv GNN over the :class:`ProteinGraph`
  from M2, consuming 28-d edge features (16 RBF + 4 quaternion + 8 learned
  seq-sep embedding).
- **Cross-modal fusion**: two cross-attention blocks (seq → struct, then
  struct → updated seq) via :class:`DualCrossAttention`. See the
  implementation note at the bottom of this docstring about why this is
  a new module rather than a reuse of ``enzymeforge.models.components.CrossAttentionBlock``.
- **Active-site embedding**: ``Linear(hidden, 128) + LayerNorm + L2-normalize``.
- **Four heads**:
    - Head A: catalytic residue classifier (``Linear(128, 1)``)
    - Head B: EC contrastive head (attention-pooled → ``Linear(128, 64)`` → L2-norm)
    - Head C: masked-LM regularizer (``Linear(128, 20)``)
    - Head D: MC Dropout — no separate module; inference code simply keeps
      dropout active via ``model.train()``.

Losses live in ``losses.py`` (milestone M4); the training loop lives in
``pretrain.py`` (milestone M5). M3 builds only the architecture and its
forward pass.

## Single-protein mode

The M3 model operates on a **single protein at a time** — ``esm_embeddings``
is ``[L, esm_dim]`` and ``graph`` is a single :class:`ProteinGraph`. Batched
training will be added in M5, either by (a) padding and masking, or (b)
block-diagonal graph batching via ``torch_geometric.data.Batch``.

## Why ``DualCrossAttention`` is a new module

The design doc §4.4 says "Reuses ``CrossAttentionBlock`` from
``enzymeforge/models/components.py``". On inspection this class is
actually a **self-attention** wrapper around ``nn.TransformerEncoderLayer``
— the name is misleading. To avoid coupling the new ForgeAS module to an
enzymeforge internal that happens to be mis-named, M3 implements a clean
:class:`DualCrossAttention` locally. The behaviour matches the design doc
intent exactly: two directional cross-attention passes (seq → struct,
then struct → updated seq) using ``nn.MultiheadAttention`` as the
primitive. This deviation is recorded in the design doc Amendments.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from new_enzyme_function_prediction.features.forgeas.graph import (
    NODE_FEATURE_DIM,
    NODE_FEATURE_DIM_GEO,
    ProteinGraph,
)

# Import PyG conv layers lazily — raise a helpful error only if
# StructureBranch is actually instantiated. This lets tests for the
# sequence branch alone run in environments without torch_geometric.
try:
    from torch_geometric.nn import GATConv as _GATConv
    from torch_geometric.nn import TransformerConv as _TransformerConv
    _PYG_IMPORT_ERROR: Optional[Exception] = None
except ImportError as _err:  # pragma: no cover - exercised only in degraded envs
    _GATConv = None  # type: ignore[assignment]
    _TransformerConv = None  # type: ignore[assignment]
    _PYG_IMPORT_ERROR = _err


# ---------------------------------------------------------------------------
# Defaults (mirror §4.1–§4.6 of forgeas_design.md)
# ---------------------------------------------------------------------------

DEFAULT_ESM_DIM = 1280  # ESM-2 650M (esm2_t33_650M_UR50D) hidden size
DEFAULT_HIDDEN_DIM = 256
DEFAULT_ACTIVE_SITE_DIM = 128
DEFAULT_EC_EMBED_DIM = 64
DEFAULT_NUM_HEADS = 4
DEFAULT_NUM_GAT_LAYERS = 3
DEFAULT_DROPOUT = 0.1
DEFAULT_NUM_AA = 20  # 20 canonical amino acids, for the MLM head

DEFAULT_RBF_DIM = 16
DEFAULT_ORIENT_DIM = 4
DEFAULT_SEQ_SEP_EMBED_DIM = 8
DEFAULT_MAX_SEQ_SEP = 32


# ---------------------------------------------------------------------------
# Output dataclass
# ---------------------------------------------------------------------------

@dataclass
class ForgeASOutput:
    """Return value of :meth:`ForgeASModel.forward`.

    Attributes
    ----------
    active_site_embed : Tensor ``[L, D_emb]``
        Unit-norm learned active-site embedding per residue. This is the
        primary feature that EnzymeForge v2 consumes as a new modality.
    catalytic_logits : Tensor ``[L]``
        Per-residue catalytic logits (pre-sigmoid) from Head A.
    catalytic_scores : Tensor ``[L]``
        Per-residue catalytic probabilities (sigmoid of logits). Convenience
        view — functionally equivalent to ``catalytic_logits``.
    ec_embedding : Optional[Tensor] ``[D_ec]``
        Per-protein unit-norm EC embedding from Head B (attention-pooled
        over the residue axis). ``None`` when ``return_ec=False``.
    mlm_logits : Optional[Tensor] ``[L, num_aa]``
        Per-residue masked-AA prediction logits from Head C. ``None`` when
        ``return_mlm=False``.
    """

    active_site_embed: torch.Tensor
    catalytic_logits: torch.Tensor
    catalytic_scores: torch.Tensor
    ec_embedding: Optional[torch.Tensor] = None
    mlm_logits: Optional[torch.Tensor] = None


# ---------------------------------------------------------------------------
# Structure branch
# ---------------------------------------------------------------------------

class StructureBranch(nn.Module):
    """Geometric GNN over a :class:`ProteinGraph`.

    Assembles per-edge features (RBF + quaternion + learned seq-sep embedding),
    projects node inputs to the hidden dimension, and runs a stack of
    GNN layers with residual connections and LayerNorm.

    Supports two convolution types via ``conv_type``:

    - ``"gat"`` (default): ``GATConv`` — edge features injected as additive
      attention bias. Lighter, matches the original ForgeAS design.
    - ``"transformer"``: ``TransformerConv`` — edge features modulate the
      attention *value* computation (not just the score). Richer edge→node
      information flow, matching GraphEC's architecture.

    Optionally includes two GraphEC-inspired enhancements:

    - **Global context gating** (``use_context_gate``): after each GNN layer,
      mean-pool all node features into a protein-level vector, pass through
      a sigmoid MLP, and gate each node's features. Gives each residue
      awareness of global protein context.
    - **Edge update MLP** (``use_edge_update``): after each GNN layer, update
      edge features via ``MLP([h_src || e_ij || h_dst])``, allowing spatial
      relationships to evolve across message-passing rounds.

    Expects the ``ProteinGraph`` produced by
    :func:`forgeas.graph.build_protein_graph`.
    """

    def __init__(
        self,
        node_input_dim: int = NODE_FEATURE_DIM,
        hidden_dim: int = DEFAULT_HIDDEN_DIM,
        num_layers: int = DEFAULT_NUM_GAT_LAYERS,
        num_heads: int = DEFAULT_NUM_HEADS,
        rbf_dim: int = DEFAULT_RBF_DIM,
        orient_dim: int = DEFAULT_ORIENT_DIM,
        seq_sep_embed_dim: int = DEFAULT_SEQ_SEP_EMBED_DIM,
        max_seq_sep: int = DEFAULT_MAX_SEQ_SEP,
        dropout: float = DEFAULT_DROPOUT,
        use_context_gate: bool = False,
        use_edge_update: bool = False,
        conv_type: str = "gat",
    ) -> None:
        super().__init__()
        if _GATConv is None:
            raise ImportError(
                "torch_geometric is required for ForgeAS StructureBranch. "
                "Install with `pip install torch_geometric`."
            ) from _PYG_IMPORT_ERROR

        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})"
            )
        if conv_type not in ("gat", "transformer"):
            raise ValueError(
                f"conv_type must be 'gat' or 'transformer', got {conv_type!r}"
            )

        self.conv_type = conv_type
        self.use_context_gate = use_context_gate
        self.use_edge_update = use_edge_update

        # Learnable embedding for the shifted sequence separation index.
        # Vocabulary size is 2 * max_seq_sep + 1 (see graph.py §edge_seq_sep).
        self.seq_sep_embedding = nn.Embedding(2 * max_seq_sep + 1, seq_sep_embed_dim)

        self.edge_feature_dim = rbf_dim + orient_dim + seq_sep_embed_dim

        # Project raw node features (48-d: AA + BLOSUM + DSSP) to hidden_dim.
        self.node_proj = nn.Linear(node_input_dim, hidden_dim)

        # Stacked GNN layers. Each outputs hidden_dim total
        # (num_heads × per_head_dim), so we can apply a residual connection.
        per_head_dim = hidden_dim // num_heads
        self.gat_layers = nn.ModuleList()
        self.layer_norms = nn.ModuleList()
        for _ in range(num_layers):
            if conv_type == "transformer":
                self.gat_layers.append(
                    _TransformerConv(
                        in_channels=hidden_dim,
                        out_channels=per_head_dim,
                        heads=num_heads,
                        edge_dim=self.edge_feature_dim,
                        dropout=dropout,
                        concat=True,
                    )
                )
            else:
                self.gat_layers.append(
                    _GATConv(
                        in_channels=hidden_dim,
                        out_channels=per_head_dim,
                        heads=num_heads,
                        edge_dim=self.edge_feature_dim,
                        dropout=dropout,
                        add_self_loops=False,
                        concat=True,
                    )
                )
            self.layer_norms.append(nn.LayerNorm(hidden_dim))

        self.dropout = nn.Dropout(dropout)

        # GraphEC-inspired: global context gating per layer.
        # sigmoid(MLP(mean(h_V))) ⊙ h_V — gives each residue awareness of
        # global protein context (e.g., protein size, overall fold class).
        if use_context_gate:
            self.context_gates = nn.ModuleList()
            for _ in range(num_layers):
                self.context_gates.append(nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.Sigmoid(),
                ))

        # GraphEC-inspired: edge update MLP per layer.
        # e_ij^{l+1} = MLP([h_i || e_ij || h_j]) — lets edge features
        # evolve with the node representations across GNN layers.
        if use_edge_update:
            self.edge_mlps = nn.ModuleList()
            for _ in range(num_layers):
                self.edge_mlps.append(nn.Sequential(
                    nn.Linear(2 * hidden_dim + self.edge_feature_dim, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, self.edge_feature_dim),
                ))

    def _build_edge_features(self, graph: ProteinGraph) -> torch.Tensor:
        """Concatenate RBF + quaternion + embedded seq-sep into ``[E, edge_feature_dim]``."""
        seq_sep_embed = self.seq_sep_embedding(graph.edge_seq_sep)  # [E, seq_sep_embed_dim]
        return torch.cat([graph.edge_rbf, graph.edge_orient, seq_sep_embed], dim=-1)

    def forward(self, graph: ProteinGraph) -> torch.Tensor:
        """Return ``[L, hidden_dim]`` per-residue structure features."""
        x = self.node_proj(graph.node_features)         # [L, hidden_dim]
        edge_attr = self._build_edge_features(graph)    # [E, edge_feature_dim]

        for layer_idx, (gat, norm) in enumerate(zip(self.gat_layers, self.layer_norms)):
            residual = x
            x = gat(x, graph.edge_index, edge_attr=edge_attr)  # [L, hidden_dim]
            x = F.gelu(x)
            x = self.dropout(x)
            x = norm(x + residual)

            # Global context gating: sigmoid(MLP(mean(h))) ⊙ h
            if self.use_context_gate:
                context = x.mean(dim=0, keepdim=True)  # [1, hidden_dim]
                gate = self.context_gates[layer_idx](context)  # [1, hidden_dim]
                x = x * gate  # broadcast [L, hidden_dim]

            # Edge update: e_ij = MLP([h_i || e_ij || h_j])
            if self.use_edge_update:
                src, dst = graph.edge_index  # [E], [E]
                edge_input = torch.cat([
                    x[src], edge_attr, x[dst],
                ], dim=-1)  # [E, 2*hidden_dim + edge_feature_dim]
                edge_attr = self.edge_mlps[layer_idx](edge_input)  # [E, edge_feature_dim]

        return x


# ---------------------------------------------------------------------------
# Cross-modal fusion
# ---------------------------------------------------------------------------

class CrossAttentionLayer(nn.Module):
    """A single cross-attention layer: ``query`` attends to ``context``.

    Standard transformer-decoder style: multi-head attention → residual
    + LayerNorm → feed-forward → residual + LayerNorm. Supports both
    batched ``[B, L, D]`` and unbatched ``[L, D]`` input.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = DEFAULT_DROPOUT,
    ) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self, query: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        unbatch = query.dim() == 2
        if unbatch:
            query = query.unsqueeze(0)
            context = context.unsqueeze(0)

        attn_out, _ = self.attn(query, context, context, need_weights=False)
        x = self.norm1(query + attn_out)
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)

        if unbatch:
            x = x.squeeze(0)
        return x


class DualCrossAttention(nn.Module):
    """Two cross-attention blocks that fuse sequence and structure features.

    Flow (per §4.4):
      1. ``seq_feat_new = CrossAttn(query=seq_feat, kv=struct_feat)``
      2. ``fused       = CrossAttn(query=struct_feat, kv=seq_feat_new)``

    The final output is the struct-side representation after having
    absorbed the already-seq-informed context — both modalities
    contribute to the fused representation.
    """

    def __init__(
        self,
        embed_dim: int = DEFAULT_HIDDEN_DIM,
        num_heads: int = DEFAULT_NUM_HEADS,
        dropout: float = DEFAULT_DROPOUT,
    ) -> None:
        super().__init__()
        self.seq_to_struct = CrossAttentionLayer(embed_dim, num_heads, dropout)
        self.struct_to_seq = CrossAttentionLayer(embed_dim, num_heads, dropout)

    def forward(
        self,
        seq_feat: torch.Tensor,
        struct_feat: torch.Tensor,
    ) -> torch.Tensor:
        seq_feat_new = self.seq_to_struct(seq_feat, struct_feat)
        fused = self.struct_to_seq(struct_feat, seq_feat_new)
        return fused


# ---------------------------------------------------------------------------
# Full ForgeAS model
# ---------------------------------------------------------------------------

class ForgeASModel(nn.Module):
    """Unified catalytic-residue predictor — ForgeAS.

    Combines the sequence branch (projected ESM-2 embeddings), the
    geometric structure branch (:class:`StructureBranch`), a two-block
    :class:`DualCrossAttention` fusion, an active-site embedding projection
    to a unit-sphere ``[L, active_site_dim]`` tensor, and three training
    heads: catalytic BCE (A), EC contrastive (B), masked-LM (C). The
    fourth "head" (MC dropout) is an inference protocol — see the module
    docstring and §4.6 of the design doc.

    Parameters
    ----------
    esm_dim : int
        Dimension of the precomputed ESM-2 embeddings. Default 1280 for
        ESM-2 650M.
    hidden_dim : int
        Internal hidden dimension for the sequence/structure branches and
        the cross-attention fusion. Default 256.
    active_site_dim : int
        Dimension of the final active-site embedding. Default 128. The
        embedding is L2-normalized to lie on the unit sphere.
    ec_embed_dim : int
        Dimension of the per-protein EC contrastive embedding (Head B).
        Default 64.
    num_heads : int
        Number of attention heads in both the GAT layers and the
        cross-attention fusion. Default 4.
    num_gat_layers : int
        Number of stacked GATConv layers in the structure branch. Default 3.
    num_aa : int
        Number of amino-acid classes predicted by the masked-LM head C.
        Default 20 (the canonical alphabet).
    dropout : float
        Dropout rate applied in GAT, cross-attention, and FFN layers.
        Default 0.1.
    node_input_dim, rbf_dim, orient_dim, seq_sep_embed_dim, max_seq_sep
        Forwarded to :class:`StructureBranch`. Defaults mirror
        :mod:`forgeas.graph` so the model works out of the box with the
        output of :func:`forgeas.graph.build_protein_graph`.
    """

    def __init__(
        self,
        *,
        esm_dim: int = DEFAULT_ESM_DIM,
        hidden_dim: int = DEFAULT_HIDDEN_DIM,
        active_site_dim: int = DEFAULT_ACTIVE_SITE_DIM,
        ec_embed_dim: int = DEFAULT_EC_EMBED_DIM,
        num_heads: int = DEFAULT_NUM_HEADS,
        num_gat_layers: int = DEFAULT_NUM_GAT_LAYERS,
        num_aa: int = DEFAULT_NUM_AA,
        dropout: float = DEFAULT_DROPOUT,
        node_input_dim: int = NODE_FEATURE_DIM,
        rbf_dim: int = DEFAULT_RBF_DIM,
        orient_dim: int = DEFAULT_ORIENT_DIM,
        seq_sep_embed_dim: int = DEFAULT_SEQ_SEP_EMBED_DIM,
        max_seq_sep: int = DEFAULT_MAX_SEQ_SEP,
        zero_structure: bool = False,
        use_context_gate: bool = False,
        use_edge_update: bool = False,
        conv_type: str = "gat",
        use_geometric_features: bool = False,
    ) -> None:
        super().__init__()

        self.esm_dim = esm_dim
        self.hidden_dim = hidden_dim
        self.active_site_dim = active_site_dim
        self.ec_embed_dim = ec_embed_dim
        self.num_aa = num_aa
        self.zero_structure = zero_structure
        self.use_geometric_features = use_geometric_features

        # Sequence branch — linear projection of precomputed ESM embeddings.
        self.seq_proj = nn.Linear(esm_dim, hidden_dim)

        # Structure branch — GNN over the protein graph.
        # When geometric features are enabled, node_input_dim increases by 9
        # (dihedral sin/cos + bond angles from GraphEC).
        struct_node_dim = (
            NODE_FEATURE_DIM_GEO if use_geometric_features else node_input_dim
        )
        self.structure_branch = StructureBranch(
            node_input_dim=struct_node_dim,
            hidden_dim=hidden_dim,
            num_layers=num_gat_layers,
            num_heads=num_heads,
            rbf_dim=rbf_dim,
            orient_dim=orient_dim,
            seq_sep_embed_dim=seq_sep_embed_dim,
            max_seq_sep=max_seq_sep,
            dropout=dropout,
            use_context_gate=use_context_gate,
            use_edge_update=use_edge_update,
            conv_type=conv_type,
        )

        # Cross-modal fusion — two cross-attention blocks.
        self.fusion = DualCrossAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
        )

        # Active-site embedding projection (unit sphere).
        self.embed_proj = nn.Linear(hidden_dim, active_site_dim)
        self.embed_norm = nn.LayerNorm(active_site_dim)

        # Head A — catalytic residue classifier.
        self.catalytic_head = nn.Linear(active_site_dim, 1)

        # Head B — EC contrastive head (attention pooling + projection).
        self.ec_pool_attn = nn.Sequential(
            nn.Linear(active_site_dim, max(active_site_dim // 2, 1)),
            nn.GELU(),
            nn.Linear(max(active_site_dim // 2, 1), 1),
        )
        self.ec_proj = nn.Linear(active_site_dim, ec_embed_dim)

        # Head C — Masked-LM regularizer.
        self.mlm_head = nn.Linear(active_site_dim, num_aa)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        esm_embeddings: torch.Tensor,
        graph: ProteinGraph,
        *,
        return_ec: bool = True,
        return_mlm: bool = True,
    ) -> ForgeASOutput:
        """Run a single protein through the model.

        Parameters
        ----------
        esm_embeddings : Tensor ``[L, esm_dim]``
            Precomputed ESM-2 embeddings. This module does **not** run
            ESM — caching is the caller's responsibility (see M5).
        graph : ProteinGraph
            Per-protein residue graph built by M2.
        return_ec : bool
            Compute Head B (EC contrastive pooling). Default True.
        return_mlm : bool
            Compute Head C (masked-LM logits). Set False at inference to
            skip unused computation. Default True.

        Returns
        -------
        ForgeASOutput
        """
        if esm_embeddings.dim() != 2 or esm_embeddings.shape[0] != graph.num_nodes:
            raise ValueError(
                f"esm_embeddings must be [L, esm_dim] with L={graph.num_nodes}; "
                f"got shape {tuple(esm_embeddings.shape)}"
            )
        if esm_embeddings.shape[1] != self.esm_dim:
            raise ValueError(
                f"ESM embedding dim {esm_embeddings.shape[1]} does not match "
                f"model esm_dim {self.esm_dim}"
            )

        # Branch 1: sequence (projection only).
        seq_feat = self.seq_proj(esm_embeddings)  # [L, hidden_dim]

        if self.zero_structure:
            # Skip GNN + cross-attention entirely — seq-only ablation.
            fused = seq_feat
        else:
            # Branch 2: structure.
            struct_feat = self.structure_branch(graph)  # [L, hidden_dim]

            # Cross-modal fusion.
            fused = self.fusion(seq_feat, struct_feat)  # [L, hidden_dim]

        # Active-site embedding on unit sphere.
        proj = self.embed_norm(self.embed_proj(fused))   # [L, active_site_dim]
        active_site_embed = F.normalize(proj, dim=-1)    # unit norm along last dim

        # Head A — catalytic logits.
        catalytic_logits = self.catalytic_head(active_site_embed).squeeze(-1)  # [L]
        catalytic_scores = torch.sigmoid(catalytic_logits)

        # Head B — attention-pooled EC embedding (optional).
        ec_embedding: Optional[torch.Tensor] = None
        if return_ec:
            attn_scores = self.ec_pool_attn(active_site_embed)          # [L, 1]
            attn_weights = torch.softmax(attn_scores, dim=0)            # [L, 1]
            pooled = (attn_weights * active_site_embed).sum(dim=0)      # [active_site_dim]
            ec_embedding = F.normalize(self.ec_proj(pooled), dim=-1)    # [ec_embed_dim]

        # Head C — Masked-LM logits (optional).
        mlm_logits: Optional[torch.Tensor] = None
        if return_mlm:
            mlm_logits = self.mlm_head(active_site_embed)  # [L, num_aa]

        return ForgeASOutput(
            active_site_embed=active_site_embed,
            catalytic_logits=catalytic_logits,
            catalytic_scores=catalytic_scores,
            ec_embedding=ec_embedding,
            mlm_logits=mlm_logits,
        )

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------

    def num_trainable_parameters(self) -> int:
        """Return the count of trainable parameters (for budget checks)."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
