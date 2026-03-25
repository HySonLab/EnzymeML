"""Shared model components for EnzymeForge.

Components:
    - GearNet: Multi-step GRU message passing on adjacency graphs
    - CofactorAwareGearNet: GearNet with cofactor virtual nodes (Issue #6)
    - CrossAttentionBlock: Transformer encoder for sequence refinement
    - CofactorCrossAttention: True cross-attention (Q=protein, K/V=cofactor)
    - CofactorFiLM: Feature-wise Linear Modulation by cofactor context
    - CofactorAwarePooling: Attention-weighted pooling conditioned on cofactor
    - RBFExpansion: Radial basis function distance encoding (Issue #4)
    - EnrichedCofactorEncoder: RBF + directional + learned type embeddings (Issue #4)
    - HierarchicalECHead: 4-level hierarchical EC classifier (Issue #8)
    - BinaryCofactorEncoder: Lightweight scalar cofactor coverage (rc-20260319)
    - PhyloContrastivePretrainer: SupCon pre-training with curriculum hard negatives (rc-20260317)
"""

import math

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# GearNet variants
# ---------------------------------------------------------------------------

class GearNet(nn.Module):
    """Multi-step GearNet with GRU message passing, residual connections, and LayerNorm.

    Args:
        input_dim: Node feature dimension.
        hidden_dim: Message passing hidden dimension.
        num_steps: Number of message passing rounds (default 3).
    """

    def __init__(self, input_dim, hidden_dim, num_steps=3):
        super(GearNet, self).__init__()
        self.num_steps = num_steps
        self.message_layers = nn.ModuleList(
            [nn.Linear(input_dim, hidden_dim) for _ in range(num_steps)]
        )
        self.update_layers = nn.ModuleList(
            [nn.GRUCell(hidden_dim, input_dim) for _ in range(num_steps)]
        )
        self.norms = nn.ModuleList(
            [nn.LayerNorm(input_dim) for _ in range(num_steps)]
        )

    def forward(self, node_feats, adj):
        B, L, D = node_feats.size()
        h = node_feats
        for i in range(self.num_steps):
            msgs = torch.bmm(adj, self.message_layers[i](h))
            h_flat = h.reshape(B * L, D)
            msgs_flat = msgs.reshape(B * L, -1)
            updated = self.update_layers[i](msgs_flat, h_flat).view(B, L, D)
            h = self.norms[i](h + updated)  # residual + LayerNorm
        return h


class CofactorAwareGearNet(nn.Module):
    """GearNet with cofactor atoms as virtual nodes in the graph.

    Addresses Issue #6: structure encoder is cofactor-blind. Adding cofactor
    positions as virtual nodes allows message passing to learn cofactor-mediated
    structural motifs (e.g., Rossmann fold cradling NAD+).

    Cofactor virtual nodes connect to all residues within ``cof_connect_radius``
    Angstroms, enabling information flow between cofactor and protein.

    Args:
        input_dim: Node feature dimension.
        hidden_dim: Message passing hidden dimension.
        num_steps: Number of message passing rounds.
        cof_connect_radius: Distance threshold (A) for cofactor-residue edges.
        max_cofactor_nodes: Max number of cofactor virtual nodes per protein.
    """

    def __init__(self, input_dim, hidden_dim, num_steps=3,
                 cof_connect_radius=10.0, max_cofactor_nodes=50):
        super(CofactorAwareGearNet, self).__init__()
        self.num_steps = num_steps
        self.cof_connect_radius = cof_connect_radius
        self.max_cofactor_nodes = max_cofactor_nodes

        self.message_layers = nn.ModuleList(
            [nn.Linear(input_dim, hidden_dim) for _ in range(num_steps)]
        )
        self.update_layers = nn.ModuleList(
            [nn.GRUCell(hidden_dim, input_dim) for _ in range(num_steps)]
        )
        self.norms = nn.ModuleList(
            [nn.LayerNorm(input_dim) for _ in range(num_steps)]
        )
        # Project cofactor node features to match residue feature dim
        self.cofactor_node_proj = nn.Linear(input_dim, input_dim)

    def forward(self, node_feats, adj, cofactor_feats=None,
                ca_coords=None, cofactor_coords=None):
        """Forward pass with optional cofactor virtual nodes.

        Args:
            node_feats: Residue features [B, L, D].
            adj: Residue adjacency [B, L, L].
            cofactor_feats: Projected cofactor features [B, L, D] or None.
            ca_coords: CA coordinates [B, L, 3] for distance computation.
            cofactor_coords: Cofactor atom coordinates [B, N_cof, 3] or None.

        Returns:
            Updated residue features [B, L, D] (cofactor nodes stripped).
        """
        B, L, D = node_feats.size()

        if cofactor_feats is None or cofactor_coords is None or ca_coords is None:
            # Fall back to standard GearNet
            return self._message_pass(node_feats, adj)

        # Build cofactor virtual nodes from per-residue cofactor features
        # Use mean-pooled cofactor features per cofactor group
        cof_node_feats = self.cofactor_node_proj(cofactor_feats)

        # Identify cofactor positions: residues with non-zero cofactor features
        # Pool nearby residues' cofactor features into virtual nodes
        cof_mask = cofactor_feats.abs().sum(dim=-1) > 0  # [B, L]

        # For efficiency, sample up to max_cofactor_nodes virtual nodes
        # from residues that have cofactor interactions
        N_cof = min(self.max_cofactor_nodes, L)

        # Build extended graph: [B, L + N_cof, L + N_cof]
        # Cofactor nodes connect to nearby residues based on cofactor presence
        ext_adj = torch.zeros(B, L + N_cof, L + N_cof,
                              device=adj.device, dtype=adj.dtype)
        ext_adj[:, :L, :L] = adj

        # Connect cofactor virtual nodes to residues that have cofactor features
        for b in range(B):
            cof_indices = cof_mask[b].nonzero(as_tuple=True)[0]
            n_cof = min(len(cof_indices), N_cof)
            if n_cof == 0:
                continue
            # Subsample if needed
            cof_idx = cof_indices[:n_cof]
            for k in range(n_cof):
                # Bidirectional edges between cofactor node and its residue
                ext_adj[b, L + k, cof_idx[k]] = 1.0
                ext_adj[b, cof_idx[k], L + k] = 1.0
                # Also connect to neighbors within cof_connect_radius
                if ca_coords is not None:
                    dists = torch.norm(
                        ca_coords[b] - ca_coords[b, cof_idx[k]:cof_idx[k]+1],
                        dim=-1,
                    )
                    nearby = (dists < self.cof_connect_radius) & ~torch.isnan(dists)
                    ext_adj[b, L + k, :L] = ext_adj[b, L + k, :L] | nearby.float()
                    ext_adj[b, :L, L + k] = ext_adj[b, L + k, :L]

        # Build extended node features
        # Use projected cofactor features at corresponding positions
        cof_node_pad = torch.zeros(B, N_cof, D, device=node_feats.device,
                                   dtype=node_feats.dtype)
        for b in range(B):
            cof_indices = cof_mask[b].nonzero(as_tuple=True)[0]
            n_cof = min(len(cof_indices), N_cof)
            if n_cof > 0:
                cof_node_pad[b, :n_cof] = cof_node_feats[b, cof_indices[:n_cof]]

        ext_feats = torch.cat([node_feats, cof_node_pad], dim=1)  # [B, L+N_cof, D]

        # Run message passing on extended graph
        ext_out = self._message_pass(ext_feats, ext_adj)

        # Return only residue nodes (strip virtual nodes)
        return ext_out[:, :L, :]

    def _message_pass(self, node_feats, adj):
        """Standard GearNet message passing."""
        B, L, D = node_feats.size()
        h = node_feats
        for i in range(self.num_steps):
            msgs = torch.bmm(adj, self.message_layers[i](h))
            h_flat = h.reshape(B * L, D)
            msgs_flat = msgs.reshape(B * L, -1)
            updated = self.update_layers[i](msgs_flat, h_flat).view(B, L, D)
            h = self.norms[i](h + updated)
        return h


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------

class CrossAttentionBlock(nn.Module):
    """Transformer encoder layer used as a self-attention mechanism."""

    def __init__(self, embed_dim, num_heads):
        super(CrossAttentionBlock, self).__init__()
        self.attn = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, batch_first=True
        )

    def forward(self, x, mask=None):
        key_padding_mask = ~mask if mask is not None else None
        out = self.attn(x, src_key_padding_mask=key_padding_mask)
        return out  # (B, L, D)


class CofactorCrossAttention(nn.Module):
    """True cross-attention: protein residue tokens attend to cofactor context.

    Unlike the self-attention CrossAttentionBlock, this module uses:
        - Queries: fused protein representations [B, L, D]
        - Keys/Values: cofactor embeddings [B, L, D]

    This lets each residue selectively attend to cofactor information,
    learning position-specific cofactor-residue interactions critical for
    distinguishing EC subclasses (e.g., NAD+ vs FAD binding in EC 1.x).

    Inspired by EasIFA's reaction cross-attention and LABind's ligand-aware
    attention, but applied to cofactor conditioning for EC prediction.

    Args:
        embed_dim: Feature dimension for queries, keys, and values.
        num_heads: Number of attention heads.
        dropout: Dropout on attention weights.
        num_layers: Number of stacked cross-attention layers.
    """

    def __init__(self, embed_dim, num_heads=4, dropout=0.1, num_layers=1):
        super(CofactorCrossAttention, self).__init__()
        self.num_layers = num_layers
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(nn.ModuleDict({
                "cross_attn": nn.MultiheadAttention(
                    embed_dim, num_heads, dropout=dropout, batch_first=True,
                ),
                "norm1": nn.LayerNorm(embed_dim),
                "ffn": nn.Sequential(
                    nn.Linear(embed_dim, embed_dim * 2),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(embed_dim * 2, embed_dim),
                    nn.Dropout(dropout),
                ),
                "norm2": nn.LayerNorm(embed_dim),
            }))

        # Learned "no cofactor" embedding for residues without cofactor signal
        self.no_cofactor_embed = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)

    def forward(self, protein_feats, cofactor_feats, mask=None, cofactor_mask=None):
        """Cross-attend protein tokens to cofactor embeddings.

        Args:
            protein_feats: Fused protein representations [B, L, D].
            cofactor_feats: Projected cofactor embeddings [B, L, D].
            mask: Padding mask [B, L], True for real residues.
            cofactor_mask: Cofactor presence mask [B, L], True where cofactor
                features are non-zero. If None, derived from cofactor_feats.

        Returns:
            Cofactor-conditioned protein features [B, L, D].
        """
        B, L, D = protein_feats.shape

        # Build cofactor mask if not provided: residues with zero cofactor
        # features get the learned "no cofactor" embedding as key/value
        if cofactor_mask is None:
            cofactor_mask = cofactor_feats.abs().sum(dim=-1) > 1e-6  # [B, L]

        # Replace zero-cofactor positions with learned embedding
        no_cof = self.no_cofactor_embed.expand(B, L, D)
        kv = torch.where(cofactor_mask.unsqueeze(-1), cofactor_feats, no_cof)

        # Build key_padding_mask for attention (mask out padded positions)
        key_padding_mask = ~mask if mask is not None else None

        x = protein_feats
        for layer in self.layers:
            # Cross-attention: Q=protein, K=V=cofactor
            residual = x
            attn_out, _ = layer["cross_attn"](
                query=x,
                key=kv,
                value=kv,
                key_padding_mask=key_padding_mask,
            )
            x = layer["norm1"](residual + attn_out)

            # Feed-forward
            residual = x
            x = layer["norm2"](residual + layer["ffn"](x))

        return x


class CofactorFiLM(nn.Module):
    """Feature-wise Linear Modulation (FiLM) conditioned on cofactor context.

    A lightweight alternative to full cross-attention. Cofactor embeddings
    produce per-residue scale (gamma) and shift (beta) parameters that
    modulate the protein representation:

        output = gamma * protein_feats + beta

    This is cheaper than cross-attention (no O(L^2) computation) while still
    allowing cofactor identity to selectively amplify or suppress features
    at each residue position.

    Args:
        embed_dim: Feature dimension.
        hidden_dim: Hidden dimension in the modulation MLP.
    """

    def __init__(self, embed_dim, hidden_dim=None):
        super(CofactorFiLM, self).__init__()
        if hidden_dim is None:
            hidden_dim = embed_dim
        self.modulation = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim * 2),  # gamma + beta
        )
        self.norm = nn.LayerNorm(embed_dim)
        # Initialize near-identity: gamma ≈ 1, beta ≈ 0
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)
        self.modulation[-1].bias.data[:embed_dim] = 1.0  # gamma init = 1

    def forward(self, protein_feats, cofactor_feats, **kwargs):
        """Modulate protein features using cofactor context.

        Args:
            protein_feats: Fused protein representations [B, L, D].
            cofactor_feats: Projected cofactor embeddings [B, L, D].

        Returns:
            Modulated protein features [B, L, D].
        """
        params = self.modulation(cofactor_feats)  # [B, L, 2*D]
        gamma, beta = params.chunk(2, dim=-1)      # each [B, L, D]
        modulated = gamma * protein_feats + beta
        return self.norm(modulated)


class CofactorAwarePooling(nn.Module):
    """Attention-weighted pooling conditioned on cofactor identity.

    Instead of masked mean pooling (which treats all residues equally),
    this learns attention weights that allow cofactor-proximal residues
    (e.g., catalytic site residues near heme) to contribute more to
    the final protein-level representation.

    Args:
        embed_dim: Feature dimension.
        cofactor_dim: Cofactor embedding dimension (same as embed_dim if projected).
    """

    def __init__(self, embed_dim, cofactor_dim=None):
        super(CofactorAwarePooling, self).__init__()
        if cofactor_dim is None:
            cofactor_dim = embed_dim
        self.query = nn.Linear(cofactor_dim, embed_dim, bias=False)
        self.key = nn.Linear(embed_dim, embed_dim, bias=False)
        self.scale = embed_dim ** -0.5

    def forward(self, residue_feats, cofactor_feats, mask=None):
        """Pool residue features with cofactor-conditioned attention.

        Args:
            residue_feats: Per-residue features [B, L, D].
            cofactor_feats: Per-residue cofactor embeddings [B, L, D].
            mask: Padding mask [B, L], True for real residues.

        Returns:
            Pooled protein representation [B, D].
        """
        # Global cofactor context = mean of non-zero cofactor features
        if mask is not None:
            cof_mask = mask.unsqueeze(-1).float()
        else:
            cof_mask = torch.ones_like(cofactor_feats[:, :, :1])
        cof_global = (cofactor_feats * cof_mask).sum(dim=1) / cof_mask.sum(dim=1).clamp(min=1)
        # [B, D]

        q = self.query(cof_global).unsqueeze(1)  # [B, 1, D]
        k = self.key(residue_feats)                # [B, L, D]
        attn_scores = (q * k).sum(dim=-1) * self.scale  # [B, L]

        if mask is not None:
            attn_scores = attn_scores.masked_fill(~mask, float("-inf"))

        attn_weights = torch.softmax(attn_scores, dim=-1)  # [B, L]
        pooled = (attn_weights.unsqueeze(-1) * residue_feats).sum(dim=1)  # [B, D]
        return pooled


# ---------------------------------------------------------------------------
# Enriched cofactor encoding (Issue #4)
# ---------------------------------------------------------------------------

class RBFExpansion(nn.Module):
    """Radial Basis Function expansion of scalar distances.

    Expands a scalar distance into a vector of Gaussian basis values,
    providing a richer representation than raw distance scalars.

    Args:
        num_rbf: Number of Gaussian basis functions.
        rbf_min: Minimum center value (Angstroms).
        rbf_max: Maximum center value (Angstroms).
        trainable: If True, centers and widths are learnable parameters.
    """

    def __init__(self, num_rbf=16, rbf_min=0.0, rbf_max=20.0, trainable=False):
        super(RBFExpansion, self).__init__()
        self.num_rbf = num_rbf
        centers = torch.linspace(rbf_min, rbf_max, num_rbf)
        width = (rbf_max - rbf_min) / num_rbf
        widths = torch.full((num_rbf,), width)

        if trainable:
            self.centers = nn.Parameter(centers)
            self.widths = nn.Parameter(widths)
        else:
            self.register_buffer("centers", centers)
            self.register_buffer("widths", widths)

    def forward(self, distances):
        """Expand distances to RBF features.

        Args:
            distances: Scalar distances [...].

        Returns:
            RBF features [..., num_rbf].
        """
        dist_expanded = distances.unsqueeze(-1)  # [..., 1]
        return torch.exp(
            -0.5 * ((dist_expanded - self.centers) / self.widths) ** 2
        )


class EnrichedCofactorEncoder(nn.Module):
    """Enriched cofactor encoding with RBF distances, directional vectors,
    and learned cofactor type embeddings.

    Addresses Issue #4: the original [L, 21] encoding (1 distance + 20 one-hot)
    is too impoverished. This encoder produces a richer representation:
        - RBF distance expansion: [L, num_rbf] (~16 dims)
        - 3D relative direction to nearest cofactor: [L, 3]
        - Learned cofactor type embedding: [L, type_embed_dim] (~32 dims)
    Total output: [L, num_rbf + 3 + type_embed_dim] (~51 dims) projected to output_dim.

    Also supports the original [L, 21] format for backward compatibility.

    Args:
        num_cofactor_types: Number of distinct cofactor types (default 20).
        num_rbf: Number of RBF Gaussian basis functions.
        type_embed_dim: Dimension of learned cofactor type embeddings.
        output_dim: Final output dimension after projection.
        legacy_input_dim: Dimension of legacy cofactor features for fallback.
    """

    def __init__(self, num_cofactor_types=20, num_rbf=16, type_embed_dim=32,
                 output_dim=256, legacy_input_dim=21):
        super(EnrichedCofactorEncoder, self).__init__()
        self.num_cofactor_types = num_cofactor_types
        self.num_rbf = num_rbf
        self.type_embed_dim = type_embed_dim

        self.rbf = RBFExpansion(num_rbf=num_rbf, rbf_min=0.0, rbf_max=20.0,
                                trainable=True)
        self.type_embedding = nn.Embedding(num_cofactor_types + 1, type_embed_dim,
                                           padding_idx=0)

        # Direction MLP: 3D vector → direction features
        self.direction_proj = nn.Sequential(
            nn.Linear(3, 16),
            nn.ReLU(),
            nn.Linear(16, 16),
        )

        enriched_dim = num_rbf + 16 + type_embed_dim  # ~64
        self.output_proj = nn.Sequential(
            nn.Linear(enriched_dim, output_dim),
            nn.ReLU(),
            nn.LayerNorm(output_dim),
        )

        # Legacy fallback for [L, 21] input
        self.legacy_proj = nn.Sequential(
            nn.Linear(legacy_input_dim, output_dim),
            nn.ReLU(),
            nn.LayerNorm(output_dim),
        )

    def forward(self, cofactor_feats, cofactor_distances=None,
                cofactor_directions=None, cofactor_types=None):
        """Encode cofactor features.

        If enriched inputs (distances, directions, types) are provided,
        uses the enriched pipeline. Otherwise falls back to legacy [L, 21].

        Args:
            cofactor_feats: Legacy features [B, L, 21] (always available).
            cofactor_distances: Scalar distances to nearest cofactor [B, L].
            cofactor_directions: 3D direction vectors [B, L, 3].
            cofactor_types: Integer cofactor type indices [B, L].

        Returns:
            Encoded cofactor features [B, L, output_dim].
        """
        if cofactor_distances is not None and cofactor_types is not None:
            # Enriched encoding
            rbf_feats = self.rbf(cofactor_distances)  # [B, L, num_rbf]

            if cofactor_directions is not None:
                dir_feats = self.direction_proj(cofactor_directions)  # [B, L, 16]
            else:
                dir_feats = torch.zeros(
                    *cofactor_distances.shape, 16,
                    device=cofactor_distances.device,
                    dtype=cofactor_distances.dtype,
                )

            type_feats = self.type_embedding(cofactor_types)  # [B, L, type_embed_dim]

            combined = torch.cat([rbf_feats, dir_feats, type_feats], dim=-1)
            return self.output_proj(combined)

        # Legacy fallback
        return self.legacy_proj(cofactor_feats)


# ---------------------------------------------------------------------------
# Hierarchical EC classification head (Issue #8)
# ---------------------------------------------------------------------------

class SparseCofactorEncoder(nn.Module):
    """Sparse-aware cofactor encoding with per-type discriminative attention.

    Addresses the cofactor paradox: 84.3% of the cofactor matrix is zero,
    drowning out highly discriminative signals (up to 67x enrichment at EC
    level-2). This encoder:

    1. Learns per-cofactor-type embeddings (21 types) instead of raw features
    2. Applies per-type importance weights to amplify discriminative cofactors
    3. Masks zero-cofactor positions to prevent noise injection
    4. Uses a sparsity-aware aggregation that normalizes by non-zero count

    Args:
        num_types: Number of cofactor types (default 21).
        type_embed_dim: Dimension of learned per-type embeddings.
        output_dim: Final output dimension.
        temperature: Softmax temperature for importance weights.
    """

    def __init__(self, num_types=21, type_embed_dim=32, output_dim=256,
                 temperature=1.0):
        super(SparseCofactorEncoder, self).__init__()
        self.num_types = num_types
        self.temperature = temperature

        # Per-type learned embeddings
        self.type_embeddings = nn.Parameter(
            torch.randn(num_types, type_embed_dim) * 0.02
        )

        # Per-type importance weights (learnable, initialized uniform)
        self.type_importance = nn.Parameter(torch.zeros(num_types))

        # Project aggregated cofactor representation
        self.output_proj = nn.Sequential(
            nn.Linear(type_embed_dim, output_dim),
            nn.GELU(),
            nn.LayerNorm(output_dim),
        )

        # Sparsity indicator embedding: explicit "no cofactor here" signal
        self.no_cofactor_embed = nn.Parameter(
            torch.randn(1, 1, output_dim) * 0.02
        )

    def forward(self, cofactor_feats, **kwargs):
        """Encode cofactor features with sparsity awareness.

        Args:
            cofactor_feats: Per-residue cofactor features [B, L, 21].
                Each value indicates presence/distance for that cofactor type.

        Returns:
            Encoded cofactor features [B, L, output_dim].
        """
        B, L, C = cofactor_feats.shape

        # Binary presence mask per type: [B, L, 21]
        presence = (cofactor_feats.abs() > 1e-6).float()

        # Per-type importance via softmax: [21]
        # Use float32 to avoid AMP half-precision issues
        importance = torch.softmax(
            self.type_importance.float() / self.temperature, dim=0
        )

        # Weighted cofactor values: [B, L, 21]
        weighted = cofactor_feats * importance.unsqueeze(0).unsqueeze(0)

        # Attention over type embeddings: [B, L, 21] x [21, type_embed_dim]
        # -> [B, L, type_embed_dim]
        type_embeds = self.type_embeddings.unsqueeze(0).unsqueeze(0)  # [1, 1, 21, D_t]
        type_embeds = type_embeds.expand(B, L, -1, -1)

        # Weight each type's embedding by its presence and importance
        attn_weights = weighted * presence  # [B, L, 21]

        # Normalize by number of present cofactors (avoid div-by-zero)
        num_present = presence.sum(dim=-1, keepdim=True).clamp(min=1)  # [B, L, 1]
        attn_weights = attn_weights / num_present  # [B, L, 21]

        # Aggregate: weighted sum of type embeddings
        # [B, L, 21, 1] * [B, L, 21, D_t] -> sum -> [B, L, D_t]
        aggregated = (attn_weights.unsqueeze(-1) * type_embeds).sum(dim=2)

        # Project to output dim
        output = self.output_proj(aggregated)  # [B, L, output_dim]

        # For residues with NO cofactors, blend in the no-cofactor embedding
        has_any = (presence.sum(dim=-1, keepdim=True) > 0).float()  # [B, L, 1]
        no_cof = self.no_cofactor_embed.expand(B, L, -1)
        output = has_any * output + (1 - has_any) * no_cof

        return output


class HierarchicalECHead(nn.Module):
    """Hierarchical EC number classifier respecting the 4-level EC tree.

    EC numbers have strict hierarchy: EC X.Y.Z.W where each level
    constrains the next. A flat classifier can produce impossible
    predictions (e.g., predicting EC 3.1.1.7 without predicting EC 3).

    This head predicts each EC level conditioned on the previous level,
    ensuring hierarchical consistency.

    Args:
        input_dim: Input feature dimension.
        ec_level_sizes: Tuple of (num_level1, num_level2, num_level3, num_level4)
            classes at each EC hierarchy level.
        dropout: Dropout rate.
    """

    def __init__(self, input_dim, ec_level_sizes=(7, 70, 250, 5106),
                 dropout=0.1):
        super(HierarchicalECHead, self).__init__()
        self.num_levels = len(ec_level_sizes)
        self.ec_level_sizes = ec_level_sizes

        # Level 1: from pooled features
        self.level1_head = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(input_dim // 2, ec_level_sizes[0]),
        )

        # Levels 2-4: conditioned on previous level's prediction
        self.level_heads = nn.ModuleList()
        for i in range(1, self.num_levels):
            prev_size = ec_level_sizes[i - 1]
            self.level_heads.append(nn.Sequential(
                nn.Linear(input_dim + prev_size, input_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(input_dim // 2, ec_level_sizes[i]),
            ))

    def forward(self, pooled_feats):
        """Predict EC numbers hierarchically.

        Args:
            pooled_feats: Pooled protein representation [B, D].

        Returns:
            Dict with keys 'level_1' through 'level_4', each [B, num_classes_at_level].
            Also includes 'logits' key with the finest level (level_4) for
            backward compatibility with flat classifier.
        """
        outputs = {}

        # Ensure float32 for pooled features to avoid AMP half-precision
        # NaN issues in softmax over large class counts (253, 5106)
        pooled_feats = pooled_feats.float()

        # Level 1
        level1_logits = self.level1_head(pooled_feats)
        outputs["level_1"] = level1_logits

        # Levels 2-4: concatenate pooled features with previous level's softmax
        # Compute softmax in float32 to prevent NaN with large class counts
        prev_probs = torch.softmax(level1_logits.float(), dim=-1)
        for i, head in enumerate(self.level_heads):
            level_input = torch.cat([pooled_feats, prev_probs], dim=-1)
            level_logits = head(level_input)
            level_key = f"level_{i + 2}"
            outputs[level_key] = level_logits
            prev_probs = torch.softmax(level_logits.float(), dim=-1)

        # Finest level for backward compatibility
        outputs["logits"] = outputs[f"level_{self.num_levels}"]

        return outputs


# ---------------------------------------------------------------------------
# Binary cofactor encoder (rc-20260319 finding: lightweight scalar coverage)
# ---------------------------------------------------------------------------

class BinaryCofactorEncoder(nn.Module):
    """Lightweight cofactor encoder using scalar coverage fraction.

    From rc-20260319 real-data experiments: a single scalar indicating the
    fraction of cofactor types present at each residue achieved the best
    standard-split performance (0.757 macro-F1) while being far simpler
    than the full 21-dim encoding.

    Collapses the 21-dim cofactor vector to a scalar coverage fraction
    per residue, then projects through a small MLP to embed_dim.

    Args:
        cofactor_dim: Input cofactor feature dimension (default 21).
        output_dim: Output embedding dimension.
    """

    def __init__(self, cofactor_dim=21, output_dim=256):
        super(BinaryCofactorEncoder, self).__init__()
        self.cofactor_dim = cofactor_dim
        self.proj = nn.Sequential(
            nn.Linear(1, output_dim // 4),
            nn.GELU(),
            nn.Linear(output_dim // 4, output_dim),
            nn.LayerNorm(output_dim),
        )

    def forward(self, cofactor_feats, **kwargs):
        """Encode cofactor features as scalar coverage.

        Args:
            cofactor_feats: Per-residue cofactor features [B, L, cofactor_dim].

        Returns:
            Encoded cofactor features [B, L, output_dim].
        """
        # Coverage fraction: what fraction of cofactor types are present
        presence = (cofactor_feats.abs() > 1e-6).float()  # [B, L, C]
        coverage = presence.mean(dim=-1, keepdim=True)     # [B, L, 1]
        return self.proj(coverage)


# ---------------------------------------------------------------------------
# Phylogenetic contrastive pre-trainer (rc-20260317 innovation)
# ---------------------------------------------------------------------------

class PhyloContrastivePretrainer(nn.Module):
    """Contrastive pre-training module with curriculum hard negative mining.

    From rc-20260317 ECHOS benchmark: learns representations robust to
    mechanism-based distribution shift by training with phylogenetically-
    informed hard negatives (same protein family, different EC class).

    Key innovations:
    - Temperature annealing: linearly decreases from temp_start to temp_end
      across training, sharpening the similarity distribution over time.
    - Curriculum hard negative schedule: 3-phase ratio controlling what
      fraction of each batch consists of hard negatives (same-family,
      different-EC) vs random samples.
    - Singleton-aware SupCon loss (from losses.supcon_loss).

    This module wraps an existing encoder and adds a projection head for
    contrastive learning. After pre-training, discard the projection head
    and fine-tune the encoder with the standard EC classifier.

    Args:
        encoder: The backbone encoder (e.g., EnzymeForgePredictor without classifier).
        embed_dim: Dimension of encoder output (pooled features).
        proj_dim: Dimension of contrastive projection space.
        temp_start: Starting temperature for contrastive loss.
        temp_end: Ending temperature for contrastive loss.
        curriculum_phases: List of hard-negative ratios for each phase.
            Training is split into len(phases) equal segments.
    """

    def __init__(self, encoder, embed_dim=256, proj_dim=128,
                 temp_start=0.1, temp_end=0.05,
                 curriculum_phases=(0.2, 0.5, 0.8)):
        super(PhyloContrastivePretrainer, self).__init__()
        self.encoder = encoder
        self.temp_start = temp_start
        self.temp_end = temp_end
        self.curriculum_phases = list(curriculum_phases)

        # Projection head (discarded after pre-training)
        self.projector = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(embed_dim, proj_dim),
        )

    def get_temperature(self, epoch, total_epochs):
        """Linearly anneal temperature from temp_start to temp_end."""
        if total_epochs <= 1:
            return self.temp_start
        progress = min(epoch / (total_epochs - 1), 1.0)
        return self.temp_start + (self.temp_end - self.temp_start) * progress

    def get_hard_negative_ratio(self, epoch, total_epochs):
        """Get the hard-negative ratio for the current curriculum phase."""
        if total_epochs <= 0:
            return self.curriculum_phases[0]
        phase_length = total_epochs / len(self.curriculum_phases)
        phase_idx = min(int(epoch / phase_length), len(self.curriculum_phases) - 1)
        return self.curriculum_phases[phase_idx]

    def forward(self, embeddings, structure_feats, adj_matrix, cofactor_feats,
                mask=None, **kwargs):
        """Produce L2-normalized projections for contrastive loss.

        Uses the encoder's forward pass up to pooling (before classifier),
        then applies the projection head.

        Args:
            embeddings: Sequence embeddings [B, L, input_dim].
            structure_feats: 3D coordinates [B, L, 5, 3].
            adj_matrix: Residue adjacency [B, L, L].
            cofactor_feats: Cofactor features [B, L, cofactor_dim].
            mask: Padding mask [B, L].

        Returns:
            L2-normalized projections [B, proj_dim].
        """
        enc = self.encoder
        B, L, _ = embeddings.shape
        struct_flat = structure_feats.reshape(B, L, -1)

        # Encode each modality
        x_seq = enc.embedding_proj(embeddings) if enc.use_sequence else None

        x_struct = enc.structure_proj(struct_flat) if enc.use_structure else None

        x_cofactor = None
        if enc.use_cofactor:
            if enc.use_sparse_cofactor and enc.cofactor_encoder is not None:
                x_cofactor = enc.cofactor_encoder(cofactor_feats)
            elif enc.use_enriched_cofactor and enc.cofactor_encoder is not None:
                x_cofactor = enc.cofactor_encoder(cofactor_feats)
            elif hasattr(enc, 'binary_cofactor_encoder') and enc.binary_cofactor_encoder is not None:
                x_cofactor = enc.binary_cofactor_encoder(cofactor_feats)
            elif enc.cofactor_proj is not None:
                x_cofactor = enc.cofactor_proj(cofactor_feats)

        # Structure via GearNet
        if enc.use_structure and x_struct is not None:
            gear_feats = enc.gearnet(x_struct, adj_matrix)
        else:
            gear_feats = None

        # Fusion
        if not enc.use_sequence and not enc.use_structure and enc.use_cofactor:
            fused = x_cofactor
        elif enc.use_sequence and not enc.use_structure and enc.use_cofactor:
            fused = enc.bridgenet(x_seq, x_cofactor)
        elif enc.use_sequence and not enc.use_structure and not enc.use_cofactor:
            fused = x_seq
        elif enc.use_cofactor and x_cofactor is not None:
            fused = enc.bridgenet(x_seq, gear_feats, x_cofactor)
        else:
            fused = enc.bridgenet(x_seq, gear_feats)

        attn_out = enc.cross_attention(fused, mask)

        # Pooling
        if mask is not None:
            mask_float = mask.unsqueeze(-1).float()
            pooled = (attn_out * mask_float).sum(dim=1) / mask.sum(
                dim=1, keepdim=True
            ).clamp(min=1).float()
        else:
            pooled = attn_out.mean(dim=1)

        # Project and normalize
        proj = self.projector(pooled)
        return torch.nn.functional.normalize(proj, dim=-1)

    @staticmethod
    def build_hard_negative_batch(labels, family_ids, hard_ratio):
        """Build batch indices prioritizing hard negatives.

        Hard negatives are proteins from the same family but different EC
        class. These are the most informative for learning mechanism-
        invariant representations.

        Args:
            labels: EC class labels [N] for the full dataset.
            family_ids: Protein family identifiers [N] (e.g., Pfam clan).
            hard_ratio: Fraction of batch that should be hard negatives.

        Returns:
            indices: Tensor of dataset indices sorted so that the first
                ``hard_ratio`` fraction are hard negative pairs.
        """
        N = len(labels)
        hard_indices = []
        easy_indices = list(range(N))

        # Find hard negative pairs: same family, different EC
        family_to_idx = {}
        for i in range(N):
            fam = family_ids[i].item() if torch.is_tensor(family_ids[i]) else family_ids[i]
            family_to_idx.setdefault(fam, []).append(i)

        for fam, members in family_to_idx.items():
            if len(members) < 2:
                continue
            member_labels = [labels[m].item() if torch.is_tensor(labels[m]) else labels[m]
                             for m in members]
            # If family has diverse EC labels, these are hard negatives
            if len(set(member_labels)) > 1:
                hard_indices.extend(members)

        hard_indices = list(set(hard_indices))
        n_hard = int(N * hard_ratio)

        if len(hard_indices) >= n_hard:
            # Subsample hard negatives
            perm = torch.randperm(len(hard_indices))[:n_hard]
            selected_hard = [hard_indices[p] for p in perm]
        else:
            selected_hard = hard_indices

        # Fill rest with random samples
        hard_set = set(selected_hard)
        remaining = [i for i in easy_indices if i not in hard_set]
        n_easy = N - len(selected_hard)
        if len(remaining) >= n_easy:
            perm = torch.randperm(len(remaining))[:n_easy]
            selected_easy = [remaining[p] for p in perm]
        else:
            selected_easy = remaining

        return torch.tensor(selected_hard + selected_easy, dtype=torch.long)
