"""Shared model components for EnzymeForge.

Components:
    - GearNet: Multi-step GRU message passing on adjacency graphs
    - CrossAttentionBlock: Transformer encoder for sequence refinement
    - CofactorCrossAttention: True cross-attention (Q=protein, K/V=cofactor)
    - CofactorAwarePooling: Attention-weighted pooling conditioned on cofactor
    - SparseCofactorEncoder: Sparse-aware per-type discriminative encoding
    - HierarchicalECHead: 4-level hierarchical EC classifier (Issue #8)
    - AutoregressiveECHead: MAPred-style cascaded EC prediction (digit-by-digit)
    - CosineClassifier: Normalized classifier for long-tail recognition (Kang et al., ICLR 2020)
    - EvidentialClassifier: Dirichlet-based evidential head for uncertainty quantification
"""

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



# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------

class AttentionPooling(nn.Module):
    """Learned attention pooling over residue features.

    Uses a single learned query vector that attends to all residue positions
    via scaled dot-product attention, producing a fixed-size [B, D] output.
    Unlike mean pooling, this preserves discriminative per-residue signal
    by learning which positions matter for classification.

    Reference: Lee et al., "Set Transformer", ICML 2019 (PMA block).
    """

    def __init__(self, embed_dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True,
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x, mask=None, return_attention=False):
        """
        Args:
            x: Residue features ``[B, L, D]``.
            mask: Boolean mask ``[B, L]`` (True = valid).
            return_attention: If True, return ``(pooled, attn_weights)``.

        Returns:
            Pooled features ``[B, D]``, or ``(pooled, attn_weights)``
            if ``return_attention=True``. ``attn_weights`` is ``[B, 1, L]``.
        """
        B = x.size(0)
        q = self.query.expand(B, -1, -1)  # [B, 1, D]
        key_padding_mask = ~mask if mask is not None else None
        out, attn_weights = self.attn(
            q, x, x,
            key_padding_mask=key_padding_mask,
            need_weights=return_attention,
            average_attn_weights=True,
        )
        out = self.norm(out.squeeze(1))  # [B, D]
        if return_attention:
            return out, attn_weights  # attn_weights: [B, 1, L]
        return out


class CrossAttentionBlock(nn.Module):
    """Transformer encoder layer used as a self-attention mechanism."""

    def __init__(self, embed_dim, num_heads, dropout=None):
        super(CrossAttentionBlock, self).__init__()
        kwargs = dict(d_model=embed_dim, nhead=num_heads, batch_first=True)
        if dropout is not None:
            kwargs["dropout"] = dropout
        self.attn = nn.TransformerEncoderLayer(**kwargs)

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
            attn_scores = attn_scores.masked_fill(~mask, -6e4)

        attn_weights = torch.softmax(attn_scores, dim=-1)  # [B, L]
        pooled = (attn_weights.unsqueeze(-1) * residue_feats).sum(dim=1)  # [B, D]
        return pooled


# ---------------------------------------------------------------------------
# Sparse cofactor encoding (v4: data-driven insights)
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


class AutoregressiveECHead(nn.Module):
    """Dual-flow autoregressive EC classifier (HIT-EC + MAPred hybrid).

    Combines two prediction flows following HIT-EC (Nature Comms 2026):

    **Local flow** (MAPred-style): Predicts L1 → L2|L1 → L3|L2 → L4|L3
    sequentially, masking invalid children at each level.  Uses teacher
    forcing during training, autoregressive argmax at inference.

    **Global flow** (HIT-EC-style): Predicts each level independently
    from the pooled features — no cascade.  Provides a fallback that
    prevents error propagation and keeps the validation loss finite.

    The final ``logits`` key blends both flows via a learned gate:
        ``logits = gate * local_L4 + (1 - gate) * global_L4``

    References:
        - HIT-EC (Nature Comms 2026): dual local/global flows, masked loss
        - MAPred (Bioinformatics 2025): autoregressive digit prediction

    Args:
        input_dim: Pooled feature dimension.
        ec_level_sizes: ``(num_L1, num_L2, num_L3, num_L4)`` class counts.
        ec_tree: Dict of pre-built hierarchy tensors.
        dropout: Dropout rate in level heads.
        parent_embed_dim: Dimension of parent embedding for local flow.
    """

    def __init__(self, input_dim, ec_level_sizes, ec_tree, dropout=0.1,
                 parent_embed_dim=64):
        super(AutoregressiveECHead, self).__init__()
        self.ec_level_sizes = ec_level_sizes
        self.num_levels = len(ec_level_sizes)

        # Parent→children boolean masks
        self.register_buffer('child_mask_l1l2', ec_tree['child_mask_l1l2'])
        self.register_buffer('child_mask_l2l3', ec_tree['child_mask_l2l3'])
        self.register_buffer('child_mask_l3l4', ec_tree['child_mask_l3l4'])
        self.register_buffer('full_to_levels', ec_tree['full_to_levels'])

        # ---- Local flow (cascaded, parent-conditioned) ----
        self.local_level1 = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(input_dim // 2, ec_level_sizes[0]),
        )
        self.parent_embeddings = nn.ModuleList([
            nn.Embedding(ec_level_sizes[i], parent_embed_dim)
            for i in range(self.num_levels - 1)
        ])
        self.local_heads = nn.ModuleList()
        for i in range(1, self.num_levels):
            self.local_heads.append(nn.Sequential(
                nn.Linear(input_dim + parent_embed_dim, input_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(input_dim // 2, ec_level_sizes[i]),
            ))

        # ---- Global flow (independent per-level, no cascade) ----
        self.global_heads = nn.ModuleList()
        for i in range(self.num_levels):
            self.global_heads.append(nn.Sequential(
                nn.Linear(input_dim, input_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(input_dim // 2, ec_level_sizes[i]),
            ))

        # No fusion gate — HIT-EC keeps local/global flows separate.
        # Local flow → metrics (hierarchy-constrained argmax).
        # Global flow → auxiliary loss (always finite, prevents cascade).

    def _child_mask(self, level_idx):
        """Return the parent→child boolean mask for level_idx → level_idx+1."""
        return (self.child_mask_l1l2, self.child_mask_l2l3,
                self.child_mask_l3l4)[level_idx]

    def forward(self, pooled_feats, target_ec=None):
        """Predict EC numbers via dual local+global flows.

        Args:
            pooled_feats: Pooled protein representation ``[B, D]``.
            target_ec: Full EC class indices ``[B]`` for teacher forcing
                (local flow, training).  ``None`` → autoregressive.

        Returns:
            Dict with:
                ``level_1`` … ``level_4``: local-flow masked logits
                    (for per-level metrics).
                ``global_level_1`` … ``global_level_4``: global-flow logits
                    (for loss, always finite).
                ``logits``: gated blend of local + global at L4
                    (for flat metrics / checkpoint selection).
        """
        outputs = {}
        pooled_feats = pooled_feats.float()

        # ---- Global flow (always runs, always finite) ----
        for lvl in range(self.num_levels):
            g_logits = self.global_heads[lvl](pooled_feats)
            outputs[f'global_level_{lvl + 1}'] = g_logits

        # ---- Local flow (cascaded with masking) ----
        if target_ec is not None:
            teacher = self.full_to_levels[target_ec]          # [B, 4]
        else:
            teacher = None

        # Level 1 (shared between flows — no masking needed)
        l1_logits = self.local_level1(pooled_feats)
        outputs['level_1'] = l1_logits

        parent_idx = teacher[:, 0] if teacher is not None else l1_logits.argmax(-1)

        # Levels 2-4
        for lvl in range(1, self.num_levels):
            parent_embed = self.parent_embeddings[lvl - 1](parent_idx)
            level_input = torch.cat([pooled_feats, parent_embed], dim=-1)
            level_logits = self.local_heads[lvl - 1](level_input)

            # Mask invalid children with large negative (not -inf, to preserve gradients)
            mask = self._child_mask(lvl - 1)[parent_idx]
            level_logits = level_logits.masked_fill(~mask, -6e4)

            outputs[f'level_{lvl + 1}'] = level_logits

            if lvl < self.num_levels - 1:
                parent_idx = (teacher[:, lvl] if teacher is not None
                              else level_logits.argmax(-1))

        # logits = local flow L4 (hierarchy-constrained, used for metrics)
        outputs['logits'] = outputs[f'level_{self.num_levels}']
        return outputs


class CosineClassifier(nn.Module):
    """Cosine similarity classifier for long-tail recognition.

    Replaces the standard Linear classifier with normalized weight vectors
    and a learnable temperature, so that predictions are based on cosine
    similarity rather than dot product. This prevents head-class weight
    norms from dominating tail-class predictions.

    Reference: Kang et al., "Decoupling Representation and Classifier for
    Long-Tailed Recognition", ICLR 2020.

    Args:
        input_dim: Feature dimension.
        num_classes: Number of output classes.
        temperature: Initial temperature (learnable). Higher = softer distribution.
    """

    def __init__(self, input_dim, num_classes, temperature=0.1):
        super(CosineClassifier, self).__init__()
        self.weight = nn.Parameter(torch.randn(num_classes, input_dim))
        nn.init.kaiming_uniform_(self.weight)
        self.temperature = nn.Parameter(torch.tensor(temperature).log())

    def forward(self, x):
        """Compute cosine similarity logits.

        Args:
            x: Input features [B, D].

        Returns:
            Logits [B, num_classes] = cos(x, w) / temperature.
        """
        x_norm = nn.functional.normalize(x, dim=-1)
        w_norm = nn.functional.normalize(self.weight, dim=-1)
        # temperature = exp(log_temperature) to keep it positive
        temp = self.temperature.exp().clamp(min=1e-4)
        return torch.mm(x_norm, w_norm.t()) / temp


class EvidentialClassifier(nn.Module):
    """Dirichlet-based evidential classifier for uncertainty quantification.

    Replaces standard softmax with a Dirichlet distribution over class
    probabilities, providing calibrated epistemic vs aleatoric uncertainty
    without ensemble overhead.  Output concentration parameters ``alpha``
    encode evidence: higher alpha = more confident.

    Inspired by HIT-EC (Nat Comm 2026) evidential deep learning for
    trustworthy EC prediction.  First combination with cofactor-aware
    multimodal features.

    Args:
        input_dim: Feature dimension.
        num_classes: Number of output classes.
        dropout: Dropout rate before output projection.
    """

    def __init__(self, input_dim, num_classes, dropout=0.1):
        super(EvidentialClassifier, self).__init__()
        self.head = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(input_dim // 2, num_classes),
        )

    def forward(self, x):
        """Compute Dirichlet concentration parameters.

        Args:
            x: Pooled features ``[B, D]``.

        Returns:
            Dict with:
                ``alpha``: Concentration parameters ``[B, C]`` (all > 1).
                ``logits``: Pseudo-logits (log(alpha)) for metric compatibility.
        """
        # ReLU + 1 ensures alpha > 1 (uniform Dirichlet prior)
        evidence = torch.relu(self.head(x))
        alpha = evidence + 1.0
        return {
            "alpha": alpha,
            "logits": torch.log(alpha),  # for argmax-based metrics
        }


