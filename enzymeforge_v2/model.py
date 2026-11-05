"""EnzymeForge v2 predictor — focused on the ForgeAS active-site modality.

This module defines :class:`EnzymeForgeV2Predictor`, a deliberately
smaller and more focused model than the v1 ``EnzymeForgePredictor``. It
supports the four modalities required for the v2 ablation table in
``docs/forgeas_design.md`` §8:

1. **Sequence embeddings** — ProtTrans / ESM-C / ESM-2 features ``[B, L, input_dim]``
2. **3D structure** — backbone coordinates ``[B, L, 5, 3]`` processed by GearNet
3. **Cofactor features** (optional) — per-residue ``[B, L, cofactor_dim]`` from AlphaFill
4. **Active-site features** — per-residue ``[B, L, active_site_dim]`` from ForgeAS

Any subset of modalities 3 and 4 can be disabled via ``use_cofactor`` /
``use_active_site`` to run the ablation rows (baseline vs cofactor-only
vs active-site-only vs both).

## Why a new class instead of subclassing v1

The v1 ``EnzymeForgePredictor`` has ~200 LOC of constructor logic handling
9+ variants (autoregressive head, evidential head, hierarchical head,
cosine classifier, sparse cofactor encoder, cofactor cross-attention,
skip connections with optional gating, embedding noise, mixup). For v2
we want a single focused architecture that does one thing well — fuse
four modalities and classify EC. Subclassing v1 would drag in all the
variant branches; writing a fresh class is simpler and clearer.

We DO reuse the shared primitives (:class:`GearNet`,
:class:`AttentionPooling`, :class:`CrossAttentionBlock`) via import from
``enzymeforge.models.components``, so there is no code duplication of
the core building blocks.

## Default config

Defaults mirror the ``enzymeforge`` variant from v1's ``VARIANT_PRESETS``
(1-step GearNet, 4 attention heads, concat BridgeNet, 0.1 classifier
dropout) plus the ForgeAS ``active_site_dim=130`` from M6.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from enzymeforge.models.components import (
    AttentionPooling,
    AutoregressiveECHead,
    CrossAttentionBlock,
    EvidentialClassifier,
    GearNet,
)
from enzymeforge_v2.bridgenet_quad import BridgeNetQuadConcat, BridgeNetQuadGated


# Default active-site feature dimension — matches ForgeAS §4.8 / M6 FEATURE_WIDTH.
DEFAULT_ACTIVE_SITE_DIM = 130
DEFAULT_COFACTOR_DIM = 21


class EnzymeForgeV2Predictor(nn.Module):
    """Four-modality EC number predictor with a ForgeAS active-site branch.

    Parameters
    ----------
    input_dim : int
        Sequence embedding dimension (1024 for ProtTrans, 1152 for ESM-C,
        1280 for ESM-2 650M).
    cofactor_dim : int
        Per-residue cofactor feature dimension. Default 21 (AlphaFill).
    active_site_dim : int
        Per-residue ForgeAS feature dimension. Default 130.
    num_ec_classes : int
        Number of EC classes (output logits).
    embed_dim : int
        Common hidden dimension for all branches + fusion + pooling. Default 256.
    num_heads : int
        Number of attention heads in the cross-attention and pooling. Default 4.
    gearnet_steps : int
        Number of GearNet message-passing rounds. Default 1 (matches v1 baseline).
    bridge_type : {"concat", "gated"}
        BridgeNet fusion variant. Default "concat".
    bridge_dropout : float
        Dropout inside the fusion MLP. Default 0.2.
    classifier_dropout : float
        Dropout in the final classifier head. Default 0.1.
    use_cofactor : bool
        Include the cofactor modality. Default True (v2 ablation row with both).
    use_active_site : bool
        Include the active-site modality. Default True (v2 main config).
    """

    def __init__(
        self,
        *,
        input_dim: int = 1280,
        cofactor_dim: int = DEFAULT_COFACTOR_DIM,
        active_site_dim: int = DEFAULT_ACTIVE_SITE_DIM,
        num_ec_classes: int = 7,
        embed_dim: int = 256,
        num_heads: int = 4,
        gearnet_steps: int = 1,
        bridge_type: str = "concat",
        bridge_dropout: float = 0.2,
        classifier_dropout: float = 0.1,
        use_cofactor: bool = True,
        use_active_site: bool = True,
        use_structure: bool = True,
        autoregressive_head: bool = False,
        use_edl: bool = False,
        ec_tree: Optional[dict] = None,
        ec_level_sizes: Optional[tuple] = None,
    ) -> None:
        super().__init__()

        if not use_cofactor and not use_active_site and use_structure:
            # The seq+struct-only baseline doesn't need v2; rely on v1's
            # ``baseline`` variant instead. Fail loudly rather than building
            # a degenerate model.
            raise ValueError(
                "EnzymeForgeV2Predictor requires at least one of "
                "use_cofactor / use_active_site to be True. "
                "For the seq+struct-only baseline, use v1's `baseline` variant."
            )

        self.input_dim = input_dim
        self.cofactor_dim = cofactor_dim
        self.active_site_dim = active_site_dim
        self.embed_dim = embed_dim
        self.num_ec_classes = num_ec_classes
        self.use_cofactor = use_cofactor
        self.use_active_site = use_active_site
        # use_structure=False drops the GearNet/backbone branch (sequence-only
        # control for the J-BHI review). The default keeps module creation
        # order, and therefore the RNG stream, identical to earlier runs.
        self.use_structure = use_structure

        # --- Per-modality projections into the common hidden dim ---
        self.embedding_proj = nn.Linear(input_dim, embed_dim)
        self.structure_proj: Optional[nn.Linear] = (
            nn.Linear(5 * 3, embed_dim) if use_structure else None
        )  # 5 backbone atoms × 3 coords
        self.cofactor_proj: Optional[nn.Linear] = (
            nn.Linear(cofactor_dim, embed_dim) if use_cofactor else None
        )

        # Active-site projection: split scalar channels (prob + uncertainty)
        # from the 128-d embedding to avoid the magnitude imbalance a shared
        # linear would impose.  Measured on the shipped caches the embedding
        # carries ~19x the per-residue L2 norm of the two scalars (the
        # embedding is unit-norm, the scalars average 0.053); see
        # reports/magnitude_ratio/.  The "75:1" this comment used to quote
        # matches no measurement.
        # NB when active_site_dim == 2 (the FA(sc) rows) _as_embed_dim is 0, so
        # active_site_embed_proj is a zero-input Linear contributing only its
        # bias.  That is deliberate, not a bug.
        if use_active_site:
            self._as_scalar_dim = 2  # col 0: catalytic prob, col 1: MC uncertainty
            self._as_embed_dim = active_site_dim - 2  # cols 2:130, unit-norm 128-d
            self.active_site_scalar_proj = nn.Linear(self._as_scalar_dim, embed_dim)
            self.active_site_embed_proj = nn.Linear(self._as_embed_dim, embed_dim)
        else:
            self.active_site_scalar_proj = None
            self.active_site_embed_proj = None

        # Per-branch LayerNorm applied *after* projection, *before* fusion.
        # Equalizes activation magnitudes across modalities (seq ~0.16 std,
        # cofactor ~0.25 std, active-site ~0.10 std without this).
        self.seq_norm = nn.LayerNorm(embed_dim)
        self.struct_norm: Optional[nn.Module] = (
            nn.LayerNorm(embed_dim) if use_structure else None
        )
        self.cofactor_norm: Optional[nn.Module] = (
            nn.LayerNorm(embed_dim) if use_cofactor else None
        )
        self.active_site_norm: Optional[nn.Module] = (
            nn.LayerNorm(embed_dim) if use_active_site else None
        )

        # --- Structure encoder (GearNet, reused from v1) ---
        self.gearnet: Optional[nn.Module] = (
            GearNet(
                input_dim=embed_dim,
                hidden_dim=embed_dim,
                num_steps=gearnet_steps,
            )
            if use_structure
            else None
        )

        # --- N-branch BridgeNet fusion ---
        num_branches = 2 if use_structure else 1  # seq (+ struct via gearnet)
        if use_cofactor:
            num_branches += 1
        if use_active_site:
            num_branches += 1
        self.num_branches = num_branches

        if bridge_type == "concat":
            self.bridgenet: nn.Module = BridgeNetQuadConcat(
                hidden_dim=embed_dim,
                num_branches=num_branches,
                dropout=bridge_dropout,
            )
        elif bridge_type == "gated":
            self.bridgenet = BridgeNetQuadGated(
                hidden_dim=embed_dim,
                num_branches=num_branches,
                dropout=bridge_dropout,
            )
        else:
            raise ValueError(
                f"bridge_type must be 'concat' or 'gated', got {bridge_type!r}"
            )

        # --- Cross-attention + pooling (reused from v1) ---
        # v1's committed ``CrossAttentionBlock`` takes only ``(embed_dim, num_heads)``;
        # dropout is baked in via the TransformerEncoderLayer default. Do not pass
        # a ``dropout`` kwarg here — it exists only in uncommitted local v1 edits.
        self.cross_attention = CrossAttentionBlock(embed_dim, num_heads)
        self.attention_pooling = AttentionPooling(
            embed_dim, num_heads, dropout=0.1
        )

        # --- EC classifier head ---
        self.autoregressive_head = autoregressive_head
        self.use_edl = use_edl
        if autoregressive_head:
            if ec_tree is None or ec_level_sizes is None:
                raise ValueError(
                    "autoregressive_head=True requires ec_tree and ec_level_sizes"
                )
            self.ar_head = AutoregressiveECHead(
                input_dim=embed_dim,
                ec_level_sizes=ec_level_sizes,
                ec_tree=ec_tree,
                dropout=classifier_dropout,
            )
            self.ec_classifier = None
        elif use_edl:
            self.ar_head = None
            self.ec_classifier = EvidentialClassifier(
                input_dim=embed_dim,
                num_classes=num_ec_classes,
                dropout=classifier_dropout,
            )
        else:
            self.ar_head = None
            self.ec_classifier = nn.Sequential(
                nn.Linear(embed_dim, embed_dim),
                nn.ReLU(),
                nn.Dropout(classifier_dropout),
                nn.Linear(embed_dim, num_ec_classes),
            )

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        embeddings: torch.Tensor,
        structure_feats: torch.Tensor,
        adj_matrix: torch.Tensor,
        cofactor_feats: Optional[torch.Tensor] = None,
        active_site_feats: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        return_features: bool = False,
        return_both: bool = False,
        return_attention: bool = False,
        target_ec: Optional[torch.Tensor] = None,
    ) -> torch.Tensor | dict | tuple:
        """Produce EC class logits.

        Parameters
        ----------
        embeddings : Tensor ``[B, L, input_dim]``
            Sequence embeddings.
        structure_feats : Tensor ``[B, L, 5, 3]``
            Backbone coordinates.
        adj_matrix : Tensor ``[B, L, L]``
            Residue-residue adjacency for GearNet.
        cofactor_feats : Tensor ``[B, L, cofactor_dim]`` or None
            Optional AlphaFill cofactor features. Required if
            ``use_cofactor=True``.
        active_site_feats : Tensor ``[B, L, active_site_dim]`` or None
            ForgeAS per-residue features. Required if
            ``use_active_site=True``.
        mask : Tensor ``[B, L]`` bool or None
            Padding mask (True = real residue). Passed to cross-attention
            and pooling.

        Returns
        -------
        Tensor ``[B, num_ec_classes]`` — EC class logits.
        """
        B, L, _ = embeddings.shape

        if self.use_cofactor and cofactor_feats is None:
            raise ValueError(
                "cofactor_feats is required when use_cofactor=True"
            )
        if self.use_active_site and active_site_feats is None:
            raise ValueError(
                "active_site_feats is required when use_active_site=True"
            )

        # --- Sequence branch ---
        x_seq = self.seq_norm(self.embedding_proj(embeddings))   # [B, L, embed_dim]

        # --- Structure branch: flatten 5 × 3 → 15, project, then GearNet ---
        branches: list[torch.Tensor] = [x_seq]
        if self.use_structure:
            struct_flat = structure_feats.reshape(B, L, -1)      # [B, L, 15]
            x_struct = self.structure_proj(struct_flat)          # [B, L, embed_dim]
            x_struct = self.struct_norm(self.gearnet(x_struct, adj_matrix))
            branches.append(x_struct)

        # --- Optional cofactor branch ---
        if self.use_cofactor:
            x_cofactor = self.cofactor_norm(
                self.cofactor_proj(cofactor_feats)
            )                                                    # [B, L, embed_dim]
            branches.append(x_cofactor)

        # --- Optional active-site branch (split scalar + embedding) ---
        if self.use_active_site:
            as_scalar = active_site_feats[..., :2]               # [B, L, 2]
            as_embed = active_site_feats[..., 2:]                # [B, L, 128]
            x_active = (
                self.active_site_scalar_proj(as_scalar)
                + self.active_site_embed_proj(as_embed)
            )                                                    # [B, L, embed_dim]
            x_active = self.active_site_norm(x_active)
            branches.append(x_active)

        # --- N-branch fusion ---
        gate_weights = None
        if return_attention and isinstance(self.bridgenet, BridgeNetQuadGated):
            fused, gate_weights = self.bridgenet(branches, return_gates=True)
        else:
            fused = self.bridgenet(branches)                     # [B, L, embed_dim]

        # --- Cross-attention over the fused representation ---
        attn_out = self.cross_attention(fused, mask=mask)        # [B, L, embed_dim]

        # --- Attention pooling to a per-protein vector ---
        pool_attn_weights = None
        if return_attention:
            pooled, pool_attn_weights = self.attention_pooling(
                attn_out, mask=mask, return_attention=True,
            )
        else:
            pooled = self.attention_pooling(attn_out, mask=mask)  # [B, embed_dim]

        # --- Return pooled features only (for contrastive loss etc.) ---
        if return_features:
            return pooled

        # --- Classifier head ---
        if self.autoregressive_head:
            output = self.ar_head(pooled, target_ec=target_ec)
        else:
            output = self.ec_classifier(pooled)                  # [B, num_ec_classes]

        if return_attention:
            attn_info = {
                "pool_attn": pool_attn_weights,  # [B, 1, L] or None
                "gate_weights": gate_weights,     # [B, L, N] or None (concat has no gates)
            }
            if return_both:
                return output, pooled, attn_info
            return output, attn_info

        if return_both:
            return output, pooled
        return output

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    def num_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
