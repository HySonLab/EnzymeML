import torch
import torch.nn as nn

from enzymeforge.models.components import (
    GearNet,
    CofactorAwareGearNet,
    CrossAttentionBlock,
    CofactorCrossAttention,
    CofactorFiLM,
    CofactorAwarePooling,
    EnrichedCofactorEncoder,
    SparseCofactorEncoder,
    HierarchicalECHead,
    BinaryCofactorEncoder,
    PhyloContrastivePretrainer,
)


class BridgeNetConcat(nn.Module):
    """Standard concat-MLP fusion (matches proposal Section 4.6).

    Projects each modality, concatenates, and passes through MLP.

    Args:
        input_dim: Input feature dimension for each modality.
        hidden_dim: Output hidden dimension.
        num_branches: Number of modalities to fuse (2 or 3).
        dropout: Dropout rate in fusion MLP.
    """

    def __init__(self, input_dim, hidden_dim, num_branches=3, dropout=0.2):
        super(BridgeNetConcat, self).__init__()
        self.proj_seq = nn.Linear(input_dim, hidden_dim)
        self.proj_struct = nn.Linear(input_dim, hidden_dim)
        self.proj_cofactor = nn.Linear(input_dim, hidden_dim) if num_branches == 3 else None
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * num_branches, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

    def forward(self, seq_feat, struct_feat, cofactor_feat=None):
        s = self.proj_seq(seq_feat)
        g = self.proj_struct(struct_feat)
        if self.proj_cofactor is not None and cofactor_feat is not None:
            c = self.proj_cofactor(cofactor_feat)
            concatenated = torch.cat([s, g, c], dim=-1)
        else:
            concatenated = torch.cat([s, g], dim=-1)
        return self.fusion(concatenated)


class BridgeNetGated(nn.Module):
    """Gated fusion: learns per-modality importance weights via softmax gating.

    Args:
        input_dim: Input feature dimension for each modality.
        hidden_dim: Output hidden dimension.
        num_branches: Number of modalities to fuse (2 or 3).
        dropout: Dropout rate in output projection.
    """

    def __init__(self, input_dim, hidden_dim, num_branches=3, dropout=0.2):
        super(BridgeNetGated, self).__init__()
        self.num_branches = num_branches
        self.proj_seq = nn.Linear(input_dim, hidden_dim)
        self.proj_struct = nn.Linear(input_dim, hidden_dim)
        self.proj_cofactor = nn.Linear(input_dim, hidden_dim) if num_branches == 3 else None
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * num_branches, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_branches),
        )
        self.out_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, seq_feat, struct_feat, cofactor_feat=None):
        s = self.proj_seq(seq_feat)
        g = self.proj_struct(struct_feat)

        if self.proj_cofactor is not None and cofactor_feat is not None:
            c = self.proj_cofactor(cofactor_feat)
            concatenated = torch.cat([s, g, c], dim=-1)
            weights = torch.softmax(self.gate(concatenated), dim=-1)
            fused = (weights[..., 0:1] * s +
                     weights[..., 1:2] * g +
                     weights[..., 2:3] * c)
        else:
            concatenated = torch.cat([s, g], dim=-1)
            weights = torch.softmax(self.gate(concatenated), dim=-1)
            fused = (weights[..., 0:1] * s +
                     weights[..., 1:2] * g)

        return self.norm(self.out_proj(fused))


class BridgeNetTwoStage(nn.Module):
    """Two-stage fusion: (structure + cofactor) first, then + sequence.

    Addresses Issue #7: cofactor features are structurally grounded,
    so fusing them with structure first creates a better representation
    before combining with sequence.

    Args:
        input_dim: Input feature dimension for each modality.
        hidden_dim: Output hidden dimension.
        dropout: Dropout rate.
    """

    def __init__(self, input_dim, hidden_dim, dropout=0.2):
        super(BridgeNetTwoStage, self).__init__()
        # Stage 1: structure + cofactor
        self.stage1 = nn.Sequential(
            nn.Linear(input_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_dim),
        )
        # Stage 2: stage1_output + sequence
        self.stage2 = nn.Sequential(
            nn.Linear(hidden_dim + input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, seq_feat, struct_feat, cofactor_feat=None):
        if cofactor_feat is not None:
            struct_cof = torch.cat([struct_feat, cofactor_feat], dim=-1)
        else:
            struct_cof = torch.cat([struct_feat,
                                    torch.zeros_like(struct_feat)], dim=-1)
        stage1_out = self.stage1(struct_cof)
        combined = torch.cat([stage1_out, seq_feat], dim=-1)
        return self.stage2(combined)


# Variant presets matching paper requirements
VARIANT_PRESETS = {
    # Proposal Section 4: controlled baseline (ESM-GearNet equivalent)
    "baseline": {
        "embed_dim": 256,
        "num_heads": 4,
        "gearnet_steps": 1,
        "bridge_type": "concat",
        "use_cofactor": False,
        "bridge_dropout": 0.2,
        "classifier_dropout": 0.1,
        "enriched_cofactor": False,
        "cofactor_aware_gearnet": False,
        "hierarchical_head": False,
        "cofactor_dropout": 0.0,
    },
    # Proposal Section 4: EnzymeForge (baseline + cofactor only)
    "enzymeforge": {
        "embed_dim": 256,
        "num_heads": 4,
        "gearnet_steps": 1,
        "bridge_type": "concat",
        "use_cofactor": True,
        "bridge_dropout": 0.2,
        "classifier_dropout": 0.1,
        "enriched_cofactor": False,
        "cofactor_aware_gearnet": False,
        "hierarchical_head": False,
        "cofactor_dropout": 0.3,
    },
    # Autoresearch best: all enhancements (for ablation studies)
    "enhanced": {
        "embed_dim": 384,
        "num_heads": 6,
        "gearnet_steps": 3,
        "bridge_type": "gated",
        "use_cofactor": True,
        "bridge_dropout": 0.2,
        "classifier_dropout": 0.1,
        "enriched_cofactor": False,
        "cofactor_aware_gearnet": False,
        "hierarchical_head": False,
        "cofactor_dropout": 0.0,
    },
    # v2: EnzymeForge with enriched cofactor encoding (Issue #4)
    "enzymeforge_v2": {
        "embed_dim": 256,
        "num_heads": 4,
        "gearnet_steps": 1,
        "bridge_type": "gated",
        "use_cofactor": True,
        "bridge_dropout": 0.2,
        "classifier_dropout": 0.1,
        "enriched_cofactor": True,
        "cofactor_aware_gearnet": False,
        "hierarchical_head": False,
        "cofactor_dropout": 0.3,
    },
    # v2 full: all review panel recommendations
    "enzymeforge_v2_full": {
        "embed_dim": 256,
        "num_heads": 4,
        "gearnet_steps": 2,
        "bridge_type": "two_stage",
        "use_cofactor": True,
        "bridge_dropout": 0.2,
        "classifier_dropout": 0.1,
        "enriched_cofactor": True,
        "cofactor_aware_gearnet": True,
        "hierarchical_head": True,
        "cofactor_dropout": 0.3,
        "cofactor_cross_attention": "none",
        "cofactor_aware_pooling": False,
    },
    # v3: cross-attention (review panel critical recommendation)
    # True cross-attention between protein tokens and cofactor embeddings.
    # This is the KEY differentiator over ESM-GearNet: without it, the
    # model is just ESM-GearNet + an appended feature vector.
    "enzymeforge_v3_crossattn": {
        "embed_dim": 256,
        "num_heads": 4,
        "gearnet_steps": 1,
        "bridge_type": "gated",
        "use_cofactor": True,
        "bridge_dropout": 0.2,
        "classifier_dropout": 0.1,
        "enriched_cofactor": False,
        "cofactor_aware_gearnet": False,
        "hierarchical_head": False,
        "cofactor_dropout": 0.3,
        "cofactor_cross_attention": "cross_attention",
        "cofactor_aware_pooling": True,
    },
    # v3 FiLM: lightweight cofactor modulation alternative
    # If cross-attention is too expensive or doesn't converge,
    # FiLM provides cofactor conditioning at O(L) instead of O(L^2).
    "enzymeforge_v3_film": {
        "embed_dim": 256,
        "num_heads": 4,
        "gearnet_steps": 1,
        "bridge_type": "gated",
        "use_cofactor": True,
        "bridge_dropout": 0.2,
        "classifier_dropout": 0.1,
        "enriched_cofactor": False,
        "cofactor_aware_gearnet": False,
        "hierarchical_head": False,
        "cofactor_dropout": 0.3,
        "cofactor_cross_attention": "film",
        "cofactor_aware_pooling": True,
    },
    # v3 full: all enhancements (target for paper submission)
    "enzymeforge_v3_full": {
        "embed_dim": 256,
        "num_heads": 4,
        "gearnet_steps": 2,
        "bridge_type": "two_stage",
        "use_cofactor": True,
        "bridge_dropout": 0.2,
        "classifier_dropout": 0.1,
        "enriched_cofactor": True,
        "cofactor_aware_gearnet": False,
        "hierarchical_head": False,
        "cofactor_dropout": 0.3,
        "cofactor_cross_attention": "cross_attention",
        "cofactor_aware_pooling": True,
    },
    # v4: sparse cofactor + hierarchical head (data-driven insights)
    # Addresses cofactor paradox (84% sparsity drowning signal),
    # per-type discriminative attention (67x enrichment signals),
    # hierarchical EC prediction (37% singleton classes),
    # and stronger regularization (train/val loss gap).
    "enzymeforge_v4": {
        "embed_dim": 256,
        "num_heads": 4,
        "gearnet_steps": 1,
        "bridge_type": "gated",
        "use_cofactor": True,
        "bridge_dropout": 0.3,
        "classifier_dropout": 0.2,
        "enriched_cofactor": False,
        "sparse_cofactor": True,
        "cofactor_aware_gearnet": False,
        "hierarchical_head": True,
        "cofactor_dropout": 0.2,
        "cofactor_cross_attention": "cross_attention",
        "cofactor_aware_pooling": True,
        "mixup_alpha": 0.2,
    },
    # v4 lite: sparse cofactor + flat head (faster, for ablation)
    "enzymeforge_v4_lite": {
        "embed_dim": 256,
        "num_heads": 4,
        "gearnet_steps": 1,
        "bridge_type": "gated",
        "use_cofactor": True,
        "bridge_dropout": 0.3,
        "classifier_dropout": 0.2,
        "enriched_cofactor": False,
        "sparse_cofactor": True,
        "cofactor_aware_gearnet": False,
        "hierarchical_head": False,
        "cofactor_dropout": 0.2,
        "cofactor_cross_attention": "none",
        "cofactor_aware_pooling": False,
        "mixup_alpha": 0.0,
    },
    # --- Ablation variants ---
    # Sequence-only ablation: ESM-C/ProtTrans embeddings -> classifier (no structure, no cofactor)
    "seq_only": {
        "embed_dim": 256,
        "num_heads": 4,
        "gearnet_steps": 1,
        "bridge_type": "concat",
        "use_cofactor": False,
        "use_structure": False,
        "bridge_dropout": 0.2,
        "classifier_dropout": 0.1,
        "enriched_cofactor": False,
        "cofactor_aware_gearnet": False,
        "hierarchical_head": False,
        "cofactor_dropout": 0.0,
    },
    # Cofactor-only ablation: cofactor features only, no seq or structure
    "cofactor_only": {
        "embed_dim": 256,
        "num_heads": 4,
        "gearnet_steps": 1,
        "bridge_type": "cofactor_only",
        "use_cofactor": True,
        "use_structure": False,
        "use_sequence": False,
        "bridge_dropout": 0.2,
        "classifier_dropout": 0.1,
        "enriched_cofactor": False,
        "cofactor_aware_gearnet": False,
        "hierarchical_head": False,
        "cofactor_dropout": 0.0,
    },
    # Sequence + cofactor ablation: no structure (tests whether 3D adds value)
    "seq_cofactor_only": {
        "embed_dim": 256,
        "num_heads": 4,
        "gearnet_steps": 1,
        "bridge_type": "concat",
        "use_cofactor": True,
        "use_structure": False,
        "bridge_dropout": 0.2,
        "classifier_dropout": 0.1,
        "enriched_cofactor": False,
        "cofactor_aware_gearnet": False,
        "hierarchical_head": False,
        "cofactor_dropout": 0.0,
    },
    # --- AutoResearchClaw-derived variants (rc-20260317 + rc-20260319) ---
    # Binary cofactor: lightweight scalar coverage (rc-20260319 best on standard split)
    "binary_cofactor": {
        "embed_dim": 256,
        "num_heads": 4,
        "gearnet_steps": 1,
        "bridge_type": "gated",
        "use_cofactor": True,
        "use_structure": True,
        "bridge_dropout": 0.2,
        "classifier_dropout": 0.1,
        "enriched_cofactor": False,
        "binary_cofactor": True,
        "cofactor_aware_gearnet": False,
        "hierarchical_head": False,
        "cofactor_dropout": 0.3,
    },
    # MechSplit-robust: seq+cofactor 2-way gated fusion, no structure
    # (rc-20260319 finding: GearNet hurts generalization under mechanism shift,
    #  seq+cofactor no-structure outperformed 3-way on MechSplit 0.378 vs 0.319)
    "mechsplit_robust": {
        "embed_dim": 256,
        "num_heads": 4,
        "gearnet_steps": 1,
        "bridge_type": "gated",
        "use_cofactor": True,
        "use_structure": False,
        "bridge_dropout": 0.2,
        "classifier_dropout": 0.1,
        "enriched_cofactor": False,
        "cofactor_aware_gearnet": False,
        "hierarchical_head": False,
        "cofactor_dropout": 0.2,
        "cofactor_cross_attention": "cross_attention",
        "cofactor_aware_pooling": True,
    },
    # MechSplit-robust with binary cofactor (combines both rc-20260319 findings)
    "mechsplit_robust_binary": {
        "embed_dim": 256,
        "num_heads": 4,
        "gearnet_steps": 1,
        "bridge_type": "gated",
        "use_cofactor": True,
        "use_structure": False,
        "bridge_dropout": 0.2,
        "classifier_dropout": 0.1,
        "enriched_cofactor": False,
        "binary_cofactor": True,
        "cofactor_aware_gearnet": False,
        "hierarchical_head": False,
        "cofactor_dropout": 0.2,
    },
}


class EnzymeForgePredictor(nn.Module):
    """EC number predictor with configurable architecture variants.

    Supports configurations via the ``variant`` parameter:
        - ``"baseline"``: ESM-GearNet equivalent (no cofactor, concat BridgeNet,
          1-step GearNet, embed_dim=256).
        - ``"enzymeforge"``: Baseline + cofactor_proj (+5K params only).
        - ``"enhanced"``: Gated BridgeNet, 3-step GearNet, embed_dim=384.
        - ``"enzymeforge_v2"``: Enriched cofactor encoding + gated fusion +
          cofactor dropout (addresses Issues #4, #5).
        - ``"enzymeforge_v2_full"``: All review panel recommendations including
          cofactor-aware GearNet, two-stage fusion, hierarchical EC head.

    Args:
        input_dim: Dimension of sequence embeddings.
        cofactor_dim: Dimension of per-residue cofactor feature vectors.
        num_ec_classes: Number of EC classification targets.
        variant: One of the preset names, or None for explicit parameters.
        embed_dim: Internal embedding dimension (ignored if variant is set).
        num_heads: Attention heads (ignored if variant is set).
        gearnet_steps: GearNet message passing rounds (ignored if variant is set).
        bridge_type: "concat", "gated", or "two_stage" (ignored if variant is set).
        use_cofactor: Whether to include cofactor branch (ignored if variant is set).
        bridge_dropout: Dropout in BridgeNet (ignored if variant is set).
        classifier_dropout: Dropout in classifier head (ignored if variant is set).
        enriched_cofactor: Use EnrichedCofactorEncoder instead of Linear.
        cofactor_aware_gearnet: Use CofactorAwareGearNet with virtual nodes.
        hierarchical_head: Use HierarchicalECHead instead of flat classifier.
        cofactor_dropout: Probability of zeroing cofactor features during training.
        cofactor_cross_attention: "none", "cross_attention", or "film".
        cofactor_aware_pooling: Use CofactorAwarePooling instead of masked mean.
        ec_level_sizes: EC hierarchy level sizes for hierarchical head.
    """

    def __init__(self, input_dim=1152, cofactor_dim=21, num_ec_classes=7,
                 variant=None, embed_dim=256, num_heads=4, gearnet_steps=1,
                 bridge_type="concat", use_cofactor=True,
                 bridge_dropout=0.2, classifier_dropout=0.1,
                 enriched_cofactor=False, sparse_cofactor=False,
                 binary_cofactor=False,
                 cofactor_aware_gearnet=False,
                 hierarchical_head=False, cofactor_dropout=0.0,
                 cofactor_cross_attention="none", cofactor_aware_pooling=False,
                 ec_level_sizes=None, mixup_alpha=0.0,
                 use_structure=True, use_sequence=True):
        super(EnzymeForgePredictor, self).__init__()

        # Apply variant preset if specified
        if variant is not None:
            if variant not in VARIANT_PRESETS:
                raise ValueError(
                    f"Unknown variant '{variant}'. "
                    f"Choose from: {list(VARIANT_PRESETS.keys())}"
                )
            preset = VARIANT_PRESETS[variant]
            embed_dim = preset["embed_dim"]
            num_heads = preset["num_heads"]
            gearnet_steps = preset["gearnet_steps"]
            bridge_type = preset["bridge_type"]
            use_cofactor = preset["use_cofactor"]
            bridge_dropout = preset["bridge_dropout"]
            classifier_dropout = preset["classifier_dropout"]
            enriched_cofactor = preset.get("enriched_cofactor", False)
            sparse_cofactor = preset.get("sparse_cofactor", False)
            binary_cofactor = preset.get("binary_cofactor", False)
            cofactor_aware_gearnet = preset.get("cofactor_aware_gearnet", False)
            cofactor_dropout = preset.get("cofactor_dropout", 0.0)
            hierarchical_head = preset.get("hierarchical_head", False)
            cofactor_cross_attention = preset.get("cofactor_cross_attention", "none")
            cofactor_aware_pooling = preset.get("cofactor_aware_pooling", False)
            mixup_alpha = preset.get("mixup_alpha", 0.0)
            use_structure = preset.get("use_structure", True)
            use_sequence = preset.get("use_sequence", True)

        self.use_cofactor = use_cofactor
        self.use_structure = use_structure
        self.use_sequence = use_sequence
        self.embed_dim = embed_dim
        self.cofactor_dropout_p = cofactor_dropout
        self.use_enriched_cofactor = enriched_cofactor
        self.use_sparse_cofactor = sparse_cofactor
        self.use_binary_cofactor = binary_cofactor
        self.use_cofactor_aware_gearnet = cofactor_aware_gearnet
        self.use_hierarchical_head = hierarchical_head
        self.cofactor_cross_attention_type = cofactor_cross_attention
        self.use_cofactor_aware_pooling = cofactor_aware_pooling
        self.mixup_alpha = mixup_alpha

        # Determine number of active branches for BridgeNet
        num_branches = sum([use_sequence, use_structure, use_cofactor])
        num_branches = max(num_branches, 1)  # at least 1

        # Sequence embedding projection
        self.embedding_proj = nn.Linear(input_dim, embed_dim)

        # Structure projection
        self.structure_proj = nn.Linear(15, embed_dim)

        # Cofactor encoding (Issue #4: enriched vs legacy, v4: sparse, binary)
        self.binary_cofactor_encoder = None
        if use_cofactor:
            if binary_cofactor:
                self.binary_cofactor_encoder = BinaryCofactorEncoder(
                    cofactor_dim=cofactor_dim,
                    output_dim=embed_dim,
                )
                self.cofactor_encoder = None
                self.cofactor_proj = None
            elif sparse_cofactor:
                self.cofactor_encoder = SparseCofactorEncoder(
                    num_types=cofactor_dim,
                    type_embed_dim=32,
                    output_dim=embed_dim,
                )
                self.cofactor_proj = None
            elif enriched_cofactor:
                self.cofactor_encoder = EnrichedCofactorEncoder(
                    num_cofactor_types=20,
                    num_rbf=16,
                    type_embed_dim=32,
                    output_dim=embed_dim,
                    legacy_input_dim=cofactor_dim,
                )
                self.cofactor_proj = None
            else:
                self.cofactor_encoder = None
                self.cofactor_proj = nn.Linear(cofactor_dim, embed_dim)
        else:
            self.cofactor_encoder = None
            self.cofactor_proj = None

        # GearNet (Issue #6: cofactor-aware variant)
        if cofactor_aware_gearnet and use_cofactor:
            self.gearnet = CofactorAwareGearNet(
                embed_dim, embed_dim, num_steps=gearnet_steps,
            )
        else:
            self.gearnet = GearNet(embed_dim, embed_dim, num_steps=gearnet_steps)

        # BridgeNet fusion (Issue #7: two-stage option)
        if bridge_type == "two_stage":
            self.bridgenet = BridgeNetTwoStage(
                embed_dim, embed_dim, dropout=bridge_dropout,
            )
        elif bridge_type == "gated":
            self.bridgenet = BridgeNetGated(
                embed_dim, embed_dim, num_branches=num_branches,
                dropout=bridge_dropout,
            )
        else:
            self.bridgenet = BridgeNetConcat(
                embed_dim, embed_dim, num_branches=num_branches,
                dropout=bridge_dropout,
            )

        self.cross_attention = CrossAttentionBlock(embed_dim, num_heads)

        # Cofactor cross-attention: true cross-attention or FiLM modulation
        if use_cofactor and cofactor_cross_attention == "cross_attention":
            self.cofactor_cross_attn = CofactorCrossAttention(
                embed_dim, num_heads=num_heads, dropout=0.1, num_layers=1,
            )
        elif use_cofactor and cofactor_cross_attention == "film":
            self.cofactor_cross_attn = CofactorFiLM(embed_dim)
        else:
            self.cofactor_cross_attn = None

        # Cofactor-aware pooling: attention-weighted by cofactor context
        if use_cofactor and cofactor_aware_pooling:
            self.cofactor_pooling = CofactorAwarePooling(embed_dim)
        else:
            self.cofactor_pooling = None

        # Classification head (Issue #8: hierarchical option)
        if hierarchical_head and ec_level_sizes is not None:
            self.ec_classifier = None
            self.hierarchical_head = HierarchicalECHead(
                input_dim=embed_dim,
                ec_level_sizes=ec_level_sizes,
                dropout=classifier_dropout,
            )
        else:
            self.hierarchical_head = None
            self.ec_classifier = nn.Sequential(
                nn.Linear(embed_dim, embed_dim // 2),
                nn.ReLU(),
                nn.Dropout(classifier_dropout),
                nn.Linear(embed_dim // 2, num_ec_classes),
            )

    def forward(self, embeddings, structure_feats, adj_matrix, cofactor_feats,
                mask=None, cofactor_distances=None, cofactor_directions=None,
                cofactor_types=None):
        """Forward pass producing EC class logits.

        Args:
            embeddings: Sequence embeddings [B, L, input_dim].
            structure_feats: 3D coordinates [B, L, 5, 3].
            adj_matrix: Residue adjacency matrix [B, L, L].
            cofactor_feats: Per-residue cofactor features [B, L, cofactor_dim].
            mask: Boolean padding mask [B, L], True for real residues.
            cofactor_distances: Scalar distances [B, L] (enriched encoding).
            cofactor_directions: 3D direction vectors [B, L, 3] (enriched encoding).
            cofactor_types: Integer cofactor type indices [B, L] (enriched encoding).

        Returns:
            EC class logits [B, num_ec_classes] (flat head), or
            dict of level logits (hierarchical head).
        """
        B, L, _ = embeddings.shape
        struct_flat = structure_feats.reshape(B, L, -1)  # [B, L, 15]

        # Sequence encoding
        x_seq = self.embedding_proj(embeddings) if self.use_sequence else None

        # Structure encoding
        x_struct = self.structure_proj(struct_flat) if self.use_structure else None

        # Cofactor encoding with optional dropout (Issue #5)
        x_cofactor = None
        if self.use_cofactor:
            if self.use_binary_cofactor and self.binary_cofactor_encoder is not None:
                x_cofactor = self.binary_cofactor_encoder(cofactor_feats)
            elif self.use_sparse_cofactor and self.cofactor_encoder is not None:
                x_cofactor = self.cofactor_encoder(cofactor_feats)
            elif self.use_enriched_cofactor and self.cofactor_encoder is not None:
                x_cofactor = self.cofactor_encoder(
                    cofactor_feats,
                    cofactor_distances=cofactor_distances,
                    cofactor_directions=cofactor_directions,
                    cofactor_types=cofactor_types,
                )
            elif self.cofactor_proj is not None:
                x_cofactor = self.cofactor_proj(cofactor_feats)

            # Cofactor dropout for robustness to noisy/missing AlphaFill data
            if x_cofactor is not None and self.training and self.cofactor_dropout_p > 0:
                drop_mask = torch.bernoulli(
                    torch.full((B, 1, 1), 1.0 - self.cofactor_dropout_p,
                               device=x_cofactor.device)
                )
                x_cofactor = x_cofactor * drop_mask

        # Structure encoding via GearNet (skip if structure disabled)
        if self.use_structure and x_struct is not None:
            if self.use_cofactor_aware_gearnet and isinstance(self.gearnet, CofactorAwareGearNet):
                ca_coords = structure_feats[:, :, 1, :]  # CA atom coords [B, L, 3]
                gear_feats = self.gearnet(
                    x_struct, adj_matrix,
                    cofactor_feats=x_cofactor,
                    ca_coords=ca_coords,
                )
            else:
                gear_feats = self.gearnet(x_struct, adj_matrix)  # [B, L, D]
        else:
            gear_feats = None

        # Fusion: handle ablation variants where some modalities are disabled
        if not self.use_sequence and not self.use_structure and self.use_cofactor:
            # cofactor_only: bypass BridgeNet, use cofactor directly
            fused = x_cofactor
        elif self.use_sequence and not self.use_structure and self.use_cofactor:
            # seq_cofactor_only: 2-branch concat of seq + cofactor
            fused = self.bridgenet(x_seq, x_cofactor)
        elif self.use_sequence and not self.use_structure and not self.use_cofactor:
            # seq_only: bypass BridgeNet, use sequence directly
            fused = x_seq
        elif self.use_cofactor and x_cofactor is not None:
            fused = self.bridgenet(x_seq, gear_feats, x_cofactor)
        else:
            fused = self.bridgenet(x_seq, gear_feats)

        attn_out = self.cross_attention(fused, mask)  # [B, L, D]

        # Cofactor cross-attention: protein tokens attend to cofactor context
        if self.cofactor_cross_attn is not None and x_cofactor is not None:
            attn_out = self.cofactor_cross_attn(
                attn_out, x_cofactor, mask=mask,
            )

        # Pooling: cofactor-aware attention pooling or masked mean
        if self.cofactor_pooling is not None and x_cofactor is not None:
            pooled = self.cofactor_pooling(attn_out, x_cofactor, mask=mask)
        elif mask is not None:
            mask_float = mask.unsqueeze(-1).float()
            masked_out = attn_out * mask_float
            pooled = masked_out.sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1).float()
        else:
            pooled = attn_out.mean(dim=1)

        # Classification
        if self.hierarchical_head is not None:
            outputs = self.hierarchical_head(pooled)
            # NaN guard on hierarchical output
            logits = outputs.get("logits")
            if logits is not None and (torch.isnan(logits).any() or torch.isinf(logits).any()):
                raise ValueError("Hierarchical logits contain NaNs or Infs")
            return outputs

        logits = self.ec_classifier(pooled)

        if torch.isnan(logits).any() or torch.isinf(logits).any():
            raise ValueError("Logits contain NaNs or Infs")

        return logits


class GatedEnsembleClassifier(nn.Module):
    """Learned gated ensemble blending similarity-based and neural predictions.

    From rc-20260317 ECHOS benchmark: instead of simple averaging, learns a
    per-sample gate that adaptively blends sequence-similarity-based scores
    (e.g., BLAST top-hit transfer) with neural model logits. The gate learns
    when to trust the similarity baseline (for well-represented EC classes)
    vs the neural model (for rare or novel EC classes).

    At inference time, computes:
        output = gate * similarity_probs + (1 - gate) * neural_probs

    where gate is a learned scalar per sample based on the neural model's
    internal representation.

    Args:
        neural_model: A trained EnzymeForgePredictor (or any model returning logits).
        num_ec_classes: Number of EC classes.
        gate_hidden_dim: Hidden dimension in the gating network.
        freeze_neural: If True, freeze neural model weights (default True).
    """

    def __init__(self, neural_model, num_ec_classes, gate_hidden_dim=64,
                 freeze_neural=True):
        super(GatedEnsembleClassifier, self).__init__()
        self.neural_model = neural_model
        self.num_ec_classes = num_ec_classes

        if freeze_neural:
            for param in self.neural_model.parameters():
                param.requires_grad = False

        # Gate network: takes neural logits, outputs a blending scalar
        self.gate = nn.Sequential(
            nn.Linear(num_ec_classes, gate_hidden_dim),
            nn.ReLU(),
            nn.Linear(gate_hidden_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, similarity_logits, embeddings, structure_feats,
                adj_matrix, cofactor_feats, mask=None, **kwargs):
        """Blend similarity-based and neural predictions via learned gate.

        Args:
            similarity_logits: Pre-computed similarity-based scores [B, num_ec_classes].
                These can come from BLAST top-hit transfer, sequence identity
                scoring, or any other non-neural baseline.
            embeddings: Sequence embeddings [B, L, input_dim].
            structure_feats: 3D coordinates [B, L, 5, 3].
            adj_matrix: Adjacency matrix [B, L, L].
            cofactor_feats: Cofactor features [B, L, cofactor_dim].
            mask: Padding mask [B, L].

        Returns:
            Blended logits [B, num_ec_classes].
        """
        # Get neural model predictions
        neural_logits = self.neural_model(
            embeddings, structure_feats, adj_matrix, cofactor_feats,
            mask=mask, **kwargs,
        )

        # Handle hierarchical head output
        if isinstance(neural_logits, dict):
            neural_logits = neural_logits["logits"]

        # Compute gate from neural logits
        gate_val = self.gate(neural_logits.detach())  # [B, 1]

        # Blend probabilities
        neural_probs = torch.softmax(neural_logits, dim=-1)
        sim_probs = torch.softmax(similarity_logits, dim=-1)
        blended_probs = gate_val * sim_probs + (1 - gate_val) * neural_probs

        # Return log-probabilities for compatibility with NLL loss
        return torch.log(blended_probs.clamp(min=1e-8))
