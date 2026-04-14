import torch
import torch.nn as nn

from enzymeforge.models.components import (
    GearNet,
    AttentionPooling,
    CrossAttentionBlock,
    CofactorCrossAttention,
    CofactorAwarePooling,
    SparseCofactorEncoder,
    HierarchicalECHead,
    AutoregressiveECHead,
    CosineClassifier,
    EvidentialClassifier,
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
        "classifier_dropout": 0.2,
        "hierarchical_head": False,
        "cofactor_dropout": 0.0,
        "mixup_alpha": 0.2,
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
        "hierarchical_head": False,
        "cofactor_dropout": 0.3,
        "cosine_classifier": True,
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
        "sparse_cofactor": True,
        "hierarchical_head": True,
        "cofactor_dropout": 0.2,
        "cofactor_cross_attention": "cross_attention",
        "cofactor_aware_pooling": True,
        "mixup_alpha": 0.2,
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
        "hierarchical_head": False,
        "cofactor_dropout": 0.0,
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
        "hierarchical_head": False,
        "cofactor_dropout": 0.2,
        "cofactor_cross_attention": "cross_attention",
        "cofactor_aware_pooling": True,
    },
}

# Suffix ``_ar`` can be appended to any variant name to enable the
# MAPred-style autoregressive cascaded head.  For example,
# ``"enzymeforge_v3_crossattn_ar"`` uses the v3_crossattn backbone
# with autoregressive EC prediction (L1→L2|L1→L3|L2→L4|L3).


def _resolve_variant(name):
    """Resolve a variant name, stripping the ``_ar`` suffix if present.

    Returns ``(preset_dict, is_autoregressive)``.
    """
    if name in VARIANT_PRESETS:
        preset = dict(VARIANT_PRESETS[name])  # shallow copy
        return preset, preset.get("autoregressive_head", False)

    if name.endswith("_ar"):
        base = name[:-3]
        if base in VARIANT_PRESETS:
            preset = dict(VARIANT_PRESETS[base])
            # Override heads: disable flat/hierarchical/cosine, enable AR
            preset["autoregressive_head"] = True
            preset["hierarchical_head"] = False
            preset.pop("cosine_classifier", None)
            return preset, True

    raise ValueError(
        f"Unknown variant '{name}'. "
        f"Choose from: {list(VARIANT_PRESETS.keys())} "
        f"(append '_ar' for autoregressive, e.g. 'enzymeforge_ar')"
    )


class EnzymeForgePredictor(nn.Module):
    """EC number predictor with configurable architecture variants.

    Supports configurations via the ``variant`` parameter:
        - ``"baseline"``: ESM-GearNet equivalent (no cofactor, concat BridgeNet,
          1-step GearNet, embed_dim=256).
        - ``"enzymeforge"``: Baseline + cofactor_proj (+5K params only).
        - ``"enzymeforge_v3_crossattn"``: + CofactorCrossAttention + CofactorAwarePooling.
        - ``"enzymeforge_v4"``: SparseCofactorEncoder + HierarchicalECHead + mixup.
        - ``"seq_only"``: Sequence embeddings only (no structure, no cofactor).
        - ``"mechsplit_robust"``: Seq + cofactor only, no structure.

    Args:
        input_dim: Dimension of sequence embeddings.
        cofactor_dim: Dimension of per-residue cofactor feature vectors.
        num_ec_classes: Number of EC classification targets.
        variant: One of the preset names, or None for explicit parameters.
        embed_dim: Internal embedding dimension (ignored if variant is set).
        num_heads: Attention heads (ignored if variant is set).
        gearnet_steps: GearNet message passing rounds (ignored if variant is set).
        bridge_type: "concat" or "gated" (ignored if variant is set).
        use_cofactor: Whether to include cofactor branch (ignored if variant is set).
        bridge_dropout: Dropout in BridgeNet (ignored if variant is set).
        classifier_dropout: Dropout in classifier head (ignored if variant is set).
        sparse_cofactor: Use SparseCofactorEncoder instead of Linear.
        hierarchical_head: Use HierarchicalECHead instead of flat classifier.
        cofactor_dropout: Probability of zeroing cofactor features during training.
        cofactor_cross_attention: "none" or "cross_attention".
        cofactor_aware_pooling: Use CofactorAwarePooling instead of masked mean.
        ec_level_sizes: EC hierarchy level sizes for hierarchical head.
        embed_noise_std: Gaussian noise std added to embeddings during training (0=off).
        crossattn_dropout: Explicit dropout for CrossAttentionBlock (None=PyTorch default).
        use_skip_gate: Gate the skip connection with a learned scalar.
    """

    def __init__(self, input_dim=1152, cofactor_dim=21, num_ec_classes=7,
                 variant=None, embed_dim=256, num_heads=4, gearnet_steps=1,
                 bridge_type="concat", use_cofactor=True,
                 bridge_dropout=0.2, classifier_dropout=0.1,
                 sparse_cofactor=False,
                 hierarchical_head=False, cofactor_dropout=0.0,
                 cofactor_cross_attention="none", cofactor_aware_pooling=False,
                 ec_level_sizes=None, mixup_alpha=0.0,
                 use_structure=True, cosine_classifier=False,
                 autoregressive_head=False, ec_tree=None,
                 embed_noise_std=0.0, crossattn_dropout=None,
                 use_skip_gate=False, evidential_head=False):
        super(EnzymeForgePredictor, self).__init__()

        # Apply variant preset if specified
        if variant is not None:
            preset, autoregressive_head = _resolve_variant(variant)
            embed_dim = preset["embed_dim"]
            num_heads = preset["num_heads"]
            gearnet_steps = preset["gearnet_steps"]
            bridge_type = preset["bridge_type"]
            use_cofactor = preset["use_cofactor"]
            bridge_dropout = preset["bridge_dropout"]
            classifier_dropout = preset["classifier_dropout"]
            sparse_cofactor = preset.get("sparse_cofactor", False)
            cofactor_dropout = preset.get("cofactor_dropout", 0.0)
            hierarchical_head = preset.get("hierarchical_head", False)
            cofactor_cross_attention = preset.get("cofactor_cross_attention", "none")
            cofactor_aware_pooling = preset.get("cofactor_aware_pooling", False)
            mixup_alpha = preset.get("mixup_alpha", 0.0)
            use_structure = preset.get("use_structure", True)
            cosine_classifier = preset.get("cosine_classifier", False)
            embed_noise_std = preset.get("embed_noise_std", embed_noise_std)
            crossattn_dropout = preset.get("crossattn_dropout", crossattn_dropout)
            use_skip_gate = preset.get("use_skip_gate", use_skip_gate)
            evidential_head = preset.get("evidential_head", evidential_head)

        self.use_cofactor = use_cofactor
        self.use_structure = use_structure
        self.embed_dim = embed_dim
        self.cofactor_dropout_p = cofactor_dropout
        self.use_sparse_cofactor = sparse_cofactor
        self.use_hierarchical_head = hierarchical_head
        self.use_autoregressive_head = autoregressive_head
        self.cofactor_cross_attention_type = cofactor_cross_attention
        self.use_cofactor_aware_pooling = cofactor_aware_pooling
        self.mixup_alpha = mixup_alpha
        self.embed_noise_std = embed_noise_std
        self.use_skip_gate = use_skip_gate

        # Determine number of active branches for BridgeNet
        num_branches = sum([True, use_structure, use_cofactor])
        num_branches = max(num_branches, 1)  # at least 1

        # Sequence embedding projection
        self.embedding_proj = nn.Linear(input_dim, embed_dim)

        # Structure projection
        self.structure_proj = nn.Linear(15, embed_dim)

        # Cofactor encoding (v4: sparse, default: linear projection)
        if use_cofactor:
            if sparse_cofactor:
                self.cofactor_encoder = SparseCofactorEncoder(
                    num_types=cofactor_dim,
                    type_embed_dim=32,
                    output_dim=embed_dim,
                )
                self.cofactor_proj = None
            else:
                self.cofactor_encoder = None
                self.cofactor_proj = nn.Linear(cofactor_dim, embed_dim)
        else:
            self.cofactor_encoder = None
            self.cofactor_proj = None

        # GearNet message passing on structure
        self.gearnet = GearNet(embed_dim, embed_dim, num_steps=gearnet_steps)

        # BridgeNet fusion
        if bridge_type == "gated":
            self.bridgenet = BridgeNetGated(
                embed_dim, embed_dim, num_branches=num_branches,
                dropout=bridge_dropout,
            )
        else:
            self.bridgenet = BridgeNetConcat(
                embed_dim, embed_dim, num_branches=num_branches,
                dropout=bridge_dropout,
            )

        self.cross_attention = CrossAttentionBlock(embed_dim, num_heads, dropout=crossattn_dropout)

        # Cofactor cross-attention
        if use_cofactor and cofactor_cross_attention == "cross_attention":
            self.cofactor_cross_attn = CofactorCrossAttention(
                embed_dim, num_heads=num_heads, dropout=0.1, num_layers=1,
            )
        else:
            self.cofactor_cross_attn = None

        # Attention pooling (replaces mean pooling to prevent feature collapse)
        self.attention_pooling = AttentionPooling(
            embed_dim, num_heads=num_heads, dropout=classifier_dropout,
        )

        # Skip projection: pool raw embeddings FIRST (preserves diversity),
        # then project to embed_dim. Order matters: mean(proj(x)) collapses,
        # but proj(mean(x)) preserves pre-trained signal.
        self.skip_proj = nn.Linear(input_dim, embed_dim)
        if use_skip_gate:
            self.skip_gate = nn.Parameter(torch.tensor(0.1))
        else:
            self.skip_gate = None

        # Cofactor-aware pooling: attention-weighted by cofactor context
        if use_cofactor and cofactor_aware_pooling:
            self.cofactor_pooling = CofactorAwarePooling(embed_dim)
        else:
            self.cofactor_pooling = None

        # Classification head (autoregressive, hierarchical, evidential, cosine, or flat)
        self.autoregressive_head_module = None
        self.evidential_head_module = None
        if autoregressive_head and ec_tree is not None and ec_level_sizes is not None:
            self.ec_classifier = None
            self.hierarchical_head = None
            self.autoregressive_head_module = AutoregressiveECHead(
                input_dim=embed_dim,
                ec_level_sizes=ec_level_sizes,
                ec_tree=ec_tree,
                dropout=classifier_dropout,
            )
        elif evidential_head:
            self.ec_classifier = None
            self.hierarchical_head = None
            self.cosine_head = None
            self.evidential_head_module = EvidentialClassifier(
                input_dim=embed_dim,
                num_classes=num_ec_classes,
                dropout=classifier_dropout,
            )
        elif hierarchical_head and ec_level_sizes is not None:
            self.ec_classifier = None
            self.hierarchical_head = HierarchicalECHead(
                input_dim=embed_dim,
                ec_level_sizes=ec_level_sizes,
                dropout=classifier_dropout,
            )
        elif cosine_classifier:
            self.hierarchical_head = None
            # Project to hidden dim, then cosine similarity classifier
            # (Kang et al., ICLR 2020: decouple representation from classifier)
            self.ec_classifier = nn.Sequential(
                nn.Linear(embed_dim, embed_dim // 2),
                nn.ReLU(),
                nn.Dropout(classifier_dropout),
            )
            self.cosine_head = CosineClassifier(
                embed_dim // 2, num_ec_classes, temperature=0.05,
            )
        else:
            self.hierarchical_head = None
            self.cosine_head = None
            self.ec_classifier = nn.Sequential(
                nn.Linear(embed_dim, embed_dim // 2),
                nn.ReLU(),
                nn.Dropout(classifier_dropout),
                nn.Linear(embed_dim // 2, num_ec_classes),
            )

    def forward(self, embeddings, structure_feats, adj_matrix, cofactor_feats,
                mask=None, return_features=False, target_ec=None):
        """Forward pass producing EC class logits.

        Args:
            embeddings: Sequence embeddings [B, L, input_dim].
            structure_feats: 3D coordinates [B, L, 5, 3].
            adj_matrix: Residue adjacency matrix [B, L, L].
            cofactor_feats: Per-residue cofactor features [B, L, cofactor_dim].
            mask: Boolean padding mask [B, L], True for real residues.
            target_ec: Ground-truth EC class indices [B] for teacher forcing
                in autoregressive mode.  None → autoregressive inference.

        Returns:
            EC class logits [B, num_ec_classes] (flat head), or
            dict of level logits (hierarchical / autoregressive head).
        """
        B, L, _ = embeddings.shape
        struct_flat = structure_feats.reshape(B, L, -1)  # [B, L, 15]

        # Embedding noise (feature-space augmentation for deterministic pre-trained embeddings)
        if self.training and self.embed_noise_std > 0:
            embeddings = embeddings + torch.randn_like(embeddings) * self.embed_noise_std

        # Sequence encoding
        x_seq = self.embedding_proj(embeddings)

        # Structure encoding
        x_struct = self.structure_proj(struct_flat) if self.use_structure else None

        # Cofactor encoding with optional dropout
        x_cofactor = None
        if self.use_cofactor:
            if self.use_sparse_cofactor and self.cofactor_encoder is not None:
                x_cofactor = self.cofactor_encoder(cofactor_feats)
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
            gear_feats = self.gearnet(x_struct, adj_matrix)  # [B, L, D]
        else:
            gear_feats = None

        # Fusion: handle ablation variants where some modalities are disabled
        if not self.use_structure and self.use_cofactor:
            # seq + cofactor (mechsplit_robust): 2-branch fusion
            fused = self.bridgenet(x_seq, x_cofactor)
        elif not self.use_structure and not self.use_cofactor:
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

        # Pooling: always use AttentionPooling (cofactor signal already
        # integrated via CofactorCrossAttention above)
        pooled = self.attention_pooling(attn_out, mask=mask)

        # Residual skip: pool RAW pre-trained embeddings FIRST (diverse),
        # then project to embed_dim. This preserves the pre-trained signal
        # that GearNet/BridgeNet/CrossAttention layers wash out at init.
        if mask is not None:
            mask_float = mask.unsqueeze(-1).float()
            raw_pooled = (embeddings * mask_float).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1).float()
        else:
            raw_pooled = embeddings.mean(dim=1)
        skip_feat = self.skip_proj(raw_pooled)
        if self.skip_gate is not None:
            pooled = pooled + torch.sigmoid(self.skip_gate) * skip_feat
        else:
            pooled = pooled + skip_feat

        # Return pooled features for contrastive learning
        if return_features:
            return pooled

        # Classification
        if self.autoregressive_head_module is not None:
            # Caller controls teacher forcing: pass target_ec for loss,
            # omit for autoregressive inference metrics.
            return self.autoregressive_head_module(pooled, target_ec=target_ec)

        if self.evidential_head_module is not None:
            return self.evidential_head_module(pooled)

        if self.hierarchical_head is not None:
            outputs = self.hierarchical_head(pooled)
            logits = outputs.get("logits")
            if logits is not None and (torch.isnan(logits).any() or torch.isinf(logits).any()):
                raise ValueError("Hierarchical logits contain NaNs or Infs")
            return outputs

        features = self.ec_classifier(pooled)
        if hasattr(self, 'cosine_head') and self.cosine_head is not None:
            logits = self.cosine_head(features)
        else:
            logits = features

        if torch.isnan(logits).any() or torch.isinf(logits).any():
            raise ValueError("Logits contain NaNs or Infs")

        return logits
