"""V2 EnzymeForge predictor with active site features.

Extends the original EnzymeForgePredictor by adding an active_site_proj
that processes [L, 5] active site features and feeds them through the
existing BridgeNet fusion pathway (replacing or augmenting cofactor features).

Does NOT modify enzymeforge/models/enzymeforge.py.
"""

import torch
import torch.nn as nn

from enzymeforge.models.enzymeforge import (
    EnzymeForgePredictor,
    BridgeNetConcat,
    BridgeNetGated,
    VARIANT_PRESETS,
)
from enzymeforge.models.components import (
    GearNet,
    CrossAttentionBlock,
    CofactorCrossAttention,
    CofactorAwarePooling,
    CosineClassifier,
    AutoregressiveECHead,
)
from enzymeforge.utils.features_extractors import get_adjacency_matrix

ACTIVE_SITE_DIM = 5

# V2 variant presets
V2_VARIANT_PRESETS = {
    # Active site replaces cofactor, same architecture as enzymeforge
    "active_site": {
        "embed_dim": 256,
        "num_heads": 4,
        "gearnet_steps": 1,
        "bridge_type": "concat",
        "use_cofactor": True,
        "bridge_dropout": 0.2,
        "classifier_dropout": 0.1,
        "cofactor_dropout": 0.3,
        # Match v1 `enzymeforge` preset: cosine classifier is required for
        # this to converge with 5106 classes + focal loss + class weights.
        # A flat Linear head gets stuck at chance in the warmup phase.
        "cosine_classifier": True,
    },
    # Active site, no structure (MechSplit-optimized)
    "active_site_mechsplit": {
        "embed_dim": 256,
        "num_heads": 4,
        "gearnet_steps": 1,
        "bridge_type": "gated",
        "use_cofactor": True,
        "use_structure": False,
        "bridge_dropout": 0.2,
        "classifier_dropout": 0.1,
        "cofactor_dropout": 0.2,
        "cofactor_cross_attention": "cross_attention",
        "cofactor_aware_pooling": True,
        "cosine_classifier": True,
    },
    # Active site + structure + gated (full v2)
    "active_site_full": {
        "embed_dim": 256,
        "num_heads": 4,
        "gearnet_steps": 1,
        "bridge_type": "gated",
        "use_cofactor": True,
        "bridge_dropout": 0.2,
        "classifier_dropout": 0.1,
        "cofactor_dropout": 0.3,
        "cofactor_cross_attention": "cross_attention",
        "cofactor_aware_pooling": True,
        "cosine_classifier": False,
    },
}


def _resolve_v2_variant(name):
    """Resolve a V2 variant name, stripping ``_ar`` suffix if present.

    Returns ``(preset_dict, is_autoregressive)``.
    """
    if name in V2_VARIANT_PRESETS:
        preset = dict(V2_VARIANT_PRESETS[name])
        return preset, False

    if name.endswith("_ar"):
        base = name[:-3]
        if base in V2_VARIANT_PRESETS:
            preset = dict(V2_VARIANT_PRESETS[base])
            # AR head replaces cosine/flat classifier
            preset.pop("cosine_classifier", None)
            return preset, True

    raise ValueError(
        f"Unknown v2 variant '{name}'. "
        f"Choose from: {list(V2_VARIANT_PRESETS.keys())} "
        f"(append '_ar' for autoregressive, e.g. 'active_site_mechsplit_ar')"
    )


class EnzymeForgeV2Predictor(nn.Module):
    """V2 predictor: uses active site features [L, 5] instead of cofactors [L, 21].

    Builds on the same architecture as EnzymeForgePredictor but replaces
    the cofactor projection with an active site projection. The rest of
    the pipeline (BridgeNet, CrossAttention, pooling, classifier) is reused.

    Supports ``_ar`` suffix on variant names to enable the dual-flow
    autoregressive EC head (HIT-EC + MAPred hybrid). Requires ``ec_tree``
    and ``ec_level_sizes`` when using AR mode.

    Args:
        input_dim: Sequence embedding dimension.
        num_ec_classes: Number of EC classes.
        variant: V2 variant name (from V2_VARIANT_PRESETS, optionally + "_ar").
        active_site_dim: Dimension of active site features (default 5).
        ec_level_sizes: Tuple of per-level class counts for AR/hierarchical head.
        ec_tree: Dict of hierarchy tensors for AutoregressiveECHead.
    """

    def __init__(self, input_dim=1024, num_ec_classes=5106,
                 variant="active_site", active_site_dim=5,
                 ec_level_sizes=None, ec_tree=None):
        super().__init__()

        preset, is_ar = _resolve_v2_variant(variant)

        embed_dim = preset["embed_dim"]
        num_heads = preset["num_heads"]
        gearnet_steps = preset["gearnet_steps"]
        bridge_type = preset["bridge_type"]
        use_cofactor = preset["use_cofactor"]
        use_structure = preset.get("use_structure", True)
        bridge_dropout = preset["bridge_dropout"]
        classifier_dropout = preset["classifier_dropout"]
        cofactor_dropout = preset.get("cofactor_dropout", 0.0)
        cofactor_cross_attention = preset.get("cofactor_cross_attention", "none")
        cofactor_aware_pooling = preset.get("cofactor_aware_pooling", False)
        cosine_classifier = preset.get("cosine_classifier", False)

        self.use_structure = use_structure
        self.use_cofactor = use_cofactor
        self.use_autoregressive_head = is_ar
        self.embed_dim = embed_dim
        self.cofactor_dropout_p = cofactor_dropout

        num_branches = sum([True, use_structure, use_cofactor])
        num_branches = max(num_branches, 1)

        # Sequence embedding projection
        self.embedding_proj = nn.Linear(input_dim, embed_dim)

        # Structure projection
        self.structure_proj = nn.Linear(15, embed_dim)

        # Active site projection (replaces cofactor_proj)
        self.active_site_proj = nn.Sequential(
            nn.Linear(active_site_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )

        # GearNet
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

        self.cross_attention = CrossAttentionBlock(embed_dim, num_heads)

        # Active site cross-attention (reuses CofactorCrossAttention architecture)
        if use_cofactor and cofactor_cross_attention == "cross_attention":
            self.active_site_cross_attn = CofactorCrossAttention(
                embed_dim, num_heads=num_heads, dropout=0.1, num_layers=1,
            )
        else:
            self.active_site_cross_attn = None

        # Pooling
        if use_cofactor and cofactor_aware_pooling:
            self.active_site_pooling = CofactorAwarePooling(embed_dim)
        else:
            self.active_site_pooling = None

        # Classification head (autoregressive, cosine, or flat)
        self.autoregressive_head_module = None
        self.cosine_head = None

        if is_ar and ec_tree is not None and ec_level_sizes is not None:
            self.ec_classifier = None
            self.autoregressive_head_module = AutoregressiveECHead(
                input_dim=embed_dim,
                ec_level_sizes=ec_level_sizes,
                ec_tree=ec_tree,
                dropout=classifier_dropout,
            )
        elif cosine_classifier:
            self.ec_classifier = nn.Sequential(
                nn.Linear(embed_dim, embed_dim // 2),
                nn.ReLU(),
                nn.Dropout(classifier_dropout),
            )
            self.cosine_head = CosineClassifier(
                embed_dim // 2, num_ec_classes, temperature=0.1,
            )
        else:
            self.ec_classifier = nn.Sequential(
                nn.Linear(embed_dim, embed_dim // 2),
                nn.ReLU(),
                nn.Dropout(classifier_dropout),
                nn.Linear(embed_dim // 2, num_ec_classes),
            )

    def forward(self, embeddings, structure_feats, adj_matrix,
                cofactor_feats, mask=None, active_site_feats=None,
                return_features=False, target_ec=None):
        """Forward pass with active site features.

        Args:
            embeddings: [B, L, input_dim]
            structure_feats: [B, L, 5, 3]
            adj_matrix: [B, L, L]
            cofactor_feats: [B, L, 21] (ignored when active_site_feats provided)
            mask: [B, L] boolean
            active_site_feats: [B, L, 5] active site features
            return_features: If True, return pooled features instead of logits.
            target_ec: [B] full EC indices for teacher forcing (AR mode only).

        Returns:
            EC logits [B, num_ec_classes] (flat/cosine head), or
            dict of level logits (autoregressive head).
        """
        B, L, _ = embeddings.shape
        struct_flat = structure_feats.reshape(B, L, -1)  # [B, L, 15]

        # Sequence
        x_seq = self.embedding_proj(embeddings)

        # Structure
        x_struct = self.structure_proj(struct_flat) if self.use_structure else None

        # Active site encoding (replaces cofactor)
        x_active = None
        if self.use_cofactor and active_site_feats is not None:
            x_active = self.active_site_proj(active_site_feats)
            if self.training and self.cofactor_dropout_p > 0:
                drop_mask = torch.bernoulli(
                    torch.full((B, 1, 1), 1.0 - self.cofactor_dropout_p,
                               device=x_active.device)
                )
                x_active = x_active * drop_mask

        # GearNet
        if self.use_structure and x_struct is not None:
            gear_feats = self.gearnet(x_struct, adj_matrix)
        else:
            gear_feats = None

        # Fusion
        if not self.use_structure and self.use_cofactor:
            fused = self.bridgenet(x_seq, x_active)
        elif not self.use_structure and not self.use_cofactor:
            fused = x_seq
        elif self.use_cofactor and x_active is not None:
            fused = self.bridgenet(x_seq, gear_feats, x_active)
        else:
            fused = self.bridgenet(x_seq, gear_feats)

        attn_out = self.cross_attention(fused, mask)

        # Active site cross-attention
        if self.active_site_cross_attn is not None and x_active is not None:
            attn_out = self.active_site_cross_attn(attn_out, x_active, mask=mask)

        # Pooling
        if self.active_site_pooling is not None and x_active is not None:
            pooled = self.active_site_pooling(attn_out, x_active, mask=mask)
        elif mask is not None:
            mask_float = mask.unsqueeze(-1).float()
            masked_out = attn_out * mask_float
            pooled = masked_out.sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1).float()
        else:
            pooled = attn_out.mean(dim=1)

        if return_features:
            return pooled

        # Classification
        if self.autoregressive_head_module is not None:
            return self.autoregressive_head_module(pooled, target_ec=target_ec)

        features = self.ec_classifier(pooled)
        if self.cosine_head is not None:
            logits = self.cosine_head(features)
        else:
            logits = features

        return logits
