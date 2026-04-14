"""Predictor variants for 3Di and homolog experiments (exp 5-8).

Extends EnzymeForgePredictor with:
- 3Di structural alphabet tokens (replaces/complements GearNet)
- Homolog EC histogram (global protein-level feature added after pooling)

Does NOT modify enzymeforge/models/enzymeforge.py.
"""

import torch
import torch.nn as nn

from enzymeforge.models.enzymeforge import (
    EnzymeForgePredictor,
    BridgeNetConcat,
    BridgeNetGated,
)
from enzymeforge.models.components import (
    GearNet,
    CrossAttentionBlock,
    CofactorCrossAttention,
    CofactorAwarePooling,
    AutoregressiveECHead,
    AttentionPooling,
)
from enzymeforge.utils.features_extractors import get_adjacency_matrix
from new_enzyme_function_prediction.train.data_loader_3di_homolog import (
    THREE_DI_VOCAB_SIZE, HOMOLOG_DIM,
)


# Experiment variant presets
EXP_VARIANT_PRESETS = {
    # Exp 5-6: 3Di replaces GearNet structure encoding
    "threedi": {
        "embed_dim": 256,
        "num_heads": 4,
        "bridge_type": "gated",
        "use_cofactor": True,
        "use_structure": False,   # No GearNet
        "use_3di": True,
        "use_homolog": False,
        "bridge_dropout": 0.2,
        "classifier_dropout": 0.1,
        "cofactor_dropout": 0.3,
        "cofactor_cross_attention": "cross_attention",
        "cofactor_aware_pooling": True,
    },
    # Exp 7-8: Homolog features added to base enzymeforge
    "homolog": {
        "embed_dim": 256,
        "num_heads": 4,
        "gearnet_steps": 1,
        "bridge_type": "gated",
        "use_cofactor": True,
        "use_structure": True,
        "use_3di": False,
        "use_homolog": True,
        "bridge_dropout": 0.2,
        "classifier_dropout": 0.1,
        "cofactor_dropout": 0.3,
        "cofactor_cross_attention": "cross_attention",
        "cofactor_aware_pooling": True,
    },
    # Exp 9: 3Di + cofactor (no GearNet, no homolog)
    "threedi_cofactor": {
        "embed_dim": 256,
        "num_heads": 4,
        "bridge_type": "gated",
        "use_cofactor": True,
        "use_structure": False,
        "use_3di": True,
        "use_homolog": False,
        "bridge_dropout": 0.2,
        "classifier_dropout": 0.1,
        "cofactor_dropout": 0.3,
        "cofactor_cross_attention": "cross_attention",
        "cofactor_aware_pooling": True,
    },
    # Exp 10: Cofactor + homolog (with GearNet)
    "cofactor_homolog": {
        "embed_dim": 256,
        "num_heads": 4,
        "gearnet_steps": 1,
        "bridge_type": "gated",
        "use_cofactor": True,
        "use_structure": True,
        "use_3di": False,
        "use_homolog": True,
        "bridge_dropout": 0.2,
        "classifier_dropout": 0.1,
        "cofactor_dropout": 0.3,
        "cofactor_cross_attention": "cross_attention",
        "cofactor_aware_pooling": True,
    },
    # Exp 11-12: Full model (3Di + cofactor + homolog)
    "full": {
        "embed_dim": 256,
        "num_heads": 4,
        "bridge_type": "gated",
        "use_cofactor": True,
        "use_structure": False,  # 3Di replaces GearNet
        "use_3di": True,
        "use_homolog": True,
        "bridge_dropout": 0.2,
        "classifier_dropout": 0.1,
        "cofactor_dropout": 0.3,
        "cofactor_cross_attention": "cross_attention",
        "cofactor_aware_pooling": True,
    },
}


def _resolve_exp_variant(name):
    """Resolve variant name, stripping _ar suffix."""
    if name in EXP_VARIANT_PRESETS:
        return dict(EXP_VARIANT_PRESETS[name]), False
    if name.endswith("_ar"):
        base = name[:-3]
        if base in EXP_VARIANT_PRESETS:
            return dict(EXP_VARIANT_PRESETS[base]), True
    raise ValueError(
        f"Unknown variant '{name}'. "
        f"Choose from: {list(EXP_VARIANT_PRESETS.keys())} "
        f"(append '_ar' for autoregressive)")


class ThreeDiEncoder(nn.Module):
    """Encode 3Di structural alphabet tokens into per-residue features.

    Learnable embedding table for the 20-letter 3Di alphabet (+ padding),
    followed by a small transformer to capture local structural context.
    """

    def __init__(self, embed_dim=256, num_heads=4, num_layers=2):
        super().__init__()
        self.embedding = nn.Embedding(THREE_DI_VOCAB_SIZE, embed_dim, padding_idx=0)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads,
            dim_feedforward=embed_dim * 2, dropout=0.1,
            batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, tokens, mask=None):
        """
        Args:
            tokens: [B, L] long tensor of 3Di token indices.
            mask: [B, L] boolean, True for valid positions.
        Returns:
            [B, L, embed_dim] per-residue 3Di features.
        """
        x = self.embedding(tokens)  # [B, L, D]
        # Transformer expects key_padding_mask True=ignore
        padding_mask = ~mask if mask is not None else None
        x = self.encoder(x, src_key_padding_mask=padding_mask)
        return self.norm(x)


class ExpPredictor(nn.Module):
    """Predictor for experiments 5-12 with 3Di and/or homolog features.

    Architecture:
        Seq embeddings ─┐
        3Di tokens ──────┤ BridgeNet → CrossAttn → Pool ─┐
        Cofactor feats ──┘                                ├─ Classifier
        GearNet feats ───┘ (if use_structure)              │
        Homolog hist ─────────────────── proj ─────────────┘
    """

    def __init__(self, input_dim=1024, num_ec_classes=5106,
                 variant="threedi", ec_level_sizes=None, ec_tree=None):
        super().__init__()

        preset, is_ar = _resolve_exp_variant(variant)

        embed_dim = preset["embed_dim"]
        num_heads = preset["num_heads"]
        gearnet_steps = preset.get("gearnet_steps", 1)
        bridge_type = preset["bridge_type"]
        use_cofactor = preset["use_cofactor"]
        use_structure = preset.get("use_structure", True)
        use_3di = preset.get("use_3di", False)
        use_homolog = preset.get("use_homolog", False)
        bridge_dropout = preset["bridge_dropout"]
        classifier_dropout = preset["classifier_dropout"]
        cofactor_dropout = preset.get("cofactor_dropout", 0.0)
        cofactor_cross_attention = preset.get("cofactor_cross_attention", "none")
        cofactor_aware_pooling = preset.get("cofactor_aware_pooling", False)

        self.use_structure = use_structure
        self.use_cofactor = use_cofactor
        self.use_3di = use_3di
        self.use_homolog = use_homolog
        self.use_autoregressive_head = is_ar
        self.embed_dim = embed_dim
        self.cofactor_dropout_p = cofactor_dropout

        # Count branches for BridgeNet: seq + (structure or 3di) + cofactor
        num_branches = 1  # seq always
        if use_structure:
            num_branches += 1
        if use_3di:
            num_branches += 1
        if use_cofactor:
            num_branches += 1

        # Sequence
        self.embedding_proj = nn.Linear(input_dim, embed_dim)

        # Structure (GearNet path)
        self.structure_proj = nn.Linear(15, embed_dim) if use_structure else None
        self.gearnet = GearNet(embed_dim, embed_dim, num_steps=gearnet_steps) if use_structure else None

        # 3Di encoder
        self.threedi_encoder = ThreeDiEncoder(embed_dim, num_heads, num_layers=2) if use_3di else None

        # Cofactor
        self.cofactor_proj = nn.Linear(21, embed_dim) if use_cofactor else None

        # BridgeNet
        if bridge_type == "gated":
            self.bridgenet = BridgeNetGated(
                embed_dim, embed_dim, num_branches=num_branches,
                dropout=bridge_dropout)
        else:
            self.bridgenet = BridgeNetConcat(
                embed_dim, embed_dim, num_branches=num_branches,
                dropout=bridge_dropout)

        self.cross_attention = CrossAttentionBlock(embed_dim, num_heads)

        # Cofactor cross-attention
        if use_cofactor and cofactor_cross_attention == "cross_attention":
            self.cofactor_cross_attn = CofactorCrossAttention(
                embed_dim, num_heads=num_heads, dropout=0.1, num_layers=1)
        else:
            self.cofactor_cross_attn = None

        # Pooling
        if use_cofactor and cofactor_aware_pooling:
            self.cofactor_pooling = CofactorAwarePooling(embed_dim)
        else:
            self.cofactor_pooling = None
        self.attention_pooling = AttentionPooling(embed_dim)

        # Skip connection (raw embedding residual)
        self.skip_proj = nn.Linear(input_dim, embed_dim)

        # Homolog projection (global feature added after pooling)
        if use_homolog:
            self.homolog_proj = nn.Sequential(
                nn.Linear(HOMOLOG_DIM, embed_dim),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(embed_dim, embed_dim),
            )
            self.homolog_gate = nn.Parameter(torch.zeros(1))
        else:
            self.homolog_proj = None
            self.homolog_gate = None

        # Classifier head
        self.autoregressive_head_module = None
        if is_ar and ec_tree is not None and ec_level_sizes is not None:
            self.ec_classifier = None
            self.autoregressive_head_module = AutoregressiveECHead(
                input_dim=embed_dim,
                ec_level_sizes=ec_level_sizes,
                ec_tree=ec_tree,
                dropout=classifier_dropout,
            )
        else:
            self.ec_classifier = nn.Sequential(
                nn.Linear(embed_dim, embed_dim // 2),
                nn.ReLU(),
                nn.Dropout(classifier_dropout),
                nn.Linear(embed_dim // 2, num_ec_classes),
            )

    def forward(self, embeddings, structure_feats, adj_matrix,
                cofactor_feats, mask=None,
                threedi_tokens=None, homolog_hist=None,
                return_features=False, target_ec=None):
        """Forward pass.

        Args:
            embeddings: [B, L, input_dim]
            structure_feats: [B, L, 5, 3]
            adj_matrix: [B, L, L]
            cofactor_feats: [B, L, 21]
            mask: [B, L] boolean
            threedi_tokens: [B, L] long (3Di token indices)
            homolog_hist: [B, 5106] float (EC vote histogram)
            target_ec: [B] for AR teacher forcing
        """
        B, L, _ = embeddings.shape

        # Sequence
        x_seq = self.embedding_proj(embeddings)

        # Collect branches for BridgeNet
        branches = [x_seq]

        # Structure (GearNet)
        if self.use_structure and self.structure_proj is not None:
            struct_flat = structure_feats.reshape(B, L, -1)
            x_struct = self.structure_proj(struct_flat)
            gear_feats = self.gearnet(x_struct, adj_matrix)
            branches.append(gear_feats)

        # 3Di
        if self.use_3di and self.threedi_encoder is not None and threedi_tokens is not None:
            x_3di = self.threedi_encoder(threedi_tokens, mask)
            branches.append(x_3di)

        # Cofactor
        x_cofactor = None
        if self.use_cofactor and self.cofactor_proj is not None:
            x_cofactor = self.cofactor_proj(cofactor_feats)
            if self.training and self.cofactor_dropout_p > 0:
                drop_mask = torch.bernoulli(
                    torch.full((B, 1, 1), 1.0 - self.cofactor_dropout_p,
                               device=x_cofactor.device))
                x_cofactor = x_cofactor * drop_mask
            branches.append(x_cofactor)

        # Fusion
        if len(branches) == 1:
            fused = branches[0]
        else:
            fused = self.bridgenet(*branches)

        attn_out = self.cross_attention(fused, mask)

        # Cofactor cross-attention
        if self.cofactor_cross_attn is not None and x_cofactor is not None:
            attn_out = self.cofactor_cross_attn(attn_out, x_cofactor, mask=mask)

        # Pooling
        if self.cofactor_pooling is not None and x_cofactor is not None:
            pooled = self.cofactor_pooling(attn_out, x_cofactor, mask=mask)
        else:
            pooled = self.attention_pooling(attn_out, mask=mask)

        # Skip connection (raw embeddings)
        if mask is not None:
            mask_float = mask.unsqueeze(-1).float()
            raw_pooled = (embeddings * mask_float).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1).float()
        else:
            raw_pooled = embeddings.mean(dim=1)
        pooled = pooled + self.skip_proj(raw_pooled)

        # Homolog features (global, added after pooling)
        if self.use_homolog and self.homolog_proj is not None and homolog_hist is not None:
            h_feat = self.homolog_proj(homolog_hist)
            pooled = pooled + torch.sigmoid(self.homolog_gate) * h_feat

        if return_features:
            return pooled

        # Classifier
        if self.autoregressive_head_module is not None:
            return self.autoregressive_head_module(pooled, target_ec=target_ec)

        return self.ec_classifier(pooled)
