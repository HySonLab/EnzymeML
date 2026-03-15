import torch
import torch.nn as nn

from enzymeforge.models.components import GearNet, CrossAttentionBlock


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
        "classifier_dropout": 0.1,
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
    },
}


class EnzymeForgePredictor(nn.Module):
    """EC number predictor with configurable architecture variants.

    Supports three paper-relevant configurations via the ``variant`` parameter:
        - ``"baseline"``: ESM-GearNet equivalent (no cofactor, concat BridgeNet,
          1-step GearNet, embed_dim=256). Matches proposal Section 4.4-4.6.
        - ``"enzymeforge"``: Baseline + cofactor_proj (+5K params only).
          Matches proposal Section 4.1 controlled comparison.
        - ``"enhanced"``: All autoresearch improvements (gated BridgeNet,
          3-step GearNet, embed_dim=384). For ablation studies.

    Args:
        input_dim: Dimension of sequence embeddings.
        cofactor_dim: Dimension of per-residue cofactor feature vectors.
        num_ec_classes: Number of EC classification targets.
        variant: One of "baseline", "enzymeforge", "enhanced", or None
            to use explicit parameters below.
        embed_dim: Internal embedding dimension (ignored if variant is set).
        num_heads: Attention heads (ignored if variant is set).
        gearnet_steps: GearNet message passing rounds (ignored if variant is set).
        bridge_type: "concat" or "gated" (ignored if variant is set).
        use_cofactor: Whether to include cofactor branch (ignored if variant is set).
        bridge_dropout: Dropout in BridgeNet (ignored if variant is set).
        classifier_dropout: Dropout in classifier head (ignored if variant is set).
    """

    def __init__(self, input_dim=1152, cofactor_dim=21, num_ec_classes=7,
                 variant=None, embed_dim=256, num_heads=4, gearnet_steps=1,
                 bridge_type="concat", use_cofactor=True,
                 bridge_dropout=0.2, classifier_dropout=0.1):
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

        self.use_cofactor = use_cofactor
        self.embed_dim = embed_dim
        num_branches = 3 if use_cofactor else 2

        self.embedding_proj = nn.Linear(input_dim, embed_dim)
        self.structure_proj = nn.Linear(15, embed_dim)
        self.cofactor_proj = (
            nn.Linear(cofactor_dim, embed_dim) if use_cofactor else None
        )

        self.gearnet = GearNet(embed_dim, embed_dim, num_steps=gearnet_steps)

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
        self.ec_classifier = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(),
            nn.Dropout(classifier_dropout),
            nn.Linear(embed_dim // 2, num_ec_classes),
        )

    def forward(self, embeddings, structure_feats, adj_matrix, cofactor_feats, mask=None):
        """Forward pass producing EC class logits.

        Args:
            embeddings: Sequence embeddings [B, L, input_dim].
            structure_feats: 3D coordinates [B, L, 5, 3].
            adj_matrix: Residue adjacency matrix [B, L, L].
            cofactor_feats: Per-residue cofactor features [B, L, cofactor_dim].
                Ignored when use_cofactor=False.
            mask: Boolean padding mask [B, L], True for real residues.

        Returns:
            EC class logits [B, num_ec_classes].
        """
        B, L, _ = embeddings.shape
        struct_flat = structure_feats.reshape(B, L, -1)  # [B, L, 15]

        x_seq = self.embedding_proj(embeddings)          # [B, L, D]
        x_struct = self.structure_proj(struct_flat)       # [B, L, D]

        gear_feats = self.gearnet(x_struct, adj_matrix)  # [B, L, D]

        if self.use_cofactor and self.cofactor_proj is not None:
            x_cofactor = self.cofactor_proj(cofactor_feats)
            fused = self.bridgenet(x_seq, gear_feats, x_cofactor)
        else:
            fused = self.bridgenet(x_seq, gear_feats)

        attn_out = self.cross_attention(fused, mask)  # [B, L, D]

        # Masked mean pooling over residue dimension
        if mask is not None:
            mask_float = mask.unsqueeze(-1).float()
            masked_out = attn_out * mask_float
            pooled = masked_out.sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1).float()
        else:
            pooled = attn_out.mean(dim=1)

        logits = self.ec_classifier(pooled)

        if torch.isnan(logits).any() or torch.isinf(logits).any():
            raise ValueError("Logits contain NaNs or Infs")

        return logits
