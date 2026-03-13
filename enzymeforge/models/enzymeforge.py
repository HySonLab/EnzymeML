import torch
import torch.nn as nn

from enzymeforge.models.components import GearNet, CrossAttentionBlock


class BridgeNet3Way(nn.Module):
    """Fuses sequence, structure, and cofactor features via concatenation + MLP."""

    def __init__(self, input_dim, hidden_dim):
        super(BridgeNet3Way, self).__init__()
        self.proj_seq = nn.Linear(input_dim, hidden_dim)
        self.proj_struct = nn.Linear(input_dim, hidden_dim)
        self.proj_cofactor = nn.Linear(input_dim, hidden_dim)
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

    def forward(self, seq_feat, struct_feat, cofactor_feat):
        """Fuse three modalities by projecting each and passing through MLP.

        Args:
            seq_feat: Sequence features [B, L, D].
            struct_feat: Structure features [B, L, D].
            cofactor_feat: Cofactor features [B, L, D].

        Returns:
            Fused features [B, L, hidden_dim].
        """
        seq_proj = self.proj_seq(seq_feat)
        struct_proj = self.proj_struct(struct_feat)
        cofactor_proj = self.proj_cofactor(cofactor_feat)
        concatenated = torch.cat([seq_proj, struct_proj, cofactor_proj], dim=-1)
        return self.fusion(concatenated)


class EnzymeForgePredictor(nn.Module):
    """EC number predictor with cofactor-aware 3-way fusion.

    Extends the ActiveSitePredictor architecture by adding cofactor feature
    integration via a 3-way BridgeNet and global pooling for sequence-level
    EC classification.

    Args:
        input_dim: Dimension of sequence embeddings (1152 for ESM-C, 1024 for ProtTrans).
        embed_dim: Internal embedding dimension for all projections.
        num_heads: Number of attention heads in CrossAttentionBlock.
        cofactor_dim: Dimension of per-residue cofactor feature vectors.
        num_ec_classes: Number of EC classification targets.
    """

    def __init__(self, input_dim=1152, embed_dim=256, num_heads=4,
                 cofactor_dim=21, num_ec_classes=7):
        super(EnzymeForgePredictor, self).__init__()
        self.embedding_proj = nn.Linear(input_dim, embed_dim)
        self.structure_proj = nn.Linear(15, embed_dim)
        self.cofactor_proj = nn.Linear(cofactor_dim, embed_dim)
        self.gearnet = GearNet(embed_dim, embed_dim)
        self.bridgenet = BridgeNet3Way(embed_dim, embed_dim)
        self.cross_attention = CrossAttentionBlock(embed_dim, num_heads)
        self.ec_classifier = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(embed_dim // 2, num_ec_classes)
        )

    def forward(self, embeddings, structure_feats, adj_matrix, cofactor_feats, mask=None):
        """Forward pass producing EC class logits.

        Args:
            embeddings: Sequence embeddings [B, L, input_dim].
            structure_feats: 3D coordinates [B, L, 5, 3].
            adj_matrix: Residue adjacency matrix [B, L, L].
            cofactor_feats: Per-residue cofactor features [B, L, cofactor_dim].
            mask: Boolean padding mask [B, L], True for real residues.

        Returns:
            EC class logits [B, num_ec_classes].
        """
        B, L, _ = embeddings.shape
        struct_flat = structure_feats.reshape(B, L, -1)  # [B, L, 15]

        x_seq = self.embedding_proj(embeddings)          # [B, L, D]
        x_struct = self.structure_proj(struct_flat)       # [B, L, D]
        x_cofactor = self.cofactor_proj(cofactor_feats)  # [B, L, D]

        gear_feats = self.gearnet(x_struct, adj_matrix)  # [B, L, D]

        fused = self.bridgenet(x_seq, gear_feats, x_cofactor)  # [B, L, D]

        attn_out = self.cross_attention(fused, mask)  # [B, L, D]

        # Masked mean pooling over residue dimension
        if mask is not None:
            mask_float = mask.unsqueeze(-1).float()          # [B, L, 1]
            masked_out = attn_out * mask_float               # [B, L, D]
            pooled = masked_out.sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1).float()
        else:
            pooled = attn_out.mean(dim=1)                    # [B, D]

        logits = self.ec_classifier(pooled)  # [B, num_ec_classes]

        if torch.isnan(logits).any() or torch.isinf(logits).any():
            raise ValueError("Logits contain NaNs or Infs")

        return logits
