import torch
import torch.nn as nn
import torch.nn.functional as F


# class ActiveSitePredictor(nn.Module):
#     """
#     A simple model for predicting active sites in protein sequences using cross-attention.
#     """

#     def __init__(self, input_dim=1152, structure_dim=15, embed_dim=256, num_heads=4):
#         super(ActiveSitePredictor, self).__init__()
#         self.embed_dim = embed_dim

#         # Project sequence embedding
#         self.input_proj = nn.Linear(input_dim, embed_dim)

#         # Project 3D structure (5, 3) → 15 → embed_dim
#         self.structure_proj = nn.Sequential(
#             nn.Flatten(),  # (5, 3) → (15)
#             nn.Linear(structure_dim, embed_dim),
#             nn.ReLU()
#         )

#         # Learnable query vector for cross-attention
#         self.query = nn.Parameter(torch.randn(1, 1, embed_dim))

#         # Cross-attention: query attends to enriched residue tokens
#         self.cross_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)

#         # Output head: binary classification
#         self.out_proj = nn.Sequential(
#             nn.Linear(embed_dim, 1)
#         )

#     def forward(self, x, structure, attention_mask=None):
#         """
#         x: (L, 1152) - sequence embeddings
#         structure: (L, 5, 3) - 3D coordinates
#         attention_mask: (L) - optional mask
#         """
#         L, _ = structure.size()[:2]

#         # Project embeddings
#         x_proj = self.input_proj(x)  # (L, D)

#         # Project structures
#         struct_flat = structure.view(L, 5, 3)
#         struct_feat = self.structure_proj(struct_flat)  # (L, D)

#         # Combine sequence and structure features
#         x_combined = x_proj + struct_feat  # (L, D)

#         # Expand query vector to match sequence length
#         q = self.query.expand(1, L, self.embed_dim)  # (1, L, D)

#         # Apply cross-attention
#         attn_out, _ = self.cross_attn(q, x_combined.unsqueeze(0), x_combined.unsqueeze(0),
#                                       key_padding_mask=~attention_mask.bool() if attention_mask is not None else None)
#         attn_out = attn_out.squeeze(0)  # (L, D)

#         # Fuse attention output with enriched token features
#         x_fused = x_combined + attn_out  # (L, D)

#         # Output logits
#         logits = self.out_proj(x_fused).squeeze(-1)  # (L)

#         return logits


# class GearNet(nn.Module):
#     def __init__(self, input_dim, hidden_dim):
#         super(GearNet, self).__init__()
#         self.message_layer = nn.Linear(input_dim, hidden_dim)
#         self.update_layer = nn.GRUCell(hidden_dim, input_dim)

#     def forward(self, node_feats, adj):
#         # node_feats: (B, L, D)
#         # adj: (B, L, L)
#         B, L, D = node_feats.size()
#         msgs = torch.bmm(adj, self.message_layer(node_feats))  # (B, L, hidden_dim)
#         node_feats_flat = node_feats.view(B * L, D)
#         msgs_flat = msgs.view(B * L, -1)
#         updated = self.update_layer(msgs_flat, node_feats_flat).view(B, L, D)
#         return updated


# class BridgeNet(nn.Module):
#     def __init__(self, input_dim, hidden_dim):
#         super(BridgeNet, self).__init__()
#         self.proj_seq = nn.Linear(input_dim, hidden_dim)
#         self.proj_struct = nn.Linear(input_dim, hidden_dim)
#         self.fusion = nn.Linear(hidden_dim * 2, hidden_dim)

#     def forward(self, seq_feat, struct_feat):
#         # seq_feat & struct_feat: (B, L, D)
#         seq_proj = self.proj_seq(seq_feat)
#         struct_proj = self.proj_struct(struct_feat)
#         fused = torch.cat([seq_proj, struct_proj], dim=-1)
#         return self.fusion(fused)  # (B, L, D)


# class CrossAttentionBlock(nn.Module):
#     def __init__(self, embed_dim, num_heads):
#         super(CrossAttentionBlock, self).__init__()
#         self.query_token = nn.Parameter(torch.randn(1, 1, embed_dim))  # (1, 1, D)
#         self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)

#     def forward(self, x, mask=None):
#         # x: (B, L, D), mask: (B, L)
#         B, L, D = x.shape
#         q = self.query_token.expand(B, 1, D)
#         key_padding_mask = ~mask if mask is not None else None
#         context, _ = self.attn(q, x, x, key_padding_mask=key_padding_mask)
#         return context.repeat(1, L, 1) + x  # (B, L, D)


# class ActiveSitePredictor(nn.Module):
#     def __init__(self, input_dim=1152, embed_dim=256, num_heads=4):
#         super(ActiveSitePredictor, self).__init__()
#         self.embedding_proj = nn.Linear(input_dim, embed_dim)
#         self.structure_proj = nn.Linear(15, embed_dim)
#         self.gearnet = GearNet(embed_dim, embed_dim)
#         self.bridgenet = BridgeNet(embed_dim, embed_dim)
#         self.cross_attention = CrossAttentionBlock(embed_dim, num_heads)
#         self.classifier = nn.Linear(embed_dim, 1)

#     def forward(self, embeddings, structure_feats, adj_matrix, mask=None):
#         # embeddings: (B, L, 1152)
#         # structure_feats: (B, L, 5, 3)
#         # adj_matrix: (B, L, L)
#         # mask: (B, L)

#         B, L, _ = embeddings.shape
#         struct_flat = structure_feats.view(B, L, -1)  # (B, L, 15)

#         x = self.embedding_proj(embeddings)           # (B, L, D)
#         x_struct = self.structure_proj(struct_flat)   # (B, L, D)

#         gear_feats = self.gearnet(x_struct, adj_matrix)  # (B, L, D)
#         fused = self.bridgenet(x, gear_feats)            # (B, L, D)

#         attn_out = self.cross_attention(fused, mask)     # (B, L, D)
#         logits = self.classifier(attn_out).squeeze(-1)   # (B, L)

#         if torch.isnan(logits).any() or torch.isinf(logits).any():
#             raise ValueError("Logits contain NaNs or Infs")

#         return logits


class GearNet(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super(GearNet, self).__init__()
        self.message_layer = nn.Linear(input_dim, hidden_dim)
        self.update_layer = nn.GRUCell(hidden_dim, input_dim)

    def forward(self, node_feats, adj):
        B, L, D = node_feats.size()
        msgs = torch.bmm(adj, self.message_layer(node_feats))  # (B, L, hidden_dim)
        node_feats_flat = node_feats.view(B * L, D)
        msgs_flat = msgs.view(B * L, -1)
        updated = self.update_layer(msgs_flat, node_feats_flat).view(B, L, D)
        return updated


class BridgeNet(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super(BridgeNet, self).__init__()
        self.proj_seq = nn.Linear(input_dim, hidden_dim)
        self.proj_struct = nn.Linear(input_dim, hidden_dim)
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

    def forward(self, seq_feat, struct_feat):
        seq_proj = self.proj_seq(seq_feat)
        struct_proj = self.proj_struct(struct_feat)
        fused = torch.cat([seq_proj, struct_proj], dim=-1)
        return self.fusion(fused)  # (B, L, D)


class CrossAttentionBlock(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super(CrossAttentionBlock, self).__init__()
        self.attn = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, batch_first=True
        )

    def forward(self, x, mask=None):
        key_padding_mask = ~mask if mask is not None else None
        out = self.attn(x, src_key_padding_mask=key_padding_mask)
        return out  # (B, L, D)


class ActiveSitePredictor(nn.Module):
    def __init__(self, input_dim=1152, embed_dim=256, num_heads=4):
        super(ActiveSitePredictor, self).__init__()
        self.embedding_proj = nn.Linear(input_dim, embed_dim)
        self.structure_proj = nn.Linear(15, embed_dim)
        self.gearnet = GearNet(embed_dim, embed_dim)
        self.bridgenet = BridgeNet(embed_dim, embed_dim)
        self.cross_attention = CrossAttentionBlock(embed_dim, num_heads)
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(embed_dim // 2, 1)
        )

    def forward(self, embeddings, structure_feats, adj_matrix, mask=None):
        B, L, _ = embeddings.shape
        struct_flat = structure_feats.view(B, L, -1)

        x = self.embedding_proj(embeddings)           # (B, L, D)
        x_struct = self.structure_proj(struct_flat)   # (B, L, D)

        gear_feats = self.gearnet(x_struct, adj_matrix)  # (B, L, D)
        fused = self.bridgenet(x, gear_feats)            # (B, L, D)

        attn_out = self.cross_attention(fused, mask)     # (B, L, D)
        logits = self.classifier(attn_out).squeeze(-1)   # (B, L)

        if torch.isnan(logits).any() or torch.isinf(logits).any():
            raise ValueError("Logits contain NaNs or Infs")

        return logits

