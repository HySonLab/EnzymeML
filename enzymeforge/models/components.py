"""Shared model components: GearNet and CrossAttentionBlock.

Migrated from the legacy models/as_predictor.py to eliminate the dependency
on the old module structure.
"""

import torch
import torch.nn as nn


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


class CrossAttentionBlock(nn.Module):
    """Transformer encoder layer used as a cross-attention mechanism."""

    def __init__(self, embed_dim, num_heads):
        super(CrossAttentionBlock, self).__init__()
        self.attn = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, batch_first=True
        )

    def forward(self, x, mask=None):
        key_padding_mask = ~mask if mask is not None else None
        out = self.attn(x, src_key_padding_mask=key_padding_mask)
        return out  # (B, L, D)
