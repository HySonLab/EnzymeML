"""Shared model components: GearNet and CrossAttentionBlock.

Migrated from the legacy models/as_predictor.py to eliminate the dependency
on the old module structure.
"""

import torch
import torch.nn as nn


class GearNet(nn.Module):
    """Simplified GearNet using GRU-based message passing on residue graphs."""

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
