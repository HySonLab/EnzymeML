"""Self-contained attention pooling for enzymeforge_v2.

A small learned attention pooling block used by
:class:`enzymeforge_v2.model.EnzymeForgeV2Predictor` to produce a fixed-size
``[B, D]`` protein representation from variable-length residue features.

This module exists inside ``enzymeforge_v2`` rather than being imported from
``enzymeforge.models.components`` because the v1 tree's ``AttentionPooling``
is not yet part of the committed public surface. Keeping v2 self-contained
avoids taking a dependency on an uncommitted v1 symbol and matches the v2
README's rule that v2 imports only stable v1 APIs.

Reference: Lee et al., "Set Transformer", ICML 2019 (PMA block).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class AttentionPooling(nn.Module):
    """Learned attention pooling over residue features.

    Uses a single learned query vector that attends to all residue positions
    via scaled dot-product attention, producing a fixed-size ``[B, D]`` output.
    Unlike mean pooling, this preserves discriminative per-residue signal by
    learning which positions matter for classification.

    Parameters
    ----------
    embed_dim : int
        Hidden dimension of the residue features (and of the learned query).
    num_heads : int
        Number of attention heads. Default 4.
    dropout : float
        Attention dropout probability. Default 0.1.
    """

    def __init__(self, embed_dim: int, num_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True,
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Pool ``[B, L, D]`` residue features into ``[B, D]``.

        Parameters
        ----------
        x : torch.Tensor
            Residue features of shape ``[B, L, D]``.
        mask : torch.Tensor, optional
            Boolean mask of shape ``[B, L]`` where ``True`` marks valid
            (non-padding) residues.
        """
        B = x.size(0)
        q = self.query.expand(B, -1, -1)  # [B, 1, D]
        key_padding_mask = ~mask if mask is not None else None
        out, _ = self.attn(q, x, x, key_padding_mask=key_padding_mask)
        out = self.norm(out.squeeze(1))  # [B, D]
        return out
