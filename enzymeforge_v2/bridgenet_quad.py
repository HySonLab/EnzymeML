"""N-branch BridgeNet fusion modules for EnzymeForge v2.

Generalizes the 2–3-branch ``BridgeNetConcat`` / ``BridgeNetGated`` from
``enzymeforge.models.components`` to an arbitrary number of modalities.
The v2 model uses ``num_branches=4`` to fuse sequence + structure (via
GearNet) + cofactor + **ForgeAS active-site features**.

## Design choices that differ from v1

- **No per-branch projection inside BridgeNet.** The caller is expected to
  have already projected each modality into the common hidden dimension
  before passing it in. The v1 ``BridgeNetConcat`` did double projections
  (once in the outer model, once inside the fusion); the v2 version
  removes that redundancy for clarity. Every branch is ``[B, L, hidden]``.
- **List-of-branches API.** Instead of accepting positional kwargs
  ``seq_feat, struct_feat, cofactor_feat``, the v2 forward takes
  ``branches: list[Tensor]`` so the caller can easily add or remove
  modalities.
- **Separate ``BridgeNetQuadConcat`` and ``BridgeNetQuadGated``** classes
  that share a common input contract; the model picks between them via
  the ``bridge_type`` config field.

Reference: ``enzymeforge/models/components.py`` lines 18–99 for the v1
two-variant implementation this module generalizes.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class BridgeNetQuadConcat(nn.Module):
    """N-branch concat-then-MLP fusion.

    Parameters
    ----------
    hidden_dim : int
        The common per-branch feature dimension. Every branch passed in
        must already have shape ``[B, L, hidden_dim]``.
    num_branches : int
        Number of modalities to fuse. Default 4 (seq + struct + cofactor
        + active-site).
    dropout : float
        Dropout rate inside the fusion MLP. Default 0.2 (matches v1).
    """

    def __init__(
        self,
        hidden_dim: int,
        num_branches: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if num_branches < 1:
            raise ValueError(f"num_branches must be >= 1, got {num_branches}")
        self.hidden_dim = hidden_dim
        self.num_branches = num_branches
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * num_branches, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

    def forward(self, branches: list[torch.Tensor]) -> torch.Tensor:
        """Fuse a list of per-modality tensors into a single output.

        Parameters
        ----------
        branches : list of Tensor
            Each element is ``[B, L, hidden_dim]``. Length must match
            ``self.num_branches``.

        Returns
        -------
        Tensor ``[B, L, hidden_dim]``.
        """
        if len(branches) != self.num_branches:
            raise ValueError(
                f"Expected {self.num_branches} branches, got {len(branches)}"
            )
        for i, b in enumerate(branches):
            if b.shape[-1] != self.hidden_dim:
                raise ValueError(
                    f"Branch {i} has last-dim {b.shape[-1]}, expected {self.hidden_dim}"
                )
        concatenated = torch.cat(branches, dim=-1)
        return self.fusion(concatenated)


class BridgeNetQuadGated(nn.Module):
    """N-branch gated fusion with a softmax-weighted weighted sum.

    Learns a per-position ``num_branches``-way softmax gate and combines
    the branches by gate-weighted summation, then runs the result through
    a LayerNorm + dropout output projection. Mirrors the v1
    ``BridgeNetGated`` design but generalized to an arbitrary number of
    branches and without the per-branch projection (the caller does it).
    """

    def __init__(
        self,
        hidden_dim: int,
        num_branches: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if num_branches < 1:
            raise ValueError(f"num_branches must be >= 1, got {num_branches}")
        self.hidden_dim = hidden_dim
        self.num_branches = num_branches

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

    def forward(
        self,
        branches: list[torch.Tensor],
        return_gates: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if len(branches) != self.num_branches:
            raise ValueError(
                f"Expected {self.num_branches} branches, got {len(branches)}"
            )
        for i, b in enumerate(branches):
            if b.shape[-1] != self.hidden_dim:
                raise ValueError(
                    f"Branch {i} has last-dim {b.shape[-1]}, expected {self.hidden_dim}"
                )

        concatenated = torch.cat(branches, dim=-1)          # [B, L, N*H]
        gate_scores = self.gate(concatenated)               # [B, L, N]
        weights = torch.softmax(gate_scores, dim=-1)        # [B, L, N]

        # Stack branches along a new axis for weighted sum.
        stacked = torch.stack(branches, dim=-2)             # [B, L, N, H]
        weights_expanded = weights.unsqueeze(-1)            # [B, L, N, 1]
        fused = (weights_expanded * stacked).sum(dim=-2)    # [B, L, H]

        out = self.norm(self.out_proj(fused))
        if return_gates:
            return out, weights  # weights: [B, L, N]
        return out
