"""Small opt-in modules for shortlist-conditioned cross-Residual alignment."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualConditionedAffineAligner(nn.Module):
    """Per-Residual affine map on a shared LayerNorm coordinate system.

    The identity initialization is identity with respect to the normalized
    feature: ``gamma=1`` and ``beta=0``.  No ECR parameter is referenced or
    modified by this module.
    """

    def __init__(self, residual_count: int, dimension: int) -> None:
        super().__init__()
        if residual_count <= 0 or dimension <= 0:
            raise ValueError("residual_count and dimension must be positive")
        self.residual_count = int(residual_count)
        self.dimension = int(dimension)
        self.gamma = nn.Parameter(torch.ones(self.residual_count, self.dimension))
        self.beta = nn.Parameter(torch.zeros(self.residual_count, self.dimension))

    def forward(self, features: torch.Tensor, residual_ids: torch.Tensor) -> torch.Tensor:
        if features.shape[:-1] != residual_ids.shape:
            raise ValueError("features leading shape must match residual_ids")
        if features.size(-1) != self.dimension:
            raise ValueError("unexpected feature dimension")
        ids = residual_ids.long()
        if ids.numel() and (int(ids.min()) < 0 or int(ids.max()) >= self.residual_count):
            raise ValueError("residual id is outside the aligner bank")
        normalized = F.layer_norm(features.float(), (self.dimension,))
        gamma = self.gamma.index_select(0, ids.reshape(-1)).reshape_as(normalized)
        beta = self.beta.index_select(0, ids.reshape(-1)).reshape_as(normalized)
        return gamma * normalized + beta

    @property
    def extra_parameters(self) -> int:
        return int(self.gamma.numel() + self.beta.numel())

