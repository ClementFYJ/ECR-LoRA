from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class StableQuery(nn.Module):
    """Frozen orthogonal projection of a shared-prefix CLS representation."""

    def __init__(self, input_dim=768, query_dim=128, seed=1729):
        super().__init__()
        input_dim, query_dim = int(input_dim), int(query_dim)
        if not 0 < query_dim <= input_dim:
            raise ValueError("query_dim must be in (0, input_dim]")
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        sample = torch.randn(input_dim, query_dim, generator=generator)
        projection = torch.linalg.qr(sample, mode="reduced").Q.transpose(0, 1)
        self.input_dim = input_dim
        self.query_dim = query_dim
        self.register_buffer("projection", projection.contiguous())

    def forward(self, cls_feature):
        if cls_feature.size(-1) != self.input_dim:
            raise ValueError("unexpected stable-query input dimension")
        normalized = F.layer_norm(cls_feature, (self.input_dim,))
        return F.normalize(F.linear(normalized, self.projection), dim=-1)
