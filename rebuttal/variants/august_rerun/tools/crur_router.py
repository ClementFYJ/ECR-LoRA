"""Calibrated Residual-Utility Retrieval primitives.

CRUR predicts the winner of the existing entropy-guided ECR-LoRA all-scan,
rather than treating the true incremental task as a routing label.  This file
contains only small sidecar modules and calibration helpers; it does not
modify the ECR-LoRA network or checkpoint format.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualUtilityRouter(nn.Module):
    """Flat linear or two-layer router over a cheap routing view."""

    def __init__(
        self,
        input_dim: int,
        residual_count: int,
        architecture: str = "linear",
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.residual_count = int(residual_count)
        self.architecture = str(architecture)
        self.hidden_dim = int(hidden_dim)
        if self.input_dim <= 0 or self.residual_count <= 1:
            raise ValueError("router dimensions must be valid")
        if self.architecture == "linear":
            self.net = nn.Linear(self.input_dim, self.residual_count)
        elif self.architecture == "mlp":
            self.net = nn.Sequential(
                nn.Linear(self.input_dim, self.hidden_dim),
                nn.GELU(),
                nn.Linear(self.hidden_dim, self.residual_count),
            )
        else:
            raise ValueError("architecture must be 'linear' or 'mlp'")
        self.reset_parameters()

    def reset_parameters(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                nn.init.zeros_(module.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2 or features.size(1) != self.input_dim:
            raise ValueError(
                "router features must have shape [batch, {}]".format(
                    self.input_dim
                )
            )
        return self.net(features.float())


class SharedResidualUtilityScorer(nn.Module):
    """Score every residual from its one-block response with shared weights.

    A small residual-ID embedding supplies task-specific bias while the main
    scorer is shared, so parameter growth is linear and every current scorer
    invocation can rank both old and newly added residuals.
    """

    def __init__(
        self,
        residual_feature_dim: int,
        context_dim: int,
        residual_count: int,
        architecture: str = "mlp",
        hidden_dim: int = 256,
        id_embedding_dim: int = 16,
    ):
        super().__init__()
        self.residual_feature_dim = int(residual_feature_dim)
        self.context_dim = int(context_dim)
        self.residual_count = int(residual_count)
        self.architecture = str(architecture)
        self.hidden_dim = int(hidden_dim)
        self.id_embedding_dim = int(id_embedding_dim)
        self.residual_embedding = nn.Embedding(
            self.residual_count, self.id_embedding_dim
        )
        input_dim = (
            self.residual_feature_dim + self.context_dim + self.id_embedding_dim
        )
        if self.architecture == "linear":
            self.scorer = nn.Linear(input_dim, 1)
        elif self.architecture == "mlp":
            self.scorer = nn.Sequential(
                nn.Linear(input_dim, self.hidden_dim),
                nn.GELU(),
                nn.Linear(self.hidden_dim, 1),
            )
        else:
            raise ValueError("architecture must be 'linear' or 'mlp'")
        nn.init.trunc_normal_(self.residual_embedding.weight, std=0.02)
        for module in self.scorer.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                nn.init.zeros_(module.bias)

    def forward(
        self, residual_features: torch.Tensor, context: torch.Tensor
    ) -> torch.Tensor:
        if residual_features.ndim != 3:
            raise ValueError("residual features must be [batch, residuals, dim]")
        batch, residuals, feature_dim = residual_features.shape
        if residuals != self.residual_count or feature_dim != self.residual_feature_dim:
            raise ValueError("residual feature shape does not match scorer")
        if context.shape != (batch, self.context_dim):
            raise ValueError("context shape does not match scorer")
        normalized = F.normalize(residual_features.float(), p=2, dim=2)
        expanded_context = context.float().unsqueeze(1).expand(-1, residuals, -1)
        ids = torch.arange(residuals, device=residual_features.device)
        embedding = self.residual_embedding(ids).unsqueeze(0).expand(batch, -1, -1)
        joined = torch.cat([normalized, expanded_context, embedding], dim=2)
        return self.scorer(joined).squeeze(2)


def standardize_features(
    features: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> torch.Tensor:
    return (features.float() - mean.float()) / std.float().clamp_min(1.0e-6)


def teacher_distribution(
    utilities: torch.Tensor, temperature: float = 1.0
) -> torch.Tensor:
    return torch.softmax(utilities.float() / max(float(temperature), 1.0e-6), dim=1)


def residual_utility_loss(
    router_logits: torch.Tensor,
    teacher_utilities: torch.Tensor,
    winners: torch.Tensor,
    teacher_temperature: float = 1.0,
    router_temperature: float = 1.0,
    winner_ce_weight: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """KL utility distillation plus direct entropy-winner cross entropy."""
    router_temperature = max(float(router_temperature), 1.0e-6)
    target = teacher_distribution(teacher_utilities, teacher_temperature)
    log_probability = torch.log_softmax(router_logits / router_temperature, dim=1)
    kl = F.kl_div(log_probability, target, reduction="batchmean")
    ce = F.cross_entropy(router_logits, winners.long())
    total = kl * (router_temperature ** 2) + float(winner_ce_weight) * ce
    return {"loss": total, "kl": kl, "ce": ce}


def fixed_topk_mask(router_logits: torch.Tensor, topk: int) -> torch.Tensor:
    count = min(max(1, int(topk)), int(router_logits.size(1)))
    indices = torch.topk(router_logits, k=count, dim=1).indices
    mask = torch.zeros_like(router_logits, dtype=torch.bool)
    mask.scatter_(1, indices, True)
    return mask


def aps_conformity_scores(
    router_logits: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Deterministic APS score: cumulative mass through the labelled class."""
    probability = torch.softmax(
        router_logits.float() / max(float(temperature), 1.0e-6), dim=1
    )
    sorted_probability, order = torch.sort(probability, dim=1, descending=True)
    cumulative = torch.cumsum(sorted_probability, dim=1)
    inverse = torch.empty_like(order)
    positions = torch.arange(order.size(1), device=order.device).view(1, -1)
    inverse.scatter_(1, order, positions.expand_as(order))
    label_position = inverse.gather(1, labels.long().view(-1, 1))
    return cumulative.gather(1, label_position).squeeze(1)


def conformal_higher_quantile(scores: torch.Tensor, alpha: float) -> float:
    """Finite-sample split-conformal higher quantile."""
    if scores.ndim != 1 or scores.numel() == 0:
        raise ValueError("calibration scores must be a non-empty vector")
    alpha = min(max(float(alpha), 0.0), 1.0)
    count = int(scores.numel())
    rank = int(math.ceil((count + 1) * (1.0 - alpha)))
    rank = min(max(rank, 1), count)
    sorted_scores = torch.sort(scores.detach().float()).values
    return float(sorted_scores[rank - 1].item())


def calibrate_aps_quantile(
    router_logits: torch.Tensor,
    labels: torch.Tensor,
    alpha: float,
    temperature: float = 1.0,
) -> float:
    scores = aps_conformity_scores(router_logits, labels, temperature)
    return conformal_higher_quantile(scores, alpha)


def aps_candidate_mask(
    router_logits: torch.Tensor,
    quantile: float,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Return APS sets, including the first class whose mass crosses q."""
    probability = torch.softmax(
        router_logits.float() / max(float(temperature), 1.0e-6), dim=1
    )
    sorted_probability, order = torch.sort(probability, dim=1, descending=True)
    cumulative_before = (
        torch.cumsum(sorted_probability, dim=1) - sorted_probability
    )
    sorted_keep = cumulative_before < float(quantile)
    sorted_keep[:, 0] = True
    mask = torch.zeros_like(sorted_keep)
    mask.scatter_(1, order, sorted_keep)
    return mask


@dataclass
class CandidateMetrics:
    winner_coverage: float
    prediction_match: float
    candidate_accuracy: float
    mean_k: float
    median_k: float
    p90_k: float
    p95_k: float
    max_k: int

    def as_dict(self):
        return dict(self.__dict__)


def serialize_router(
    router: ResidualUtilityRouter,
    feature_mean: torch.Tensor,
    feature_std: torch.Tensor,
) -> Dict[str, object]:
    return {
        "input_dim": router.input_dim,
        "residual_count": router.residual_count,
        "architecture": router.architecture,
        "hidden_dim": router.hidden_dim,
        "feature_mean": feature_mean.detach().cpu(),
        "feature_std": feature_std.detach().cpu(),
        "state_dict": {
            key: value.detach().cpu() for key, value in router.state_dict().items()
        },
    }


def deserialize_router(payload: Dict[str, object], device):
    router = ResidualUtilityRouter(
        int(payload["input_dim"]),
        int(payload["residual_count"]),
        str(payload["architecture"]),
        int(payload["hidden_dim"]),
    )
    router.load_state_dict(payload["state_dict"])
    router.to(device).eval()
    for parameter in router.parameters():
        parameter.requires_grad_(False)
    return router
