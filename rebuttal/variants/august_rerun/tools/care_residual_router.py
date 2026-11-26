"""CaRE-inspired task-growing routing policies for ECR-LoRA residual banks.

The module is intentionally independent from the ECR-LoRA network classes.  A
task ``t`` owns one frozen linear policy whose output covers residuals
``0, ..., t``.  Policies are trained from current-task examples through the
existing task-local classifier; no residual/expert labels are required.

At inference, a cheap level-1 selector chooses a small number of policies.
Each selected policy proposes Top-K residuals, and the existing entropy-guided
ECR-LoRA classifier is evaluated only on their union.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


TaskRanges = Sequence[Tuple[int, int]]


class ResidualRoutingPolicy(nn.Module):
    """One task-owned routing policy with immutable output dimensionality."""

    def __init__(self, feature_dim: int, num_accessible_residuals: int):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.num_accessible_residuals = int(num_accessible_residuals)
        if self.feature_dim <= 0 or self.num_accessible_residuals <= 0:
            raise ValueError("policy dimensions must be positive")
        self.proj = nn.Linear(self.feature_dim, self.num_accessible_residuals)
        nn.init.trunc_normal_(self.proj.weight, std=0.02)
        nn.init.zeros_(self.proj.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2 or features.size(1) != self.feature_dim:
            raise ValueError(
                "policy features must have shape [batch, {}]".format(self.feature_dim)
            )
        # ECR-LoRA's final ViT representation is already layer-normalized.  L2
        # normalization removes task-dependent norm drift without adding a
        # trainable normalizer that would itself need continual protection.
        return self.proj(F.normalize(features.float(), p=2, dim=1))


class ResidualClassPerceptron(nn.Module):
    """Task-local class head over an After-Residual routing feature."""

    def __init__(self, feature_dim: int, class_count: int):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.class_count = int(class_count)
        if self.feature_dim <= 0 or self.class_count <= 1:
            raise ValueError("perceptron dimensions must be valid")
        self.proj = nn.Linear(self.feature_dim, self.class_count)
        nn.init.trunc_normal_(self.proj.weight, std=0.02)
        nn.init.zeros_(self.proj.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2 or features.size(1) != self.feature_dim:
            raise ValueError(
                "perceptron features must have shape [batch, {}]".format(
                    self.feature_dim
                )
            )
        return self.proj(F.normalize(features.float(), p=2, dim=1))


def masked_topk_softmax(
    logits: torch.Tensor,
    topk: int | None,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Return dense or Top-K-renormalized routing weights."""
    if logits.ndim != 2:
        raise ValueError("router logits must have shape [batch, residuals]")
    temperature = max(float(temperature), 1.0e-6)
    scaled = logits / temperature
    if topk is None or int(topk) <= 0 or int(topk) >= scaled.size(1):
        return torch.softmax(scaled, dim=1)
    keep_count = min(int(topk), int(scaled.size(1)))
    indices = torch.topk(scaled, k=keep_count, dim=1).indices
    keep = torch.zeros_like(scaled, dtype=torch.bool)
    keep.scatter_(1, indices, True)
    return torch.softmax(scaled.masked_fill(~keep, -100.0), dim=1)


def compose_residual_features(
    expert_features: torch.Tensor,
    routing_weights: torch.Tensor,
) -> torch.Tensor:
    """Mix already-computed residual features for router supervision.

    Args:
        expert_features: ``[batch, residuals, feature_dim]``.
        routing_weights: ``[batch, residuals]`` and row-normalized.
    """
    if expert_features.ndim != 3 or routing_weights.ndim != 2:
        raise ValueError("invalid expert feature or routing weight rank")
    if expert_features.shape[:2] != routing_weights.shape:
        raise ValueError("expert and routing shapes do not match")
    return torch.einsum("be,bed->bd", routing_weights, expert_features.float())


def task_local_cosine_logits(
    features: torch.Tensor,
    classifier_weight: torch.Tensor,
    sigma: torch.Tensor | float,
) -> torch.Tensor:
    """Apply a frozen ECR-LoRA task-local cosine classifier block."""
    logits = F.linear(
        F.normalize(features.float(), p=2, dim=1),
        F.normalize(classifier_weight.float(), p=2, dim=1),
    )
    if torch.is_tensor(sigma):
        return logits * sigma.float()
    return logits * float(sigma)


def normalized_negative_entropy_from_task_logits(
    task_logits: torch.Tensor,
) -> torch.Tensor:
    """ECR-LoRA level-1 policy score with class-count normalization.

    ``task_logits`` has shape ``[batch, tasks, classes_per_task]``.  Higher
    returned scores denote more confident policies.
    """
    if task_logits.ndim != 3:
        raise ValueError("task logits must have shape [batch, tasks, classes]")
    probs = torch.softmax(task_logits.float(), dim=2)
    negative_entropy = (probs * torch.log(probs.clamp_min(1.0e-12))).sum(dim=2)
    return negative_entropy / math.log(max(2, int(task_logits.size(2))))


def select_level1_policies(task_logits: torch.Tensor, topm: int) -> torch.Tensor:
    """Select Top-M policies from normalized core task entropy."""
    scores = normalized_negative_entropy_from_task_logits(task_logits)
    count = min(max(1, int(topm)), int(scores.size(1)))
    return torch.topk(scores, k=count, dim=1).indices


def select_level1_perceptrons(
    per_task_logits: Sequence[torch.Tensor], topm: int
) -> torch.Tensor:
    """Select task policies by normalized entropy from task-owned heads."""
    if not per_task_logits:
        raise ValueError("per-task logits cannot be empty")
    logits = torch.stack(list(per_task_logits), dim=1)
    return select_level1_policies(logits, topm)


def candidate_mask_from_policy_outputs(
    policy_ids: torch.Tensor,
    policy_logits: Sequence[torch.Tensor],
    task_count: int,
    topk_experts: int,
    include_policy_residual: bool = True,
) -> torch.Tensor:
    """Build the union of residuals proposed by selected policies.

    ``policy_logits[j]`` corresponds to ``policy_ids[:, j]``.  Rows can have
    different accessible residual counts, so logits are supplied as a sequence
    whose elements may be padded with ``-inf`` to ``task_count``.
    """
    if policy_ids.ndim != 2 or len(policy_logits) != policy_ids.size(1):
        raise ValueError("policy ids/logits do not describe the same selections")
    batch_size = int(policy_ids.size(0))
    task_count = int(task_count)
    candidate = torch.zeros(
        batch_size, task_count, dtype=torch.bool, device=policy_ids.device
    )
    rows = torch.arange(batch_size, device=policy_ids.device)
    for column, logits in enumerate(policy_logits):
        if logits.shape != (batch_size, task_count):
            raise ValueError("policy logits must be padded to [batch, task_count]")
        accessible = torch.isfinite(logits)
        accessible_count = accessible.sum(dim=1)
        # All real policies expose at least one residual.  Top-K is clamped per
        # row by padding inaccessible entries with -inf.
        keep_count = min(max(1, int(topk_experts)), task_count)
        top = torch.topk(logits, k=keep_count, dim=1).indices
        valid = accessible.gather(1, top)
        candidate[rows.unsqueeze(1).expand_as(top)[valid], top[valid]] = True
        if include_policy_residual:
            owner = policy_ids[:, column]
            candidate[rows, owner] = True
        # A row with fewer than global K accessible experts may return padded
        # indices; the validity mask above ensures they are never activated.
        if bool((accessible_count <= 0).any().item()):
            raise ValueError("a selected policy has no accessible residual")
    return candidate


def entropy_guided_scores(
    core_task_logits: torch.Tensor,
    residual_task_logits: torch.Tensor,
    beta: float = 4.0,
    candidate_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply the repository's existing entropy-guided score formula."""
    if core_task_logits.shape != residual_task_logits.shape:
        raise ValueError("core and residual task logits must have identical shapes")
    local_probability = torch.softmax(residual_task_logits.float(), dim=2)
    prior = normalized_negative_entropy_from_task_logits(core_task_logits)
    score = local_probability + float(beta) * prior.unsqueeze(2)
    if candidate_mask is not None:
        if candidate_mask.shape != score.shape[:2]:
            raise ValueError("candidate mask must have shape [batch, tasks]")
        score = score.masked_fill(~candidate_mask.unsqueeze(2), -1.0e9)
    return score


@dataclass
class RouterTrainingSummary:
    task_id: int
    samples: int
    epochs: int
    topk: int
    dense_warmup_epochs: int
    initial_loss: float
    final_loss: float
    initial_accuracy: float
    final_accuracy: float
    self_topk_rate: float
    mean_self_weight: float
    mean_entropy: float

    def as_dict(self) -> Dict[str, float | int]:
        return dict(self.__dict__)


def serialize_policy(policy: ResidualRoutingPolicy) -> Dict[str, object]:
    return {
        "feature_dim": int(policy.feature_dim),
        "num_accessible_residuals": int(policy.num_accessible_residuals),
        "state_dict": {key: value.detach().cpu() for key, value in policy.state_dict().items()},
    }


def deserialize_policy(payload: Dict[str, object], device: torch.device | str):
    policy = ResidualRoutingPolicy(
        int(payload["feature_dim"]), int(payload["num_accessible_residuals"])
    )
    policy.load_state_dict(payload["state_dict"])
    policy.to(device)
    policy.eval()
    for parameter in policy.parameters():
        parameter.requires_grad_(False)
    return policy


def serialize_perceptron(perceptron: ResidualClassPerceptron) -> Dict[str, object]:
    return {
        "feature_dim": int(perceptron.feature_dim),
        "class_count": int(perceptron.class_count),
        "state_dict": {
            key: value.detach().cpu()
            for key, value in perceptron.state_dict().items()
        },
    }


def deserialize_perceptron(payload: Dict[str, object], device: torch.device | str):
    perceptron = ResidualClassPerceptron(
        int(payload["feature_dim"]), int(payload["class_count"])
    )
    perceptron.load_state_dict(payload["state_dict"])
    perceptron.to(device)
    perceptron.eval()
    for parameter in perceptron.parameters():
        parameter.requires_grad_(False)
    return perceptron
