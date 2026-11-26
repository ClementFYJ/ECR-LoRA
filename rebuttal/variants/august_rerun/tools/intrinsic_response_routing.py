"""Inference-only routing from intrinsic ECR-LoRA residual responses.

The first residual attention block receives the same normalized split tokens
for every task.  Its task-specific q/v LoRA operators are therefore cheap,
content-dependent keys that can be evaluated before any full residual suffix.
This module uses their normalized response followed by Sparsemax to construct a
variable-size candidate set.  It does not modify model parameters or training.
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, Sequence, Tuple

import torch
import torch.nn.functional as F

from models.intrinsic_lora_keys import (
    normalized_key_response,
    normalized_operator_response,
)
from tools.inference_utils import _all_task_logits_from_features


TaskRanges = Sequence[Tuple[int, int]]


def sparsemax(scores: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Project scores onto the probability simplex (Martins & Astudillo, 2016)."""
    if scores.numel() == 0:
        return scores
    dim = int(dim)
    if dim < 0:
        dim += scores.dim()
    if not 0 <= dim < scores.dim():
        raise ValueError("invalid sparsemax dimension")

    shifted = scores - scores.max(dim=dim, keepdim=True).values
    sorted_scores = torch.sort(shifted, dim=dim, descending=True).values
    cumulative = sorted_scores.cumsum(dim)
    size = scores.size(dim)
    ranks_shape = [1] * scores.dim()
    ranks_shape[dim] = size
    ranks = torch.arange(
        1, size + 1, device=scores.device, dtype=scores.dtype
    ).view(ranks_shape)
    support = 1.0 + ranks * sorted_scores > cumulative
    support_size = support.sum(dim=dim, keepdim=True).clamp_min(1)
    threshold_sum = cumulative.gather(dim, support_size - 1)
    threshold = (threshold_sum - 1.0) / support_size.to(scores.dtype)
    output = torch.clamp(shifted - threshold, min=0.0)
    # The closed form already sums to one; this division only removes tiny
    # floating-point drift without changing exact zeros.
    return output / output.sum(dim=dim, keepdim=True).clamp_min(
        torch.finfo(output.dtype).tiny
    )


def taskwise_layer_norm(scores: torch.Tensor, eps: float = 1.0e-5) -> torch.Tensor:
    """Per-sample LayerNorm across residual/task scores, without parameters."""
    if scores.ndim != 2:
        raise ValueError("routing scores must have shape [batch, tasks]")
    centered = scores - scores.mean(dim=1, keepdim=True)
    variance = centered.pow(2).mean(dim=1, keepdim=True)
    return centered / torch.sqrt(variance + float(eps))


def lora_operator_frobenius_sq(module) -> torch.Tensor:
    """Compute ||B A||_F^2 in O(d r^2), without materializing a d-by-d matrix."""
    matrix_a = module.lora_A.weight.float()
    matrix_b = module.lora_B.weight.float()
    gram_b = matrix_b.transpose(0, 1) @ matrix_b
    gram_a = matrix_a @ matrix_a.transpose(0, 1)
    return torch.clamp((gram_b * gram_a).sum(), min=0.0)


def first_residual_block(net):
    positions = list(getattr(net.image_encoder, "specific_pos", []))
    if not positions:
        raise RuntimeError("the network has no task-specific residual block")
    position = int(min(positions))
    split = net.image_encoder.routing_split_index()
    if split is None or int(split) != position:
        raise RuntimeError("intrinsic routing requires residuals to start at the routing split")
    return position, net.image_encoder.blocks[position]


def _projection_modules(attention, projection: str):
    modules = getattr(attention, "lora_{}".format(str(projection)), None)
    if modules is None:
        raise RuntimeError("projection {} has no task-specific LoRA".format(projection))
    return modules


@torch.no_grad()
def intrinsic_response_scores_from_normalized_tokens(
    net,
    normalized_tokens: torch.Tensor,
    task_count: int,
    projections: Iterable[str] = ("q", "v"),
    eps: float = 1.0e-12,
) -> torch.Tensor:
    """Return rho_s in [0,1] for every sample and seen residual.

    For each token and LoRA operator M=BA, the score is
    ``||M h||^2 / (||M||_F^2 ||h||^2 + eps)``.  The Frobenius inequality makes
    it bounded by one.  Scores are averaged across tokens and projections.
    """
    task_count = int(task_count)
    if task_count <= 0:
        raise ValueError("task_count must be positive")
    _, block = first_residual_block(net)
    projection_names = tuple(str(item) for item in projections)
    if not projection_names:
        raise ValueError("at least one projection is required")

    tokens = normalized_tokens.float()
    input_norm_sq = tokens.pow(2).sum(dim=-1)
    task_scores = tokens.new_zeros((tokens.size(0), task_count))
    for projection in projection_names:
        modules = _projection_modules(block.attn, projection)
        if task_count > len(modules):
            raise ValueError(
                "requested {} tasks but projection {} contains {} LoRAs".format(
                    task_count, projection, len(modules)
                )
            )
        projection_scores = []
        for task_id in range(task_count):
            module = modules[task_id]
            # Explicit F.linear keeps the routing computation visible and
            # avoids hooks or changes to the model's normal forward path.
            low_rank = F.linear(tokens, module.lora_A.weight.float())
            response = F.linear(low_rank, module.lora_B.weight.float())
            numerator = response.pow(2).sum(dim=-1)
            operator_norm_sq = lora_operator_frobenius_sq(module)
            denominator = operator_norm_sq * input_norm_sq + float(eps)
            ratio = numerator / denominator
            projection_scores.append(ratio.mean(dim=1))
        task_scores += torch.stack(projection_scores, dim=1)
    task_scores /= float(len(projection_names))
    return task_scores.clamp(min=0.0, max=1.0)


@torch.no_grad()
def intrinsic_response_scores(
    net,
    prefix_tokens: torch.Tensor,
    task_count: int,
    projections: Iterable[str] = ("q", "v"),
    eps: float = 1.0e-12,
) -> torch.Tensor:
    """Apply the first residual block's actual attention LayerNorm, then score."""
    _, block = first_residual_block(net)
    normalized_tokens = block.norm1(prefix_tokens)
    return intrinsic_response_scores_from_normalized_tokens(
        net,
        normalized_tokens,
        task_count,
        projections=projections,
        eps=eps,
    )


@torch.no_grad()
def build_intrinsic_probe_bank(
    net,
    task_count: int,
    projections: Iterable[str] = ("q", "v"),
) -> Dict[str, torch.Tensor]:
    """Stack A and precompute G=B^T B for one checkpoint.

    The bank is deployment state derived only from frozen LoRA parameters; it
    introduces no trainable parameters.  ``operator_norm_sq`` equals
    ``||B A||_F^2`` and is used by the normalized response denominator.
    """
    task_count = int(task_count)
    _, block = first_residual_block(net)
    projection_names = tuple(str(item) for item in projections)
    matrices_a = []
    gram_b = []
    operator_norms = []
    for task_id in range(task_count):
        task_a = []
        task_g = []
        task_norm = []
        for projection in projection_names:
            module = _projection_modules(block.attn, projection)[task_id]
            matrix_a = module.lora_A.weight.detach().float()
            matrix_b = module.lora_B.weight.detach().float()
            matrix_g = matrix_b.transpose(0, 1) @ matrix_b
            gram_a = matrix_a @ matrix_a.transpose(0, 1)
            task_a.append(matrix_a)
            task_g.append(matrix_g)
            task_norm.append(torch.clamp((matrix_g * gram_a).sum(), min=0.0))
        matrices_a.append(torch.stack(task_a, dim=0))
        gram_b.append(torch.stack(task_g, dim=0))
        operator_norms.append(torch.stack(task_norm, dim=0))
    return {
        "A": torch.stack(matrices_a, dim=0),  # [T, P, r, d]
        "G": torch.stack(gram_b, dim=0),  # [T, P, r, r]
        "operator_norm_sq": torch.stack(operator_norms, dim=0),  # [T, P]
        "projections": projection_names,
    }


def _cached_intrinsic_probe_bank(
    net,
    task_count: int,
    projections: Iterable[str],
) -> Dict[str, torch.Tensor]:
    projection_names = tuple(str(item) for item in projections)
    key = (int(task_count), projection_names)
    cache = getattr(net, "_intrinsic_probe_bank_cache", None)
    if cache is None:
        cache = {}
        setattr(net, "_intrinsic_probe_bank_cache", cache)
    if key not in cache:
        cache[key] = build_intrinsic_probe_bank(
            net, int(task_count), projections=projection_names
        )
    return cache[key]


@torch.no_grad()
def intrinsic_response_scores_gram(
    net,
    prefix_tokens: torch.Tensor,
    task_count: int,
    token_mode: str = "all",
    projections: Iterable[str] = ("q", "v"),
    eps: float = 1.0e-12,
) -> torch.Tensor:
    """Batched intrinsic response using u=A h and ||B A h||^2=u^T G u.

    ``token_mode='all'`` is algebraically equivalent to the explicit all-token
    implementation.  ``token_mode='cls'`` probes only the split CLS token.
    """
    _, block = first_residual_block(net)
    tokens = block.norm1(prefix_tokens).float()
    mode = str(token_mode).lower().replace("-", "_")
    if mode in {"cls", "cls_only"}:
        tokens = tokens[:, 0, :]
    elif mode not in {"all", "all_tokens", "tokens"}:
        raise ValueError("unknown token mode {}".format(token_mode))

    bank = _cached_intrinsic_probe_bank(net, task_count, projections)
    matrix_a = bank["A"]
    matrix_g = bank["G"]
    operator_norm_sq = bank["operator_norm_sq"]
    if tokens.dim() == 2:
        # u: [batch, task, projection, rank]
        low_rank = torch.einsum("bd,tprd->btpr", tokens, matrix_a)
        energy = torch.einsum(
            "btpr,tprq,btpq->btp", low_rank, matrix_g, low_rank
        )
        input_norm_sq = tokens.pow(2).sum(dim=-1)
        denominator = (
            input_norm_sq[:, None, None] * operator_norm_sq[None, :, :]
            + float(eps)
        )
        score = (energy / denominator).mean(dim=2)
    else:
        # u: [batch, task, token, projection, rank]
        low_rank = torch.einsum("bnd,tprd->btnpr", tokens, matrix_a)
        energy = torch.einsum(
            "btnpr,tprq,btnpq->btnp", low_rank, matrix_g, low_rank
        )
        input_norm_sq = tokens.pow(2).sum(dim=-1)
        denominator = (
            input_norm_sq[:, None, :, None]
            * operator_norm_sq[None, :, None, :]
            + float(eps)
        )
        score = (energy / denominator).mean(dim=(2, 3))
    return score.clamp(min=0.0, max=1.0)


@torch.no_grad()
def intrinsic_spectral_scores_gram(
    net,
    prefix_tokens: torch.Tensor,
    task_count: int,
    token_mode: str = "all",
    projections: Iterable[str] = ("q", "v"),
    eps: float = 1.0e-12,
) -> torch.Tensor:
    """Return unnormalised full-spectrum LoRA response magnitudes.

    If ``BA = U S V^T``, SpectR's aligned low-rank routing score is
    ``||S V^T h||_2``.  Because ``U`` has orthonormal columns, this is exactly
    ``||BAh||_2`` and can be evaluated from the existing low-rank Gram bank as
    ``sqrt((Ah)^T (B^T B) (Ah))``.  Unlike ``intrinsic_response_scores_gram``
    this deliberately retains between-adapter operator scale.

    SpectR is token- and layer-local.  For image-level routing we average the
    fixed first-residual-block q/v magnitudes across the selected tokens and
    projections; no temperature, learned weight, or response normalisation is
    introduced here.
    """
    _, block = first_residual_block(net)
    tokens = block.norm1(prefix_tokens).float()
    mode = str(token_mode).lower().replace("-", "_")
    if mode in {"cls", "cls_only"}:
        tokens = tokens[:, 0, :]
    elif mode not in {"all", "all_tokens", "tokens"}:
        raise ValueError("unknown token mode {}".format(token_mode))

    bank = _cached_intrinsic_probe_bank(net, task_count, projections)
    matrix_a = bank["A"]
    matrix_g = bank["G"]
    if tokens.dim() == 2:
        low_rank = torch.einsum("bd,tprd->btpr", tokens, matrix_a)
        energy = torch.einsum(
            "btpr,tprq,btpq->btp", low_rank, matrix_g, low_rank
        )
        return energy.clamp_min(float(eps)).sqrt().mean(dim=2)

    low_rank = torch.einsum("bnd,tprd->btnpr", tokens, matrix_a)
    energy = torch.einsum(
        "btnpr,tprq,btnpq->btnp", low_rank, matrix_g, low_rank
    )
    return energy.clamp_min(float(eps)).sqrt().mean(dim=(2, 3))


@torch.no_grad()
def pathway_activation_scores(
    net,
    prefix_tokens: torch.Tensor,
    task_count: int,
    token_mode: str = "all",
    projections: Iterable[str] = ("q", "v"),
) -> torch.Tensor:
    """Return PASs-style raw down-projection activation energy.

    PASs-guided reweighting (Hou et al., ACL 2026) uses
    ``||A_e h||_2^2 / r``.  This differs from both the normalized ``BAh``
    intrinsic score and SpectR's raw ``||BAh||``: the up-projection ``B`` is
    deliberately absent.  For image routing we average this fixed score over
    the first residual block's q/v projections and either all tokens or CLS.
    """
    _, block = first_residual_block(net)
    tokens = block.norm1(prefix_tokens).float()
    mode = str(token_mode).lower().replace("-", "_")
    if mode in {"cls", "cls_only"}:
        tokens = tokens[:, 0, :]
    elif mode not in {"all", "all_tokens", "tokens"}:
        raise ValueError("unknown token mode {}".format(token_mode))
    bank = _cached_intrinsic_probe_bank(net, task_count, projections)
    matrix_a = bank["A"]
    if tokens.dim() == 2:
        low_rank = torch.einsum("bd,tprd->btpr", tokens, matrix_a)
        return low_rank.pow(2).mean(dim=(2, 3))
    low_rank = torch.einsum("bnd,tprd->btnpr", tokens, matrix_a)
    return low_rank.pow(2).mean(dim=(2, 3, 4))


@torch.no_grad()
def key_sliced_response_scores(
    net,
    prefix_tokens: torch.Tensor,
    task_count: int,
    key_rank: int = 2,
    token_mode: str = "all",
    projections: Iterable[str] = ("q", "v"),
    score_mode: str = "a_subspace",
    eps: float = 1.0e-8,
) -> torch.Tensor:
    """Score the rank slice trained by Self-Indexing Residual LoRA.

    Unlike the earlier post-hoc PASs probe, this reads only the rank rows that
    were explicitly trained as retrieval keys and uses the same scale-free
    score as the training loss.  No ``B`` matrix or residual suffix is needed.
    """
    task_count = int(task_count)
    score_mode = str(score_mode).lower().replace("-", "_")
    projection_names = tuple(str(item) for item in projections)
    tokens = net.intrinsic_key_tokens(prefix_tokens, token_mode=token_mode)
    if score_mode == "ba_operator":
        matrix_a, matrix_b = net.intrinsic_operator_bank(
            task_count,
            key_rank=int(key_rank),
            projections=projection_names,
        )
        response = normalized_operator_response(
            tokens, matrix_a, matrix_b, eps=eps
        )
    elif score_mode == "a_subspace":
        keys = net.intrinsic_key_bank(
            task_count,
            key_rank=int(key_rank),
            projections=projection_names,
        )
        response = normalized_key_response(tokens, keys, eps=eps)
    else:
        raise ValueError("unknown intrinsic key score mode {}".format(score_mode))
    return response.clamp(0.0, 1.0)


def sparse_route_from_response(
    response: torch.Tensor,
    temperature: float = 1.0,
    layer_norm_eps: float = 1.0e-5,
) -> Dict[str, torch.Tensor]:
    temperature = float(temperature)
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    normalized = taskwise_layer_norm(response, eps=layer_norm_eps)
    weights = sparsemax(normalized / temperature, dim=1)
    selected = weights > 0.0
    return {
        "response": response,
        "normalized_response": normalized,
        "weights": weights,
        "selected_mask": selected,
        "support_size": selected.sum(dim=1),
    }


@torch.no_grad()
def intrinsic_sparse_route(
    net,
    prefix_tokens: torch.Tensor,
    task_count: int,
    projections: Iterable[str] = ("q", "v"),
    response_eps: float = 1.0e-12,
    layer_norm_eps: float = 1.0e-5,
    temperature: float = 1.0,
    implementation: str = "explicit",
    token_mode: str = "all",
) -> Dict[str, torch.Tensor]:
    if str(implementation).lower() in {"gram", "bank", "batched"}:
        response = intrinsic_response_scores_gram(
            net,
            prefix_tokens,
            task_count,
            token_mode=token_mode,
            projections=projections,
            eps=response_eps,
        )
    else:
        if str(token_mode).lower() not in {"all", "all_tokens", "tokens"}:
            raise ValueError("explicit implementation supports all tokens only")
        response = intrinsic_response_scores(
            net,
            prefix_tokens,
            task_count,
            projections=projections,
            eps=response_eps,
        )
    return sparse_route_from_response(
        response,
        temperature=temperature,
        layer_norm_eps=layer_norm_eps,
    )


def entropy_core_prior_scores(
    core_logits: torch.Tensor,
    residual_logits: torch.Tensor,
    ranges: TaskRanges,
    beta: float = 4.0,
) -> torch.Tensor:
    """Return the repository's existing entropy-guided score in global layout."""
    if core_logits.shape != residual_logits.shape:
        raise ValueError("core and residual logits must have identical shapes")
    score = core_logits.new_full(core_logits.shape, float("-inf"))
    for task_id, (start, end) in enumerate(ranges):
        core_probability = torch.softmax(core_logits[:, start:end], dim=1)
        negative_entropy = (
            core_probability * torch.log(core_probability.clamp_min(1.0e-12))
        ).sum(dim=1, keepdim=True) / math.log(max(2, int(end - start)))
        local_probability = torch.softmax(residual_logits[:, start:end], dim=1)
        score[:, start:end] = local_probability + float(beta) * negative_entropy
    return score


def mask_global_task_scores(
    global_scores: torch.Tensor,
    selected_mask: torch.Tensor,
    ranges: TaskRanges,
) -> torch.Tensor:
    if selected_mask.shape != (global_scores.size(0), len(ranges)):
        raise ValueError("selected_mask has the wrong shape")
    output = global_scores.clone()
    for task_id, (start, end) in enumerate(ranges):
        output[:, start:end] = output[:, start:end].masked_fill(
            ~selected_mask[:, task_id : task_id + 1], float("-inf")
        )
    return output


def support_size_statistics(support_size: torch.Tensor, total_tasks: int) -> Dict[str, object]:
    counts = support_size.detach().long().cpu().flatten()
    if counts.numel() == 0:
        raise ValueError("support_size must be non-empty")
    total_tasks = int(total_tasks)
    quantiles = torch.quantile(
        counts.float(), torch.tensor([0.5, 0.9, 0.95], dtype=torch.float32)
    )
    histogram = torch.bincount(counts, minlength=total_tasks + 1)[1 : total_tasks + 1]
    sample_count = int(counts.numel())
    mean = float(counts.float().mean().item())
    return {
        "samples": sample_count,
        "total_tasks": total_tasks,
        "mean": mean,
        "median": float(quantiles[0].item()),
        "p90": float(quantiles[1].item()),
        "p95": float(quantiles[2].item()),
        "min": int(counts.min().item()),
        "max": int(counts.max().item()),
        "residual_fraction": mean / float(total_tasks),
        "residual_only_analytic_speedup": float(total_tasks) / mean,
        "histogram": {
            str(index): {
                "count": int(value),
                "ratio": float(value) / float(sample_count),
            }
            for index, value in enumerate(histogram.tolist(), start=1)
        },
    }


@torch.no_grad()
def core_logits_from_prefix(net, prefix_tokens: torch.Tensor, task_count: int):
    """Run the core suffix once from an already computed shared prefix."""
    encoder = net.image_encoder
    backups = net._drop_specific_backups()
    try:
        current_task = max(0, int(net._cur_task))
        tokens = encoder.forward_feature_from_prefix_tokens(
            prefix_tokens, task_id=current_task, use_new=True
        )
    finally:
        net._restore_backups(backups)
    return _all_task_logits_from_features(
        net, tokens[:, 0, :], int(task_count), net.fc.out_features
    )


@torch.no_grad()
def cached_all_residual_logits_from_prefix(
    net, inputs: torch.Tensor, prefix_tokens: torch.Tensor, task_count: int
) -> torch.Tensor:
    logits = prefix_tokens.new_full(
        (prefix_tokens.size(0), net.fc.out_features), -1.0e9
    )
    for task_id in range(int(task_count)):
        start, end = net._task_class_range(task_id)
        features = net.encode_task_features(
            inputs,
            task_id,
            use_new=True,
            prefix_tokens=prefix_tokens,
        )
        logits[:, start:end] = net.fc.forward_all(
            features,
            task_id,
            inc=net.increment,
            feature_dim=net.feature_dim,
        )
    return logits


@torch.no_grad()
def entropy_cached_allscan_online(net, inputs: torch.Tensor, task_count: int):
    encoder = net.image_encoder
    prefix = encoder.forward_prefix_tokens(inputs, use_new=True)
    core_logits = core_logits_from_prefix(net, prefix, task_count)
    residual_logits = cached_all_residual_logits_from_prefix(
        net, inputs, prefix, task_count
    )
    ranges = [net._task_class_range(task_id) for task_id in range(int(task_count))]
    score = entropy_core_prior_scores(core_logits, residual_logits, ranges)
    return {
        "prediction": score.argmax(dim=1),
        "score": score,
        "core_logits": core_logits,
        "residual_logits": residual_logits,
    }


@torch.no_grad()
def intrinsic_filtered_entropy_online(net, inputs: torch.Tensor, task_count: int):
    """Sparse route, run selected residual suffixes, then use existing entropy score."""
    return intrinsic_filtered_entropy_online_configured(
        net,
        inputs,
        task_count,
        token_mode="all",
        temperature=1.0,
        implementation="explicit",
    )


@torch.no_grad()
def intrinsic_filtered_entropy_online_configured(
    net,
    inputs: torch.Tensor,
    task_count: int,
    token_mode: str = "all",
    temperature: float = 1.0,
    implementation: str = "gram",
):
    """Configured sparse route followed by the unchanged entropy score."""
    task_count = int(task_count)
    encoder = net.image_encoder
    prefix = encoder.forward_prefix_tokens(inputs, use_new=True)
    route = intrinsic_sparse_route(
        net,
        prefix,
        task_count,
        temperature=temperature,
        implementation=implementation,
        token_mode=token_mode,
    )
    core_logits = core_logits_from_prefix(net, prefix, task_count)
    ranges = [net._task_class_range(task_id) for task_id in range(task_count)]
    global_score = core_logits.new_full(core_logits.shape, float("-inf"))

    # One small host transfer creates task-grouped batches without a CUDA sync
    # for every task membership probe.
    selected_cpu = route["selected_mask"].detach().cpu()
    for task_id, (start, end) in enumerate(ranges):
        row_index_cpu = torch.nonzero(selected_cpu[:, task_id], as_tuple=False).flatten()
        if row_index_cpu.numel() == 0:
            continue
        row_index = row_index_cpu.to(device=inputs.device)
        features = net.encode_task_features(
            inputs.index_select(0, row_index),
            task_id,
            use_new=True,
            prefix_tokens=prefix.index_select(0, row_index),
        )
        residual_logits = net.fc.forward_all(
            features,
            task_id,
            inc=net.increment,
            feature_dim=net.feature_dim,
        )
        local_probability = torch.softmax(residual_logits, dim=1)
        core_probability = torch.softmax(
            core_logits.index_select(0, row_index)[:, start:end], dim=1
        )
        negative_entropy = (
            core_probability * torch.log(core_probability.clamp_min(1.0e-12))
        ).sum(dim=1, keepdim=True) / math.log(max(2, int(end - start)))
        global_score[row_index, start:end] = local_probability + 4.0 * negative_entropy
    return {
        "prediction": global_score.argmax(dim=1),
        "score": global_score,
        "selected_mask": route["selected_mask"],
        "support_size": route["support_size"],
        "response": route["response"],
        "weights": route["weights"],
    }
