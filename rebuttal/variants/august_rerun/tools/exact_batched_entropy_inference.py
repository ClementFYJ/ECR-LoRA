"""Exact entropy all-scan with chunked residual-expert batching.

This module is a checkpoint-only inference extension. It preserves the
repository's entropy-guided score while evaluating several residual suffixes in
one enlarged batch. The task dimension is flattened into the sample dimension,
so the existing per-sample task-id LoRA path remains the source of truth.
"""
from __future__ import annotations

from typing import Dict, Iterable, List

import torch

from tools.intrinsic_response_routing import (
    core_logits_from_prefix,
    entropy_core_prior_scores,
)


def _as_task_ids(task_ids: Iterable[int], device: torch.device) -> torch.Tensor:
    value = torch.as_tensor(list(task_ids), device=device, dtype=torch.long)
    if value.dim() != 1 or value.numel() == 0:
        raise ValueError("task_ids must be a non-empty one-dimensional sequence")
    return value


@torch.no_grad()
def batched_residual_features_from_prefix(
    net,
    prefix_tokens: torch.Tensor,
    task_ids: Iterable[int],
) -> torch.Tensor:
    """Return task-major CLS features with shape [experts, batch, dim].

    The result is algebraically the same as calling encode_task_features once
    for each task. No candidate is dropped.
    """
    encoder = net.image_encoder
    task_ids = _as_task_ids(task_ids, prefix_tokens.device)
    task_count = int(task_ids.numel())
    batch_size = int(prefix_tokens.size(0))
    split = encoder.routing_split_index()
    if split is None:
        raise RuntimeError("exact batched suffix inference requires a prefix/suffix split")

    # Task-major layout: [task0 batch, task1 batch, ...].
    x = (
        prefix_tokens.unsqueeze(0)
        .expand(task_count, *prefix_tokens.shape)
        .reshape(task_count * batch_size, *prefix_tokens.shape[1:])
        .contiguous()
    )
    sample_task_ids = (
        task_ids[:, None].expand(task_count, batch_size).reshape(-1)
    )

    block_weight_bank = torch.stack(
        [encoder._effective_block_weights(int(task_id)) for task_id in task_ids.tolist()],
        dim=0,
    )
    use_bounded = encoder.uses_bounded_residual()
    if use_bounded:
        beta_bank = torch.stack(
            [encoder.bounded_residual_beta(int(task_id)) for task_id in task_ids.tolist()]
        )
        sample_beta = beta_bank.repeat_interleave(batch_size, dim=0)
    else:
        sample_beta = None

    for block_index in range(split, len(encoder.blocks)):
        block = encoder.blocks[block_index]
        if block_index not in encoder.adapt_pos:
            x = block(x)
            continue

        shared_gate, specific_gate = encoder._layer_gates(block_index)
        has_specific = block_index in encoder.specific_pos
        if has_specific:
            specific_index = encoder.specific_pos.index(block_index)
            layer_weight = block_weight_bank[:, specific_index]
            sample_weight = layer_weight.repeat_interleave(batch_size, dim=0)
        else:
            sample_weight = None

        if has_specific and use_bounded:
            x, _ = block.forward_bounded_residual(
                x,
                sample_task_ids,
                sample_weight,
                sample_beta,
                True,
                encoder.bounded_residual_norm_target,
                encoder.bounded_residual_norm_eps,
                shared_gate=shared_gate,
                specific_gate=specific_gate,
            )
        else:
            x = block(
                x,
                sample_task_ids if has_specific else None,
                sample_weight,
                True,
                shared_gate=shared_gate,
                specific_gate=specific_gate if has_specific else None,
            )

    x = encoder.norm(x)
    return x[:, 0, :].reshape(task_count, batch_size, -1)


@torch.no_grad()
def chunked_all_residual_logits_from_prefix(
    net,
    prefix_tokens: torch.Tensor,
    task_count: int,
    expert_chunk_size: int,
) -> torch.Tensor:
    """Evaluate every residual exactly, batching up to expert_chunk_size tasks."""
    task_count = int(task_count)
    expert_chunk_size = int(expert_chunk_size)
    if task_count <= 0:
        raise ValueError("task_count must be positive")
    if expert_chunk_size <= 0:
        raise ValueError("expert_chunk_size must be positive")

    logits = prefix_tokens.new_full(
        (prefix_tokens.size(0), net.fc.out_features), -1.0e9
    )
    for first in range(0, task_count, expert_chunk_size):
        task_ids: List[int] = list(
            range(first, min(task_count, first + expert_chunk_size))
        )
        features = batched_residual_features_from_prefix(net, prefix_tokens, task_ids)
        for local_index, task_id in enumerate(task_ids):
            start, end = net._task_class_range(task_id)
            logits[:, start:end] = net.fc.forward_all(
                features[local_index],
                task_id,
                inc=net.increment,
                feature_dim=net.feature_dim,
            )
    return logits


@torch.no_grad()
def serial_residual_logits_for_tasks_from_prefix(
    net,
    prefix_tokens: torch.Tensor,
    task_ids: Iterable[int],
) -> torch.Tensor:
    """Evaluate an explicit task subset serially on one device."""
    logits = prefix_tokens.new_full(
        (prefix_tokens.size(0), net.fc.out_features), -1.0e9
    )
    for task_id in [int(item) for item in task_ids]:
        features = net.encode_task_features(
            None,
            task_id,
            use_new=True,
            prefix_tokens=prefix_tokens,
        )
        start, end = net._task_class_range(task_id)
        logits[:, start:end] = net.fc.forward_all(
            features,
            task_id,
            inc=net.increment,
            feature_dim=net.feature_dim,
        )
    return logits


@torch.no_grad()
def entropy_batched_allscan_online(
    net,
    inputs: torch.Tensor,
    task_count: int,
    expert_chunk_size: int = 4,
) -> Dict[str, torch.Tensor]:
    """Exact entropy-guided inference with chunked residual parallelism."""
    task_count = int(task_count)
    prefix = net.image_encoder.forward_prefix_tokens(inputs, use_new=True)
    core_logits = core_logits_from_prefix(net, prefix, task_count)
    residual_logits = chunked_all_residual_logits_from_prefix(
        net,
        prefix,
        task_count,
        expert_chunk_size=expert_chunk_size,
    )
    ranges = [net._task_class_range(task_id) for task_id in range(task_count)]
    score = entropy_core_prior_scores(core_logits, residual_logits, ranges)
    return {
        "prediction": score.argmax(dim=1),
        "score": score,
        "core_logits": core_logits,
        "residual_logits": residual_logits,
        "expert_chunk_size": int(expert_chunk_size),
    }
