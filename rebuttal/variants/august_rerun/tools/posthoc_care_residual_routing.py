#!/usr/bin/env python
"""Train and evaluate CaRE-inspired residual routing policies on ECR-LoRA.

This is a checkpoint-sidecar experiment.  It does not modify ECR-LoRA model
weights or the default ``network.interface`` path.  For every task ``t`` it:

1. loads the ordinary task-t checkpoint;
2. evaluates current-task images with residuals 0..t;
3. trains a small frozen policy R_t from task-t residual features through the
   existing task-local cosine classifier;
4. evaluates a two-level sparse inference path whose level-1 selector is the
   normalized core entropy and whose level-2 policies propose residuals.

The exhaustive entropy path is retained as the accuracy and winner-recall
reference.  A separate online timing pass executes only selected residuals.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.care_residual_router import (  # noqa: E402
    ResidualClassPerceptron,
    ResidualRoutingPolicy,
    RouterTrainingSummary,
    candidate_mask_from_policy_outputs,
    compose_residual_features,
    deserialize_perceptron,
    deserialize_policy,
    entropy_guided_scores,
    masked_topk_softmax,
    select_level1_perceptrons,
    select_level1_policies,
    serialize_perceptron,
    serialize_policy,
    task_local_cosine_logits,
)
from tools.inference_utils import (  # noqa: E402
    _all_task_logits_from_features,
    accuracy,
    build_model,
    flatten_task_logits,
    get_loader,
    load_json,
    stack_task_logits,
    task_ids_from_targets,
    task_ranges,
)
from tools.intrinsic_response_routing import entropy_cached_allscan_online  # noqa: E402


def _active_network(model):
    network = model.network
    return network.module if hasattr(network, "module") else network


def _current_task_train_loader(data_manager, cfg, task_id, batch_size):
    ranges = task_ranges(cfg, int(task_id) + 1)
    start, end = ranges[int(task_id)]
    dataset = data_manager.get_dataset(
        np.arange(start, end), source="train", mode="test"
    )
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(cfg.get("num_workers", 8)),
        pin_memory=True,
    )


def _core_features_from_prefix(network, prefix_tokens, current_task):
    backups = network._drop_specific_backups()
    try:
        return network.encode_task_features(
            image=None,
            task_id=int(current_task),
            use_new=True,
            prefix_tokens=prefix_tokens,
        )
    finally:
        network._restore_backups(backups)


def _first_specific_tokens(network, prefix_tokens, task_id):
    """Run exactly the first specific ECR-LoRA transformer block."""
    encoder = network.image_encoder
    position = int(min(encoder.specific_pos))
    block = encoder.blocks[position]
    weights = encoder._effective_block_weights(int(task_id))
    block_weight = weights[encoder.specific_pos.index(position)]
    shared_gate, specific_gate = encoder._layer_gates(position)
    if encoder.uses_bounded_residual():
        output, _ = block.forward_bounded_residual(
            prefix_tokens,
            int(task_id),
            block_weight,
            encoder.bounded_residual_beta(int(task_id)),
            True,
            encoder.bounded_residual_norm_target,
            encoder.bounded_residual_norm_eps,
            shared_gate=shared_gate,
            specific_gate=specific_gate,
        )
        return output
    return block(
        prefix_tokens,
        int(task_id),
        block_weight,
        True,
        shared_gate=shared_gate,
        specific_gate=specific_gate,
    )


def _first_specific_feature(network, prefix_tokens, task_id):
    tokens = _first_specific_tokens(network, prefix_tokens, task_id)
    return network.image_encoder.norm(tokens)[:, 0, :]


@torch.no_grad()
def collect_router_training_cache(model, data_manager, cfg, task_id, batch_size):
    """Collect deterministic current-task residual features once."""
    network = _active_network(model)
    device = cfg["device"][0]
    loader = _current_task_train_loader(
        data_manager, cfg, task_id, batch_size=batch_size
    )
    feature_parts, level1_parts, teacher_parts, target_parts = [], [], [], []
    network.eval()
    for _, inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        prefix = network.image_encoder.forward_prefix_tokens(inputs, use_new=True)
        residual_features = []
        for residual_id in range(int(task_id) + 1):
            features = network.encode_task_features(
                image=None,
                task_id=int(residual_id),
                use_new=True,
                prefix_tokens=prefix,
            )
            residual_features.append(features.detach().float().cpu())
        feature_parts.append(torch.stack(residual_features, dim=1))
        level1_parts.append(
            _first_specific_feature(network, prefix, int(task_id))
            .detach()
            .float()
            .cpu()
        )
        teacher_parts.append(
            network.fc.forward_all(
                residual_features[int(task_id)].to(device),
                int(task_id),
                inc=network.increment,
                feature_dim=network.feature_dim,
            )
            .detach()
            .float()
            .cpu()
        )
        target_parts.append(targets.detach().long().cpu())

    start, end = network._task_class_range(int(task_id))
    classifier_weight = network.fc.weight[
        start:end,
        int(task_id) * network.feature_dim : (int(task_id) + 1) * network.feature_dim,
    ].detach().float().cpu()
    sigma = network.fc.sigma.detach().float().cpu()
    targets = torch.cat(target_parts) - int(start)
    return {
        "expert_features": torch.cat(feature_parts),
        "level1_features": torch.cat(level1_parts),
        "level1_teacher_logits": torch.cat(teacher_parts),
        "targets": targets,
        "classifier_weight": classifier_weight,
        "sigma": sigma,
        "class_start": int(start),
        "class_end": int(end),
    }


@torch.no_grad()
def _perceptron_metrics(perceptron, features, targets, batch_size):
    device = next(perceptron.parameters()).device
    correct = 0
    loss_sum = 0.0
    for offset in range(0, int(targets.numel()), int(batch_size)):
        sl = slice(offset, offset + int(batch_size))
        logits = perceptron(features[sl].to(device, non_blocking=True))
        labels = targets[sl].to(device, non_blocking=True)
        loss_sum += float(
            torch.nn.functional.cross_entropy(logits, labels, reduction="sum").item()
        )
        correct += int((logits.argmax(dim=1) == labels).sum().item())
    samples = max(1, int(targets.numel()))
    return {
        "loss": loss_sum / samples,
        "accuracy": 100.0 * correct / samples,
    }


def train_class_perceptron_from_cache(
    cache,
    task_id,
    device,
    epochs,
    lr,
    weight_decay,
    train_batch_size,
    seed,
    distill_weight=1.0,
):
    """Train CaRE-style C_t on the first After-Residual block feature."""
    features = cache["level1_features"]
    targets = cache["targets"]
    teacher_logits = cache["level1_teacher_logits"]
    perceptron = ResidualClassPerceptron(
        int(features.size(1)), int(teacher_logits.size(1))
    ).to(device)
    optimizer = torch.optim.AdamW(
        perceptron.parameters(), lr=float(lr), weight_decay=float(weight_decay)
    )
    initial = _perceptron_metrics(
        perceptron, features, targets, train_batch_size
    )
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed) * 2027 + int(task_id))
    samples = int(targets.numel())
    perceptron.train()
    for _ in range(int(epochs)):
        order = torch.randperm(samples, generator=generator)
        for offset in range(0, samples, int(train_batch_size)):
            indices = order[offset : offset + int(train_batch_size)]
            logits = perceptron(features[indices].to(device, non_blocking=True))
            labels = targets[indices].to(device, non_blocking=True)
            teacher = teacher_logits[indices].to(device, non_blocking=True)
            hard = torch.nn.functional.cross_entropy(logits, labels)
            soft = torch.nn.functional.kl_div(
                torch.log_softmax(logits, dim=1),
                torch.softmax(teacher, dim=1),
                reduction="batchmean",
            )
            loss = hard + float(distill_weight) * soft
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    perceptron.eval()
    final = _perceptron_metrics(perceptron, features, targets, train_batch_size)
    return perceptron, {
        "task_id": int(task_id),
        "samples": samples,
        "epochs": int(epochs),
        "initial_loss": float(initial["loss"]),
        "final_loss": float(final["loss"]),
        "initial_accuracy": float(initial["accuracy"]),
        "final_accuracy": float(final["accuracy"]),
    }


@torch.no_grad()
def _policy_cache_metrics(
    policy,
    expert_features,
    targets,
    classifier_weight,
    sigma,
    topk,
    temperature,
    batch_size,
):
    device = next(policy.parameters()).device
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    self_topk = 0
    self_weight = 0.0
    entropy = 0.0
    owner = int(expert_features.size(1) - 1)
    for offset in range(0, int(targets.numel()), int(batch_size)):
        sl = slice(offset, offset + int(batch_size))
        features = expert_features[sl].to(device, non_blocking=True)
        labels = targets[sl].to(device, non_blocking=True)
        logits = policy(features[:, owner])
        weights = masked_topk_softmax(logits, topk=topk, temperature=temperature)
        mixed = compose_residual_features(features, weights)
        class_logits = task_local_cosine_logits(
            mixed,
            classifier_weight.to(device, non_blocking=True),
            sigma.to(device, non_blocking=True),
        )
        loss = torch.nn.functional.cross_entropy(class_logits, labels, reduction="sum")
        batch = int(labels.numel())
        total_loss += float(loss.item())
        total_correct += int((class_logits.argmax(dim=1) == labels).sum().item())
        total_samples += batch
        keep = torch.topk(logits, k=min(int(topk), logits.size(1)), dim=1).indices
        self_topk += int((keep == owner).any(dim=1).sum().item())
        self_weight += float(weights[:, owner].sum().item())
        entropy += float(
            (-(weights * torch.log(weights.clamp_min(1.0e-12))).sum(dim=1)).sum().item()
        )
    return {
        "loss": total_loss / max(1, total_samples),
        "accuracy": 100.0 * total_correct / max(1, total_samples),
        "self_topk_rate": 100.0 * self_topk / max(1, total_samples),
        "mean_self_weight": self_weight / max(1, total_samples),
        "mean_entropy": entropy / max(1, total_samples),
    }


def train_policy_from_cache(
    cache,
    task_id,
    device,
    epochs,
    lr,
    weight_decay,
    topk,
    dense_warmup_epochs,
    temperature,
    train_batch_size,
    seed,
):
    expert_features = cache["expert_features"]
    targets = cache["targets"]
    classifier_weight = cache["classifier_weight"]
    sigma = cache["sigma"]
    policy = ResidualRoutingPolicy(
        int(expert_features.size(2)), int(expert_features.size(1))
    ).to(device)
    optimizer = torch.optim.AdamW(
        policy.parameters(), lr=float(lr), weight_decay=float(weight_decay)
    )

    initial = _policy_cache_metrics(
        policy,
        expert_features,
        targets,
        classifier_weight,
        sigma,
        topk=topk,
        temperature=temperature,
        batch_size=train_batch_size,
    )
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed) * 1009 + int(task_id))
    policy.train()
    num_samples = int(targets.numel())
    for epoch in range(int(epochs)):
        order = torch.randperm(num_samples, generator=generator)
        active_topk = None if epoch < int(dense_warmup_epochs) else int(topk)
        for offset in range(0, num_samples, int(train_batch_size)):
            indices = order[offset : offset + int(train_batch_size)]
            features = expert_features[indices].to(device, non_blocking=True)
            labels = targets[indices].to(device, non_blocking=True)
            logits = policy(features[:, int(task_id)])
            weights = masked_topk_softmax(
                logits, topk=active_topk, temperature=temperature
            )
            mixed = compose_residual_features(features, weights)
            class_logits = task_local_cosine_logits(
                mixed,
                classifier_weight.to(device, non_blocking=True),
                sigma.to(device, non_blocking=True),
            )
            loss = torch.nn.functional.cross_entropy(class_logits, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    policy.eval()
    final = _policy_cache_metrics(
        policy,
        expert_features,
        targets,
        classifier_weight,
        sigma,
        topk=topk,
        temperature=temperature,
        batch_size=train_batch_size,
    )
    summary = RouterTrainingSummary(
        task_id=int(task_id),
        samples=num_samples,
        epochs=int(epochs),
        topk=min(int(topk), int(task_id) + 1),
        dense_warmup_epochs=int(dense_warmup_epochs),
        initial_loss=float(initial["loss"]),
        final_loss=float(final["loss"]),
        initial_accuracy=float(initial["accuracy"]),
        final_accuracy=float(final["accuracy"]),
        self_topk_rate=float(final["self_topk_rate"]),
        mean_self_weight=float(final["mean_self_weight"]),
        mean_entropy=float(final["mean_entropy"]),
    )
    return policy, summary


def _padded_policy_logits(policy, features, task_count):
    logits = policy(features)
    padded = logits.new_full((logits.size(0), int(task_count)), float("-inf"))
    padded[:, : logits.size(1)] = logits
    return padded


def _selected_policy_outputs(policy_ids, expert_features, policies, task_count):
    """Evaluate selected task-owned policies from exhaustive feature tensors."""
    outputs = []
    batch_size = int(policy_ids.size(0))
    for column in range(int(policy_ids.size(1))):
        padded = expert_features.new_full(
            (batch_size, int(task_count)), float("-inf")
        )
        for policy_id in policy_ids[:, column].unique(sorted=True).tolist():
            mask = policy_ids[:, column] == int(policy_id)
            logits = policies[int(policy_id)](
                expert_features[mask, int(policy_id)]
            )
            padded[mask, : logits.size(1)] = logits
        outputs.append(padded)
    return outputs


@torch.no_grad()
def evaluate_stage_exhaustive(
    model,
    data_manager,
    cfg,
    task_count,
    policies,
    perceptrons,
    level1_selector,
    topm_policies,
    topk_experts,
    beta,
):
    """Evaluate candidates and exact reference from one exhaustive feature pass."""
    network = _active_network(model)
    loader = get_loader(data_manager, cfg, task_count)
    ranges = task_ranges(cfg, task_count)
    device = cfg["device"][0]
    totals = {
        "samples": 0,
        "allscan_correct": 0,
        "candidate_correct": 0,
        "oracle_policy_correct": 0,
        "prediction_match": 0,
        "winner_covered": 0,
        "true_task_covered": 0,
        "level1_true_task": 0,
        "future_policy": 0,
        "candidate_count_sum": 0.0,
        "candidate_counts": [],
    }
    network.eval()
    for _, inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        prefix = network.image_encoder.forward_prefix_tokens(inputs, use_new=True)
        core_features = _core_features_from_prefix(network, prefix, task_count - 1)
        core_logits = _all_task_logits_from_features(
            network, core_features, task_count, ranges[-1][1]
        )
        core_task_logits = stack_task_logits(core_logits, ranges)

        expert_features = []
        level1_features = []
        residual_task_logits = []
        for residual_id in range(int(task_count)):
            if level1_selector == "after_one_block_cp":
                level1_features.append(
                    _first_specific_feature(network, prefix, residual_id)
                )
            features = network.encode_task_features(
                image=None,
                task_id=int(residual_id),
                use_new=True,
                prefix_tokens=prefix,
            )
            expert_features.append(features)
            residual_task_logits.append(
                network.fc.forward_all(
                    features,
                    int(residual_id),
                    inc=network.increment,
                    feature_dim=network.feature_dim,
                )
            )
        expert_features = torch.stack(expert_features, dim=1)
        residual_task_logits = torch.stack(residual_task_logits, dim=1)

        all_scores = entropy_guided_scores(
            core_task_logits, residual_task_logits, beta=beta
        )
        all_prediction = flatten_task_logits(all_scores, ranges).argmax(dim=1)
        all_winner = all_scores.flatten(2).max(dim=2).values.argmax(dim=1)

        if level1_selector == "after_one_block_cp":
            level1_logits = [
                perceptrons[task_id](level1_features[task_id])
                for task_id in range(int(task_count))
            ]
            policy_ids = select_level1_perceptrons(
                level1_logits, topm_policies
            )
        else:
            policy_ids = select_level1_policies(core_task_logits, topm_policies)
        policy_outputs = _selected_policy_outputs(
            policy_ids, expert_features, policies, task_count
        )
        candidates = candidate_mask_from_policy_outputs(
            policy_ids,
            policy_outputs,
            task_count=task_count,
            topk_experts=topk_experts,
            include_policy_residual=True,
        )
        candidate_scores = entropy_guided_scores(
            core_task_logits,
            residual_task_logits,
            beta=beta,
            candidate_mask=candidates,
        )
        candidate_prediction = flatten_task_logits(
            candidate_scores, ranges
        ).argmax(dim=1)

        true_task = task_ids_from_targets(targets, ranges)
        oracle_policy_ids = true_task.view(-1, 1)
        oracle_outputs = _selected_policy_outputs(
            oracle_policy_ids, expert_features, policies, task_count
        )
        oracle_candidates = candidate_mask_from_policy_outputs(
            oracle_policy_ids,
            oracle_outputs,
            task_count=task_count,
            topk_experts=topk_experts,
            include_policy_residual=True,
        )
        oracle_scores = entropy_guided_scores(
            core_task_logits,
            residual_task_logits,
            beta=beta,
            candidate_mask=oracle_candidates,
        )
        oracle_prediction = flatten_task_logits(oracle_scores, ranges).argmax(dim=1)

        count = int(targets.numel())
        candidate_counts = candidates.sum(dim=1)
        totals["samples"] += count
        totals["allscan_correct"] += int((all_prediction == targets).sum().item())
        totals["candidate_correct"] += int(
            (candidate_prediction == targets).sum().item()
        )
        totals["oracle_policy_correct"] += int(
            (oracle_prediction == targets).sum().item()
        )
        totals["prediction_match"] += int(
            (candidate_prediction == all_prediction).sum().item()
        )
        totals["winner_covered"] += int(
            candidates.gather(1, all_winner.view(-1, 1)).sum().item()
        )
        totals["true_task_covered"] += int(
            candidates.gather(1, true_task.view(-1, 1)).sum().item()
        )
        totals["level1_true_task"] += int(
            (policy_ids == true_task.view(-1, 1)).any(dim=1).sum().item()
        )
        totals["future_policy"] += int(
            (policy_ids > true_task.view(-1, 1)).any(dim=1).sum().item()
        )
        totals["candidate_count_sum"] += float(candidate_counts.sum().item())
        totals["candidate_counts"].append(candidate_counts.detach().cpu())

    sample_count = max(1, int(totals["samples"]))
    counts = torch.cat(totals.pop("candidate_counts")).float()
    return {
        "num_tasks": int(task_count),
        "num_samples": int(sample_count),
        "allscan_entropy_accuracy": 100.0
        * totals["allscan_correct"]
        / sample_count,
        "candidate_entropy_accuracy": 100.0
        * totals["candidate_correct"]
        / sample_count,
        "delta_accuracy": 100.0
        * (totals["candidate_correct"] - totals["allscan_correct"])
        / sample_count,
        "oracle_true_policy_accuracy": 100.0
        * totals["oracle_policy_correct"]
        / sample_count,
        "prediction_match_rate": 100.0
        * totals["prediction_match"]
        / sample_count,
        "entropy_winner_recall": 100.0
        * totals["winner_covered"]
        / sample_count,
        "true_task_coverage": 100.0
        * totals["true_task_covered"]
        / sample_count,
        "level1_true_task_recall": 100.0
        * totals["level1_true_task"]
        / sample_count,
        "future_policy_rate": 100.0 * totals["future_policy"] / sample_count,
        "residual_counts": {
            "mean": float(counts.mean().item()),
            "median": float(counts.median().item()),
            "p90": float(torch.quantile(counts, 0.90).item()),
            "p95": float(torch.quantile(counts, 0.95).item()),
            "max": int(counts.max().item()),
        },
    }


@torch.no_grad()
def care_sparse_online(
    network,
    inputs,
    task_count,
    policies,
    topm_policies,
    topk_experts,
    beta,
):
    """Execute only level-1 policy owners and their proposed residual union."""
    ranges = [network._task_class_range(i) for i in range(int(task_count))]
    batch_size = int(inputs.size(0))
    device = inputs.device
    prefix = network.image_encoder.forward_prefix_tokens(inputs, use_new=True)
    core_features = _core_features_from_prefix(network, prefix, task_count - 1)
    core_logits = _all_task_logits_from_features(
        network, core_features, task_count, ranges[-1][1]
    )
    core_task_logits = stack_task_logits(core_logits, ranges)
    policy_ids = select_level1_policies(core_task_logits, topm_policies)

    feature_cache = prefix.new_zeros(
        (batch_size, int(task_count), int(network.feature_dim))
    )
    computed = torch.zeros(
        batch_size, int(task_count), dtype=torch.bool, device=device
    )

    def ensure_features(task_id, mask):
        missing = mask & ~computed[:, int(task_id)]
        if bool(missing.any().item()):
            features = network.encode_task_features(
                image=None,
                task_id=int(task_id),
                use_new=True,
                prefix_tokens=prefix[missing],
            )
            feature_cache[missing, int(task_id)] = features
            computed[missing, int(task_id)] = True

    for task_id in policy_ids.unique(sorted=True).tolist():
        ensure_features(int(task_id), (policy_ids == int(task_id)).any(dim=1))

    policy_outputs = []
    for column in range(int(policy_ids.size(1))):
        padded = prefix.new_full((batch_size, int(task_count)), float("-inf"))
        for policy_id in policy_ids[:, column].unique(sorted=True).tolist():
            mask = policy_ids[:, column] == int(policy_id)
            logits = policies[int(policy_id)](
                feature_cache[mask, int(policy_id)]
            )
            padded[mask, : logits.size(1)] = logits
        policy_outputs.append(padded)

    candidates = candidate_mask_from_policy_outputs(
        policy_ids,
        policy_outputs,
        task_count=task_count,
        topk_experts=topk_experts,
        include_policy_residual=True,
    )
    residual_task_logits = prefix.new_full(
        (batch_size, int(task_count), ranges[0][1] - ranges[0][0]),
        -1.0e9,
    )
    for task_id in range(int(task_count)):
        mask = candidates[:, int(task_id)]
        if not bool(mask.any().item()):
            continue
        ensure_features(int(task_id), mask)
        logits = network.fc.forward_all(
            feature_cache[mask, int(task_id)],
            int(task_id),
            inc=network.increment,
            feature_dim=network.feature_dim,
        )
        residual_task_logits[mask, int(task_id), : logits.size(1)] = logits

    scores = entropy_guided_scores(
        core_task_logits,
        residual_task_logits,
        beta=beta,
        candidate_mask=candidates,
    )
    prediction = flatten_task_logits(scores, ranges).argmax(dim=1)
    return {
        "prediction": prediction,
        "evaluated_counts": candidates.sum(dim=1),
        "candidate_mask": candidates,
    }


def _measure_online(
    name,
    fn,
    network,
    loader,
    device,
    warmup_batches,
    max_batches,
):
    first = next(iter(loader))[1].to(device, non_blocking=True)
    for _ in range(int(warmup_batches)):
        fn(network, first)
    torch.cuda.synchronize(device)
    elapsed = 0.0
    samples = 0
    batches = 0
    predictions, targets_all, counts = [], [], []
    for _, inputs, targets in loader:
        if int(max_batches) > 0 and batches >= int(max_batches):
            break
        inputs = inputs.to(device, non_blocking=True)
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        output = fn(network, inputs)
        torch.cuda.synchronize(device)
        elapsed += time.perf_counter() - start
        predictions.append(output["prediction"].detach().cpu())
        targets_all.append(targets.detach().long().cpu())
        if "evaluated_counts" in output:
            counts.append(output["evaluated_counts"].detach().float().cpu())
        samples += int(inputs.size(0))
        batches += 1
    prediction = torch.cat(predictions)
    target = torch.cat(targets_all)
    result = {
        "name": name,
        "samples": int(samples),
        "batches": int(batches),
        "seconds": float(elapsed),
        "ms_per_batch": 1000.0 * elapsed / max(1, batches),
        "ms_per_image": 1000.0 * elapsed / max(1, samples),
        "images_per_second": samples / max(elapsed, 1.0e-12),
        "accuracy": accuracy(prediction, target),
    }
    if counts:
        merged = torch.cat(counts)
        result["mean_residuals"] = float(merged.mean().item())
        result["p95_residuals"] = float(torch.quantile(merged, 0.95).item())
    return result, prediction


def measure_final_latency(
    model,
    data_manager,
    cfg,
    task_count,
    policies,
    topm_policies,
    topk_experts,
    beta,
    warmup_batches,
    max_batches,
):
    network = _active_network(model)
    loader = get_loader(data_manager, cfg, task_count)
    device = cfg["device"][0]

    def reference(net, inputs):
        return entropy_cached_allscan_online(net, inputs, task_count)

    def routed(net, inputs):
        return care_sparse_online(
            net,
            inputs,
            task_count,
            policies,
            topm_policies,
            topk_experts,
            beta,
        )

    reference_result, reference_prediction = _measure_online(
        "cached_entropy_allscan",
        reference,
        network,
        loader,
        device,
        warmup_batches,
        max_batches,
    )
    routed_result, routed_prediction = _measure_online(
        "care_residual_routing",
        routed,
        network,
        loader,
        device,
        warmup_batches,
        max_batches,
    )
    count = min(reference_prediction.numel(), routed_prediction.numel())
    routed_result["prediction_match_reference"] = float(
        (reference_prediction[:count] == routed_prediction[:count]).float().mean().item()
        * 100.0
    )
    routed_result["speedup_vs_cached_allscan"] = float(
        reference_result["seconds"] / max(routed_result["seconds"], 1.0e-12)
    )
    return {"reference": reference_result, "routed": routed_result}


def _summarize(stage_results):
    return {
        "allscan": {
            "FAA": stage_results[-1]["allscan_entropy_accuracy"],
            "AAA": sum(row["allscan_entropy_accuracy"] for row in stage_results)
            / len(stage_results),
        },
        "routed": {
            "FAA": stage_results[-1]["candidate_entropy_accuracy"],
            "AAA": sum(row["candidate_entropy_accuracy"] for row in stage_results)
            / len(stage_results),
            "delta_FAA": stage_results[-1]["delta_accuracy"],
            "delta_AAA": sum(row["delta_accuracy"] for row in stage_results)
            / len(stage_results),
            "final_winner_recall": stage_results[-1]["entropy_winner_recall"],
            "final_prediction_match": stage_results[-1]["prediction_match_rate"],
            "final_mean_residuals": stage_results[-1]["residual_counts"]["mean"],
            "final_p95_residuals": stage_results[-1]["residual_counts"]["p95"],
        },
    }


def _write_markdown(path, payload):
    summary = payload["summary"]
    routed = summary["routed"]
    lines = [
        "# CaRE-Inspired Residual Routing: {}".format(payload["job"]),
        "",
        "- config: `{}`".format(payload["config"]),
        "- checkpoint directory: `{}`".format(payload["ckpt_dir"]),
        "- Top-M policies / Top-K residuals: `{}/{}`".format(
            payload["topm_policies"], payload["topk_experts"]
        ),
        "- Level-1 selector: `{}`".format(payload["level1_selector"]),
        "- Level-2: task-growing frozen linear policy trained by current-task classifier CE",
        "- Final classifier: existing entropy-guided ECR-LoRA score over candidate residuals",
        "",
        "## Summary",
        "",
        "| Metric | Result |",
        "| --- | ---: |",
        "| Entropy all-scan FAA | {:.3f} |".format(summary["allscan"]["FAA"]),
        "| Routed FAA | {:.3f} |".format(routed["FAA"]),
        "| Delta FAA | {:+.3f} |".format(routed["delta_FAA"]),
        "| Entropy all-scan AAA | {:.3f} |".format(summary["allscan"]["AAA"]),
        "| Routed AAA | {:.3f} |".format(routed["AAA"]),
        "| Delta AAA | {:+.3f} |".format(routed["delta_AAA"]),
        "| Final entropy-winner recall | {:.3f}% |".format(
            routed["final_winner_recall"]
        ),
        "| Final prediction match | {:.3f}% |".format(
            routed["final_prediction_match"]
        ),
        "| Final mean / p95 residuals | {:.3f} / {:.3f} |".format(
            routed["final_mean_residuals"], routed["final_p95_residuals"]
        ),
        "",
        "## Router Training",
        "",
        "| Task | Samples | Initial acc | Final acc | Self Top-K | Self weight |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in payload["router_training"]:
        lines.append(
            "| {task_id} | {samples} | {initial_accuracy:.2f} | {final_accuracy:.2f} | "
            "{self_topk_rate:.2f}% | {mean_self_weight:.3f} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Class Perceptron Training",
            "",
            "| Task | Samples | Initial acc | Final acc |",
            "| ---: | ---: | ---: | ---: |",
        ]
    )
    for row in payload["perceptron_training"]:
        lines.append(
            "| {task_id} | {samples} | {initial_accuracy:.2f} | "
            "{final_accuracy:.2f} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Stage Curve",
            "",
            "| Tasks | All-scan | Routed | Delta | Winner recall | Level-1 true-task | Mean K | p95 K |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in payload["stage_results"]:
        lines.append(
            "| {num_tasks} | {allscan_entropy_accuracy:.2f} | "
            "{candidate_entropy_accuracy:.2f} | {delta_accuracy:+.2f} | "
            "{entropy_winner_recall:.2f}% | {level1_true_task_recall:.2f}% | "
            "{mean:.2f} | {p95:.2f} |".format(
                **row, **row["residual_counts"]
            )
        )
    if payload.get("latency"):
        reference = payload["latency"]["reference"]
        routed_latency = payload["latency"]["routed"]
        lines.extend(
            [
                "",
                "## Final-Stage Online Latency",
                "",
                "| Path | ms/batch | ms/image | Accuracy |",
                "| --- | ---: | ---: | ---: |",
                "| Cached entropy all-scan | {:.3f} | {:.3f} | {:.3f} |".format(
                    reference["ms_per_batch"],
                    reference["ms_per_image"],
                    reference["accuracy"],
                ),
                "| CaRE residual routing | {:.3f} | {:.3f} | {:.3f} |".format(
                    routed_latency["ms_per_batch"],
                    routed_latency["ms_per_image"],
                    routed_latency["accuracy"],
                ),
                "",
                "- speedup vs cached all-scan: `{:.3f}x`".format(
                    routed_latency["speedup_vs_cached_allscan"]
                ),
                "- measured prediction match: `{:.3f}%`".format(
                    routed_latency["prediction_match_reference"]
                ),
            ]
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt-dir", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--task-count", type=int, required=True)
    parser.add_argument("--topm-policies", type=int, default=2)
    parser.add_argument("--topk-experts", type=int, default=3)
    parser.add_argument(
        "--level1-selector",
        choices=("core_entropy", "after_one_block_cp"),
        default="core_entropy",
    )
    parser.add_argument("--beta", type=float, default=4.0)
    parser.add_argument("--router-epochs", type=int, default=100)
    parser.add_argument("--router-lr", type=float, default=1.0e-2)
    parser.add_argument("--router-weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--router-temperature", type=float, default=1.0)
    parser.add_argument("--dense-warmup-epochs", type=int, default=20)
    parser.add_argument("--feature-batch-size", type=int, default=32)
    parser.add_argument("--router-batch-size", type=int, default=256)
    parser.add_argument("--perceptron-epochs", type=int, default=100)
    parser.add_argument("--perceptron-lr", type=float, default=1.0e-2)
    parser.add_argument("--perceptron-distill-weight", type=float, default=1.0)
    parser.add_argument("--eval-stages", choices=("all", "final"), default="all")
    parser.add_argument("--latency-warmup-batches", type=int, default=2)
    parser.add_argument("--latency-max-batches", type=int, default=0)
    parser.add_argument("--skip-latency", action="store_true")
    parser.add_argument(
        "--out-dir", default="results/care_residual_routing"
    )
    args_cli = parser.parse_args()

    cfg_base = load_json(args_cli.config)
    cfg_base["seed"] = int(args_cli.seed)
    ckpt_dir = Path(args_cli.ckpt_dir)
    out_dir = Path(args_cli.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bank_path = out_dir / "{}.routers.pt".format(args_cli.job)
    json_path = out_dir / "{}.json".format(args_cli.job)
    markdown_path = out_dir / "{}.md".format(args_cli.job)

    serialized_policies = []
    serialized_perceptrons = []
    router_training = []
    perceptron_training = []
    stage_results = []
    final_context = None

    for task_id in range(int(args_cli.task_count)):
        ckpt_path = ckpt_dir / "task_{}.pth".format(task_id)
        if not ckpt_path.exists():
            raise FileNotFoundError(str(ckpt_path))
        model, data_manager, incompatible, cfg = build_model(
            cfg_base, str(ckpt_path), args_cli.device, task_id + 1
        )
        unexpected = list(incompatible.unexpected_keys)
        if unexpected:
            raise RuntimeError("unexpected checkpoint keys: {}".format(unexpected[:8]))
        cache = collect_router_training_cache(
            model,
            data_manager,
            cfg,
            task_id,
            batch_size=args_cli.feature_batch_size,
        )
        policy, train_summary = train_policy_from_cache(
            cache,
            task_id=task_id,
            device=cfg["device"][0],
            epochs=args_cli.router_epochs,
            lr=args_cli.router_lr,
            weight_decay=args_cli.router_weight_decay,
            topk=args_cli.topk_experts,
            dense_warmup_epochs=args_cli.dense_warmup_epochs,
            temperature=args_cli.router_temperature,
            train_batch_size=args_cli.router_batch_size,
            seed=args_cli.seed,
        )
        perceptron, perceptron_summary = train_class_perceptron_from_cache(
            cache,
            task_id=task_id,
            device=cfg["device"][0],
            epochs=args_cli.perceptron_epochs,
            lr=args_cli.perceptron_lr,
            weight_decay=args_cli.router_weight_decay,
            train_batch_size=args_cli.router_batch_size,
            seed=args_cli.seed,
            distill_weight=args_cli.perceptron_distill_weight,
        )
        serialized_policies.append(serialize_policy(policy))
        serialized_perceptrons.append(serialize_perceptron(perceptron))
        router_training.append(train_summary.as_dict())
        perceptron_training.append(perceptron_summary)
        torch.save(
            {
                "version": 1,
                "seed": int(args_cli.seed),
                "topk_experts": int(args_cli.topk_experts),
                "policies": serialized_policies,
                "perceptrons": serialized_perceptrons,
                "router_training": router_training,
                "perceptron_training": perceptron_training,
            },
            bank_path,
        )
        policies = [
            deserialize_policy(item, cfg["device"][0])
            for item in serialized_policies
        ]
        perceptrons = [
            deserialize_perceptron(item, cfg["device"][0])
            for item in serialized_perceptrons
        ]
        should_evaluate = (
            args_cli.eval_stages == "all"
            or task_id == int(args_cli.task_count) - 1
        )
        if should_evaluate:
            stage = evaluate_stage_exhaustive(
                model,
                data_manager,
                cfg,
                task_count=task_id + 1,
                policies=policies,
                perceptrons=perceptrons,
                level1_selector=args_cli.level1_selector,
                topm_policies=args_cli.topm_policies,
                topk_experts=args_cli.topk_experts,
                beta=args_cli.beta,
            )
            stage_results.append(stage)
            print(
                "[care-router] task={} allscan={:.2f} routed={:.2f} "
                "winner={:.2f}% meanK={:.2f}".format(
                    task_id + 1,
                    stage["allscan_entropy_accuracy"],
                    stage["candidate_entropy_accuracy"],
                    stage["entropy_winner_recall"],
                    stage["residual_counts"]["mean"],
                ),
                flush=True,
            )
        print(
            "[care-router] trained task={} samples={} acc={:.2f}->{:.2f} "
            "self_topk={:.2f}%".format(
                task_id,
                train_summary.samples,
                train_summary.initial_accuracy,
                train_summary.final_accuracy,
                train_summary.self_topk_rate,
            ),
            flush=True,
        )
        if task_id == int(args_cli.task_count) - 1:
            final_context = (model, data_manager, cfg, policies, perceptrons)
        else:
            del model, policies, perceptrons, policy, perceptron, cache
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if not stage_results:
        raise RuntimeError("no evaluation stage was produced")
    latency = None
    if not args_cli.skip_latency:
        model, data_manager, cfg, policies, perceptrons = final_context
        if args_cli.level1_selector != "core_entropy":
            raise RuntimeError(
                "online timing for after_one_block_cp is enabled only after its "
                "accuracy pilot passes; use --skip-latency for this diagnostic"
            )
        latency = measure_final_latency(
            model,
            data_manager,
            cfg,
            task_count=args_cli.task_count,
            policies=policies,
            topm_policies=args_cli.topm_policies,
            topk_experts=args_cli.topk_experts,
            beta=args_cli.beta,
            warmup_batches=args_cli.latency_warmup_batches,
            max_batches=args_cli.latency_max_batches,
        )

    summary = _summarize(stage_results)
    payload = {
        "job": args_cli.job,
        "config": args_cli.config,
        "ckpt_dir": str(ckpt_dir),
        "seed": int(args_cli.seed),
        "task_count": int(args_cli.task_count),
        "topm_policies": int(args_cli.topm_policies),
        "topk_experts": int(args_cli.topk_experts),
        "level1_selector": args_cli.level1_selector,
        "beta": float(args_cli.beta),
        "router_epochs": int(args_cli.router_epochs),
        "router_lr": float(args_cli.router_lr),
        "router_weight_decay": float(args_cli.router_weight_decay),
        "router_temperature": float(args_cli.router_temperature),
        "dense_warmup_epochs": int(args_cli.dense_warmup_epochs),
        "router_training": router_training,
        "perceptron_training": perceptron_training,
        "stage_results": stage_results,
        "summary": summary,
        "latency": latency,
        "bank_path": str(bank_path),
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _write_markdown(markdown_path, payload)
    print("[care-router] wrote {}".format(markdown_path), flush=True)
    print("[care-router] wrote {}".format(json_path), flush=True)


if __name__ == "__main__":
    main()
