#!/usr/bin/env python
"""Causally cache current-task Residual utility at task boundaries.

This module is an opt-in training hook.  At task ``t`` it only reads the
current task's ordinary, non-augmented training loader, while the model may
execute Residuals ``0..t`` as training-time teachers.  The resulting cache is
used to train cheap pre-execution routers; it is never consulted by the ECR
classifier or by default inference.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F


def _task_evidence(class_logits, ranges):
    return torch.stack(
        [
            torch.logsumexp(class_logits[:, start:end].float(), dim=1)
            - math.log(float(end - start))
            for start, end in ranges
        ],
        dim=1,
    )


def _classification_margin(logits, targets):
    target = logits.gather(1, targets[:, None]).squeeze(1)
    competing = logits.clone()
    competing.scatter_(1, targets[:, None], -torch.inf)
    return target - competing.max(dim=1).values


def _local_logit_observations(logits):
    """Return label-free summaries that are also available at inference.

    The candidate ranker must not consume CE/margins relative to the target.
    These summaries only inspect a candidate Residual's own task-class slice,
    so the same features can be computed after executing an OAS shortlist.
    """
    logits = logits.float()
    probability = torch.softmax(logits, dim=1)
    top = probability.topk(min(2, logits.size(1)), dim=1).values
    probability_margin = (
        top[:, 0] - top[:, 1] if logits.size(1) > 1 else top[:, 0]
    )
    entropy = -(
        probability * probability.clamp_min(1.0e-12).log()
    ).sum(dim=1) / math.log(float(max(2, logits.size(1))))
    return torch.stack(
        [
            logits.max(dim=1).values,
            torch.logsumexp(logits, dim=1),
            logits.mean(dim=1),
            logits.std(dim=1, unbiased=False),
            top[:, 0],
            probability_margin,
            1.0 - entropy,
        ],
        dim=1,
    )


CANDIDATE_OBSERVATION_NAMES = [
    "local_logit_max",
    "local_logsumexp",
    "local_logit_mean",
    "local_logit_std",
    "local_max_probability",
    "local_probability_margin",
    "local_neg_normalized_entropy",
    "core_local_max_probability",
    "core_local_probability_margin",
    "core_local_neg_normalized_entropy",
]


def _augmented_candidate_observations(values):
    """Match the 13-D deployable candidate feature without importing eval code."""
    base = values[..., :10].float()
    delta = torch.stack(
        (
            base[..., 4] - base[..., 7],
            base[..., 5] - base[..., 8],
            base[..., 6] - base[..., 9],
        ),
        dim=-1,
    )
    return torch.cat((base, delta), dim=-1)


def _compact_moments(values):
    values = values.float().reshape(-1, values.size(-1))
    if not int(values.size(0)):
        return None
    mean = values.mean(dim=0)
    centered = values - mean
    covariance = centered.transpose(0, 1) @ centered
    covariance = covariance / float(max(1, values.size(0)))
    covariance = covariance + 1.0e-6 * torch.eye(values.size(1))
    return {
        "count": int(values.size(0)),
        "mean": mean,
        "variance": values.var(dim=0, unbiased=False).clamp_min(1.0e-8),
        "covariance": covariance,
    }


def candidate_utility_moment_summary(observations, losses, residual_ids):
    """Compress bounded-anchor CE supervision without retaining labels/losses."""
    observations = observations.float()
    losses = losses.float()
    residual_ids = torch.as_tensor(residual_ids).long()
    if observations.ndim != 3 or losses.shape != observations.shape[:2]:
        raise ValueError("candidate observations/losses must align as [N,K,D]/[N,K]")
    if int(residual_ids.numel()) != int(observations.size(1)):
        raise ValueError("Residual IDs must align with candidate columns")
    best_position = losses.argmin(dim=1)
    positive_mask = torch.zeros_like(losses, dtype=torch.bool)
    positive_mask.scatter_(1, best_position[:, None], True)
    features = _augmented_candidate_observations(observations)
    histogram = torch.bincount(
        best_position, minlength=int(observations.size(1))
    )
    return {
        "positive": _compact_moments(features[positive_mask]),
        "negative": _compact_moments(features[~positive_mask]),
        "best_residual_histogram": {
            int(residual_id): int(histogram[position])
            for position, residual_id in enumerate(residual_ids.tolist())
        },
        "target": "minimum_global_cross_entropy_within_bounded_anchors",
        "labels_or_losses_retained": False,
        "raw_examples_retained": False,
    }


@torch.inference_mode()
def collect_current_task_utility(network, loader, task_id):
    """Return a CPU cache built from current-task data and seen Residuals."""
    task_id = int(task_id)
    task_count = task_id + 1
    ranges = [network._task_class_range(index) for index in range(task_count)]
    was_training = bool(network.training)
    network.eval()
    feature_parts = []
    target_parts = []
    index_parts = []
    core_loss_parts = []
    core_margin_parts = []
    residual_loss_parts = []
    residual_margin_parts = []
    residual_prediction_parts = []
    candidate_observation_parts = []
    evidence_parts = []
    started = time.time()
    try:
        for indices, inputs_cpu, targets_cpu in loader:
            inputs = inputs_cpu.to(network._device, non_blocking=True)
            targets = targets_cpu.to(network._device, non_blocking=True).long()
            prefix = network.image_encoder.forward_prefix_tokens(inputs, use_new=True)
            descriptor = network.forward_residual_free_lookahead_features(
                prefix_tokens=prefix,
                use_new=True,
            ).float()
            descriptor = F.normalize(descriptor, dim=1)
            core_logits = network.diagonal_classifier_logits(descriptor).float()
            core_losses = F.cross_entropy(core_logits, targets, reduction="none")
            core_margins = _classification_margin(core_logits, targets)
            core_task_observations = []
            for start, end in ranges:
                local = _local_logit_observations(core_logits[:, start:end])
                core_task_observations.append(local[:, [4, 5, 6]])
            core_task_observations = torch.stack(core_task_observations, dim=1)

            batch_losses = []
            batch_margins = []
            batch_predictions = []
            batch_observations = []
            for residual_id in range(task_count):
                selected = torch.full(
                    (inputs.size(0), 1),
                    residual_id,
                    dtype=torch.long,
                    device=inputs.device,
                )
                coefficients = prefix.new_ones((inputs.size(0), 1))
                features, _, _ = network.encode_sparse_selected_features(
                    prefix,
                    selected,
                    coefficients,
                    use_new=True,
                )
                logits = network.diagonal_classifier_logits(features).float()
                start, end = ranges[residual_id]
                local_observations = _local_logit_observations(
                    logits[:, start:end]
                )
                batch_observations.append(
                    torch.cat(
                        [
                            local_observations,
                            core_task_observations[:, residual_id],
                        ],
                        dim=1,
                    )
                )
                batch_losses.append(
                    F.cross_entropy(logits, targets, reduction="none")
                )
                batch_margins.append(_classification_margin(logits, targets))
                batch_predictions.append(logits.argmax(dim=1))

            feature_parts.append(descriptor.cpu())
            target_parts.append(targets_cpu.detach().long().cpu().clone())
            index_parts.append(torch.as_tensor(indices).detach().long().cpu().clone())
            core_loss_parts.append(core_losses.cpu())
            core_margin_parts.append(core_margins.cpu())
            residual_loss_parts.append(torch.stack(batch_losses, dim=1).cpu())
            residual_margin_parts.append(torch.stack(batch_margins, dim=1).cpu())
            residual_prediction_parts.append(
                torch.stack(batch_predictions, dim=1).cpu()
            )
            candidate_observation_parts.append(
                torch.stack(batch_observations, dim=1).cpu()
            )
            if bool(getattr(network, "lookahead_oas_enabled", False)):
                class_logits = network.lookahead_oas_class_logits(
                    descriptor,
                    task_count=task_count,
                )
                evidence_parts.append(_task_evidence(class_logits, ranges).cpu())
    finally:
        network.train(was_training)

    core_losses = torch.cat(core_loss_parts)
    core_margins = torch.cat(core_margin_parts)
    residual_losses = torch.cat(residual_loss_parts)
    residual_margins = torch.cat(residual_margin_parts)
    cache = {
        "task_id": task_id,
        "task_count": task_count,
        "descriptor": torch.cat(feature_parts),
        "targets": torch.cat(target_parts),
        "indices": torch.cat(index_parts),
        "core_losses": core_losses,
        "core_margins": core_margins,
        "residual_losses": residual_losses,
        "residual_margins": residual_margins,
        "residual_predictions": torch.cat(residual_prediction_parts),
        "candidate_observations": torch.cat(candidate_observation_parts),
        "candidate_observation_names": list(CANDIDATE_OBSERVATION_NAMES),
        "loss_reduction_utility": core_losses[:, None] - residual_losses,
        "margin_gain_utility": residual_margins - core_margins[:, None],
        "elapsed_seconds": float(time.time() - started),
    }
    if evidence_parts:
        cache["oas_evidence"] = torch.cat(evidence_parts)
    return cache


def transport_residual_ids(task_id, max_residuals=0):
    """Return deterministic age-stratified anchors including the new Residual."""
    task_id = int(task_id)
    task_count = task_id + 1
    max_residuals = int(max_residuals)
    if max_residuals <= 0 or max_residuals >= task_count:
        return list(range(task_count))
    historical_budget = max(0, max_residuals - 1)
    if historical_budget == 0:
        return [task_id]
    # Evenly cover the complete historical age range.  Rounding may duplicate
    # anchors for very short histories, so fill deterministically from oldest
    # to newest until the fixed budget is reached.
    anchors = torch.linspace(
        0,
        max(0, task_id - 1),
        steps=historical_budget,
    ).round().long().tolist()
    selected = []
    for residual_id in anchors + list(range(task_id)):
        residual_id = int(residual_id)
        if residual_id not in selected:
            selected.append(residual_id)
        if len(selected) >= historical_budget:
            break
    return selected + [task_id]


@torch.inference_mode()
def select_transport_residual_ids(
    network,
    loader,
    task_id,
    max_residuals=0,
    strategy="age_stratified",
    max_batches=4,
):
    """Choose bounded transport anchors before any candidate suffix executes.

    ``oas_hard_age`` uses the previous merged Core (``use_new=False``), which
    is in the same coordinate system as the historical OAS statistics.  Half
    of the historical budget targets high-evidence confusers; the remainder
    preserves deterministic age coverage.  Only cheap core/look-ahead batches
    are added, never a Residual suffix.
    """
    task_id = int(task_id)
    strategy = str(strategy or "age_stratified")
    baseline = transport_residual_ids(task_id, max_residuals=max_residuals)
    if strategy == "age_stratified" or task_id <= 0:
        return baseline, {
            "strategy": strategy,
            "selection_batches": 0,
            "hard_residual_ids": [],
            "age_residual_ids": baseline[:-1],
        }
    if strategy != "oas_hard_age":
        raise ValueError(f"unknown transport anchor strategy: {strategy}")
    historical_budget = len(baseline) - 1
    if historical_budget <= 0:
        return baseline, {
            "strategy": strategy,
            "selection_batches": 0,
            "hard_residual_ids": [],
            "age_residual_ids": [],
        }
    if not bool(getattr(network, "lookahead_oas_enabled", False)):
        raise RuntimeError("oas_hard_age anchors require lookahead OAS")

    hard_budget = min(task_id, (historical_budget + 1) // 2)
    age_budget = historical_budget - hard_budget
    ranges = [network._task_class_range(index) for index in range(task_id)]
    evidence_sum = torch.zeros(task_id, device=network._device)
    sample_count = 0
    batches = 0
    was_training = bool(network.training)
    network.eval()
    try:
        for batch_index, (_, inputs_cpu, _) in enumerate(loader):
            if int(max_batches) > 0 and batch_index >= int(max_batches):
                break
            inputs = inputs_cpu.to(network._device, non_blocking=True)
            features = network.forward_residual_free_lookahead_features(
                image=inputs,
                use_new=False,
            ).float()
            class_logits = network.lookahead_oas_class_logits(
                features,
                task_count=task_id,
            )
            evidence_sum += _task_evidence(class_logits, ranges).sum(dim=0)
            sample_count += int(inputs.size(0))
            batches += 1
    finally:
        network.train(was_training)
    if sample_count <= 0:
        raise RuntimeError("OAS-hard anchor selection observed no samples")
    mean_evidence = evidence_sum / float(sample_count)
    hard_order = sorted(
        range(task_id),
        key=lambda residual_id: (
            -float(mean_evidence[residual_id].item()),
            int(residual_id),
        ),
    )
    hard = hard_order[:hard_budget]
    age = transport_residual_ids(task_id, max_residuals=age_budget + 1)[:-1]
    selected = []
    for residual_id in hard + age + hard_order + baseline[:-1]:
        residual_id = int(residual_id)
        if residual_id not in selected:
            selected.append(residual_id)
        if len(selected) >= historical_budget:
            break
    selected.append(task_id)
    return selected, {
        "strategy": strategy,
        "selection_batches": int(batches),
        "selection_samples": int(sample_count),
        "hard_residual_ids": [int(value) for value in hard],
        "age_residual_ids": [int(value) for value in age],
        "historical_mean_evidence": [float(value) for value in mean_evidence.cpu()],
    }


@torch.inference_mode()
def collect_current_task_candidate_observations(
    network,
    loader,
    task_id,
    residual_ids=None,
    collect_utility_summary=False,
):
    """Collect only label-free candidate evidence in the current Core state.

    This lighter cache is intended for a *pre-merge* capture.  The ordinary
    utility cache remains the post-merge observation.  Dataset indices make
    the two shuffled loader traversals exactly alignable without retaining
    images.  The pre-merge call omits targets and label-dependent utility.  An
    opt-in post-merge call may use ordinary current-task labels only to
    compress bounded candidates into utility moments; it never retains targets
    or per-example losses in this cache.
    """
    task_id = int(task_id)
    task_count = task_id + 1
    residual_ids = (
        list(range(task_count))
        if residual_ids is None
        else [int(value) for value in residual_ids]
    )
    if not residual_ids or len(set(residual_ids)) != len(residual_ids):
        raise ValueError("transport residual ids must be non-empty and unique")
    if any(not 0 <= value < task_count for value in residual_ids):
        raise ValueError("transport residual id is outside the seen bank")
    if task_id not in residual_ids:
        raise ValueError("transport anchors must include the arriving Residual")
    ranges = [network._task_class_range(index) for index in range(task_count)]
    was_training = bool(network.training)
    network.eval()
    index_parts = []
    candidate_observation_parts = []
    candidate_loss_parts = []
    started = time.time()
    try:
        for indices, inputs_cpu, targets_cpu in loader:
            inputs = inputs_cpu.to(network._device, non_blocking=True)
            targets = (
                targets_cpu.to(network._device, non_blocking=True).long()
                if bool(collect_utility_summary)
                else None
            )
            prefix = network.image_encoder.forward_prefix_tokens(inputs, use_new=True)
            descriptor = network.forward_residual_free_lookahead_features(
                prefix_tokens=prefix,
                use_new=True,
            ).float()
            descriptor = F.normalize(descriptor, dim=1)
            core_logits = network.diagonal_classifier_logits(descriptor).float()
            core_task_observations = []
            for start, end in ranges:
                local = _local_logit_observations(core_logits[:, start:end])
                core_task_observations.append(local[:, [4, 5, 6]])
            core_task_observations = torch.stack(core_task_observations, dim=1)

            batch_observations = []
            batch_losses = []
            for residual_id in residual_ids:
                selected = torch.full(
                    (inputs.size(0), 1),
                    residual_id,
                    dtype=torch.long,
                    device=inputs.device,
                )
                coefficients = prefix.new_ones((inputs.size(0), 1))
                features, _, _ = network.encode_sparse_selected_features(
                    prefix,
                    selected,
                    coefficients,
                    use_new=True,
                )
                logits = network.diagonal_classifier_logits(features).float()
                start, end = ranges[residual_id]
                local_observations = _local_logit_observations(
                    logits[:, start:end]
                )
                batch_observations.append(
                    torch.cat(
                        [
                            local_observations,
                            core_task_observations[:, residual_id],
                        ],
                        dim=1,
                    )
                )
                if targets is not None:
                    batch_losses.append(
                        F.cross_entropy(logits, targets, reduction="none")
                    )
            index_parts.append(torch.as_tensor(indices).detach().long().cpu().clone())
            candidate_observation_parts.append(
                torch.stack(batch_observations, dim=1).cpu()
            )
            if batch_losses:
                candidate_loss_parts.append(torch.stack(batch_losses, dim=1).cpu())
    finally:
        network.train(was_training)
    cache = {
        "task_id": task_id,
        "task_count": task_count,
        "residual_ids": torch.tensor(residual_ids, dtype=torch.long),
        "indices": torch.cat(index_parts),
        "candidate_observations": torch.cat(candidate_observation_parts),
        "candidate_observation_names": list(CANDIDATE_OBSERVATION_NAMES),
        "elapsed_seconds": float(time.time() - started),
        "labels_used": False,
        "images_retained": False,
        "core_state": "premerge",
    }
    if candidate_loss_parts:
        cache["utility_summary"] = candidate_utility_moment_summary(
            cache["candidate_observations"],
            torch.cat(candidate_loss_parts),
            cache["residual_ids"],
        )
        cache["labels_used_for_utility_summary"] = True
    else:
        cache["labels_used_for_utility_summary"] = False
    return cache


def run_premerge_candidate_observation_cache_hook(model, args, stage_id):
    """Persist a pre-merge observation cache when explicitly requested."""
    if not bool(args.get("candidate_observation_transport_capture", False)):
        return None
    if not hasattr(model, "train_loader_for_protonet"):
        raise RuntimeError("pre-merge capture requires train_loader_for_protonet")
    network = model.network.module if hasattr(model.network, "module") else model.network
    residual_ids, anchor_selection = select_transport_residual_ids(
        network,
        model.train_loader_for_protonet,
        stage_id,
        max_residuals=args.get(
            "candidate_observation_transport_max_residuals", 0
        ),
        strategy=args.get(
            "candidate_observation_transport_anchor_strategy",
            "age_stratified",
        ),
        max_batches=args.get(
            "candidate_observation_transport_anchor_selection_batches", 4
        ),
    )
    cache = collect_current_task_candidate_observations(
        network,
        model.train_loader_for_protonet,
        int(stage_id),
        residual_ids=residual_ids,
    )
    cache["anchor_strategy"] = str(anchor_selection["strategy"])
    cache["anchor_selection"] = anchor_selection
    output_root = Path(
        str(
            args.get(
                "single_residual_utility_cache_dir",
                "results/single_residual_router/router_cache",
            )
        ).format(seed=int(args.get("seed", 0)))
    )
    task_dir = output_root / "task_{}".format(int(stage_id))
    task_dir.mkdir(parents=True, exist_ok=True)
    output = task_dir / "cache_premerge.pt"
    torch.save(cache, output)
    summary = {
        "task_id": int(stage_id),
        "task_count": int(stage_id) + 1,
        "samples": int(cache["indices"].numel()),
        "candidate_dimension": int(cache["candidate_observations"].size(2)),
        "residuals_evaluated": int(cache["candidate_observations"].size(1)),
        "residual_ids": [int(value) for value in cache["residual_ids"].tolist()],
        "anchor_strategy": str(cache["anchor_strategy"]),
        "anchor_selection_batches": int(
            anchor_selection.get("selection_batches", 0)
        ),
        "elapsed_seconds": float(cache["elapsed_seconds"]),
        "labels_used": False,
        "images_retained": False,
        "output": str(output.resolve()),
    }
    (task_dir / "premerge_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return output, summary


def run_postmerge_candidate_observation_cache_hook(model, args, stage_id):
    """Persist the matched post-merge anchor observations.

    When the broader utility cache is enabled, reuse and subset it instead of
    executing the suffixes a second time.  Otherwise run only the same bounded
    anchor set used by the pre-merge hook.
    """
    if not bool(args.get("candidate_observation_transport_capture", False)):
        return None
    if not hasattr(model, "train_loader_for_protonet"):
        raise RuntimeError("post-merge capture requires train_loader_for_protonet")
    output_root = Path(
        str(
            args.get(
                "single_residual_utility_cache_dir",
                "results/single_residual_router/router_cache",
            )
        ).format(seed=int(args.get("seed", 0)))
    )
    task_dir = output_root / "task_{}".format(int(stage_id))
    task_dir.mkdir(parents=True, exist_ok=True)
    premerge_path = task_dir / "cache_premerge.pt"
    if premerge_path.is_file():
        premerge = torch.load(premerge_path, map_location="cpu")
        residual_ids = [int(value) for value in premerge["residual_ids"].tolist()]
        anchor_strategy = str(
            premerge.get("anchor_strategy", "age_stratified")
        )
        anchor_selection = dict(premerge.get("anchor_selection", {}))
    else:
        residual_ids = transport_residual_ids(
            stage_id,
            args.get("candidate_observation_transport_max_residuals", 0),
        )
        anchor_strategy = "age_stratified_fallback"
        anchor_selection = {}
    utility_path = task_dir / "cache.pt"
    if bool(args.get("single_residual_utility_cache", False)) and utility_path.is_file():
        source = torch.load(utility_path, map_location="cpu")
        cache = {
            "task_id": int(stage_id),
            "task_count": int(stage_id) + 1,
            "residual_ids": torch.tensor(residual_ids, dtype=torch.long),
            "indices": source["indices"].long().clone(),
            "candidate_observations": source["candidate_observations"][
                :, residual_ids
            ].float().clone(),
            "candidate_observation_names": list(
                source["candidate_observation_names"]
            ),
            "elapsed_seconds": 0.0,
            "labels_used": False,
            "images_retained": False,
            "core_state": "postmerge",
            "reused_utility_cache": True,
            "anchor_strategy": anchor_strategy,
            "anchor_selection": anchor_selection,
        }
        if bool(args.get("candidate_observation_utility_summary", False)):
            cache["utility_summary"] = candidate_utility_moment_summary(
                cache["candidate_observations"],
                source["residual_losses"][:, residual_ids].float(),
                cache["residual_ids"],
            )
            cache["labels_used_for_utility_summary"] = True
        else:
            cache["labels_used_for_utility_summary"] = False
    else:
        network = (
            model.network.module if hasattr(model.network, "module") else model.network
        )
        cache = collect_current_task_candidate_observations(
            network,
            model.train_loader_for_protonet,
            int(stage_id),
            residual_ids=residual_ids,
            collect_utility_summary=bool(
                args.get("candidate_observation_utility_summary", False)
            ),
        )
        cache["core_state"] = "postmerge"
        cache["reused_utility_cache"] = False
        cache["anchor_strategy"] = anchor_strategy
        cache["anchor_selection"] = anchor_selection
    output = task_dir / "cache_postmerge_transport.pt"
    torch.save(cache, output)
    summary = {
        "task_id": int(stage_id),
        "task_count": int(stage_id) + 1,
        "samples": int(cache["indices"].numel()),
        "candidate_dimension": int(cache["candidate_observations"].size(2)),
        "residuals_evaluated": int(cache["candidate_observations"].size(1)),
        "residual_ids": [int(value) for value in cache["residual_ids"].tolist()],
        "anchor_strategy": str(cache["anchor_strategy"]),
        "elapsed_seconds": float(cache["elapsed_seconds"]),
        "labels_used": False,
        "labels_used_for_utility_summary": bool(
            cache.get("labels_used_for_utility_summary", False)
        ),
        "utility_summary_retains_labels_or_losses": False,
        "images_retained": False,
        "reused_utility_cache": bool(cache["reused_utility_cache"]),
        "output": str(output.resolve()),
    }
    (task_dir / "postmerge_transport_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return output, summary


def run_training_stage_utility_cache_hook(model, args, stage_id):
    """Persist one causal cache file when explicitly enabled in the config."""
    if not bool(args.get("single_residual_utility_cache", False)):
        return None
    if not hasattr(model, "train_loader_for_protonet"):
        raise RuntimeError("utility cache hook requires train_loader_for_protonet")
    network = model.network.module if hasattr(model.network, "module") else model.network
    cache = collect_current_task_utility(
        network,
        model.train_loader_for_protonet,
        int(stage_id),
    )
    output_root = Path(
        str(args.get(
            "single_residual_utility_cache_dir",
            "results/single_residual_router/router_cache",
        )).format(seed=int(args.get("seed", 0)))
    )
    task_dir = output_root / "task_{}".format(int(stage_id))
    task_dir.mkdir(parents=True, exist_ok=True)
    output = task_dir / "cache.pt"
    torch.save(cache, output)
    best = cache["loss_reduction_utility"].argmax(dim=1)
    summary = {
        "task_id": int(stage_id),
        "task_count": int(stage_id) + 1,
        "samples": int(cache["targets"].numel()),
        "descriptor_dimension": int(cache["descriptor"].size(1)),
        "elapsed_seconds": float(cache["elapsed_seconds"]),
        "utility_best_is_current_task_percent": float(
            (best == int(stage_id)).float().mean().item() * 100.0
        ),
        "mean_current_task_loss_reduction": float(
            cache["loss_reduction_utility"][:, int(stage_id)].mean().item()
        ),
        "output": str(output.resolve()),
    }
    (task_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return output, summary
