#!/usr/bin/env python
"""Selective speculative residual routing with exact all-scan fallback.

The first-block CRUR scorer is not accurate enough to route every sample.
This checkpoint-only experiment instead asks whether it can safely route a
subset of easy samples.  All residuals execute one block, the router's Top-K
continue to the end, and a calibrated verifier either accepts that prediction
or resumes every remaining residual exactly.  Fallback predictions are the
existing entropy-guided all-scan teacher.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.crur_router import SharedResidualUtilityScorer, standardize_features
from tools.posthoc_crur_firstblock import core_context, scorer_logits
from tools.posthoc_crur_router import stratified_split


def build_scorer(sidecar, residual_feature_dim, context_dim, residual_count):
    state = sidecar["state_dict"]
    embedding_dim = int(state["residual_embedding.weight"].shape[1])
    hidden_dim = (
        int(state["scorer.0.weight"].shape[0])
        if sidecar["architecture"] == "mlp"
        else 1
    )
    scorer = SharedResidualUtilityScorer(
        residual_feature_dim=int(residual_feature_dim),
        context_dim=int(context_dim),
        residual_count=int(residual_count),
        architecture=sidecar["architecture"],
        hidden_dim=hidden_dim,
        id_embedding_dim=embedding_dim,
    )
    scorer.load_state_dict(state)
    scorer.eval()
    return scorer


def speculative_observations(
    router_logits,
    task_scores,
    teacher_predictions,
    topk,
    feature_mode="full",
    compact_dimension_topk=None,
):
    """Build verifier features using only router and evaluated Top-K branches."""
    sample_count, task_count = router_logits.shape
    requested_topk = max(1, int(topk))
    topk = min(max(1, int(topk)), int(task_count))
    router_probability = torch.softmax(router_logits.float(), dim=1)
    sorted_probability, order = router_probability.sort(dim=1, descending=True)
    selected = order[:, :topk]
    mask = torch.zeros_like(router_probability, dtype=torch.bool)
    mask.scatter_(1, selected, True)

    masked_scores = task_scores.float().masked_fill(~mask.unsqueeze(2), -1.0e9)
    flat_scores = masked_scores.flatten(1)
    candidate_predictions = flat_scores.argmax(dim=1)
    flat_top = flat_scores.topk(min(2, flat_scores.size(1)), dim=1).values
    class_margin = (
        flat_top[:, 0] - flat_top[:, 1]
        if flat_top.size(1) > 1
        else flat_top[:, 0]
    )

    utility = task_scores.float().max(dim=2).values.masked_fill(~mask, -1.0e9)
    utility_top = utility.topk(min(2, topk), dim=1).values
    utility_margin = (
        utility_top[:, 0] - utility_top[:, 1]
        if utility_top.size(1) > 1
        else utility_top[:, 0]
    )
    candidate_task = utility.argmax(dim=1)
    boundary_gap = (
        sorted_probability[:, topk - 1] - sorted_probability[:, topk]
        if topk < task_count
        else torch.ones(sample_count)
    )
    router_entropy = -(
        router_probability * router_probability.clamp_min(1e-12).log()
    ).sum(dim=1) / math.log(max(2, task_count))
    agreement = (candidate_task == order[:, 0]).float()
    base_features = torch.stack(
        [
            sorted_probability[:, 0],
            sorted_probability[:, :topk].sum(dim=1),
            boundary_gap,
            1.0 - router_entropy,
            flat_top[:, 0],
            class_margin,
            utility_top[:, 0],
            utility_margin,
            agreement,
        ],
        dim=1,
    )
    # Preserve the confidence-curve shape and the evidence observed from each
    # actually executed branch.  Values are gathered in router rank order, so
    # the verifier remains shared rather than learning one head per residual.
    per_task_top = task_scores.float().topk(
        min(2, task_scores.size(2)), dim=2
    ).values
    per_task_margin = (
        per_task_top[:, :, 0] - per_task_top[:, :, 1]
        if per_task_top.size(2) > 1
        else per_task_top[:, :, 0]
    )
    selected_utility = task_scores.float().max(dim=2).values.gather(1, selected)
    selected_margin = per_task_margin.gather(1, selected)
    if feature_mode == "full":
        feature_parts = [
            base_features,
            sorted_probability,
            selected_utility,
            selected_margin,
        ]
    elif feature_mode in {
        "compact",
        "compact_task_normalized",
        "compact_router_raw",
    }:
        # Fixed 9 + 2K dimensional representation.  Omitting the complete
        # T-long confidence curve makes a shared streaming verifier possible
        # without growing its parameter count as tasks arrive.
        compact_base = base_features
        if feature_mode == "compact_task_normalized":
            # The first three quantities are masses/gaps after a softmax over
            # T tasks and therefore shrink mechanically as T grows.  Express
            # them relative to their uniform-router baselines without fitting
            # a target-domain moment or temperature.
            compact_base = base_features.clone()
            compact_base[:, 0] *= float(task_count)
            compact_base[:, 1] *= float(task_count) / float(topk)
            compact_base[:, 2] *= float(task_count)
        elif feature_mode == "compact_router_raw":
            # Proposal order already comes from these raw task evidences.
            # Avoid re-softmaxing them over a T-dependent denominator in the
            # verifier representation.
            sorted_raw = router_logits.float().gather(1, order)
            raw_gap = (
                sorted_raw[:, topk - 1] - sorted_raw[:, topk]
                if topk < task_count
                else torch.ones(sample_count, device=sorted_raw.device)
            )
            raw_centered = router_logits.float() - router_logits.float().mean(
                dim=1, keepdim=True
            )
            raw_z = raw_centered / router_logits.float().std(
                dim=1, keepdim=True, unbiased=False
            ).clamp_min(1e-6)
            compact_base = base_features.clone()
            compact_base[:, 0] = sorted_raw[:, 0]
            compact_base[:, 1] = sorted_raw[:, :topk].mean(dim=1)
            compact_base[:, 2] = raw_gap
            compact_base[:, 3] = raw_z.gather(1, order)[:, 0]
        compact_width = (
            requested_topk
            if compact_dimension_topk is None
            else max(1, int(compact_dimension_topk))
        )
        if compact_width < topk:
            raise ValueError(
                "compact_dimension_topk cannot be smaller than executed topk"
            )
        if compact_width > topk:
            padding = compact_width - topk
            selected_utility = F.pad(selected_utility, (0, padding), value=0.0)
            selected_margin = F.pad(selected_margin, (0, padding), value=0.0)
        feature_parts = [compact_base, selected_utility, selected_margin]
    else:
        raise ValueError("unknown speculative feature mode: {}".format(feature_mode))
    features = torch.cat(feature_parts, dim=1)
    labels = (
        (candidate_predictions == teacher_predictions).float()
        if teacher_predictions is not None
        else None
    )
    return {
        "features": features,
        "labels": labels,
        "candidate_predictions": candidate_predictions,
        "candidate_tasks": candidate_task,
        "mask": mask,
    }


def router_only_observations(
    router_logits, task_scores, teacher_predictions, topk
):
    """Predict safety before any residual suffix has been executed."""
    sample_count, task_count = router_logits.shape
    topk = min(max(1, int(topk)), int(task_count))
    probability = torch.softmax(router_logits.float(), dim=1)
    sorted_probability, order = probability.sort(dim=1, descending=True)
    mask = torch.zeros_like(probability, dtype=torch.bool)
    mask.scatter_(1, order[:, :topk], True)
    candidate_scores = task_scores.float().masked_fill(~mask.unsqueeze(2), -1.0e9)
    candidate_predictions = candidate_scores.flatten(1).argmax(dim=1)
    centered = router_logits.float() - router_logits.float().mean(dim=1, keepdim=True)
    normalized_logits = centered / centered.std(
        dim=1, keepdim=True, unbiased=False
    ).clamp_min(1e-6)
    sorted_logits = normalized_logits.gather(1, order)
    boundary_gap = (
        sorted_probability[:, topk - 1] - sorted_probability[:, topk]
        if topk < task_count
        else torch.ones(sample_count)
    )
    entropy = -(
        probability * probability.clamp_min(1e-12).log()
    ).sum(dim=1) / math.log(max(2, task_count))
    features = torch.cat(
        [
            sorted_probability,
            sorted_logits,
            mask.float(),
            sorted_probability[:, :topk].sum(dim=1, keepdim=True),
            boundary_gap[:, None],
            (1.0 - entropy)[:, None],
        ],
        dim=1,
    )
    labels = (
        (candidate_predictions == teacher_predictions).float()
        if teacher_predictions is not None
        else None
    )
    return {
        "features": features,
        "labels": labels,
        "candidate_predictions": candidate_predictions,
        "mask": mask,
    }


def calibrate_acceptance_threshold(probability, correct, target_precision):
    """Largest confidence-prefix satisfying an empirical precision target."""
    probability = probability.float().flatten()
    correct = correct.float().flatten()
    if probability.numel() != correct.numel():
        raise ValueError("probability/correct size mismatch")
    if probability.numel() == 0:
        return float("inf"), 0
    order = probability.argsort(descending=True)
    sorted_probability = probability[order]
    cumulative_precision = correct[order].cumsum(0) / torch.arange(
        1, correct.numel() + 1, dtype=torch.float32
    )
    valid = torch.nonzero(
        cumulative_precision >= float(target_precision), as_tuple=False
    ).flatten()
    if valid.numel() == 0:
        return float("inf"), 0
    accepted = int(valid[-1].item()) + 1
    if accepted == probability.numel():
        threshold = float(sorted_probability[-1].item()) - 1e-7
    else:
        threshold = float(
            (sorted_probability[accepted - 1] + sorted_probability[accepted]).item()
            / 2.0
        )
    return threshold, accepted


def binomial_risk_upper_bound(errors, samples, delta=0.05):
    """One-sided exact Clopper--Pearson upper bound on mismatch risk."""
    from scipy.stats import beta

    errors, samples = int(errors), int(samples)
    if samples <= 0 or errors < 0 or errors > samples:
        raise ValueError("invalid binomial counts")
    if errors == samples:
        return 1.0
    return float(beta.ppf(1.0 - float(delta), errors + 1, samples - errors))


def calibrate_fixed_sequence_risk_threshold(
    probability,
    correct,
    risk_epsilon,
    delta=0.05,
    grid_size=1001,
):
    """Select a certified threshold by monotone fixed-sequence testing.

    Thresholds are fixed before observing calibration labels and tested from
    most conservative to least conservative.  The overall error event
    ``accept and incorrect`` is monotone along this sequence.  Stopping at the
    first non-certified threshold therefore controls the probability of ever
    crossing the first true null at ``delta`` without a multiple-testing
    correction.  This is intentionally different from choosing an arbitrary
    post-hoc margin after inspecting a calibration error.
    """
    probability = probability.float().flatten()
    correct = correct.float().flatten()
    if probability.numel() != correct.numel():
        raise ValueError("probability/correct size mismatch")
    samples = int(probability.numel())
    if samples <= 0:
        raise ValueError("fixed-sequence calibration requires samples")
    if not 0.0 < float(risk_epsilon) < 1.0:
        raise ValueError("risk_epsilon must be in (0, 1)")
    if int(grid_size) < 2:
        raise ValueError("grid_size must be at least two")

    # +inf is the explicit reject-all anchor.  If even its zero-error upper
    # bound exceeds epsilon, the calibration sample is too small to certify
    # any policy at the requested confidence.
    zero_error_upper = binomial_risk_upper_bound(0, samples, delta=delta)
    if zero_error_upper > float(risk_epsilon):
        return {
            "threshold": float("inf"),
            "accepted": 0,
            "errors": 0,
            "risk_upper": float(zero_error_upper),
            "tested": 0,
        }

    best = {
        "threshold": float("inf"),
        "accepted": 0,
        "errors": 0,
        "risk_upper": float(zero_error_upper),
        "tested": 0,
    }
    thresholds = torch.linspace(1.0, 0.0, int(grid_size), dtype=torch.float64)
    incorrect = correct < 0.5
    for tested, threshold_tensor in enumerate(thresholds, start=1):
        threshold = float(threshold_tensor.item())
        accept = probability >= threshold
        errors = int((accept & incorrect).sum().item())
        upper = binomial_risk_upper_bound(errors, samples, delta=delta)
        if upper > float(risk_epsilon):
            break
        best = {
            "threshold": threshold,
            "accepted": int(accept.sum().item()),
            "errors": errors,
            "risk_upper": float(upper),
            "tested": int(tested),
        }
    return best


def train_verifier(
    features,
    labels,
    train_indices,
    validation_indices,
    seed,
    epochs=200,
    architecture="linear",
    feature_normalization="zscore",
):
    if feature_normalization == "zscore":
        mean = features[train_indices].mean(dim=0)
        std = features[train_indices].std(dim=0, unbiased=False).clamp_min(1e-6)
    elif feature_normalization == "none":
        mean = torch.zeros(features.size(1), dtype=features.dtype)
        std = torch.ones(features.size(1), dtype=features.dtype)
    else:
        raise ValueError(
            "unknown verifier feature normalization: {}".format(
                feature_normalization
            )
        )
    if architecture == "linear":
        verifier = torch.nn.Linear(features.size(1), 1)
    elif architecture == "mlp":
        verifier = torch.nn.Sequential(
            torch.nn.Linear(features.size(1), 32),
            torch.nn.GELU(),
            torch.nn.Linear(32, 1),
        )
    else:
        raise ValueError("unknown verifier architecture: {}".format(architecture))
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed) * 6151 + int(features.size(1)))
    with torch.no_grad():
        for module in verifier.modules():
            if isinstance(module, torch.nn.Linear):
                module.weight.normal_(generator=generator, std=0.02)
                module.bias.zero_()
    optimizer = torch.optim.AdamW(verifier.parameters(), lr=0.02, weight_decay=1e-3)
    best_state = copy.deepcopy(verifier.state_dict())
    best_loss = float("inf")
    standardized = standardize_features(features, mean, std)
    for _ in range(int(epochs)):
        verifier.train()
        prediction = verifier(standardized[train_indices]).squeeze(1)
        loss = F.binary_cross_entropy_with_logits(prediction, labels[train_indices])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        verifier.eval()
        with torch.no_grad():
            value = float(
                F.binary_cross_entropy_with_logits(
                    verifier(standardized[validation_indices]).squeeze(1),
                    labels[validation_indices],
                ).item()
            )
        if value < best_loss:
            best_loss = value
            best_state = copy.deepcopy(verifier.state_dict())
    verifier.load_state_dict(best_state)
    verifier.eval()
    return verifier, mean, std, best_loss


@torch.no_grad()
def verifier_probability(verifier, features, mean, std):
    mean = mean.to(features.device)
    std = std.to(features.device)
    return torch.sigmoid(
        verifier(standardize_features(features, mean, std)).squeeze(1)
    )


def selective_metrics(
    probability,
    threshold,
    observations,
    teacher_predictions,
    targets,
    task_count,
    topk,
    probe_blocks_per_residual=1.0,
    remaining_blocks=5.0,
):
    accepted = probability >= float(threshold)
    hybrid = torch.where(
        accepted, observations["candidate_predictions"], teacher_predictions
    )
    accepted_count = int(accepted.sum().item())
    accepted_precision = (
        float(observations["labels"][accepted].mean().item() * 100.0)
        if accepted_count
        else 100.0
    )
    fallback = 1.0 - accepted.float().mean().item()
    block_equivalents = float(probe_blocks_per_residual) * float(task_count) + float(
        remaining_blocks
    ) * (
        float(topk) + fallback * (float(task_count) - float(topk))
    )
    teacher_accuracy = (teacher_predictions == targets).float().mean()
    hybrid_accuracy = (hybrid == targets).float().mean()
    candidate_accuracy = (
        observations["candidate_predictions"] == targets
    ).float().mean()
    return {
        "accept_rate": float(accepted.float().mean().item() * 100.0),
        "accepted_precision": accepted_precision,
        "prediction_match": float(
            (hybrid == teacher_predictions).float().mean().item() * 100.0
        ),
        "accuracy": float(hybrid_accuracy.item() * 100.0),
        "delta_accuracy": float((hybrid_accuracy - teacher_accuracy).item() * 100.0),
        # Proposal-only diagnostics are independent of the verifier threshold.
        # They make training-side changes to the evolving core comparable even
        # when a conservative verifier falls back on every sample.
        "candidate_match_without_fallback": float(
            observations["labels"].float().mean().item() * 100.0
        ),
        "candidate_accuracy_without_fallback": float(
            candidate_accuracy.item() * 100.0
        ),
        "mean_block_equivalents": block_equivalents,
        "speedup_vs_allscan_blocks": float(6.0 * task_count / block_equivalents),
        "accepted_samples": accepted_count,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher-cache", required=True)
    parser.add_argument("--probe-cache", required=True)
    parser.add_argument("--scorers", required=True)
    parser.add_argument("--architecture", default="mlp")
    parser.add_argument("--verifier-architecture", default="linear")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--topks", default="1,2,3,4,5")
    parser.add_argument("--target-precisions", default="1.0,0.999,0.995,0.99")
    parser.add_argument("--risk-delta", type=float, default=0.05)
    parser.add_argument("--risk-epsilons", default="0.005,0.01")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    teacher = torch.load(args.teacher_cache, map_location="cpu")
    probes = torch.load(args.probe_cache, map_location="cpu")
    bundle = torch.load(args.scorers, map_location="cpu")
    sidecar = next(
        item for item in bundle["scorers"] if item["architecture"] == args.architecture
    )
    train_teacher, eval_teacher = teacher["train"], teacher["evaluation"]
    train_probe, eval_probe = probes["train"], probes["evaluation"]
    task_count = int(bundle["task_count"])
    train_context, eval_context = core_context(train_teacher), core_context(eval_teacher)
    scorer = build_scorer(
        sidecar,
        train_probe["residual_features"].size(2),
        train_context.size(1),
        task_count,
    )
    train_router_logits = scorer_logits(
        scorer,
        train_probe["residual_features"],
        train_context,
        sidecar["context_mean"],
        sidecar["context_std"],
        torch.device("cpu"),
    )
    eval_router_logits = scorer_logits(
        scorer,
        eval_probe["residual_features"],
        eval_context,
        sidecar["context_mean"],
        sidecar["context_std"],
        torch.device("cpu"),
    )
    train_indices, validation_indices, calibration_indices = stratified_split(
        train_teacher["targets"], args.seed, 0.15, 0.15
    )
    precisions = [float(item) for item in args.target_precisions.split(",") if item]
    rows, risk_rows = [], []
    for topk in [int(item) for item in args.topks.split(",") if item]:
        train_observations = speculative_observations(
            train_router_logits,
            train_teacher["task_scores"],
            train_teacher["teacher_predictions"],
            topk,
        )
        eval_observations = speculative_observations(
            eval_router_logits,
            eval_teacher["task_scores"],
            eval_teacher["teacher_predictions"],
            topk,
        )
        verifier, mean, std, validation_loss = train_verifier(
            train_observations["features"],
            train_observations["labels"],
            train_indices,
            validation_indices,
            args.seed + topk,
            architecture=args.verifier_architecture,
        )
        calibration_probability = verifier_probability(
            verifier,
            train_observations["features"][calibration_indices],
            mean,
            std,
        )
        eval_probability = verifier_probability(
            verifier, eval_observations["features"], mean, std
        )
        validation_probability = verifier_probability(
            verifier,
            train_observations["features"][validation_indices],
            mean,
            std,
        )
        risk_threshold, validation_accepted = calibrate_acceptance_threshold(
            validation_probability,
            train_observations["labels"][validation_indices],
            1.0,
        )
        calibration_accept = calibration_probability >= float(risk_threshold)
        calibration_errors = int(
            (
                calibration_accept
                & (train_observations["labels"][calibration_indices] < 0.5)
            ).sum().item()
        )
        calibration_risk_upper = binomial_risk_upper_bound(
            calibration_errors,
            int(calibration_indices.numel()),
            delta=args.risk_delta,
        )
        risk_row = selective_metrics(
            eval_probability,
            risk_threshold,
            eval_observations,
            eval_teacher["teacher_predictions"],
            eval_teacher["targets"],
            task_count,
            topk,
        )
        risk_row.update(
            {
                "topk": int(topk),
                "threshold_selected_on": "validation_zero_mismatch",
                "threshold": float(risk_threshold),
                "validation_accepted": int(validation_accepted),
                "calibration_samples": int(calibration_indices.numel()),
                "calibration_accepted": int(calibration_accept.sum().item()),
                "calibration_errors": calibration_errors,
                "risk_delta": float(args.risk_delta),
                "calibration_overall_risk_upper": calibration_risk_upper,
                "certified": {
                    str(float(epsilon)): bool(calibration_risk_upper <= float(epsilon))
                    for epsilon in [
                        float(item) for item in args.risk_epsilons.split(",") if item
                    ]
                },
            }
        )
        risk_rows.append(risk_row)
        for target_precision in precisions:
            threshold, calibration_accepted = calibrate_acceptance_threshold(
                calibration_probability,
                train_observations["labels"][calibration_indices],
                target_precision,
            )
            row = selective_metrics(
                eval_probability,
                threshold,
                eval_observations,
                eval_teacher["teacher_predictions"],
                eval_teacher["targets"],
                task_count,
                topk,
            )
            row.update(
                {
                    "topk": int(topk),
                    "target_precision": float(target_precision * 100.0),
                    "threshold": threshold,
                    "calibration_accepted": int(calibration_accepted),
                    "validation_bce": float(validation_loss),
                    "candidate_match_without_fallback": float(
                        eval_observations["labels"].mean().item() * 100.0
                    ),
                }
            )
            rows.append(row)
    payload = {
        "method": "first_block_crur_selective_exact_fallback",
        "architecture": args.architecture,
        "verifier_architecture": args.verifier_architecture,
        "task_count": task_count,
        "teacher_accuracy": float(eval_teacher["teacher_accuracy"]),
        "evaluation_samples": int(eval_teacher["targets"].numel()),
        "rows": rows,
        "risk_controlled_rows": risk_rows,
    }
    rendered = json.dumps(payload, indent=2, sort_keys=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
