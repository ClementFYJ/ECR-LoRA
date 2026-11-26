#!/usr/bin/env python
"""Selective exact fallback using only existing core-head evidence."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.posthoc_crur_router import stratified_split
from tools.posthoc_selective_residual_fallback import (
    binomial_risk_upper_bound,
    calibrate_acceptance_threshold,
    router_only_observations,
    selective_metrics,
    train_verifier,
    verifier_probability,
)


def core_router_logits(cache, task_count, source):
    context = cache["features"][:, 768:]
    task_count = int(task_count)
    blocks = {
        "neg_entropy": context[:, :task_count],
        "max_prob": context[:, task_count : 2 * task_count],
        "margin": context[:, 2 * task_count : 3 * task_count],
    }
    if source == "combined":
        normalized = []
        for value in blocks.values():
            normalized.append(
                (value - value.mean(dim=1, keepdim=True))
                / value.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-6)
            )
        return torch.stack(normalized).mean(dim=0)
    return blocks[source]


def score_cache(cache, source):
    """Select the unchanged candidate competition used in stage 2."""
    if source == "entropy_guided":
        return cache
    if source != "raw_logits":
        raise ValueError("unknown score source: {}".format(source))
    output = dict(cache)
    output["task_scores"] = cache["raw_task_logits"].float()
    output["utilities"] = output["task_scores"].max(dim=2).values
    output["winners"] = output["utilities"].argmax(dim=1)
    output["teacher_predictions"] = cache["raw_teacher_predictions"].long()
    output["teacher_accuracy"] = float(cache["raw_teacher_accuracy"])
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher-cache", required=True)
    parser.add_argument(
        "--sources", default="neg_entropy,max_prob,margin,combined"
    )
    parser.add_argument(
        "--score-source",
        choices=("entropy_guided", "raw_logits"),
        default="entropy_guided",
        help="exact ECR candidate score used after the cheap shortlist",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--topks", default="1,2,3,4,5,6,7,8")
    parser.add_argument("--risk-delta", type=float, default=0.05)
    parser.add_argument("--risk-epsilons", default="0.005,0.01")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    teacher = torch.load(args.teacher_cache, map_location="cpu")
    train_cache = score_cache(teacher["train"], args.score_source)
    eval_cache = score_cache(teacher["evaluation"], args.score_source)
    task_count = int(train_cache["utilities"].size(1))
    train_indices, validation_indices, calibration_indices = stratified_split(
        train_cache["targets"], args.seed, 0.15, 0.15
    )
    epsilons = [float(item) for item in args.risk_epsilons.split(",") if item]
    rows = []
    for source in [item for item in args.sources.split(",") if item]:
        train_logits = core_router_logits(train_cache, task_count, source)
        eval_logits = core_router_logits(eval_cache, task_count, source)
        for topk in [int(item) for item in args.topks.split(",") if item]:
            train_observations = router_only_observations(
                train_logits,
                train_cache["task_scores"],
                train_cache["teacher_predictions"],
                topk,
            )
            eval_observations = router_only_observations(
                eval_logits,
                eval_cache["task_scores"],
                eval_cache["teacher_predictions"],
                topk,
            )
            verifier, mean, std, validation_bce = train_verifier(
                train_observations["features"],
                train_observations["labels"],
                train_indices,
                validation_indices,
                args.seed + topk + len(source) * 101,
                architecture="linear",
            )
            validation_probability = verifier_probability(
                verifier,
                train_observations["features"][validation_indices],
                mean,
                std,
            )
            threshold, validation_accepted = calibrate_acceptance_threshold(
                validation_probability,
                train_observations["labels"][validation_indices],
                1.0,
            )
            calibration_probability = verifier_probability(
                verifier,
                train_observations["features"][calibration_indices],
                mean,
                std,
            )
            calibration_accept = calibration_probability >= float(threshold)
            calibration_errors = int(
                (
                    calibration_accept
                    & (train_observations["labels"][calibration_indices] < 0.5)
                ).sum().item()
            )
            upper = binomial_risk_upper_bound(
                calibration_errors,
                int(calibration_indices.numel()),
                delta=args.risk_delta,
            )
            eval_probability = verifier_probability(
                verifier, eval_observations["features"], mean, std
            )
            row = selective_metrics(
                eval_probability,
                threshold,
                eval_observations,
                eval_cache["teacher_predictions"],
                eval_cache["targets"],
                task_count,
                topk,
                probe_blocks_per_residual=0.0,
                remaining_blocks=6.0,
            )
            row.update(
                {
                    "source": source,
                    "topk": int(topk),
                    "threshold": float(threshold),
                    "validation_accepted": int(validation_accepted),
                    "calibration_samples": int(calibration_indices.numel()),
                    "calibration_accepted": int(calibration_accept.sum().item()),
                    "calibration_errors": calibration_errors,
                    "calibration_overall_risk_upper": upper,
                    "certified": {
                        str(epsilon): bool(upper <= epsilon) for epsilon in epsilons
                    },
                    "validation_bce": float(validation_bce),
                    "candidate_match_without_fallback": float(
                        eval_observations["labels"].mean().item() * 100.0
                    ),
                }
            )
            rows.append(row)
    payload = {
        "method": "core_evidence_router_only_selective_fallback",
        "task_count": task_count,
        "teacher_accuracy": float(eval_cache["teacher_accuracy"]),
        "score_source": str(args.score_source),
        "evaluation_samples": int(eval_cache["targets"].numel()),
        "rows": rows,
    }
    rendered = json.dumps(payload, indent=2, sort_keys=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
