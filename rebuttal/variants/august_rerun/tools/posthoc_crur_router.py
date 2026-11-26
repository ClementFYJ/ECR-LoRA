#!/usr/bin/env python
"""Offline CRUR feasibility upper bound for ECR-LoRA.

The final checkpoint supplies an entropy all-scan teacher. A small sidecar
router receives the shared-prefix CLS plus cheap core evidence and predicts
the teacher residual utility/winner. Seen-task train data are split into
route-train, validation and conformal-calibration subsets; the ordinary test
set is held out for evaluation. This is not yet a continual-learning claim.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.care_residual_router import (
    entropy_guided_scores,
    normalized_negative_entropy_from_task_logits,
)
from tools.crur_router import (
    ResidualUtilityRouter,
    aps_candidate_mask,
    calibrate_aps_quantile,
    fixed_topk_mask,
    residual_utility_loss,
    serialize_router,
    standardize_features,
)
from tools.inference_utils import (
    _all_task_logits_from_features,
    build_model,
    get_loader,
    load_json,
    stack_task_logits,
    task_ranges,
)
from tools.posthoc_care_residual_routing import (
    _active_network,
    _core_features_from_prefix,
)


def all_seen_train_loader(data_manager, cfg, task_count, batch_size):
    ranges = task_ranges(cfg, task_count)
    dataset = data_manager.get_dataset(
        np.arange(0, ranges[-1][1]), source="train", mode="test"
    )
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(cfg.get("num_workers", 8)),
        pin_memory=True,
    )


def router_feature(prefix, network, core_task_logits):
    split_cls = F.normalize(
        network.image_encoder.norm(prefix)[:, 0, :].float(), p=2, dim=1
    )
    probability = torch.softmax(core_task_logits.float(), dim=2)
    entropy = normalized_negative_entropy_from_task_logits(core_task_logits)
    maximum = probability.max(dim=2).values
    top_two = torch.topk(probability, k=min(2, probability.size(2)), dim=2).values
    margin = (
        top_two[:, :, 0] - top_two[:, :, 1]
        if top_two.size(2) > 1
        else top_two[:, :, 0]
    )
    return torch.cat([split_cls, entropy, maximum, margin], dim=1)


@torch.no_grad()
def frozen_base_feature_pyramid(network, images, capture_depths=(3, 6, 9, 12)):
    """Return stable CLS features at selected frozen-ViT block depths.

    This is a stable, task-independent coordinate system from the frozen ViT.
    It deliberately performs a separate full-backbone forward: shared LoRA is
    suppressed by a zero shared gate, task residual LoRA by a zero residual
    gate/weight, and optional absorbed LoRA by temporarily setting its scale to
    zero.  Model parameters and the default inference path are left unchanged.
    """
    encoder = network.image_encoder
    absorption_scales = []
    for block in encoder.blocks:
        attention = getattr(block, "attn", None)
        if attention is None or not hasattr(attention, "absorption_scale"):
            continue
        absorption_scales.append((attention, float(attention.absorption_scale)))
        attention.absorption_scale = 0.0
    try:
        tokens = encoder.prepare_tokens(images)
        zero = tokens.new_zeros(())
        adapt_positions = set(int(value) for value in encoder.adapt_pos)
        shared_positions = set(int(value) for value in encoder.shared_pos)
        specific_positions = set(int(value) for value in encoder.specific_pos)
        available_depths = {
            int(depth)
            for depth in capture_depths
            if 0 < int(depth) <= len(encoder.blocks)
        }
        outputs = {}
        for index, block in enumerate(encoder.blocks):
            if index not in adapt_positions:
                tokens = block(tokens)
            else:
                has_specific = index in specific_positions
                tokens = block(
                    tokens,
                    task_id=0 if has_specific else None,
                    blk_weight=tokens.new_zeros(3) if has_specific else None,
                    use_new=False,
                    shared_gate=zero if index in shared_positions else None,
                    specific_gate=zero if has_specific else None,
                )
            depth = index + 1
            if depth in available_depths:
                outputs[depth] = encoder.norm(tokens)[:, 0, :]
        if set(outputs) != available_depths:
            raise RuntimeError("failed to capture requested frozen-base depths")
        return outputs
    finally:
        for attention, scale in absorption_scales:
            attention.absorption_scale = scale


@torch.no_grad()
def frozen_base_features(network, images):
    """Return final CLS features with every ECR-LoRA contribution disabled."""
    depth = len(network.image_encoder.blocks)
    return frozen_base_feature_pyramid(network, images, (depth,))[depth]


def build_teacher_cache(
    network,
    loader,
    cfg,
    task_count,
    beta,
    include_frozen_base_features=False,
    intrinsic_key_rank=0,
    intrinsic_key_token_mode="all",
    intrinsic_key_projections=("q", "v"),
    intrinsic_key_score_mode="a_subspace",
    residual_expert_chunk_size=1,
    progress_label=None,
    progress_every=0,
):
    device = cfg["device"][0]
    ranges = task_ranges(cfg, task_count)
    feature_parts, core_feature_parts = [], []
    base_feature_parts = {}
    utility_parts, score_parts, raw_task_logit_parts = [], [], []
    intrinsic_key_parts = []
    winner_parts, target_parts, index_parts = [], [], []
    network.eval()
    residual_expert_chunk_size = max(1, int(residual_expert_chunk_size))
    progress_every = max(0, int(progress_every))
    total_batches = len(loader) if hasattr(loader, "__len__") else None
    started = time.perf_counter()
    processed = 0
    for batch_index, (indices, inputs, targets) in enumerate(loader, start=1):
        inputs = inputs.to(device, non_blocking=True)
        prefix = network.image_encoder.forward_prefix_tokens(inputs, use_new=True)
        if int(intrinsic_key_rank) > 0:
            from tools.intrinsic_response_routing import key_sliced_response_scores

            intrinsic_key_parts.append(
                key_sliced_response_scores(
                    network,
                    prefix,
                    task_count,
                    key_rank=int(intrinsic_key_rank),
                    token_mode=intrinsic_key_token_mode,
                    projections=intrinsic_key_projections,
                    score_mode=intrinsic_key_score_mode,
                ).detach().float().cpu()
            )
        core_features = _core_features_from_prefix(network, prefix, task_count - 1)
        if include_frozen_base_features:
            pyramid = frozen_base_feature_pyramid(network, inputs)
            for depth, value in pyramid.items():
                base_feature_parts.setdefault(int(depth), []).append(
                    value.detach().float().cpu()
                )
        core_logits = _all_task_logits_from_features(
            network, core_features, task_count, ranges[-1][1]
        )
        core_task_logits = stack_task_logits(core_logits, ranges)
        if residual_expert_chunk_size == 1:
            residual_logits = []
            for residual_id in range(int(task_count)):
                features = network.encode_task_features(
                    image=None,
                    task_id=residual_id,
                    use_new=True,
                    prefix_tokens=prefix,
                )
                residual_logits.append(
                    network.fc.forward_all(
                        features,
                        residual_id,
                        inc=network.increment,
                        feature_dim=network.feature_dim,
                    )
                )
            residual_task_logits = torch.stack(residual_logits, dim=1)
        else:
            # This is an exact scheduling optimization: it flattens several
            # residual IDs into the effective sample batch but still executes
            # every residual and uses the same mixed-adapter suffix path as the
            # ordinary network.  No router, score or candidate set changes.
            from tools.exact_batched_entropy_inference import (
                chunked_all_residual_logits_from_prefix,
            )

            residual_global_logits = chunked_all_residual_logits_from_prefix(
                network,
                prefix,
                int(task_count),
                expert_chunk_size=residual_expert_chunk_size,
            )
            residual_task_logits = stack_task_logits(
                residual_global_logits, ranges
            )
        scores = entropy_guided_scores(
            core_task_logits, residual_task_logits, beta=beta
        )
        utilities = scores.max(dim=2).values
        feature_parts.append(
            router_feature(prefix, network, core_task_logits).detach().cpu()
        )
        core_feature_parts.append(core_features.detach().float().cpu())
        utility_parts.append(utilities.detach().float().cpu())
        score_parts.append(scores.detach().float().cpu())
        raw_task_logit_parts.append(
            residual_task_logits.detach().float().cpu()
        )
        winner_parts.append(utilities.argmax(dim=1).detach().long().cpu())
        target_parts.append(targets.detach().long().cpu())
        # A worker-backed CPU tensor retains its multiprocessing file
        # descriptor when ``long().cpu()`` is already a no-op.  Thousands of
        # batch-one T50 entries can therefore exhaust a 1024 soft FD limit
        # exactly when the evaluation loader starts.  Own the small index
        # tensor in the parent process before retaining it in the cache.
        index_parts.append(
            torch.as_tensor(indices).detach().long().cpu().clone()
        )
        processed += int(targets.numel())
        if progress_label and progress_every and (
            batch_index % progress_every == 0
            or (total_batches is not None and batch_index == total_batches)
        ):
            elapsed = max(time.perf_counter() - started, 1.0e-9)
            batch_text = (
                "{}/{}".format(batch_index, total_batches)
                if total_batches is not None
                else str(batch_index)
            )
            print(
                "[rcsre-cache] progress split={} batches={} samples={} "
                "samples_per_second={:.3f} elapsed_seconds={:.1f}".format(
                    progress_label,
                    batch_text,
                    processed,
                    processed / elapsed,
                    elapsed,
                ),
                flush=True,
            )
    features = torch.cat(feature_parts)
    utilities = torch.cat(utility_parts)
    scores = torch.cat(score_parts)
    raw_task_logits = torch.cat(raw_task_logit_parts)
    winners = torch.cat(winner_parts)
    targets = torch.cat(target_parts)
    predictions = scores.flatten(1).argmax(dim=1)
    raw_predictions = raw_task_logits.flatten(1).argmax(dim=1)
    cache = {
        "features": features,
        "core_features": torch.cat(core_feature_parts),
        "utilities": utilities,
        "task_scores": scores,
        "raw_task_logits": raw_task_logits,
        "winners": winners,
        "targets": targets,
        "indices": torch.cat(index_parts),
        "teacher_predictions": predictions,
        "teacher_accuracy": float(
            (predictions == targets).float().mean().item() * 100.0
        ),
        "raw_teacher_predictions": raw_predictions,
        "raw_teacher_accuracy": float(
            (raw_predictions == targets).float().mean().item() * 100.0
        ),
    }
    if base_feature_parts:
        cache["base_features_by_depth"] = {
            str(depth): torch.cat(parts)
            for depth, parts in sorted(base_feature_parts.items())
        }
        final_depth = str(max(base_feature_parts))
        cache["base_features"] = cache["base_features_by_depth"][final_depth]
    if intrinsic_key_parts:
        cache["intrinsic_key_scores"] = torch.cat(intrinsic_key_parts)
    return cache


def stratified_split(targets, seed, validation_fraction, calibration_fraction):
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed) * 7919 + 17)
    train, validation, calibration = [], [], []
    for target in torch.unique(targets, sorted=True).tolist():
        indices = torch.nonzero(targets == int(target), as_tuple=False).squeeze(1)
        indices = indices[torch.randperm(indices.numel(), generator=generator)]
        count = int(indices.numel())
        val_count = max(1, int(round(count * float(validation_fraction))))
        cal_count = max(1, int(round(count * float(calibration_fraction))))
        if val_count + cal_count >= count:
            val_count = max(1, count // 5)
            cal_count = max(1, count // 5)
        validation.append(indices[:val_count])
        calibration.append(indices[val_count : val_count + cal_count])
        train.append(indices[val_count + cal_count :])
    return torch.cat(train), torch.cat(validation), torch.cat(calibration)


@torch.no_grad()
def router_logits(router, raw_features, mean, std, device, batch_size=1024):
    output = []
    mean_device = mean.to(device)
    std_device = std.to(device)
    for offset in range(0, int(raw_features.size(0)), int(batch_size)):
        features = raw_features[offset : offset + int(batch_size)].to(
            device, non_blocking=True
        )
        output.append(
            router(
                standardize_features(features, mean_device, std_device)
            ).detach().cpu()
        )
    return torch.cat(output)


def train_router(
    cache,
    train_indices,
    validation_indices,
    architecture,
    hidden_dim,
    device,
    epochs,
    batch_size,
    lr,
    weight_decay,
    teacher_temperature,
    router_temperature,
    winner_ce_weight,
    seed,
):
    raw_features = cache["features"]
    mean = raw_features[train_indices].mean(dim=0)
    std = raw_features[train_indices].std(dim=0, unbiased=False).clamp_min(1e-6)
    router = ResidualUtilityRouter(
        raw_features.size(1),
        cache["utilities"].size(1),
        architecture=architecture,
        hidden_dim=hidden_dim,
    ).to(device)
    optimizer = torch.optim.AdamW(
        router.parameters(), lr=float(lr), weight_decay=float(weight_decay)
    )
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed) * 3571 + (architecture == "mlp"))
    best_state = copy.deepcopy(router.state_dict())
    best_ce, best_epoch = float("inf"), -1
    for epoch in range(int(epochs)):
        router.train()
        order = train_indices[
            torch.randperm(train_indices.numel(), generator=generator)
        ]
        for offset in range(0, int(order.numel()), int(batch_size)):
            indices = order[offset : offset + int(batch_size)]
            features = standardize_features(
                raw_features[indices].to(device), mean.to(device), std.to(device)
            )
            output = router(features)
            loss = residual_utility_loss(
                output,
                cache["utilities"][indices].to(device),
                cache["winners"][indices].to(device),
                teacher_temperature=teacher_temperature,
                router_temperature=router_temperature,
                winner_ce_weight=winner_ce_weight,
            )["loss"]
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if epoch % 5 == 0 or epoch == int(epochs) - 1:
            router.eval()
            logits = router_logits(
                router,
                raw_features[validation_indices],
                mean,
                std,
                device,
            )
            value = float(
                F.cross_entropy(logits, cache["winners"][validation_indices]).item()
            )
            if value < best_ce:
                best_ce = value
                best_epoch = int(epoch)
                best_state = copy.deepcopy(router.state_dict())
    router.load_state_dict(best_state)
    router.eval()
    return router, mean, std, {
        "best_epoch": best_epoch,
        "best_validation_ce": best_ce,
    }


def candidate_metrics(cache, mask):
    candidate_scores = cache["task_scores"].masked_fill(
        ~mask.unsqueeze(2), -1e9
    )
    prediction = candidate_scores.flatten(1).argmax(dim=1)
    reference = cache["teacher_predictions"]
    targets = cache["targets"]
    counts = mask.sum(dim=1).float()
    return {
        "winner_coverage": float(
            mask.gather(1, cache["winners"][:, None]).float().mean().item() * 100
        ),
        "prediction_match": float(
            (prediction == reference).float().mean().item() * 100
        ),
        "candidate_accuracy": float(
            (prediction == targets).float().mean().item() * 100
        ),
        "delta_accuracy": float(
            (
                (prediction == targets).float().mean()
                - (reference == targets).float().mean()
            ).item()
            * 100
        ),
        "mean_k": float(counts.mean().item()),
        "median_k": float(counts.median().item()),
        "p90_k": float(torch.quantile(counts, 0.90).item()),
        "p95_k": float(torch.quantile(counts, 0.95).item()),
        "max_k": int(counts.max().item()),
    }


def evaluate_router(
    router,
    mean,
    std,
    train_cache,
    eval_cache,
    train_indices,
    validation_indices,
    calibration_indices,
    device,
    alphas,
):
    logits = {
        "train": router_logits(
            router, train_cache["features"][train_indices], mean, std, device
        ),
        "validation": router_logits(
            router, train_cache["features"][validation_indices], mean, std, device
        ),
        "calibration": router_logits(
            router, train_cache["features"][calibration_indices], mean, std, device
        ),
        "evaluation": router_logits(
            router, eval_cache["features"], mean, std, device
        ),
    }
    labels = {
        "train": train_cache["winners"][train_indices],
        "validation": train_cache["winners"][validation_indices],
        "calibration": train_cache["winners"][calibration_indices],
        "evaluation": eval_cache["winners"],
    }
    result = {
        "winner_accuracy": {
            name: float(
                (logits[name].argmax(dim=1) == labels[name])
                .float()
                .mean()
                .item()
                * 100
            )
            for name in logits
        },
        "fixed_topk": [],
        "aps": [],
    }
    for topk in range(1, int(logits["evaluation"].size(1)) + 1):
        row = candidate_metrics(
            eval_cache, fixed_topk_mask(logits["evaluation"], topk)
        )
        row["topk"] = topk
        result["fixed_topk"].append(row)
    for alpha in alphas:
        quantile = calibrate_aps_quantile(
            logits["calibration"], labels["calibration"], float(alpha)
        )
        cal_mask = aps_candidate_mask(logits["calibration"], quantile)
        eval_mask = aps_candidate_mask(logits["evaluation"], quantile)
        row = candidate_metrics(eval_cache, eval_mask)
        row.update(
            {
                "alpha": float(alpha),
                "target_coverage": (1.0 - float(alpha)) * 100.0,
                "quantile": float(quantile),
                "calibration_coverage": float(
                    cal_mask.gather(1, labels["calibration"][:, None])
                    .float()
                    .mean()
                    .item()
                    * 100
                ),
                "calibration_mean_k": float(
                    cal_mask.sum(dim=1).float().mean().item()
                ),
            }
        )
        result["aps"].append(row)
    return result


def write_markdown(path, payload):
    lines = [
        "# CRUR Offline Feasibility: {}".format(payload["job"]),
        "",
        "- Offline upper bound using all seen-task train data.",
        "- Routing view: current split CLS + core entropy/max/margin evidence.",
        "- Teacher: existing entropy-guided exhaustive residual utility/winner.",
        "- Train / validation / calibration: {}/{}/{} samples.".format(
            payload["split_sizes"]["train"],
            payload["split_sizes"]["validation"],
            payload["split_sizes"]["calibration"],
        ),
        "- Held-out evaluation: {} samples.".format(payload["evaluation_samples"]),
        "- Entropy all-scan evaluation accuracy: {:.3f}.".format(
            payload["teacher_accuracy"]
        ),
        "",
    ]
    for router in payload["routers"]:
        evaluation = router["evaluation"]
        lines.extend(
            [
                "## {}".format(router["architecture"]),
                "",
                "- Best epoch: {}; evaluation winner Top-1: {:.3f}%.".format(
                    router["training"]["best_epoch"],
                    evaluation["winner_accuracy"]["evaluation"],
                ),
                "",
                "### Fixed Top-K",
                "",
                "| K | Winner coverage | Match | FAA | Delta |",
                "| ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in evaluation["fixed_topk"]:
            lines.append(
                "| {topk} | {winner_coverage:.2f}% | {prediction_match:.2f}% | "
                "{candidate_accuracy:.2f} | {delta_accuracy:+.2f} |".format(**row)
            )
        lines.extend(
            [
                "",
                "### APS",
                "",
                "| Target | Cal coverage | Eval coverage | Mean K | p95 K | Match | FAA | Delta |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in evaluation["aps"]:
            lines.append(
                "| {target_coverage:.1f}% | {calibration_coverage:.2f}% | "
                "{winner_coverage:.2f}% | {mean_k:.2f} | {p95_k:.2f} | "
                "{prediction_match:.2f}% | {candidate_accuracy:.2f} | "
                "{delta_accuracy:+.2f} |".format(**row)
            )
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--task-count", type=int, required=True)
    parser.add_argument("--architectures", nargs="+", default=["linear", "mlp"])
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--feature-batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--teacher-temperature", type=float, default=0.25)
    parser.add_argument("--router-temperature", type=float, default=1.0)
    parser.add_argument("--winner-ce-weight", type=float, default=1.0)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--calibration-fraction", type=float, default=0.15)
    parser.add_argument("--alphas", default="0.05,0.02,0.01,0.005")
    parser.add_argument("--beta", type=float, default=4.0)
    parser.add_argument("--reuse-cache", action="store_true")
    parser.add_argument("--out-dir", default="results/crur_router")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "{}.teacher_cache.pt".format(args.job)
    sidecar_path = out_dir / "{}.routers.pt".format(args.job)
    json_path = out_dir / "{}.json".format(args.job)
    markdown_path = out_dir / "{}.md".format(args.job)
    cfg_base = load_json(args.config)
    cfg_base["seed"] = int(args.seed)
    model, data_manager, incompatible, cfg = build_model(
        cfg_base, args.ckpt, args.device, int(args.task_count)
    )
    if incompatible.unexpected_keys:
        raise RuntimeError(
            "unexpected checkpoint keys: {}".format(
                list(incompatible.unexpected_keys)[:8]
            )
        )
    network = _active_network(model)
    if args.reuse_cache and cache_path.exists():
        caches = torch.load(cache_path, map_location="cpu")
        print("[crur] reused {}".format(cache_path), flush=True)
    else:
        print("[crur] building seen-train teacher cache", flush=True)
        train_cache = build_teacher_cache(
            network,
            all_seen_train_loader(
                data_manager, cfg, args.task_count, args.feature_batch_size
            ),
            cfg,
            args.task_count,
            args.beta,
        )
        print("[crur] building held-out evaluation teacher cache", flush=True)
        eval_cache = build_teacher_cache(
            network,
            get_loader(data_manager, cfg, args.task_count),
            cfg,
            args.task_count,
            args.beta,
        )
        caches = {"train": train_cache, "evaluation": eval_cache}
        torch.save(caches, cache_path)
        print("[crur] wrote {}".format(cache_path), flush=True)
    train_cache, eval_cache = caches["train"], caches["evaluation"]
    train_indices, validation_indices, calibration_indices = stratified_split(
        train_cache["targets"],
        args.seed,
        args.validation_fraction,
        args.calibration_fraction,
    )
    alphas = [float(value) for value in args.alphas.split(",") if value]
    device = cfg["device"][0]
    sidecars, rows = [], []
    for architecture in args.architectures:
        print("[crur] training {} router".format(architecture), flush=True)
        router, mean, std, training = train_router(
            train_cache,
            train_indices,
            validation_indices,
            architecture,
            args.hidden_dim,
            device,
            args.epochs,
            args.batch_size,
            args.lr,
            args.weight_decay,
            args.teacher_temperature,
            args.router_temperature,
            args.winner_ce_weight,
            args.seed,
        )
        evaluation = evaluate_router(
            router,
            mean,
            std,
            train_cache,
            eval_cache,
            train_indices,
            validation_indices,
            calibration_indices,
            device,
            alphas,
        )
        sidecars.append(serialize_router(router, mean, std))
        rows.append(
            {
                "architecture": architecture,
                "training": training,
                "evaluation": evaluation,
            }
        )
        row = min(
            evaluation["aps"],
            key=lambda item: abs(item["target_coverage"] - 99.5),
        )
        print(
            "[crur] {} eval_top1={:.2f}% APS99.5 coverage={:.2f}% "
            "meanK={:.2f} FAA={:.2f}".format(
                architecture,
                evaluation["winner_accuracy"]["evaluation"],
                row["winner_coverage"],
                row["mean_k"],
                row["candidate_accuracy"],
            ),
            flush=True,
        )
    torch.save(
        {"version": 1, "task_count": args.task_count, "routers": sidecars},
        sidecar_path,
    )
    payload = {
        "job": args.job,
        "config": args.config,
        "checkpoint": args.ckpt,
        "seed": args.seed,
        "task_count": args.task_count,
        "view": "current_split_cls_plus_core_entropy_max_margin",
        "offline_upper_bound": True,
        "teacher_accuracy": eval_cache["teacher_accuracy"],
        "train_teacher_accuracy": train_cache["teacher_accuracy"],
        "split_sizes": {
            "train": int(train_indices.numel()),
            "validation": int(validation_indices.numel()),
            "calibration": int(calibration_indices.numel()),
        },
        "evaluation_samples": int(eval_cache["targets"].numel()),
        "hyperparameters": {
            "epochs": args.epochs,
            "hidden_dim": args.hidden_dim,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "teacher_temperature": args.teacher_temperature,
            "router_temperature": args.router_temperature,
            "winner_ce_weight": args.winner_ce_weight,
            "alphas": alphas,
        },
        "routers": rows,
        "cache_path": str(cache_path),
        "sidecar_path": str(sidecar_path),
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_markdown(markdown_path, payload)
    print("[crur] wrote {}".format(json_path), flush=True)
    print("[crur] wrote {}".format(markdown_path), flush=True)


if __name__ == "__main__":
    main()
