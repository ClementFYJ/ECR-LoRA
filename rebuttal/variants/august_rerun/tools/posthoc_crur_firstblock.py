#!/usr/bin/env python
"""High-fidelity CRUR pilot using one real block from every residual.

All residuals run only their first specific transformer block. A shared
utility scorer predicts the final entropy all-scan utility from those
After-Residual responses and cheap core evidence. Only calibrated candidates
would continue through the remaining five blocks if this offline pilot passes.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.crur_router import (
    SharedResidualUtilityScorer,
    aps_candidate_mask,
    calibrate_aps_quantile,
    fixed_topk_mask,
    residual_utility_loss,
    standardize_features,
)
from tools.inference_utils import build_model, get_loader, load_json
from tools.posthoc_care_residual_routing import (
    _active_network,
    _first_specific_feature,
)
from tools.posthoc_crur_router import (
    all_seen_train_loader,
    candidate_metrics,
    stratified_split,
)


@torch.no_grad()
def build_firstblock_cache(network, loader, cfg, task_count):
    device = cfg["device"][0]
    features, targets, indices = [], [], []
    network.eval()
    for batch_indices, inputs, batch_targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        prefix = network.image_encoder.forward_prefix_tokens(inputs, use_new=True)
        responses = [
            _first_specific_feature(network, prefix, residual_id)
            .detach()
            .float()
            .cpu()
            for residual_id in range(int(task_count))
        ]
        features.append(torch.stack(responses, dim=1))
        targets.append(batch_targets.detach().long().cpu())
        indices.append(torch.as_tensor(batch_indices).detach().long().cpu())
    return {
        "residual_features": torch.cat(features),
        "targets": torch.cat(targets),
        "indices": torch.cat(indices),
    }


def core_context(teacher_cache):
    # The first 768 dimensions are split CLS. The one-block response already
    # contains it, so retain only entropy, maximum probability and margin.
    return teacher_cache["features"][:, 768:].float()


@torch.no_grad()
def scorer_logits(
    scorer,
    residual_features,
    raw_context,
    context_mean,
    context_std,
    device,
    batch_size=256,
):
    outputs = []
    mean = context_mean.to(device)
    std = context_std.to(device)
    for offset in range(0, int(residual_features.size(0)), int(batch_size)):
        features = residual_features[offset : offset + int(batch_size)].to(
            device, non_blocking=True
        )
        context = standardize_features(
            raw_context[offset : offset + int(batch_size)].to(
                device, non_blocking=True
            ),
            mean,
            std,
        )
        outputs.append(scorer(features, context).detach().cpu())
    return torch.cat(outputs)


def train_scorer(
    teacher_cache,
    probe_cache,
    train_indices,
    validation_indices,
    architecture,
    hidden_dim,
    id_embedding_dim,
    device,
    epochs,
    batch_size,
    lr,
    weight_decay,
    teacher_temperature,
    winner_ce_weight,
    seed,
    target_mode="winner",
):
    raw_context = core_context(teacher_cache)
    context_mean = raw_context[train_indices].mean(dim=0)
    context_std = raw_context[train_indices].std(
        dim=0, unbiased=False
    ).clamp_min(1e-6)
    residual_features = probe_cache["residual_features"]
    scorer = SharedResidualUtilityScorer(
        residual_feature_dim=residual_features.size(2),
        context_dim=raw_context.size(1),
        residual_count=residual_features.size(1),
        architecture=architecture,
        hidden_dim=hidden_dim,
        id_embedding_dim=id_embedding_dim,
    ).to(device)
    optimizer = torch.optim.AdamW(
        scorer.parameters(), lr=float(lr), weight_decay=float(weight_decay)
    )
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed) * 4591 + (architecture == "mlp"))
    best_state = copy.deepcopy(scorer.state_dict())
    best_ce, best_epoch = float("inf"), -1
    mean_device, std_device = context_mean.to(device), context_std.to(device)
    for epoch in range(int(epochs)):
        scorer.train()
        order = train_indices[
            torch.randperm(train_indices.numel(), generator=generator)
        ]
        for offset in range(0, int(order.numel()), int(batch_size)):
            selected = order[offset : offset + int(batch_size)]
            features = residual_features[selected].to(device, non_blocking=True)
            context = standardize_features(
                raw_context[selected].to(device, non_blocking=True),
                mean_device,
                std_device,
            )
            logits = scorer(features, context)
            if target_mode == "true_task":
                class_width = int(teacher_cache["task_scores"].size(2))
                labels = torch.div(
                    teacher_cache["targets"][selected],
                    class_width,
                    rounding_mode="floor",
                ).to(device)
                loss = F.cross_entropy(logits, labels)
            elif target_mode == "winner":
                loss = residual_utility_loss(
                    logits,
                    teacher_cache["utilities"][selected].to(device),
                    teacher_cache["winners"][selected].to(device),
                    teacher_temperature=teacher_temperature,
                    winner_ce_weight=winner_ce_weight,
                )["loss"]
            else:
                raise ValueError("target_mode must be winner or true_task")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if epoch % 5 == 0 or epoch == int(epochs) - 1:
            scorer.eval()
            logits = scorer_logits(
                scorer,
                residual_features[validation_indices],
                raw_context[validation_indices],
                context_mean,
                context_std,
                device,
            )
            if target_mode == "true_task":
                class_width = int(teacher_cache["task_scores"].size(2))
                validation_labels = torch.div(
                    teacher_cache["targets"][validation_indices],
                    class_width,
                    rounding_mode="floor",
                )
            else:
                validation_labels = teacher_cache["winners"][validation_indices]
            value = float(F.cross_entropy(logits, validation_labels).item())
            if value < best_ce:
                best_ce = value
                best_epoch = int(epoch)
                best_state = copy.deepcopy(scorer.state_dict())
    scorer.load_state_dict(best_state)
    scorer.eval()
    return scorer, context_mean, context_std, {
        "best_epoch": best_epoch,
        "best_validation_ce": best_ce,
    }


def evaluate_scorer(
    scorer,
    context_mean,
    context_std,
    train_teacher,
    eval_teacher,
    train_probe,
    eval_probe,
    train_indices,
    validation_indices,
    calibration_indices,
    device,
    alphas,
    target_mode="winner",
):
    train_context = core_context(train_teacher)
    eval_context = core_context(eval_teacher)
    logits = {
        "train": scorer_logits(
            scorer,
            train_probe["residual_features"][train_indices],
            train_context[train_indices],
            context_mean,
            context_std,
            device,
        ),
        "validation": scorer_logits(
            scorer,
            train_probe["residual_features"][validation_indices],
            train_context[validation_indices],
            context_mean,
            context_std,
            device,
        ),
        "calibration": scorer_logits(
            scorer,
            train_probe["residual_features"][calibration_indices],
            train_context[calibration_indices],
            context_mean,
            context_std,
            device,
        ),
        "evaluation": scorer_logits(
            scorer,
            eval_probe["residual_features"],
            eval_context,
            context_mean,
            context_std,
            device,
        ),
    }
    if target_mode == "true_task":
        class_width = int(train_teacher["task_scores"].size(2))
        train_labels = torch.div(
            train_teacher["targets"], class_width, rounding_mode="floor"
        )
        eval_labels = torch.div(
            eval_teacher["targets"], class_width, rounding_mode="floor"
        )
    elif target_mode == "winner":
        train_labels = train_teacher["winners"]
        eval_labels = eval_teacher["winners"]
    else:
        raise ValueError("target_mode must be winner or true_task")
    labels = {
        "train": train_labels[train_indices],
        "validation": train_labels[validation_indices],
        "calibration": train_labels[calibration_indices],
        "evaluation": eval_labels,
    }
    result = {
        "selection_target": target_mode,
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
            eval_teacher, fixed_topk_mask(logits["evaluation"], topk)
        )
        row["topk"] = topk
        result["fixed_topk"].append(row)
    for alpha in alphas:
        quantile = calibrate_aps_quantile(
            logits["calibration"], labels["calibration"], float(alpha)
        )
        cal_mask = aps_candidate_mask(logits["calibration"], quantile)
        eval_mask = aps_candidate_mask(logits["evaluation"], quantile)
        row = candidate_metrics(eval_teacher, eval_mask)
        row.update(
            {
                "alpha": float(alpha),
                "target_coverage": (1.0 - float(alpha)) * 100,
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
        "# CRUR First-Block Cascade: {}".format(payload["job"]),
        "",
        "- Offline upper bound; all residuals execute one specific block.",
        "- Shared scorer target: final entropy all-scan residual utility/winner.",
        "- Entropy all-scan FAA: {:.3f}.".format(payload["teacher_accuracy"]),
        "",
    ]
    for scorer in payload["scorers"]:
        evaluation = scorer["evaluation"]
        lines.extend(
            [
                "## {} / target={}".format(
                    scorer["architecture"], scorer.get("target_mode", "winner")
                ),
                "",
                "- Evaluation winner Top-1: {:.3f}%.".format(
                    evaluation["winner_accuracy"]["evaluation"]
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
                "| Target | Eval coverage | Mean K | p95 K | Match | FAA | Delta |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in evaluation["aps"]:
            lines.append(
                "| {target_coverage:.1f}% | {winner_coverage:.2f}% | "
                "{mean_k:.2f} | {p95_k:.2f} | {prediction_match:.2f}% | "
                "{candidate_accuracy:.2f} | {delta_accuracy:+.2f} |".format(**row)
            )
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--teacher-cache", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--task-count", type=int, required=True)
    parser.add_argument("--architectures", nargs="+", default=["linear", "mlp"])
    parser.add_argument(
        "--target-modes",
        default="winner",
        help="comma-separated selection targets: winner,true_task",
    )
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--id-embedding-dim", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--feature-batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--teacher-temperature", type=float, default=0.25)
    parser.add_argument("--winner-ce-weight", type=float, default=1.0)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--calibration-fraction", type=float, default=0.15)
    parser.add_argument("--alphas", default="0.05,0.02,0.01,0.005")
    parser.add_argument("--reuse-probe-cache", action="store_true")
    parser.add_argument("--out-dir", default="results/crur_firstblock")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    probe_path = out_dir / "{}.probe_cache.pt".format(args.job)
    sidecar_path = out_dir / "{}.scorers.pt".format(args.job)
    json_path = out_dir / "{}.json".format(args.job)
    markdown_path = out_dir / "{}.md".format(args.job)
    teacher = torch.load(args.teacher_cache, map_location="cpu")
    train_teacher, eval_teacher = teacher["train"], teacher["evaluation"]
    cfg_base = load_json(args.config)
    cfg_base["seed"] = int(args.seed)
    model, data_manager, incompatible, cfg = build_model(
        cfg_base, args.ckpt, args.device, int(args.task_count)
    )
    if incompatible.unexpected_keys:
        raise RuntimeError("unexpected checkpoint keys")
    network = _active_network(model)
    if args.reuse_probe_cache and probe_path.exists():
        probes = torch.load(probe_path, map_location="cpu")
        print("[crur-block1] reused {}".format(probe_path), flush=True)
    else:
        print("[crur-block1] building seen-train probe cache", flush=True)
        train_probe = build_firstblock_cache(
            network,
            all_seen_train_loader(
                data_manager, cfg, args.task_count, args.feature_batch_size
            ),
            cfg,
            args.task_count,
        )
        print("[crur-block1] building evaluation probe cache", flush=True)
        eval_probe = build_firstblock_cache(
            network,
            get_loader(data_manager, cfg, args.task_count),
            cfg,
            args.task_count,
        )
        probes = {"train": train_probe, "evaluation": eval_probe}
        torch.save(probes, probe_path)
        print("[crur-block1] wrote {}".format(probe_path), flush=True)
    train_probe, eval_probe = probes["train"], probes["evaluation"]
    for name, probe, reference in [
        ("train", train_probe, train_teacher),
        ("evaluation", eval_probe, eval_teacher),
    ]:
        if not torch.equal(probe["targets"], reference["targets"]):
            raise RuntimeError("{} target order mismatch".format(name))
        if not torch.equal(probe["indices"], reference["indices"]):
            raise RuntimeError("{} sample order mismatch".format(name))
    train_indices, validation_indices, calibration_indices = stratified_split(
        train_teacher["targets"],
        args.seed,
        args.validation_fraction,
        args.calibration_fraction,
    )
    alphas = [float(value) for value in args.alphas.split(",") if value]
    device = cfg["device"][0]
    sidecars, rows = [], []
    target_modes = [value for value in args.target_modes.split(",") if value]
    for target_mode in target_modes:
      for architecture in args.architectures:
        print(
            "[crur-block1] training {} scorer target={}".format(
                architecture, target_mode
            ),
            flush=True,
        )
        scorer, mean, std, training = train_scorer(
            train_teacher,
            train_probe,
            train_indices,
            validation_indices,
            architecture,
            args.hidden_dim,
            args.id_embedding_dim,
            device,
            args.epochs,
            args.batch_size,
            args.lr,
            args.weight_decay,
            args.teacher_temperature,
            args.winner_ce_weight,
            args.seed,
            target_mode=target_mode,
        )
        evaluation = evaluate_scorer(
            scorer,
            mean,
            std,
            train_teacher,
            eval_teacher,
            train_probe,
            eval_probe,
            train_indices,
            validation_indices,
            calibration_indices,
            device,
            alphas,
            target_mode=target_mode,
        )
        sidecars.append(
            {
                "architecture": architecture,
                "target_mode": target_mode,
                "context_mean": mean,
                "context_std": std,
                "state_dict": {
                    key: value.detach().cpu()
                    for key, value in scorer.state_dict().items()
                },
            }
        )
        rows.append(
            {
                "architecture": architecture,
                "target_mode": target_mode,
                "training": training,
                "evaluation": evaluation,
            }
        )
        row = min(
            evaluation["aps"],
            key=lambda item: abs(item["target_coverage"] - 99.5),
        )
        print(
            "[crur-block1] {} top1={:.2f}% APS99.5 coverage={:.2f}% "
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
        {"version": 1, "task_count": args.task_count, "scorers": sidecars},
        sidecar_path,
    )
    payload = {
        "job": args.job,
        "seed": args.seed,
        "task_count": args.task_count,
        "teacher_accuracy": eval_teacher["teacher_accuracy"],
        "evaluation_samples": int(eval_teacher["targets"].numel()),
        "view": "all_residual_first_block_cls_plus_core_evidence",
        "offline_upper_bound": True,
        "scorers": rows,
        "teacher_cache": args.teacher_cache,
        "probe_cache": str(probe_path),
        "sidecar_path": str(sidecar_path),
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_markdown(markdown_path, payload)
    print("[crur-block1] wrote {}".format(json_path), flush=True)
    print("[crur-block1] wrote {}".format(markdown_path), flush=True)


if __name__ == "__main__":
    main()
