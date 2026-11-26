#!/usr/bin/env python
import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.inference_utils import (  # noqa: E402
    accuracy,
    build_model,
    collect_core_and_allscan,
    flatten_task_logits,
    load_json,
    normalize_task_scores,
    stack_task_logits,
    task_ids_from_targets,
    task_ranges,
    task_scores_from_core,
    transform_candidate_logits,
)


FORMULAS = [
    {
        "name": "max_core_beta_1",
        "label": "Max-core prior, beta=1",
        "local": "raw",
        "prior": "max",
        "prior_norm": "raw",
        "beta": 1.0,
    },
    {
        "name": "max_core_beta_0p5",
        "label": "Max-core prior, beta=0.5",
        "local": "raw",
        "prior": "max",
        "prior_norm": "raw",
        "beta": 0.5,
    },
    {
        "name": "entropy_core_prior_beta_4",
        "label": "Entropy-Guided Core-Prior Inference, beta=4",
        "local": "prob",
        "prior": "neg_entropy",
        "prior_norm": "raw",
        "beta": 4.0,
    },
]


def split_masks(n):
    idx = torch.arange(n)
    cal = (idx % 2) == 0
    return cal, ~cal


def masked_accuracy(pred, targets, mask):
    if mask is None:
        return accuracy(pred, targets)
    total = int(mask.sum().item())
    if total == 0:
        return 0.0
    return float((pred[mask] == targets[mask]).float().mean().item() * 100.0)


def oracle_logits_from_allscan(allscan_logits, targets, ranges):
    allscan_task = stack_task_logits(allscan_logits, ranges)
    true_task = task_ids_from_targets(targets, ranges)
    oracle = allscan_task.new_full(allscan_task.shape, -1.0e9)
    oracle[torch.arange(targets.numel()), true_task] = allscan_task[torch.arange(targets.numel()), true_task]
    return flatten_task_logits(oracle, ranges)


def evaluate_stage(
    core_logits,
    allscan_logits,
    targets,
    ranges,
    classifier_alignment_logits=None,
):
    cal_mask, eval_mask = split_masks(targets.numel())
    oracle_logits = oracle_logits_from_allscan(allscan_logits, targets, ranges)
    allscan_pred = allscan_logits.argmax(dim=1)
    core_pred = core_logits.argmax(dim=1)
    oracle_pred = oracle_logits.argmax(dim=1)
    specific_task = stack_task_logits(allscan_logits, ranges)

    stage = {
        "num_samples": int(targets.numel()),
        "num_tasks": int(len(ranges)),
        "num_classes": int(ranges[-1][1]),
        "baselines": {
            "allscan": {
                "acc_all": masked_accuracy(allscan_pred, targets, None),
                "acc_cal": masked_accuracy(allscan_pred, targets, cal_mask),
                "acc_eval": masked_accuracy(allscan_pred, targets, eval_mask),
            },
            "core_only": {
                "acc_all": masked_accuracy(core_pred, targets, None),
                "acc_cal": masked_accuracy(core_pred, targets, cal_mask),
                "acc_eval": masked_accuracy(core_pred, targets, eval_mask),
            },
            "oracle_task_specific": {
                "acc_all": masked_accuracy(oracle_pred, targets, None),
                "acc_cal": masked_accuracy(oracle_pred, targets, cal_mask),
                "acc_eval": masked_accuracy(oracle_pred, targets, eval_mask),
            },
        },
        "formulas": [],
    }

    if classifier_alignment_logits is not None:
        aligned_pred = classifier_alignment_logits.argmax(dim=1)
        stage["baselines"]["core_ca_prior"] = {
            "acc_all": masked_accuracy(aligned_pred, targets, None),
            "acc_cal": masked_accuracy(aligned_pred, targets, cal_mask),
            "acc_eval": masked_accuracy(aligned_pred, targets, eval_mask),
        }

    for spec in FORMULAS:
        local = transform_candidate_logits(specific_task, spec["local"])
        prior_raw = task_scores_from_core(core_logits, ranges, spec["prior"])
        prior = normalize_task_scores(prior_raw, spec["prior_norm"])
        work = local + float(spec["beta"]) * prior.unsqueeze(2)
        pred = flatten_task_logits(work, ranges).argmax(dim=1)
        stage["formulas"].append(
            {
                "name": spec["name"],
                "label": spec["label"],
                "local": spec["local"],
                "prior": spec["prior"],
                "prior_norm": spec["prior_norm"],
                "beta": float(spec["beta"]),
                "topk": int(len(ranges)),
                "acc_all": masked_accuracy(pred, targets, None),
                "acc_cal": masked_accuracy(pred, targets, cal_mask),
                "acc_eval": masked_accuracy(pred, targets, eval_mask),
            }
        )
    return stage


def summarize(stage_results):
    summary = {"baselines": {}, "formulas": []}
    baseline_keys = ["allscan", "core_only", "oracle_task_specific"]
    if "core_ca_prior" in stage_results[-1]["baselines"]:
        baseline_keys.append("core_ca_prior")
    for key in baseline_keys:
        vals = [stage["baselines"][key]["acc_all"] for stage in stage_results]
        summary["baselines"][key] = {
            "FAA": vals[-1],
            "AAA": sum(vals) / len(vals),
            "final_cal": stage_results[-1]["baselines"][key]["acc_cal"],
            "final_eval": stage_results[-1]["baselines"][key]["acc_eval"],
        }

    allscan_faa = summary["baselines"]["allscan"]["FAA"]
    allscan_aaa = summary["baselines"]["allscan"]["AAA"]
    for spec in FORMULAS:
        vals = [
            next(row for row in stage["formulas"] if row["name"] == spec["name"])["acc_all"]
            for stage in stage_results
        ]
        final_row = next(row for row in stage_results[-1]["formulas"] if row["name"] == spec["name"])
        summary["formulas"].append(
            {
                "name": spec["name"],
                "label": spec["label"],
                "local": spec["local"],
                "prior": spec["prior"],
                "prior_norm": spec["prior_norm"],
                "beta": float(spec["beta"]),
                "topk": "all",
                "FAA": vals[-1],
                "AAA": sum(vals) / len(vals),
                "final_cal": final_row["acc_cal"],
                "final_eval": final_row["acc_eval"],
                "delta_FAA_vs_allscan": vals[-1] - allscan_faa,
                "delta_AAA_vs_allscan": (sum(vals) / len(vals)) - allscan_aaa,
            }
        )
    return summary


def write_markdown(path, payload):
    summary = payload["summary"]
    task_count = len(payload.get("stage_results", []))
    state_kind = "online states" if payload.get("ckpt_dir") == "online/no-ckpt" else "checkpoints"
    protocol = f"task1 -> task{task_count} {state_kind}, cumulative seen-class test set"
    lines = [
        f"# Entropy-Guided Core-Prior Inference: {payload['job']}",
        "",
        f"- config: `{payload['config']}`",
        f"- ckpt_dir: `{payload['ckpt_dir']}`",
        f"- seed: `{payload['seed']}`",
        f"- protocol: {protocol}",
        "- topk: all seen tasks at each stage",
        "",
        "## Summary",
        "",
        "| Variant | FAA | AAA | Final cal | Final eval | Delta FAA | Delta AAA |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    allscan = summary["baselines"]["allscan"]
    lines.append(
        f"| allscan | {allscan['FAA']:.2f} | {allscan['AAA']:.2f} | "
        f"{allscan['final_cal']:.2f} | {allscan['final_eval']:.2f} | 0.00 | 0.00 |"
    )
    for key, label in [("core_only", "core-only"), ("oracle_task_specific", "oracle true-task specific")]:
        row = summary["baselines"][key]
        lines.append(
            f"| {label} | {row['FAA']:.2f} | {row['AAA']:.2f} | "
            f"{row['final_cal']:.2f} | {row['final_eval']:.2f} | n/a | n/a |"
        )
    if "core_ca_prior" in summary["baselines"]:
        row = summary["baselines"]["core_ca_prior"]
        lines.append(
            f"| core-only CA task prior | {row['FAA']:.2f} | {row['AAA']:.2f} | "
            f"{row['final_cal']:.2f} | {row['final_eval']:.2f} | "
            f"{row['FAA'] - allscan['FAA']:+.2f} | {row['AAA'] - allscan['AAA']:+.2f} |"
        )
    for row in summary["formulas"]:
        lines.append(
            f"| {row['label']} | {row['FAA']:.2f} | {row['AAA']:.2f} | "
            f"{row['final_cal']:.2f} | {row['final_eval']:.2f} | "
            f"{row['delta_FAA_vs_allscan']:+.2f} | {row['delta_AAA_vs_allscan']:+.2f} |"
        )

    lines.extend(["", "## Stage Curve", ""])
    has_core_ca = "core_ca_prior" in payload["stage_results"][-1]["baselines"]
    header = ["Task", "Allscan", "Core", "Oracle"]
    if has_core_ca:
        header.append("Core-CA prior")
    header += [spec["name"] for spec in FORMULAS]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join(["---:"] * len(header)) + " |")
    for idx, stage in enumerate(payload["stage_results"], start=1):
        cells = [
            str(idx),
            f"{stage['baselines']['allscan']['acc_all']:.2f}",
            f"{stage['baselines']['core_only']['acc_all']:.2f}",
            f"{stage['baselines']['oracle_task_specific']['acc_all']:.2f}",
        ]
        if has_core_ca:
            cells.append(f"{stage['baselines']['core_ca_prior']['acc_all']:.2f}")
        for spec in FORMULAS:
            row = next(item for item in stage["formulas"] if item["name"] == spec["name"])
            cells.append(f"{row['acc_all']:.2f}")
        lines.append("| " + " | ".join(cells) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt-dir", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--task-count", type=int, default=10)
    parser.add_argument("--out-dir", default="results/online_eval")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    args_cli = parser.parse_args()

    base_cfg = load_json(args_cli.config)
    base_cfg["seed"] = int(args_cli.seed)
    if args_cli.batch_size is not None:
        base_cfg["batch_size"] = int(args_cli.batch_size)
    if args_cli.num_workers is not None:
        base_cfg["num_workers"] = int(args_cli.num_workers)

    ckpt_dir = Path(args_cli.ckpt_dir)
    stage_results = []
    for stage_idx in range(int(args_cli.task_count)):
        task_num = stage_idx + 1
        ckpt_path = ckpt_dir / f"task_{stage_idx}.pth"
        if not ckpt_path.exists():
            raise FileNotFoundError(str(ckpt_path))
        model, data_manager, incompatible, cfg = build_model(base_cfg, str(ckpt_path), args_cli.device, task_num)
        ranges = task_ranges(cfg, task_num)
        core_logits, allscan_logits, targets = collect_core_and_allscan(model, data_manager, cfg, task_num)
        stage = evaluate_stage(core_logits, allscan_logits, targets, ranges)
        stage_results.append(stage)
        max_core_row = next(row for row in stage["formulas"] if row["name"] == "max_core_beta_1")
        entropy_row = next(row for row in stage["formulas"] if row["name"] == "entropy_core_prior_beta_4")
        print(
            f"[online-inference] {args_cli.job} task={task_num} "
            f"allscan={stage['baselines']['allscan']['acc_all']:.2f} "
            f"max_core={max_core_row['acc_all']:.2f} entropy_prior={entropy_row['acc_all']:.2f} "
            f"missing={len(incompatible.missing_keys)} unexpected={len(incompatible.unexpected_keys)}"
        )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary = summarize(stage_results)
    out_dir = Path(args_cli.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "job": args_cli.job,
        "config": args_cli.config,
        "ckpt_dir": str(ckpt_dir),
        "seed": int(args_cli.seed),
        "formulas": FORMULAS,
        "stage_results": stage_results,
        "summary": summary,
    }
    json_path = out_dir / f"{args_cli.job}.json"
    md_path = out_dir / f"{args_cli.job}.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_markdown(md_path, payload)
    print(f"[online-inference] wrote {md_path}")
    print(f"[online-inference] wrote {json_path}")


if __name__ == "__main__":
    main()
