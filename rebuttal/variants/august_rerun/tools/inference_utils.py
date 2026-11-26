#!/usr/bin/env python
import argparse
import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dataloaders.data_manager import DataManager
from utils.factory import get_model
from utils.toolkit import set_device, set_random


def configure_torch_threads(num_threads=1):
    """Bound tiny sidecar CPU work on hosts exposing hundreds of cores."""
    num_threads = 1 if num_threads is None else max(1, int(num_threads))
    torch.set_num_threads(num_threads)


def _empty_logits(batch_size, total_classes, device):
    return torch.full((int(batch_size), int(total_classes)), -1e9, device=device)


@torch.no_grad()
def _all_task_logits_from_features(network, features, num_tasks, total_classes):
    logits = _empty_logits(features.size(0), total_classes, features.device)
    for task_id in range(int(num_tasks)):
        task_logits = network.fc.forward_all(
            features,
            int(task_id),
            inc=network.increment,
            feature_dim=network.feature_dim,
        )
        start_cls, end_cls = network._task_class_range(int(task_id))
        logits[:, start_cls:end_cls] = task_logits
    return logits


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_int_list(value):
    return [int(v.strip()) for v in str(value).split(",") if v.strip()]


def parse_float_list(value):
    return [float(v.strip()) for v in str(value).split(",") if v.strip()]


def task_ranges(args, task_num):
    ranges = []
    start = 0
    for task_id in range(int(task_num)):
        count = int(args["init_cls"]) if task_id == 0 else int(args["increment"])
        ranges.append((start, start + count))
        start += count
    return ranges


def task_ids_from_targets(targets, ranges):
    out = torch.empty_like(targets)
    for task_id, (start, end) in enumerate(ranges):
        out[(targets >= start) & (targets < end)] = int(task_id)
    return out


def stack_task_logits(logits, ranges):
    counts = [end - start for start, end in ranges]
    if len(set(counts)) != 1:
        raise ValueError(f"equal task sizes expected, got {counts}")
    return torch.stack([logits[:, start:end] for start, end in ranges], dim=1)


def flatten_task_logits(task_logits, ranges):
    flat = torch.full(
        (task_logits.size(0), ranges[-1][1]),
        -1.0e9,
        dtype=task_logits.dtype,
        device=task_logits.device,
    )
    for task_id, (start, end) in enumerate(ranges):
        flat[:, start:end] = task_logits[:, task_id, : end - start]
    return flat


def accuracy(pred, targets):
    return float((pred == targets).float().mean().item() * 100.0)


def build_model(args, ckpt_path, device_id, task_num):
    args = copy.deepcopy(args)
    configure_torch_threads(args.get("torch_num_threads", 1))
    args["seed"] = int(args["seed"])
    args["device"] = [str(device_id)]
    args["debug"] = False
    args["save_ckp"] = False
    args.setdefault("log_tag", "inference-eval")
    args.setdefault("logdir", "logs/inference_eval")

    set_random(args)
    set_device(args)
    data_manager = DataManager(
        args["dataset"],
        args["shuffle"],
        args["seed"],
        args["init_cls"],
        args["increment"],
        args,
    )
    model = get_model(args["method"], args)

    model.cur_task = -1
    model.known_classes = 0
    for _ in range(int(task_num)):
        model.cur_task += 1
        model.total_classes = model.known_classes + data_manager.get_task_size(model.cur_task)
        model.network.update_fc(model.total_classes)
        model.known_classes = model.total_classes

    state = torch.load(ckpt_path, map_location=args["device"][0])
    incompatible = model.network.load_state_dict(state, strict=False)
    model.network.to(args["device"][0])
    model.network.eval()
    return model, data_manager, incompatible, args


def get_loader(data_manager, args, task_num):
    total_classes = int(args["init_cls"]) + (int(task_num) - 1) * int(args["increment"])
    dataset = data_manager.get_dataset(np.arange(0, total_classes), source="test", mode="test")
    return DataLoader(
        dataset,
        batch_size=int(args["batch_size"]),
        shuffle=False,
        num_workers=int(args.get("num_workers", 8)),
    )


def task_scores_from_core(core_logits, ranges, mode):
    task_logits = stack_task_logits(core_logits, ranges)
    if mode == "max":
        return task_logits.max(dim=2).values
    if mode == "prob":
        return torch.softmax(task_logits, dim=2).max(dim=2).values
    if mode == "neg_entropy":
        prob = torch.softmax(task_logits, dim=2)
        ent = -(prob * torch.log(prob.clamp_min(1e-12))).sum(dim=2)
        return -ent / math.log(max(2, task_logits.size(2)))
    if mode == "margin":
        vals = torch.topk(task_logits, k=min(2, task_logits.size(2)), dim=2).values
        return vals[:, :, 0] - vals[:, :, 1] if vals.size(2) > 1 else vals[:, :, 0]
    raise ValueError(mode)


def normalize_task_scores(scores, mode):
    if mode == "raw":
        return scores
    if mode == "center":
        return scores - scores.mean(dim=1, keepdim=True)
    if mode == "zscore":
        centered = scores - scores.mean(dim=1, keepdim=True)
        return centered / scores.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-6)
    if mode == "minmax":
        lo = scores.min(dim=1, keepdim=True).values
        hi = scores.max(dim=1, keepdim=True).values
        return (scores - lo) / (hi - lo).clamp_min(1e-6)
    raise ValueError(mode)


def transform_candidate_logits(candidate_logits, mode):
    if mode == "raw":
        return candidate_logits
    out = candidate_logits.clone()
    finite = out > -1.0e8
    if mode == "center":
        for task_id in range(out.size(1)):
            valid = finite[:, task_id].any(dim=1)
            if bool(valid.any().item()):
                vals = out[valid, task_id]
                out[valid, task_id] = vals - vals.mean(dim=1, keepdim=True)
        return out
    if mode == "prob":
        out.fill_(-1.0e9)
        for task_id in range(candidate_logits.size(1)):
            valid = finite[:, task_id].any(dim=1)
            if bool(valid.any().item()):
                out[valid, task_id] = torch.softmax(candidate_logits[valid, task_id], dim=1)
        return out
    raise ValueError(mode)


@torch.no_grad()
def collect_core_and_allscan(
    model,
    data_manager,
    args,
    task_num,
    return_classifier_alignment=False,
):
    network = model.network.module if hasattr(model.network, "module") else model.network
    ranges = task_ranges(args, task_num)
    total_classes = ranges[-1][1]
    loader = get_loader(data_manager, args, task_num)
    device = args["device"][0]
    core_logits, allscan_logits, aligned_logits, targets = [], [], [], []
    for _, inputs, target in loader:
        inputs = inputs.to(device, non_blocking=True)
        features = network.forward_core_features(inputs, use_new=True)
        core = _all_task_logits_from_features(network, features, task_num, total_classes)
        allscan = network.interface(inputs, apply_classifier_alignment=False)
        core_logits.append(core.detach().float().cpu())
        allscan_logits.append(allscan.detach().float().cpu())
        if return_classifier_alignment:
            aligned = network.core_classifier_alignment_prior_logits(
                allscan,
                features,
            )
            aligned_logits.append(aligned.detach().float().cpu())
        targets.append(target.detach().long().cpu())
    output = (
        torch.cat(core_logits, dim=0),
        torch.cat(allscan_logits, dim=0),
        torch.cat(targets, dim=0),
    )
    if return_classifier_alignment:
        return output + (torch.cat(aligned_logits, dim=0),)
    return output


@torch.no_grad()
def collect_selected_specific(model, data_manager, args, task_num, selected_max, class_count):
    network = model.network.module if hasattr(model.network, "module") else model.network
    loader = get_loader(data_manager, args, task_num)
    device = args["device"][0]
    n = int(selected_max.size(0))
    candidate_logits = torch.full((n, task_num, class_count), -1.0e9, dtype=torch.float32)
    offset = 0
    for _, inputs, _ in loader:
        batch_size = int(inputs.size(0))
        batch_slice = slice(offset, offset + batch_size)
        batch_selected = selected_max[batch_slice]
        inputs = inputs.to(device, non_blocking=True)
        for task_id in range(int(task_num)):
            mask = (batch_selected == int(task_id)).any(dim=1)
            if not bool(mask.any().item()):
                continue
            device_mask = mask.to(device=device)
            features = network.encode_task_features(inputs[device_mask], int(task_id), use_new=True)
            logits = network.fc.forward_all(
                features,
                int(task_id),
                inc=network.increment,
                feature_dim=network.feature_dim,
            )
            global_idx = torch.arange(offset, offset + batch_size)[mask]
            candidate_logits[global_idx, int(task_id), : logits.size(1)] = logits.detach().float().cpu()
        offset += batch_size
    return candidate_logits


def evaluate_stage(core_logits, allscan_logits, selected_logits, targets, ranges, selected_order, topks, betas, prior_mode, prior_norm, local_mode):
    task_num = len(ranges)
    true_task = task_ids_from_targets(targets, ranges)
    class_count = ranges[0][1] - ranges[0][0]
    allscan_task = stack_task_logits(allscan_logits, ranges)
    oracle = allscan_task.new_full(allscan_task.shape, -1.0e9)
    oracle[torch.arange(targets.numel()), true_task] = allscan_task[torch.arange(targets.numel()), true_task]

    rows = []
    prior_raw = task_scores_from_core(core_logits, ranges, prior_mode)
    prior = normalize_task_scores(prior_raw, prior_norm)
    local = transform_candidate_logits(selected_logits, local_mode)
    for topk in topks:
        topk = min(int(topk), task_num)
        keep = torch.zeros((targets.numel(), task_num), dtype=torch.bool)
        keep.scatter_(1, selected_order[:, :topk], True)
        hit = (selected_order[:, :topk] == true_task.view(-1, 1)).any(dim=1).float().mean().item() * 100.0
        masked_local = local.clone()
        masked_local[~keep] = -1.0e9
        for beta in betas:
            work = masked_local + float(beta) * prior.unsqueeze(2)
            pred = flatten_task_logits(work, ranges).argmax(dim=1)
            rows.append(
                {
                    "topk": int(topk),
                    "beta": float(beta),
                    "acc": accuracy(pred, targets),
                    "task_hit": float(hit),
                    "avg_total_forwards": float(1.0 + topk),
                    "speedup_vs_allscan_t": float(task_num / (1.0 + topk)),
                }
            )
    return {
        "allscan": accuracy(allscan_logits.argmax(dim=1), targets),
        "core_only": accuracy(core_logits.argmax(dim=1), targets),
        "oracle_task": accuracy(flatten_task_logits(oracle, ranges).argmax(dim=1), targets),
        "rows": rows,
        "num_samples": int(targets.numel()),
        "num_tasks": int(task_num),
        "num_classes": int(ranges[-1][1]),
        "class_count": int(class_count),
    }


def summarize_curve(stage_results, topks, betas):
    summary = {
        "allscan": {
            "FAA": stage_results[-1]["allscan"],
            "AAA": sum(r["allscan"] for r in stage_results) / len(stage_results),
        },
        "core_only": {
            "FAA": stage_results[-1]["core_only"],
            "AAA": sum(r["core_only"] for r in stage_results) / len(stage_results),
        },
        "oracle_task": {
            "FAA": stage_results[-1]["oracle_task"],
            "AAA": sum(r["oracle_task"] for r in stage_results) / len(stage_results),
        },
        "core_prior_topk": [],
    }
    for topk in topks:
        for beta in betas:
            vals = []
            hits = []
            totals = []
            speedups = []
            for stage in stage_results:
                row = next(
                    r for r in stage["rows"]
                    if int(r["topk"]) == min(int(topk), int(stage["num_tasks"]))
                    and abs(float(r["beta"]) - float(beta)) < 1e-9
                )
                vals.append(row["acc"])
                hits.append(row["task_hit"])
                totals.append(row["avg_total_forwards"])
                speedups.append(row["speedup_vs_allscan_t"])
            summary["core_prior_topk"].append(
                {
                    "topk": int(topk),
                    "beta": float(beta),
                    "FAA": vals[-1],
                    "AAA": sum(vals) / len(vals),
                    "final_task_hit": hits[-1],
                    "mean_task_hit": sum(hits) / len(hits),
                    "final_avg_total_forwards": totals[-1],
                    "mean_avg_total_forwards": sum(totals) / len(totals),
                    "final_speedup_vs_allscan_t": speedups[-1],
                    "mean_speedup_vs_allscan_t": sum(speedups) / len(speedups),
                }
            )
    return summary


def write_markdown(path, job, config, ckpt_dir, stage_results, summary, prior_mode, prior_norm, local_mode):
    lines = [
        f"# Core-Prior Top-k Evaluation: {job}",
        "",
        f"- config: `{config}`",
        f"- ckpt_dir: `{ckpt_dir}`",
        f"- formula: `score_t,c = local(specific_t,c) + beta * prior_t`",
        f"- local: `{local_mode}`",
        f"- prior: `{prior_mode}`",
        f"- prior_norm: `{prior_norm}`",
        "- evaluation: task1 -> task10 checkpoints, cumulative seen-class test set",
        "",
        "## Summary",
        "",
        "| Variant | FAA | AAA | final task hit | avg total forwards | speedup vs 10-task allscan |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        f"| allscan | {summary['allscan']['FAA']:.2f} | {summary['allscan']['AAA']:.2f} | n/a | 10.00 | 1.00x |",
        f"| core-only | {summary['core_only']['FAA']:.2f} | {summary['core_only']['AAA']:.2f} | n/a | 1.00 | 10.00x |",
        f"| oracle true-task specific | {summary['oracle_task']['FAA']:.2f} | {summary['oracle_task']['AAA']:.2f} | 100.00 | n/a | n/a |",
    ]
    for row in summary["core_prior_topk"]:
        lines.append(
            "| core-prior top{topk} beta={beta:g} | {FAA:.2f} | {AAA:.2f} | "
            "{final_task_hit:.2f} | {final_avg_total_forwards:.2f} | {final_speedup_vs_allscan_t:.2f}x |".format(**row)
        )
    lines.extend(["", "## Stage Curve", ""])
    header = ["Task", "Allscan", "Core", "Oracle"]
    for row in summary["core_prior_topk"]:
        header.append(f"top{row['topk']} b{row['beta']:g}")
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join(["---:"] * len(header)) + " |")
    for idx, stage in enumerate(stage_results):
        cells = [
            str(idx + 1),
            f"{stage['allscan']:.2f}",
            f"{stage['core_only']:.2f}",
            f"{stage['oracle_task']:.2f}",
        ]
        for row in summary["core_prior_topk"]:
            cur = next(
                r for r in stage["rows"]
                if int(r["topk"]) == min(int(row["topk"]), int(stage["num_tasks"]))
                and abs(float(r["beta"]) - float(row["beta"])) < 1e-9
            )
            cells.append(f"{cur['acc']:.2f}")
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
    parser.add_argument("--topks", default="1,2,3,5")
    parser.add_argument("--betas", default="1.0")
    parser.add_argument("--prior-mode", default="max")
    parser.add_argument("--prior-norm", default="raw")
    parser.add_argument("--local-mode", default="raw")
    parser.add_argument("--out-dir", default="results/inference_eval")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    args_cli = parser.parse_args()

    base_cfg = load_json(args_cli.config)
    base_cfg["seed"] = int(args_cli.seed)
    if args_cli.batch_size is not None:
        base_cfg["batch_size"] = int(args_cli.batch_size)
    if args_cli.num_workers is not None:
        base_cfg["num_workers"] = int(args_cli.num_workers)

    topks = parse_int_list(args_cli.topks)
    betas = parse_float_list(args_cli.betas)
    max_topk = max(topks)
    ckpt_dir = Path(args_cli.ckpt_dir)
    stage_results = []

    for stage_idx in range(int(args_cli.task_count)):
        task_num = stage_idx + 1
        ckpt_path = ckpt_dir / f"task_{stage_idx}.pth"
        if not ckpt_path.exists():
            raise FileNotFoundError(str(ckpt_path))
        model, data_manager, incompatible, cfg = build_model(base_cfg, str(ckpt_path), args_cli.device, task_num)
        ranges = task_ranges(cfg, task_num)
        class_count = ranges[0][1] - ranges[0][0]
        core_logits, allscan_logits, targets = collect_core_and_allscan(model, data_manager, cfg, task_num)
        scores = task_scores_from_core(core_logits, ranges, args_cli.prior_mode)
        selected = torch.topk(scores, k=min(int(max_topk), int(task_num)), dim=1).indices
        selected_logits = collect_selected_specific(model, data_manager, cfg, task_num, selected, class_count)
        stage = evaluate_stage(
            core_logits,
            allscan_logits,
            selected_logits,
            targets,
            ranges,
            selected,
            topks,
            betas,
            args_cli.prior_mode,
            args_cli.prior_norm,
            args_cli.local_mode,
        )
        stage_results.append(stage)
        print(
            f"[core-prior-topk] {args_cli.job} task={task_num} "
            f"allscan={stage['allscan']:.2f} core={stage['core_only']:.2f} "
            f"oracle={stage['oracle_task']:.2f}"
        )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary = summarize_curve(stage_results, topks, betas)
    out_dir = Path(args_cli.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{args_cli.job}.json"
    md_path = out_dir / f"{args_cli.job}.md"
    payload = {
        "job": args_cli.job,
        "config": args_cli.config,
        "ckpt_dir": str(ckpt_dir),
        "seed": int(args_cli.seed),
        "prior_mode": args_cli.prior_mode,
        "prior_norm": args_cli.prior_norm,
        "local_mode": args_cli.local_mode,
        "stage_results": stage_results,
        "summary": summary,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_markdown(md_path, args_cli.job, args_cli.config, str(ckpt_dir), stage_results, summary, args_cli.prior_mode, args_cli.prior_norm, args_cli.local_mode)
    print(f"[core-prior-topk] wrote {md_path}")
    print(f"[core-prior-topk] wrote {json_path}")


if __name__ == "__main__":
    main()
