#!/usr/bin/env python
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.net_cslora import Net


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def make_args(base, device, sessions, split):
    args = dict(base)
    args["device"] = [torch.device(device)]
    args["sessions"] = int(sessions)
    args["pretrained"] = False
    args["save_ckp"] = False
    args["debug"] = False
    args["seed"] = 0
    args["shared_pos"], args["specific_pos"] = split
    return args


def build_net(args, tasks):
    net = Net(args).to(args["device"][0])
    for task_id in range(int(tasks)):
        classes = int(args["init_cls"]) if task_id == 0 else int(args["increment"])
        total_classes = (0 if net.fc is None else net.fc.out_features) + classes
        net.update_fc(total_classes)
    net.eval()
    return net


def count_named_params(net, predicate):
    return sum(p.numel() for name, p in net.named_parameters() if predicate(name, p))


def lora_param_count(net):
    return count_named_params(net, lambda name, _: "lora_" in name)


def deployable_lora_storage(net, tasks):
    """Core + residual bank storage used for inference.

    Shared branches keep only the merged core at deployment. Residual branches
    keep task-specific adapters for all seen tasks. Working buffers such as
    shared old/new are excluded.
    """
    total = 0
    for name, p in net.named_parameters():
        if ".core.lora_" in name:
            total += p.numel()
        elif ".attn.lora_" in name:
            parts = name.split(".")
            try:
                task_id = int(parts[parts.index("lora_q") + 1])
            except ValueError:
                try:
                    task_id = int(parts[parts.index("lora_v") + 1])
                except ValueError:
                    continue
            if task_id < int(tasks):
                total += p.numel()
    return total


def trainable_params_for_current_task(net, task_id):
    total = 0
    for name, p in net.named_parameters():
        if f"block_weights.{task_id}" in name:
            total += p.numel()
        elif ".new.lora_B.weight" in name:
            total += p.numel()
        elif f".lora_q.{task_id}.lora_B.weight" in name or f".lora_v.{task_id}.lora_B.weight" in name:
            total += p.numel()
        elif name.startswith("proxy_fc."):
            total += p.numel()
    return total


def all_task_logits_from_features(net, features, num_tasks, total_classes):
    logits = torch.full((features.size(0), total_classes), -1e9, device=features.device)
    for task_id in range(int(num_tasks)):
        task_logits = net.fc.forward_all(
            features,
            int(task_id),
            inc=net.increment,
            feature_dim=net.feature_dim,
        )
        start, end = net._task_class_range(int(task_id))
        logits[:, start:end] = task_logits
    return logits


@torch.no_grad()
def run_current_allscan(net, x, tasks):
    return net.interface(x)


@torch.no_grad()
def run_cached_allscan(net, x, tasks):
    prefix = net.image_encoder.forward_prefix_tokens(x, use_new=True)
    features = [
        net.encode_task_features(x, task_id, use_new=True, prefix_tokens=prefix)
        for task_id in range(int(tasks))
    ]
    return net.fc(torch.cat(features, dim=1))


@torch.no_grad()
def run_core_only(net, x, tasks):
    features = net.forward_core_features(x, use_new=True)
    return all_task_logits_from_features(net, features, int(tasks), net.fc.out_features)


@torch.no_grad()
def run_core_prior_top1(net, x, tasks):
    core_logits = run_core_only(net, x, tasks)
    task_scores = []
    for task_id in range(int(tasks)):
        start, end = net._task_class_range(task_id)
        task_scores.append(core_logits[:, start:end].max(dim=1).values)
    selected = torch.stack(task_scores, dim=1).argmax(dim=1)

    prefix = net.image_encoder.forward_prefix_tokens(x, use_new=True)
    logits = torch.full((x.size(0), net.fc.out_features), -1e9, device=x.device)
    for task_id in range(int(tasks)):
        mask = selected == int(task_id)
        if not bool(mask.any().item()):
            continue
        features = net.encode_task_features(
            x[mask],
            task_id,
            use_new=True,
            prefix_tokens=prefix[mask],
        )
        start, end = net._task_class_range(task_id)
        logits[mask, start:end] = net.fc.forward_all(
            features,
            task_id,
            inc=net.increment,
            feature_dim=net.feature_dim,
        )
    return logits


def benchmark(name, fn, net, x, tasks, warmup, iters):
    device = x.device
    peak_mb = 0.0
    with torch.no_grad():
        for _ in range(int(warmup)):
            fn(net, x, tasks)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(int(iters)):
            fn(net, x, tasks)
        end.record()
        torch.cuda.synchronize(device)
        elapsed_ms = start.elapsed_time(end) / float(iters)
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
    return {"mode": name, "latency_ms_per_batch": elapsed_ms, "peak_memory_mb": peak_mb}


def write_outputs(rows, summary, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "efficiency_latency.csv"
    md_path = out_dir / "efficiency_report.md"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# ECRLoRA Efficiency and Storage",
        "",
        "## Parameter and Storage Summary",
        "",
        "| Method | Trainable params/task | Deployable LoRA params after T tasks | Storage ratio vs full per-task bank |",
        "|---|---:|---:|---:|",
    ]
    for row in summary:
        lines.append(
            "| {method} | {trainable_params_task:,} | {deployable_lora_params:,} | {storage_ratio:.2%} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## Latency",
            "",
            "| Mode | Batch latency (ms) | Peak memory (MB) |",
            "|---|---:|---:|",
        ]
    )
    for row in rows:
        lines.append(
            "| {mode} | {latency_ms_per_batch:.2f} | {peak_memory_mb:.1f} |".format(**row)
        )
    lines.extend(
        [
            "",
            "Notes:",
            "- Current all-scan executes every task adapter path.",
            "- Cached-prefix all-scan shares the early core prefix and reruns only the residual suffix.",
            "- Core-prior top-1 includes one core pass plus one selected residual path per sample.",
            "- These are microbenchmarks on random inputs and should be reported as implementation-level latency, not accuracy.",
        ]
    )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, md_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/imagenet-a.json")
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--tasks", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--out_dir", default="results/efficiency")
    args = parser.parse_args()

    base = load_config(args.config)
    device = torch.device(args.device)
    x = torch.randn(args.batch_size, 3, 224, 224, device=device)

    cslora_args = make_args(base, args.device, args.tasks, (list(range(6)), list(range(6, 12))))
    cslora = build_net(cslora_args, args.tasks)

    vanilla_args = make_args(base, args.device, args.tasks, ([], list(range(12))))
    vanilla_args["bounded_residual_enabled"] = False
    vanilla_args["bounded_residual_unified_gamma"] = False
    vanilla = build_net(vanilla_args, args.tasks)

    full_bank_storage = deployable_lora_storage(vanilla, args.tasks)
    summary = [
        {
            "method": "Vanilla per-task LoRA bank",
            "trainable_params_task": trainable_params_for_current_task(vanilla, args.tasks - 1),
            "deployable_lora_params": full_bank_storage,
            "storage_ratio": 1.0,
        },
        {
            "method": "ECRLoRA",
            "trainable_params_task": trainable_params_for_current_task(cslora, args.tasks - 1),
            "deployable_lora_params": deployable_lora_storage(cslora, args.tasks),
            "storage_ratio": deployable_lora_storage(cslora, args.tasks) / max(1, full_bank_storage),
        },
    ]

    rows = []
    rows.append(benchmark("Vanilla bank all-scan", run_current_allscan, vanilla, x, args.tasks, args.warmup, args.iters))
    rows.append(benchmark("ECRLoRA current all-scan", run_current_allscan, cslora, x, args.tasks, args.warmup, args.iters))
    rows.append(benchmark("ECRLoRA cached-prefix all-scan", run_cached_allscan, cslora, x, args.tasks, args.warmup, args.iters))
    rows.append(benchmark("ECRLoRA core-only", run_core_only, cslora, x, args.tasks, args.warmup, args.iters))
    rows.append(benchmark("ECRLoRA core-prior top1", run_core_prior_top1, cslora, x, args.tasks, args.warmup, args.iters))

    csv_path, md_path = write_outputs(rows, summary, Path(args.out_dir))
    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")
    for row in summary:
        print(row)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
