#!/usr/bin/env python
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
def collect_core_and_allscan(model, data_manager, args, task_num):
    network = model.network.module if hasattr(model.network, "module") else model.network
    ranges = task_ranges(args, task_num)
    total_classes = ranges[-1][1]
    loader = get_loader(data_manager, args, task_num)
    device = args["device"][0]
    core_logits, allscan_logits, targets = [], [], []
    for _, inputs, target in loader:
        inputs = inputs.to(device, non_blocking=True)
        features, allscan = network.forward_core_and_allscan(inputs, use_new=True)
        core = _all_task_logits_from_features(network, features, task_num, total_classes)
        core_logits.append(core.detach().float().cpu())
        allscan_logits.append(allscan.detach().float().cpu())
        targets.append(target.detach().long().cpu())
    return torch.cat(core_logits, dim=0), torch.cat(allscan_logits, dim=0), torch.cat(targets, dim=0)
