#!/usr/bin/env python
"""Evaluate native affine and cosine-prototype readouts on frozen EWC-LoRA features.

This is a post-hoc representation diagnostic.  Prototype construction revisits the
training split and therefore is not reported as a rehearsal-free online result.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import logging
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataloaders.data_manager import DataManager  # noqa: E402
from models.net_ewclora import Net  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_config(path: Path, device: str) -> dict:
    args = json.loads(path.read_text())
    args["device"] = [torch.device(device)]
    args["debug"] = False
    args["save_ckp"] = True
    args["config"] = str(path)
    return args


def build_loader(data_manager, classes, source, batch_size, num_workers):
    dataset = data_manager.get_dataset(
        np.asarray(list(classes)), source=source, mode="test"
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )


@torch.inference_mode()
def build_prototypes(network, data_manager, device, batch_size, num_workers):
    class_count = data_manager.total_class_num
    feature_dim = network.feature_dim
    sums = torch.zeros(class_count, feature_dim, dtype=torch.float64)
    counts = torch.zeros(class_count, dtype=torch.long)
    loader = build_loader(
        data_manager, range(class_count), "train", batch_size, num_workers
    )
    for _, inputs, targets in loader:
        features = network.extract_features(inputs.to(device), task=None).double().cpu()
        sums.index_add_(0, targets.long(), features)
        counts.index_add_(0, targets.long(), torch.ones_like(targets, dtype=torch.long))
    if torch.any(counts == 0):
        missing = torch.nonzero(counts == 0).flatten().tolist()
        raise RuntimeError("classes without training samples: {}".format(missing))
    prototypes = (sums / counts[:, None]).float()
    prototypes = F.normalize(prototypes, dim=1)
    return prototypes.to(device), counts.tolist()


def metric_record(pred, true, class_per_task):
    pred = np.asarray(pred, dtype=np.int64)
    true = np.asarray(true, dtype=np.int64)
    pred_task = pred // class_per_task
    true_task = true // class_per_task
    errors = pred != true
    error_total = int(errors.sum())
    per_task = {}
    for task in range(int(true_task.max()) + 1):
        mask = true_task == task
        per_task[str(task)] = float((pred[mask] == true[mask]).mean() * 100.0)
    return {
        "accuracy": float((pred == true).mean() * 100.0),
        "task_prediction_accuracy": float((pred_task == true_task).mean() * 100.0),
        "per_true_task_accuracy": per_task,
        "error_count": error_total,
        "error_to_later_task_fraction": (
            float(((pred_task > true_task) & errors).sum() * 100.0 / error_total)
            if error_total else 0.0
        ),
        "error_to_earlier_task_fraction": (
            float(((pred_task < true_task) & errors).sum() * 100.0 / error_total)
            if error_total else 0.0
        ),
        "error_within_task_fraction": (
            float(((pred_task == true_task) & errors).sum() * 100.0 / error_total)
            if error_total else 0.0
        ),
    }


@torch.inference_mode()
def evaluate(network, data_manager, prototypes, device, batch_size, num_workers, class_per_task):
    loader = build_loader(
        data_manager, range(data_manager.total_class_num), "test", batch_size, num_workers
    )
    predictions = {"native_affine": [], "cosine_prototype": []}
    oracle_predictions = {"native_affine": [], "cosine_prototype": []}
    targets_all = []
    for _, inputs, targets in loader:
        inputs = inputs.to(device)
        targets_device = targets.to(device)
        features = network.extract_features(inputs, task=None)
        affine_logits = torch.cat(
            [head(features) for head in network.classifier_pool], dim=1
        )
        cosine_logits = F.normalize(features, dim=1) @ prototypes.t()
        targets_all.append(targets.numpy())
        for name, logits in (
            ("native_affine", affine_logits),
            ("cosine_prototype", cosine_logits),
        ):
            predictions[name].append(logits.argmax(dim=1).cpu().numpy())
            true_task = torch.div(targets_device, class_per_task, rounding_mode="trunc")
            local = torch.empty_like(targets_device)
            for task in range(len(network.classifier_pool)):
                mask = true_task == task
                if mask.any():
                    start = task * class_per_task
                    local[mask] = logits[mask, start:start + class_per_task].argmax(dim=1) + start
            oracle_predictions[name].append(local.cpu().numpy())

    true = np.concatenate(targets_all)
    results = {}
    for name in predictions:
        pred = np.concatenate(predictions[name])
        oracle = np.concatenate(oracle_predictions[name])
        record = metric_record(pred, true, class_per_task)
        record["oracle_task_accuracy"] = float((oracle == true).mean() * 100.0)
        results[name] = record
    return results


def parse_final_curve(log_path: Path):
    if not log_path.is_file():
        return None
    for line in reversed(log_path.read_text(errors="replace").splitlines()):
        marker = "(curve) top1 Acc:"
        if marker in line:
            return [float(value) for value in ast.literal_eval(line.split(marker, 1)[1].strip())]
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--train-log", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    args_cli = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    config_path = args_cli.config.resolve()
    checkpoint_path = args_cli.checkpoint.resolve()
    train_log = args_cli.train_log.resolve()
    args = load_config(config_path, args_cli.device)
    if args["method"] != "ewclora" or args["sessions"] != 10:
        raise ValueError("This control requires EWC-LoRA with 10 sessions")

    torch.manual_seed(int(args["seed"][0]))
    np.random.seed(int(args["seed"][0]))
    data_manager = DataManager(
        args["dataset"], args["shuffle"], int(args["seed"][0]),
        args["init_cls"], args["increment"], args,
    )
    if data_manager.task_num != args["sessions"]:
        raise RuntimeError("task-count mismatch")

    network = Net(args)
    network._cur_task = args["sessions"] - 1
    state = torch.load(checkpoint_path, map_location="cpu")
    result = network.load_state_dict(state, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError("checkpoint mismatch: {}".format(result))
    network.to(args_cli.device).eval()

    logging.info("Building deterministic train-set class prototypes")
    prototypes, counts = build_prototypes(
        network, data_manager, args_cli.device, args_cli.batch_size, args_cli.num_workers
    )
    logging.info("Evaluating native affine and cosine prototype readouts")
    metrics = evaluate(
        network, data_manager, prototypes, args_cli.device,
        args_cli.batch_size, args_cli.num_workers, args["increment"],
    )
    curve = parse_final_curve(train_log)
    if curve is None or len(curve) != args["sessions"]:
        raise RuntimeError("missing complete 10-session training curve")
    native_difference = abs(metrics["native_affine"]["accuracy"] - curve[-1])
    # The training log is rounded to two decimals. On ImageNet-A, one changed
    # prediction is about 0.067 percentage points, so allow one-sample
    # quantization plus the logged rounding error while still rejecting a
    # materially different checkpoint/evaluation path.
    if native_difference > 0.08:
        raise RuntimeError(
            "native evaluator differs from training curve by {:.6f} pp".format(native_difference)
        )

    payload = {
        "protocol": "posthoc_frozen_ewclora_readout_control",
        "scope": "representation_diagnostic_not_rehearsal_free_online_result",
        "dataset": args["dataset"],
        "seed": int(args["seed"][0]),
        "task_count": int(args["sessions"]),
        "class_count": int(data_manager.total_class_num),
        "config": str(config_path),
        "checkpoint": str(checkpoint_path),
        "train_log": str(train_log),
        "config_sha256": sha256(config_path),
        "checkpoint_sha256": sha256(checkpoint_path),
        "train_samples_per_class": counts,
        "training_curve": curve,
        "native_curve_validation_abs_pp": native_difference,
        "metrics": metrics,
    }
    args_cli.output.parent.mkdir(parents=True, exist_ok=True)
    args_cli.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
