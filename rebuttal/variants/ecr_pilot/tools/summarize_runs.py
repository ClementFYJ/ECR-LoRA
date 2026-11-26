#!/usr/bin/env python3
"""Aggregate the three-seed benchmark outputs produced by main.py."""

import argparse
import json
from pathlib import Path

import numpy as np


SESSIONS = {
    "cifar100": 10,
    "imagenet-a": 10,
    "imagenet-r": 10,
    "domainnet": 5,
}


def statistics(values):
    values = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(values.mean()),
        "population_std": float(values.std(ddof=0)),
        "values": [float(value) for value in values],
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=sorted(SESSIONS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--log-root", type=Path, default=Path("logs"))
    parser.add_argument("--online-root", type=Path, default=Path("results/online_eval"))
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    task_count = SESSIONS[args.dataset]
    run_root = args.log_root / "ecrlora" / args.dataset / f"t{task_count}"
    config = json.loads(Path(f"configs/{args.dataset}.json").read_text(encoding="utf-8"))
    online_job = config["online_core_prior_job"]
    rows = []
    core_rows = []
    for seed in args.seeds:
        path = run_root / f"seed{seed}" / "results.json"
        if not path.is_file():
            raise SystemExit(f"missing result: {path}")
        result = json.loads(path.read_text(encoding="utf-8"))
        if result["tasks_completed"] != task_count:
            raise SystemExit(f"incomplete result: {path}")
        rows.append(result)
        online_path = args.online_root / args.dataset / f"{online_job}_seed{seed}.json"
        if not online_path.is_file():
            raise SystemExit(f"missing online result: {online_path}")
        online = json.loads(online_path.read_text(encoding="utf-8"))
        entropy = next(
            item for item in online["summary"]["formulas"]
            if item["name"] == "entropy_core_prior_beta_4"
        )
        core_rows.append(entropy)

    payload = {
        "dataset": args.dataset,
        "sessions": task_count,
        "seeds": args.seeds,
        "allscan_ALast": statistics(
            [row["final_class_incremental_top1"] for row in rows]
        ),
        "allscan_AAvg": statistics(
            [row["average_class_incremental_top1"] for row in rows]
        ),
        "core_prior_ALast": statistics([row["FAA"] for row in core_rows]),
        "core_prior_AAvg": statistics([row["AAA"] for row in core_rows]),
        "oracle_ALast": statistics(
            [row["final_task_oracle_top1"] for row in rows]
        ),
        "task_prediction_ALast": statistics(
            [row["final_task_prediction_top1"] for row in rows]
        ),
    }
    destination = args.output or (run_root / "three_seed_summary.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    for name in (
        "allscan_ALast",
        "allscan_AAvg",
        "core_prior_ALast",
        "core_prior_AAvg",
        "oracle_ALast",
        "task_prediction_ALast",
    ):
        item = payload[name]
        print(f"{name}: {item['mean']:.4f} +/- {item['population_std']:.4f}")
    print(destination)


if __name__ == "__main__":
    main()
