import argparse
import copy
import json
from pathlib import Path

from trainer import start
from utils.toolkit import make_logdir


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train ECR-LoRA for class-incremental learning.",
        allow_abbrev=False,
    )
    parser.add_argument("--config", required=True, help="Path to a JSON config.")
    parser.add_argument("--device", default="0", help="CUDA ids, e.g. 0 or 0,1. Use -1 for CPU.")
    parser.add_argument("--seed", type=int, nargs="*", default=None, help="Override config seed list.")
    parser.add_argument("--max_tasks", type=int, default=None, help="Override number of incremental tasks.")
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch override for smoke tests.")
    parser.add_argument("--log_tag", default="", help="Optional suffix for log directory.")
    parser.add_argument("--save_ckp", action="store_true", help="Save task checkpoints.")
    parser.add_argument("--debug", action="store_true", help="Write logs under a debug subdirectory.")
    return parser.parse_args()


def main():
    cli = parse_args()
    args = load_config(cli.config)

    args["config"] = cli.config
    args["device"] = cli.device
    args["debug"] = cli.debug
    args["save_ckp"] = cli.save_ckp
    args["log_tag"] = cli.log_tag
    if cli.seed is not None:
        args["seed"] = cli.seed
    if cli.max_tasks is not None:
        args["max_tasks"] = cli.max_tasks
    if cli.epochs is not None:
        args["epochs"] = cli.epochs

    Path("logs").mkdir(exist_ok=True)
    device_list = copy.deepcopy(str(args["device"])).split(",")
    seed_list = args["seed"] if isinstance(args["seed"], list) else [args["seed"]]

    for seed in seed_list:
        run_args = copy.deepcopy(args)
        run_args["seed"] = int(seed)
        run_args["device"] = device_list
        run_args["logdir"] = make_logdir(run_args)
        start(run_args)


if __name__ == "__main__":
    main()
