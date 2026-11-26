import logging
import json
import os
import random
import time
from experiment_audit import event
from pathlib import Path

import numpy as np
import torch

from dataloaders.data_manager import DataManager
from utils.factory import get_model
from utils.toolkit import format_elapsed_time, print_args, set_device, set_random, setup_logging


def start(args):
    data_manager, model = initialize(args)
    train(data_manager, model, args)


def initialize(args):
    args['logfilename'] = os.path.join(args['logdir'], 'seed{}'.format(args['seed']))
    setup_logging(args['logfilename'], args['save_ckp'])

    set_random(args)
    set_device(args)
    print_args(args)

    data_manager = DataManager(
        args['dataset'],
        args['shuffle'],
        args['seed'],
        args['init_cls'],
        args['increment'],
        args,
    )
    event(args, "class_order", order=[int(x) for x in data_manager._class_order])
    model = get_model(args['method'], args)

    return data_manager, model


def train(data_manager, model, args):
    curve_accy, curve_accy_with_task, curve_accy_task = {'top1': []}, {'top1': []}, {'top1': []}
    core_prior_stage_results = []

    max_tasks = int(args.get("max_tasks", data_manager.task_num))
    task_num = min(data_manager.task_num, max_tasks)
    for task in range(task_num):
        logging.info('='*80)
        model.before_task(data_manager)

        time_start = time.time()
        model.incremental_train(data_manager)
        time_end = time.time()
        event(args, 'train_task', task=task, seconds=time_end-time_start)
        logging.info('Training time: {}'.format(format_elapsed_time(time_start, time_end)))

        time_start = time.time()
        accy, accy_with_task, accy_task = model.incremental_test(data_manager)
        time_end = time.time()
        event(args, 'eval_task', task=task, seconds=time_end-time_start)
        logging.info('Evaluation time: {}'.format(format_elapsed_time(time_start, time_end)))

        task_end_start = time.time()
        model.after_task()
        event(args, "after_task", task=task, seconds=time.time()-task_end_start)
        cp_start = time.time()
        _run_online_core_prior_eval(data_manager, model, args, core_prior_stage_results, task=task)
        event(args, "cp_eval", task=task, seconds=time.time()-cp_start)

        logging.info('Accuracy: {}'.format(accy['grouped']))
        if bool(args.get("log_oracle_grouped", False)):
            logging.info('[transfer_diag] Accuracy with task grouped: {}'.format(accy_with_task['grouped']))
        curve_accy['top1'].append(accy['top1'])
        curve_accy_with_task['top1'].append(accy_with_task['top1'])
        curve_accy_task['top1'].append(accy_task)
        logging.info('(curve) top1 Acc: {}'.format(curve_accy['top1']))  # Average Accuracy (A_t)
        logging.info('(curve) top1 Acc with task: {}'.format(curve_accy_with_task['top1']))  # Average Accuracy with task id
        logging.info('(curve) top1 Acc task: {}'.format(curve_accy_task['top1']))
        logging.info('='*80)

        if args['save_ckp']:
            checkpoint_root = Path(args.get("checkpoint_output_dir", args['logfilename']))
            checkpoint_root = checkpoint_root / "seed{}".format(args['seed'])
            checkpoint_root.mkdir(parents=True, exist_ok=True)
            with (checkpoint_root / "task_{}.pth".format(int(task))).open("xb") as handle:
                torch.save(model.network.state_dict(), handle)
            event(args, "task_complete", task=task)

    result_root = Path(args.get("result_output_dir", args['logdir']))
    result_root = result_root / "seed{}".format(args['seed'])
    result_root.mkdir(parents=True, exist_ok=True)
    final_result = {
        "seed": int(args["seed"]),
        "dataset": args["dataset"],
        "method": args["method"],
        "tasks_completed": int(task_num),
        "class_incremental_top1_curve": [float(x) for x in curve_accy["top1"]],
        "task_oracle_top1_curve": [float(x) for x in curve_accy_with_task["top1"]],
        "task_prediction_top1_curve": [float(x) for x in curve_accy_task["top1"]],
        "final_class_incremental_top1": float(curve_accy["top1"][-1]),
        "average_class_incremental_top1": float(np.mean(curve_accy["top1"])),
        "final_task_oracle_top1": float(curve_accy_with_task["top1"][-1]),
        "average_task_oracle_top1": float(np.mean(curve_accy_with_task["top1"])),
        "final_task_prediction_top1": float(curve_accy_task["top1"][-1]),
        "average_task_prediction_top1": float(np.mean(curve_accy_task["top1"])),
    }
    result_path = result_root / "results.json"
    result_path.write_text(json.dumps(final_result, indent=2), encoding="utf-8")
    logging.info("Wrote final result summary to %s", result_path)


def _active_network(model):
    network = getattr(model, 'network', None)
    if hasattr(network, 'module'):
        return network.module
    return network


def _run_online_core_prior_eval(data_manager, model, args, stage_results, task):
    if not bool(args.get("online_core_prior_eval", False)):
        return

    from tools.inference_utils import collect_core_and_allscan, task_ranges
    from tools.online_inference import FORMULAS, evaluate_stage, summarize, write_markdown

    task_num = int(task) + 1
    task_ranges(args, task_num)
    network_obj = getattr(model, "network", None)
    was_training = bool(getattr(network_obj, "training", False))
    py_rng_state = random.getstate()
    np_rng_state = np.random.get_state()
    torch_rng_state = torch.get_rng_state()
    cuda_rng_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    if hasattr(network_obj, "eval"):
        network_obj.eval()

    time_start = time.time()
    try:
        ranges = task_ranges(args, task_num)
        core_logits, allscan_logits, targets = collect_core_and_allscan(model, data_manager, args, task_num)
        stage = evaluate_stage(core_logits, allscan_logits, targets, ranges)
    finally:
        if was_training and hasattr(network_obj, "train"):
            network_obj.train()
        random.setstate(py_rng_state)
        np.random.set_state(np_rng_state)
        torch.set_rng_state(torch_rng_state)
        if cuda_rng_state is not None:
            torch.cuda.set_rng_state_all(cuda_rng_state)
    time_end = time.time()

    stage_results.append(stage)
    summary = summarize(stage_results)
    max_core_row = next(row for row in stage["formulas"] if row["name"] == "max_core_beta_1")
    half_core_row = next(row for row in stage["formulas"] if row["name"] == "max_core_beta_0p5")
    entropy_row = next(row for row in stage["formulas"] if row["name"] == "entropy_core_prior_beta_4")
    max_core_summary = next(row for row in summary["formulas"] if row["name"] == "max_core_beta_1")
    half_core_summary = next(row for row in summary["formulas"] if row["name"] == "max_core_beta_0p5")
    entropy_summary = next(row for row in summary["formulas"] if row["name"] == "entropy_core_prior_beta_4")

    logging.info(
        "[core_prior] task=%d/%s allscan=%.2f core_only=%.2f oracle=%.2f "
        "max_core_b1=%.2f max_core_b0p5=%.2f entropy_prior=%.2f time=%s",
        task_num,
        args.get("max_tasks", "?"),
        stage["baselines"]["allscan"]["acc_all"],
        stage["baselines"]["core_only"]["acc_all"],
        stage["baselines"]["oracle_task_specific"]["acc_all"],
        max_core_row["acc_all"],
        half_core_row["acc_all"],
        entropy_row["acc_all"],
        format_elapsed_time(time_start, time_end),
    )
    logging.info(
        "[core_prior] summary task=%d allscan_FAA=%.2f allscan_AAA=%.2f "
        "core_FAA=%.2f core_AAA=%.2f oracle_FAA=%.2f oracle_AAA=%.2f "
        "max_core_b1_FAA=%.2f max_core_b1_AAA=%.2f "
        "max_core_b0p5_FAA=%.2f max_core_b0p5_AAA=%.2f "
        "entropy_prior_FAA=%.2f entropy_prior_AAA=%.2f",
        task_num,
        summary["baselines"]["allscan"]["FAA"],
        summary["baselines"]["allscan"]["AAA"],
        summary["baselines"]["core_only"]["FAA"],
        summary["baselines"]["core_only"]["AAA"],
        summary["baselines"]["oracle_task_specific"]["FAA"],
        summary["baselines"]["oracle_task_specific"]["AAA"],
        max_core_summary["FAA"],
        max_core_summary["AAA"],
        half_core_summary["FAA"],
        half_core_summary["AAA"],
        entropy_summary["FAA"],
        entropy_summary["AAA"],
    )

    out_dir = Path(args.get("online_core_prior_out_dir", "results/online_eval"))
    out_dir.mkdir(parents=True, exist_ok=True)
    explicit_job = args.get("online_core_prior_job")
    if explicit_job:
        job = f"{explicit_job}_seed{args.get('seed', 'unknown')}"
    elif args.get("log_tag"):
        job = f"{args.get('log_tag')}-seed{args.get('seed', 'unknown')}"
    else:
        job = f"core-prior-seed{args.get('seed', 'unknown')}"
    payload = {
        "job": job,
        "config": args.get("config", ""),
        "ckpt_dir": "online/no-ckpt",
        "seed": int(args["seed"]),
        "formulas": FORMULAS,
        "summary": summary,
        "stage_results": stage_results,
    }
    json_path = out_dir / f"{job}.json"
    md_path = out_dir / f"{job}.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_markdown(md_path, payload)
    logging.info("[core_prior] wrote %s and %s", json_path, md_path)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
