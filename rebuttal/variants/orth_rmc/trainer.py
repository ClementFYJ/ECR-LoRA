import logging
import os
import random
import time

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
    model = get_model(args['method'], args)

    return data_manager, model


def train(data_manager, model, args):
    curve_accy, curve_accy_with_task, curve_accy_task = {'top1': []}, {'top1': []}, {'top1': []}
    online_unified_stage_results = []

    max_tasks = int(args.get("max_tasks", data_manager.task_num))
    task_num = min(data_manager.task_num, max_tasks)
    for task in range(task_num):
        logging.info('='*80)
        model.before_task(data_manager)

        time_start = time.time()
        model.incremental_train(data_manager)
        time_end = time.time()
        logging.info('Training time: {}'.format(format_elapsed_time(time_start, time_end)))

        time_start = time.time()
        accy, accy_with_task, accy_task = model.incremental_test(data_manager)
        time_end = time.time()
        logging.info('Evaluation time: {}'.format(format_elapsed_time(time_start, time_end)))

        model.after_task()
        _run_online_unified_formula_eval(data_manager, model, args, online_unified_stage_results, task=task)

        # logging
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

        torch.save(model.network.state_dict(), os.path.join(args['logfilename'], "task_{}.pth".format(int(task)))) if args['save_ckp'] else None


def _active_network(model):
    network = getattr(model, 'network', None)
    if hasattr(network, 'module'):
        return network.module
    return network


def _run_online_unified_formula_eval(data_manager, model, args, stage_results, task):
    if not bool(args.get("online_unified_formula_eval", False)):
        return

    import json
    from pathlib import Path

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
    main_row = next(row for row in stage["formulas"] if row["name"] == "main_raw_max_b1")
    coremax_row = next((row for row in stage["formulas"] if row["name"] == "coremax_raw_b0p5"), None)
    eval_row = next(row for row in stage["formulas"] if row["name"] == "eval_prob_negentropy_b4")
    main_summary = next(row for row in summary["formulas"] if row["name"] == "main_raw_max_b1")
    coremax_summary = next((row for row in summary["formulas"] if row["name"] == "coremax_raw_b0p5"), None)
    eval_summary = next(row for row in summary["formulas"] if row["name"] == "eval_prob_negentropy_b4")

    logging.info(
        "[online_unified_formula] task=%d/%s allscan=%.2f core_only=%.2f oracle=%.2f "
        "CAC_full=%.2f coremax_b0p5=%.2f eval_candidate=%.2f time=%s",
        task_num,
        args.get("max_tasks", "?"),
        stage["baselines"]["allscan"]["acc_all"],
        stage["baselines"]["core_only"]["acc_all"],
        stage["baselines"]["oracle_task_specific"]["acc_all"],
        main_row["acc_all"],
        coremax_row["acc_all"] if coremax_row else float("nan"),
        eval_row["acc_all"],
        format_elapsed_time(time_start, time_end),
    )
    logging.info(
        "[online_unified_formula] summary task=%d allscan_FAA=%.2f allscan_AAA=%.2f "
        "core_FAA=%.2f core_AAA=%.2f oracle_FAA=%.2f oracle_AAA=%.2f "
        "CAC_full_FAA=%.2f CAC_full_AAA=%.2f coremax_b0p5_FAA=%.2f coremax_b0p5_AAA=%.2f "
        "eval_candidate_FAA=%.2f eval_candidate_AAA=%.2f",
        task_num,
        summary["baselines"]["allscan"]["FAA"],
        summary["baselines"]["allscan"]["AAA"],
        summary["baselines"]["core_only"]["FAA"],
        summary["baselines"]["core_only"]["AAA"],
        summary["baselines"]["oracle_task_specific"]["FAA"],
        summary["baselines"]["oracle_task_specific"]["AAA"],
        main_summary["FAA"],
        main_summary["AAA"],
        coremax_summary["FAA"] if coremax_summary else float("nan"),
        coremax_summary["AAA"] if coremax_summary else float("nan"),
        eval_summary["FAA"],
        eval_summary["AAA"],
    )

    out_dir = Path(args.get("online_unified_formula_out_dir", "results/online_eval"))
    out_dir.mkdir(parents=True, exist_ok=True)
    explicit_job = args.get("online_unified_formula_job")
    if explicit_job:
        job = f"{explicit_job}_seed{args.get('seed', 'unknown')}"
    elif args.get("log_tag"):
        job = f"{args.get('log_tag')}-seed{args.get('seed', 'unknown')}"
    else:
        job = f"online-unified-seed{args.get('seed', 'unknown')}"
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
    logging.info("[online_unified_formula] wrote %s and %s", json_path, md_path)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
