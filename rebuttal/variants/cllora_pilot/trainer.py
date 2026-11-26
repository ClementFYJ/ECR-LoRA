from pathlib import Path
import json
import os
import os.path
import random
import time
import torch
import logging
import numpy as np

from utils.factory import get_model
from utils.toolkit import print_args, format_elapsed_time
from utils.toolkit import setup_logging, set_device, set_random
from dataloaders.data_manager import DataManager


def start(args):
    data_manager, model = initialize(args)
    train(data_manager, model, args)


def initialize(args):
    # log
    args['logfilename'] = os.path.join(args['logdir'], 'seed{}'.format(args['seed']))
    setup_logging(args['logfilename'], args['save_ckp'])

    # random seed and device
    set_random(args)
    set_device(args)
    print_args(args)

    # datamanager
    data_manager = DataManager(args['dataset'], args['shuffle'], args['seed'], args['init_cls'], 
                               args['increment'], args)
    # model
    model = get_model(args['method'], args)

    return data_manager, model


def train(data_manager, model, args):

    curve_accy, curve_accy_with_task, curve_accy_task = {'top1': []}, {'top1': []}, {'top1': []}
    core_prior_stage_results = []
    start_task = 0
    rolling_path = _rolling_checkpoint_path(args)

    if rolling_path and args.get('resume_rolling_checkpoint', False) and os.path.isfile(rolling_path):
        checkpoint = torch.load(rolling_path, map_location='cpu')
        completed_task = checkpoint['completed_task']
        for _ in range(completed_task + 1):
            model.before_task(data_manager)
            model.after_task()

        load_result = model.network.load_state_dict(checkpoint['method_state'], strict=False)
        method_markers = ('classifier_pool.', '.lora_', 'scaling_factor')
        missing_method_keys = [
            key for key in load_result.missing_keys
            if any(marker in key for marker in method_markers)
        ]
        if load_result.unexpected_keys or missing_method_keys:
            raise RuntimeError(
                'Rolling checkpoint is incompatible: unexpected={}, missing method keys={}'.format(
                    load_result.unexpected_keys, missing_method_keys))

        curve_accy = checkpoint['curve_accy']
        curve_accy_with_task = checkpoint['curve_accy_with_task']
        curve_accy_task = checkpoint['curve_accy_task']
        _restore_rng_state(checkpoint['rng_state'])
        start_task = completed_task + 1
        logging.info('Resumed rolling checkpoint {} after task {}'.format(rolling_path, completed_task))

    # Train and Eval sequentially for N tasks
    for task in range(start_task, data_manager.task_num):
        logging.info('='*80)
        model.before_task(data_manager)

        # learning on the new task (train)
        time_start = time.time()
        model.incremental_train(data_manager)
        time_end = time.time()
        logging.info('Training time: {}'.format(format_elapsed_time(time_start, time_end)))

        # evaluate the model (eval)
        time_start = time.time()
        accy, accy_with_task, accy_task = model.incremental_test(data_manager)
        time_end = time.time()
        logging.info('Evaluation time: {}'.format(format_elapsed_time(time_start, time_end)))

        _run_online_core_prior_eval(data_manager, model, args, core_prior_stage_results, task=task)

        # The reported task metric is measured before after_task() consolidates
        # and resets the current LoRA.  Save that exact state for readout
        # controls when explicitly requested.
        save_pre_after_task = (
            args['save_ckp']
            and args.get('save_final_pre_after_task_checkpoint', False)
            and task == data_manager.task_num - 1
        )
        if save_pre_after_task:
            torch.save(
                model.network.state_dict(),
                os.path.join(args['logfilename'], "task_{}.pth".format(int(task)))
            )

        model.after_task()

        # logging
        logging.info('Accuracy: {}'.format(accy['grouped']))
        curve_accy['top1'].append(accy['top1'])
        curve_accy_with_task['top1'].append(accy_with_task['top1'])
        curve_accy_task['top1'].append(accy_task)
        logging.info('(curve) top1 Acc: {}'.format(curve_accy['top1']))  # Average Accuracy (A_t)
        logging.info('(curve) top1 Acc with task: {}'.format(curve_accy_with_task['top1']))  # Average Accuracy with task id
        logging.info('(curve) top1 Acc task: {}'.format(curve_accy_task['top1']))
        logging.info('='*80)

        if rolling_path:
            _save_rolling_checkpoint(
                rolling_path, model, task,
                curve_accy, curve_accy_with_task, curve_accy_task)

        # Upstream saves every task when --save_ckp is set.  Long classifier
        # controls only need the final representation, so expose an opt-in
        # final-only mode without changing the upstream default.
        save_this_task = args['save_ckp'] and (
            not args.get('save_final_checkpoint_only', False)
            or task == data_manager.task_num - 1
        ) and not save_pre_after_task
        if save_this_task:
            torch.save(
                model.network.state_dict(),
                os.path.join(args['logfilename'], "task_{}.pth".format(int(task)))
            )

    if rolling_path and args.get('delete_rolling_checkpoint_on_complete', False):
        os.remove(rolling_path)
        logging.info('Removed completed rolling checkpoint {}'.format(rolling_path))


def _rolling_checkpoint_path(args):
    checkpoint_dir = args.get('rolling_checkpoint_dir')
    if not checkpoint_dir:
        return None
    os.makedirs(checkpoint_dir, exist_ok=True)
    return os.path.join(checkpoint_dir, 'seed{}.pt'.format(args['seed']))


def _save_rolling_checkpoint(path, model, completed_task,
                             curve_accy, curve_accy_with_task, curve_accy_task):
    method_markers = ('classifier_pool.', '.lora_', 'scaling_factor')
    method_state = {
        key: value.detach().cpu()
        for key, value in model.network.state_dict().items()
        if any(marker in key for marker in method_markers)
    }
    payload = {
        'completed_task': completed_task,
        'method_state': method_state,
        'curve_accy': curve_accy,
        'curve_accy_with_task': curve_accy_with_task,
        'curve_accy_task': curve_accy_task,
        'rng_state': {
            'python': random.getstate(),
            'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all(),
        },
    }
    temporary_path = path + '.tmp'
    torch.save(payload, temporary_path)
    os.replace(temporary_path, path)
    logging.info('Updated rolling checkpoint {} after task {}'.format(path, completed_task))


def _restore_rng_state(rng_state):
    random.setstate(rng_state['python'])
    np.random.set_state(rng_state['numpy'])
    torch.set_rng_state(rng_state['torch'])
    torch.cuda.set_rng_state_all(rng_state['cuda'])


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
