import os
import os.path
import time
import torch
import logging
import random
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
    online_unified_stage_results = []

    # Train and Eval sequentially for N tasks
    max_tasks = int(args.get("max_tasks", data_manager.task_num))
    task_num = min(data_manager.task_num, max_tasks)
    for task in range(task_num):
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
        _run_extra_rematch_evals(data_manager, model, args, task=task, task_num=task_num)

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

        # save model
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

    from tools.posthoc_efficient_core_anchor import collect_core_and_allscan, task_ranges
    from tools.posthoc_unified_formula_aaa import FORMULAS, evaluate_stage, summarize, write_markdown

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

    out_dir = Path(args.get("online_unified_formula_out_dir", "posthoc_online_unified_formula_aaa"))
    out_dir.mkdir(parents=True, exist_ok=True)
    explicit_job = args.get("online_unified_formula_job")
    if explicit_job:
        job = str(explicit_job)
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


def _parse_rematch_spec(spec):
    if isinstance(spec, dict):
        mode = str(spec.get('mode', 'none')).lower()
        score = str(spec.get('score', 'energy' if 'energy' in mode else 'max_prob')).lower()
        energy = str(spec.get('energy', 'logsumexp')).lower()
        topm = spec.get('topm', None)
        temperature = spec.get('temperature', None)
        use_energy_norm = spec.get('use_energy_norm', None)
        return mode, score, energy, topm, temperature, use_energy_norm

    parts = str(spec).split(':')
    mode = parts[0].lower()
    score = parts[1].lower() if len(parts) > 1 and parts[1] else ('energy' if 'energy' in mode else 'max_prob')
    energy = parts[2].lower() if len(parts) > 2 and parts[2] else 'logsumexp'
    return mode, score, energy, None, None, None


def _run_extra_rematch_evals(data_manager, model, args, task=None, task_num=None):
    specs = args.get('eval_router_rematch_modes', [])
    if not specs:
        return
    if bool(args.get('eval_router_rematch_final_only', False)):
        if task is None or task_num is None or int(task) != int(task_num) - 1:
            return

    network = _active_network(model)
    if network is None or not hasattr(network, 'router_rematch_mode'):
        return

    original = {
        'mode': network.router_rematch_mode,
        'score': network.router_rematch_score,
        'energy': network.router_rematch_energy,
        'topm': getattr(network, 'router_rematch_topm', 1),
        'temperature': getattr(network, 'router_rematch_temperature', 1.0),
        'use_energy_norm': getattr(network, 'router_rematch_use_energy_norm', False),
    }

    try:
        for spec in specs:
            mode, score, energy, topm, temperature, use_energy_norm = _parse_rematch_spec(spec)
            network.router_rematch_mode = 'none' if mode in {'none', 'union'} else mode
            network.router_rematch_score = score
            network.router_rematch_energy = energy
            network.router_rematch_topm = int(original['topm'] if topm is None else topm)
            network.router_rematch_temperature = float(
                original['temperature'] if temperature is None else temperature
            )
            network.router_rematch_use_energy_norm = bool(
                original['use_energy_norm'] if use_energy_norm is None else use_energy_norm
            )

            time_start = time.time()
            accy, accy_with_task, accy_task = model.incremental_test(data_manager)
            time_end = time.time()
            logging.info(
                '[rematch_eval] spec=%s mode=%s score=%s energy=%s topm=%s temp=%.4g norm=%s Accuracy: %s',
                str(spec),
                network.router_rematch_mode,
                network.router_rematch_score,
                network.router_rematch_energy,
                getattr(network, 'router_rematch_topm', 1),
                getattr(network, 'router_rematch_temperature', 1.0),
                getattr(network, 'router_rematch_use_energy_norm', False),
                accy['grouped'],
            )
            logging.info(
                '[rematch_eval] spec=%s top1=%.2f with_task=%.2f task_acc=%.2f time=%s',
                str(spec),
                accy['top1'],
                accy_with_task['top1'],
                accy_task,
                format_elapsed_time(time_start, time_end),
            )
    finally:
        network.router_rematch_mode = original['mode']
        network.router_rematch_score = original['score']
        network.router_rematch_energy = original['energy']
        network.router_rematch_topm = original['topm']
        network.router_rematch_temperature = original['temperature']
        network.router_rematch_use_energy_norm = original['use_energy_norm']
