import json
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

    # Large multi-GPU hosts may expose hundreds of CPU cores to each process.
    # Leaving PyTorch at that default creates severe thread oversubscription
    # once DataLoader workers and paired continual-learning runs coexist.
    # Keep the original behavior unless a config opts into an explicit limit.
    if args.get('torch_num_threads', None) is not None:
        torch.set_num_threads(max(1, int(args['torch_num_threads'])))
    if args.get('torch_num_interop_threads', None) is not None:
        torch.set_num_interop_threads(max(1, int(args['torch_num_interop_threads'])))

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
    core_prior_stage_results = []
    long_sequence_stats = []
    rolling_checkpoint_path = None

    max_tasks = int(args.get("max_tasks", data_manager.task_num))
    task_num = min(data_manager.task_num, max_tasks)
    evaluation_interval = max(1, int(args.get("evaluation_interval", 1)))
    for task in range(task_num):
        logging.info('='*80)
        model.before_task(data_manager)

        time_start = time.time()
        model.incremental_train(data_manager)
        time_end = time.time()
        training_seconds = float(time_end - time_start)
        logging.info('Training time: {}'.format(format_elapsed_time(time_start, time_end)))

        # Opt-in causal transport diagnostic.  Capture label-free candidate
        # observations before Core consolidation; the existing utility hook
        # below captures the same indexed current-task samples after merge.
        # The hook isolates RNG state and does not alter default training,
        # checkpoints, or inference when disabled.
        _run_premerge_candidate_observation_cache(model, args, task=task)

        # Mean-transported routing statistics describe the deployed, merged
        # Core coordinate system.  Long-sequence single-path experiments may
        # therefore opt to complete after_task before evaluation.  The legacy
        # order remains the default for checkpoint/result compatibility.
        after_task_applied = False
        if bool(args.get('evaluate_after_task_update', False)):
            time_start = time.time()
            model.after_task()
            time_end = time.time()
            after_task_seconds = float(time_end - time_start)
            training_seconds += after_task_seconds
            after_task_applied = True
            logging.info(
                'After-task update time: {}'.format(
                    format_elapsed_time(time_start, time_end)
                )
            )

        should_evaluate = (
            (int(task) + 1) % evaluation_interval == 0
            or int(task) + 1 == int(task_num)
        )
        if should_evaluate:
            evaluation_rng = (
                _capture_rng_state()
                if bool(args.get("isolate_evaluation_rng", False))
                else None
            )
            time_start = time.time()
            try:
                accy, accy_with_task, accy_task = model.incremental_test(
                    data_manager
                )
            finally:
                if evaluation_rng is not None:
                    _restore_rng_state(evaluation_rng)
            time_end = time.time()
            evaluation_seconds = float(time_end - time_start)
            logging.info(
                'Evaluation time: {}'.format(
                    format_elapsed_time(time_start, time_end)
                )
            )

            active_network = _active_network(model)
            effective_residuals = (
                int(active_network.effective_residual_count(task))
                if hasattr(active_network, 'effective_residual_count')
                else int(task + 1)
            )
            residual_blocks = (
                int(active_network.residual_block_equivalents(task))
                if hasattr(active_network, 'residual_block_equivalents')
                else None
            )
            inference_blocks = (
                int(active_network.inference_block_equivalents(task))
                if hasattr(active_network, 'inference_block_equivalents')
                else None
            )
            if bool(args.get('log_long_sequence_stats', False)):
                if bool(
                    getattr(
                        active_network, 'full_depth_sparse_composition', False
                    )
                    or getattr(
                        active_network,
                        'single_path_sparse_suffix_composition',
                        False,
                    )
                ):
                    full_allscan_blocks = int(12 * (task + 1))
                else:
                    full_allscan_blocks = int(6 * (task + 1))
                task_route_ids = list(
                    getattr(active_network, '_task_route_ids', [])
                )[: task + 1]
                task_tail_ids = list(
                    getattr(active_network, '_task_tail_ids', [])
                )[: task + 1]
                stage_record = {
                    'task': int(task),
                    'top1': float(accy['top1']),
                    'task_aware_top1': float(accy_with_task['top1']),
                    'task_prediction_top1': float(accy_task),
                    'training_seconds': training_seconds,
                    'evaluation_seconds': evaluation_seconds,
                    'effective_residuals': effective_residuals,
                    'residual_block_equivalents': residual_blocks,
                    'inference_block_equivalents': inference_blocks,
                    'full_allscan_block_equivalents': full_allscan_blocks,
                    'task_route_ids': [
                        int(value) for value in task_route_ids
                    ],
                    'task_tail_ids': [int(value) for value in task_tail_ids],
                }
                long_sequence_stats.append(stage_record)
                logging.info(
                    '[long_sequence] task=%d effective_residuals=%d/%d '
                    'residual_blocks=%s/%d',
                    task,
                    effective_residuals,
                    task + 1,
                    str(residual_blocks),
                    full_allscan_blocks,
                )
                os.makedirs(args['logfilename'], exist_ok=True)
                with open(
                    os.path.join(
                        args['logfilename'], 'long_sequence_summary.json'
                    ),
                    'w',
                    encoding='utf-8',
                ) as handle:
                    json.dump(
                        {
                            'experiment': args.get('experiment', ''),
                            'seed': int(args['seed']),
                            'stages': long_sequence_stats,
                        },
                        handle,
                        indent=2,
                        sort_keys=True,
                    )
        else:
            accy = accy_with_task = accy_task = None
            logging.info(
                'Skipped intermediate evaluation at task %d/%d '
                '(evaluation_interval=%d)',
                int(task) + 1,
                int(task_num),
                int(evaluation_interval),
            )

        if not after_task_applied:
            model.after_task()
        _save_core_snapshot(model, args, task)
        _run_single_residual_utility_cache(model, args, task=task)
        _run_postmerge_candidate_observation_cache(model, args, task=task)
        _run_streaming_residual_summary(data_manager, model, args, task=task)
        _run_online_core_prior_eval(data_manager, model, args, core_prior_stage_results, task=task)

        if should_evaluate:
            logging.info('Accuracy: {}'.format(accy['grouped']))
            if bool(args.get("log_oracle_grouped", False)):
                logging.info(
                    '[transfer_diag] Accuracy with task grouped: {}'.format(
                        accy_with_task['grouped']
                    )
                )
            curve_accy['top1'].append(accy['top1'])
            curve_accy_with_task['top1'].append(accy_with_task['top1'])
            curve_accy_task['top1'].append(accy_task)
            logging.info('(curve) top1 Acc: {}'.format(curve_accy['top1']))
            logging.info(
                '(curve) top1 Acc with task: {}'.format(
                    curve_accy_with_task['top1']
                )
            )
            logging.info(
                '(curve) top1 Acc task: {}'.format(curve_accy_task['top1'])
            )
        logging.info('='*80)

        if args['save_ckp']:
            checkpoint_interval = max(1, int(args.get('checkpoint_interval', 1)))
            save_final = bool(args.get('save_final_checkpoint', True))
            is_interval_boundary = (int(task) + 1) % checkpoint_interval == 0
            is_final_boundary = int(task) + 1 == int(task_num)
            if is_interval_boundary or (save_final and is_final_boundary):
                checkpoint_path = os.path.join(
                    args['logfilename'], "task_{}.pth".format(int(task))
                )
                rolling_checkpoint_path = _save_network_checkpoint(
                    model.network,
                    checkpoint_path,
                    previous_path=rolling_checkpoint_path,
                    keep_last_intermediate=bool(
                        args.get('checkpoint_keep_last_intermediate', False)
                    ),
                    is_final=is_final_boundary,
                )
                logging.info('Saved checkpoint: %s', checkpoint_path)


def _save_network_checkpoint(
    network,
    checkpoint_path,
    previous_path=None,
    keep_last_intermediate=False,
    is_final=False,
):
    """Save a task-boundary state and optionally retain one recovery point.

    Deletion happens only after the new ``torch.save`` succeeds.  Thus an
    interrupted long run keeps its preceding recovery checkpoint, while a
    completed run retains only the final artifact.  The legacy behavior is
    unchanged unless ``checkpoint_keep_last_intermediate`` is explicitly set.
    """
    torch.save(network.state_dict(), checkpoint_path)
    if (
        bool(keep_last_intermediate)
        and previous_path is not None
        and os.path.abspath(previous_path) != os.path.abspath(checkpoint_path)
        and os.path.isfile(previous_path)
    ):
        os.remove(previous_path)
        logging.info('Removed superseded recovery checkpoint: %s', previous_path)
    if bool(keep_last_intermediate) and not bool(is_final):
        return checkpoint_path
    return None


def _active_network(model):
    network = getattr(model, 'network', None)
    if hasattr(network, 'module'):
        return network.module
    return network


def _capture_rng_state():
    """Capture process RNGs so read-only evaluation cannot steer training."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else None
        ),
    }


def _restore_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def _save_core_snapshot(model, args, task):
    """Persist only the consolidated shared-Core LoRA interface.

    Backward-compatibility diagnostics need historical Core versions but not
    historical copies of the frozen ViT, classifier, or Residual bank.  This
    opt-in snapshot is therefore MB-scale instead of a full 350+ MB checkpoint.
    """
    if not bool(args.get("save_core_snapshots", False)):
        return
    network = _active_network(model)
    state = network.state_dict()
    core = {
        key: value.detach().cpu().clone()
        for key, value in state.items()
        if ".attn.shared_" in key
        and ".core.lora_" in key
        and key.endswith(".weight")
    }
    if not core:
        raise RuntimeError("no shared-Core LoRA parameters found for snapshot")
    output_dir = os.path.join(args["logfilename"], "core_snapshots")
    os.makedirs(output_dir, exist_ok=True)
    output = os.path.join(output_dir, "core_task_{}.pt".format(int(task)))
    torch.save(
        {
            "task": int(task),
            "shared_positions": [
                int(value)
                for value in getattr(network.image_encoder, "shared_pos", [])
            ],
            "state": core,
        },
        output,
    )
    logging.info(
        "[backward-compat] saved core snapshot task=%d tensors=%d path=%s",
        int(task),
        len(core),
        output,
    )


def _run_single_residual_utility_cache(model, args, task):
    """Optionally cache current-task, all-seen-Residual teacher utilities."""
    if not bool(args.get("single_residual_utility_cache", False)):
        return
    from tools.cache_single_residual_training_utility import (
        run_training_stage_utility_cache_hook,
    )

    py_rng_state = random.getstate()
    np_rng_state = np.random.get_state()
    torch_rng_state = torch.get_rng_state()
    cuda_rng_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        result = run_training_stage_utility_cache_hook(model, args, int(task))
    finally:
        random.setstate(py_rng_state)
        np.random.set_state(np_rng_state)
        torch.set_rng_state(torch_rng_state)
        if cuda_rng_state is not None:
            torch.cuda.set_rng_state_all(cuda_rng_state)
    if result is None:
        return
    output, summary = result
    logging.info(
        "[single-residual-utility-cache] task=%d samples=%d "
        "best_current=%.3f%% seconds=%.2f output=%s",
        int(task),
        int(summary["samples"]),
        float(summary["utility_best_is_current_task_percent"]),
        float(summary["elapsed_seconds"]),
        str(output),
    )


def _run_premerge_candidate_observation_cache(model, args, task):
    """Optionally cache current-task candidate evidence before Core merge."""
    if not bool(args.get("candidate_observation_transport_capture", False)):
        return
    from tools.cache_single_residual_training_utility import (
        run_premerge_candidate_observation_cache_hook,
    )

    py_rng_state = random.getstate()
    np_rng_state = np.random.get_state()
    torch_rng_state = torch.get_rng_state()
    cuda_rng_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        result = run_premerge_candidate_observation_cache_hook(
            model, args, int(task)
        )
    finally:
        random.setstate(py_rng_state)
        np.random.set_state(np_rng_state)
        torch.set_rng_state(torch_rng_state)
        if cuda_rng_state is not None:
            torch.cuda.set_rng_state_all(cuda_rng_state)
    if result is None:
        return
    output, summary = result
    logging.info(
        "[candidate-observation-premerge] task=%d samples=%d dim=%d "
        "seconds=%.2f output=%s",
        int(task),
        int(summary["samples"]),
        int(summary["candidate_dimension"]),
        float(summary["elapsed_seconds"]),
        str(output),
    )


def _run_postmerge_candidate_observation_cache(model, args, task):
    """Optionally cache the matched bounded anchors after Core merge."""
    if not bool(args.get("candidate_observation_transport_capture", False)):
        return
    from tools.cache_single_residual_training_utility import (
        run_postmerge_candidate_observation_cache_hook,
    )

    py_rng_state = random.getstate()
    np_rng_state = np.random.get_state()
    torch_rng_state = torch.get_rng_state()
    cuda_rng_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        result = run_postmerge_candidate_observation_cache_hook(
            model, args, int(task)
        )
    finally:
        random.setstate(py_rng_state)
        np.random.set_state(np_rng_state)
        torch.set_rng_state(torch_rng_state)
        if cuda_rng_state is not None:
            torch.cuda.set_rng_state_all(cuda_rng_state)
    if result is None:
        return
    output, summary = result
    logging.info(
        "[candidate-observation-postmerge] task=%d samples=%d anchors=%d "
        "reused_utility=%s seconds=%.2f output=%s",
        int(task),
        int(summary["samples"]),
        int(summary["residuals_evaluated"]),
        bool(summary["reused_utility_cache"]),
        float(summary["elapsed_seconds"]),
        str(output),
    )


def _run_streaming_residual_summary(data_manager, model, args, task):
    """Optionally persist only current-task fixed-dimensional safety evidence."""
    if not bool(args.get('streaming_residual_summary', False)):
        return
    from tools.streaming_observed_candidate_summary import (
        run_training_stage_summary_hook,
    )

    result = run_training_stage_summary_hook(
        data_manager, model, args, stage_id=int(task)
    )
    if result is None:
        return
    output, metadata = result
    logging.info(
        '[streaming_summary] task=%d samples=%d dim=%d match=%.3f%% '
        'bytes=%d seconds=%.2f output=%s',
        int(task),
        int(metadata['sample_count']),
        int(metadata['feature_dimension']),
        float(metadata['candidate_match_on_current_task']),
        int(metadata['tensor_bytes']),
        float(metadata['elapsed_seconds']),
        str(output),
    )


def _run_online_core_prior_eval(data_manager, model, args, stage_results, task):
    if not bool(args.get("online_core_prior_eval", False)):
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

    # Temperature and prior-weight calibration are inference-only.  Keep the
    # temperature used to fit the angular CA head unchanged, then optionally
    # override the two values only while collecting the online evaluation.
    # This makes a transferred calibration setting reproducible at every task
    # boundary without changing training or the saved checkpoint.
    eval_tau = args.get("online_core_ca_head_temperature_override")
    eval_beta = args.get("online_core_ca_prior_beta_override")
    original_ca_tau = getattr(
        network_obj, "classifier_alignment_head_temperature", None
    )
    original_ca_beta = getattr(
        network_obj, "classifier_alignment_prior_beta", None
    )
    if eval_tau is not None:
        network_obj.classifier_alignment_head_temperature = float(eval_tau)
    if eval_beta is not None:
        network_obj.classifier_alignment_prior_beta = float(eval_beta)

    time_start = time.time()
    try:
        ranges = task_ranges(args, task_num)
        wants_core_ca = bool(
            getattr(network_obj, "classifier_alignment_enabled", False)
            and getattr(network_obj, "classifier_alignment_output_mode", "")
            == "core_task_prior"
            and bool(network_obj.classifier_alignment_ready.item())
        )
        collected = collect_core_and_allscan(
            model,
            data_manager,
            args,
            task_num,
            return_classifier_alignment=wants_core_ca,
        )
        core_logits, allscan_logits, targets = collected[:3]
        aligned_logits = collected[3] if wants_core_ca else None
        stage = evaluate_stage(
            core_logits,
            allscan_logits,
            targets,
            ranges,
            classifier_alignment_logits=aligned_logits,
        )
    finally:
        if eval_tau is not None:
            network_obj.classifier_alignment_head_temperature = original_ca_tau
        if eval_beta is not None:
            network_obj.classifier_alignment_prior_beta = original_ca_beta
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
    if "core_ca_prior" in stage["baselines"]:
        core_ca = stage["baselines"]["core_ca_prior"]
        core_ca_summary = summary["baselines"]["core_ca_prior"]
        logging.info(
            "[core_ca] task=%d/%s acc=%.2f FAA=%.2f AAA=%.2f "
            "delta_FAA_vs_allscan=%+.2f delta_AAA_vs_allscan=%+.2f",
            task_num,
            args.get("max_tasks", "?"),
            core_ca["acc_all"],
            core_ca_summary["FAA"],
            core_ca_summary["AAA"],
            core_ca_summary["FAA"] - summary["baselines"]["allscan"]["FAA"],
            core_ca_summary["AAA"] - summary["baselines"]["allscan"]["AAA"],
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
        "core_ca_eval_override": {
            "head_temperature": (
                float(eval_tau) if eval_tau is not None else None
            ),
            "prior_beta": float(eval_beta) if eval_beta is not None else None,
        },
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
