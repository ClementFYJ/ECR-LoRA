import random
import sys
import logging
import copy
import torch
from utils import factory
from utils.data_manager import DataManager
from utils.toolkit import count_parameters
import os
import numpy as np
import time
import json
from pathlib import Path

def train(args):
    seed_list = copy.deepcopy(args["seed"])
    device = copy.deepcopy(args["device"])

    for seed in seed_list:
        args["seed"] = seed
        args["device"] = device
        _train(args)


def _train(args):
    result_dir = Path(args["result_dir"]) if args.get("result_dir") else None
    if result_dir:
        result_dir.mkdir(parents=True, exist_ok=True)

    init_cls = 0 if args ["init_cls"] == args["increment"] else args["init_cls"]
    logs_name = "logs/{}/{}/{}/{}".format(args["model_name"],args["dataset"], init_cls, args['increment'])
    
    os.makedirs(logs_name, exist_ok=True)

    logfilename = "logs/{}/{}/{}/{}/{}_{}_{}".format(
        args["model_name"],
        args["dataset"],
        init_cls,
        args["increment"],
        args["prefix"],
        args["seed"],
        args["backbone_type"],
    )
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(filename)s] => %(message)s",
        handlers=[
            logging.FileHandler(filename=logfilename + ".log"),
            logging.StreamHandler(sys.stdout),
        ],
    )

    _set_random(args["seed"])
    _set_device(args)
    print_args(args)

    data_manager = DataManager(
        args["dataset"],
        args["shuffle"],
        args["seed"],
        args["init_cls"],
        args["increment"],
        args,
    )
    
    args["nb_classes"] = data_manager.nb_classes # update args
    args["nb_tasks"] = data_manager.nb_tasks
    model = factory.get_model(args["model_name"], args)

    cnn_curve, nme_curve = {"top1": [], "top5": []}, {"top1": [], "top5": []}
    core_prior_stages = []
    cnn_matrix, nme_matrix = [], []
    start_time = time.time()

    for task in range(data_manager.nb_tasks):
        logging.info("All params: {}".format(count_parameters(model._network)))
        logging.info(
            "Trainable params: {}".format(count_parameters(model._network, True))
        )
        model.incremental_train(data_manager)
        cnn_accy, nme_accy = model.eval_task()
        _run_core_prior(model, args, core_prior_stages, task)
        model.after_task()
        if task == data_manager.nb_tasks - 1 and result_dir:
            backbone = model._network.backbone
            torch.save({
                "network": model._network.state_dict(),
                "adapter_list": [[module.state_dict() for module in adapters] for adapters in backbone.adapter_list],
                "block_weight_list": [weight.detach().cpu() for weight in backbone.block_weight_list],
            }, result_dir / "final.pth")

        if nme_accy is not None:
            logging.info("CNN: {}".format(cnn_accy["grouped"]))
            logging.info("NME: {}".format(nme_accy["grouped"]))

            cnn_keys = [key for key in cnn_accy["grouped"].keys() if '-' in key]    
            cnn_values = [cnn_accy["grouped"][key] for key in cnn_keys]
            cnn_matrix.append(cnn_values)

            nme_keys = [key for key in nme_accy["grouped"].keys() if '-' in key]
            nme_values = [nme_accy["grouped"][key] for key in nme_keys]
            nme_matrix.append(nme_values)

            cnn_curve["top1"].append(cnn_accy["top1"])
            cnn_curve["top5"].append(cnn_accy["top5"])

            nme_curve["top1"].append(nme_accy["top1"])
            nme_curve["top5"].append(nme_accy["top5"])

            logging.info("CNN top1 curve: {}".format(cnn_curve["top1"]))
            logging.info("CNN top5 curve: {}".format(cnn_curve["top5"]))
            logging.info("NME top1 curve: {}".format(nme_curve["top1"]))
            logging.info("NME top5 curve: {}\n".format(nme_curve["top5"]))

            print('Average Accuracy (CNN):', sum(cnn_curve["top1"])/len(cnn_curve["top1"]))
            print('Average Accuracy (NME):', sum(nme_curve["top1"])/len(nme_curve["top1"]))

            logging.info("Average Accuracy (CNN): {}".format(sum(cnn_curve["top1"])/len(cnn_curve["top1"])))
            logging.info("Average Accuracy (NME): {}".format(sum(nme_curve["top1"])/len(nme_curve["top1"])))
        else:
            logging.info("No NME accuracy.")
            logging.info("CNN: {}".format(cnn_accy["grouped"]))

            cnn_keys = [key for key in cnn_accy["grouped"].keys() if '-' in key]
            cnn_values = [cnn_accy["grouped"][key] for key in cnn_keys]
            cnn_matrix.append(cnn_values)

            cnn_curve["top1"].append(cnn_accy["top1"])
            cnn_curve["top5"].append(cnn_accy["top5"])

            logging.info("CNN top1 curve: {}".format(cnn_curve["top1"]))
            logging.info("CNN top5 curve: {}\n".format(cnn_curve["top5"]))

            print('Average Accuracy (CNN):', sum(cnn_curve["top1"])/len(cnn_curve["top1"]))
            logging.info("Average Accuracy (CNN): {} \n".format(sum(cnn_curve["top1"])/len(cnn_curve["top1"])))
        if result_dir:
            payload = {
                "task": task,
                "num_tasks": data_manager.nb_tasks,
                "seed": args["seed"],
                "dataset": args["dataset"],
                "class_order": data_manager._class_order,
                "top1_curve": cnn_curve["top1"],
                "ALast_percent": cnn_curve["top1"][-1],
                "AAvg_percent": sum(cnn_curve["top1"]) / len(cnn_curve["top1"]),
                "args": json.loads(json.dumps(args, default=str)),
            }
            target = result_dir / f"task{task}.json"
            temporary = target.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(payload, indent=2) + "\n")
            temporary.replace(target)
    end_time = time.time()
    total_time = end_time - start_time
    if result_dir:
        summary = {
            "status": "complete",
            "method": "CL-LoRA",
            "dataset": args["dataset"],
            "sessions": data_manager.nb_tasks,
            "seed": args["seed"],
            "ALast_percent": cnn_curve["top1"][-1],
            "AAvg_percent": sum(cnn_curve["top1"]) / len(cnn_curve["top1"]),
            "top1_curve": cnn_curve["top1"],
            "elapsed_seconds": total_time,
        }
        target = result_dir / "summary.json"
        temporary = target.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(summary, indent=2) + "\n")
        temporary.replace(target)
    # print ('--+--+---+---+---total time is --+--+---+---+---')
    # print (total_time)

    if 'print_forget' in args.keys() and args['print_forget'] is True:
        if len(cnn_matrix) > 0:
            np_acctable = np.zeros([task + 1, task + 1])
            for idxx, line in enumerate(cnn_matrix):
                idxy = len(line)
                np_acctable[idxx, :idxy] = np.array(line)
            np_acctable = np_acctable.T
            forgetting = np.mean((np.max(np_acctable, axis=1) - np_acctable[:, task])[:task])
            print('Accuracy Matrix (CNN):')
            print(np_acctable)
            logging.info('Forgetting (CNN): {}'.format(forgetting))
        if len(nme_matrix) > 0:
            np_acctable = np.zeros([task + 1, task + 1])
            for idxx, line in enumerate(nme_matrix):
                idxy = len(line)
                np_acctable[idxx, :idxy] = np.array(line)
            np_acctable = np_acctable.T
            forgetting = np.mean((np.max(np_acctable, axis=1) - np_acctable[:, task])[:task])
            print('Accuracy Matrix (NME):')
            print(np_acctable)
        logging.info('Forgetting (NME): {}'.format(forgetting))


def _set_device(args):
    device_type = args["device"]
    gpus = []

    for device in device_type:
        if device == -1:
            device = torch.device("cpu")
        else:
            device = torch.device("cuda:{}".format(device))

        gpus.append(device)

    args["device"] = gpus


def _set_random(seed=1):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def print_args(args):
    for key, value in args.items():
        logging.info("{}: {}".format(key, value))


def _run_core_prior(model, args, stages, task):
    """Evaluate ECR-LoRA's core-prior formulas on the official CL-LoRA model."""
    from tools.inference_utils import task_ranges
    from tools.online_inference import evaluate_stage, summarize
    net = model._network
    net.eval()
    py_state, np_state, torch_state = random.getstate(), np.random.get_state(), torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all()
    core_all, scan_all, tgt_all = [], [], []
    with torch.no_grad():
        for _, inputs, targets in model.test_loader:
            inputs = inputs.to(model._device)
            scan_all.append(net.forward(inputs, test=True)["logits"].float().cpu())
            core = net.backbone.forward_core(inputs).repeat(1, task + 1)
            core_all.append(net.fc.forward_diagonal(core, cur_task=model._cur_task, alpha=net.alpha, init_cls=net.init_cls,
                                                    inc=net.inc, use_init_ptm=False, beta=net.beta)["logits"].float().cpu())
            tgt_all.append(targets.long())
    random.setstate(py_state); np.random.set_state(np_state); torch.set_rng_state(torch_state); torch.cuda.set_rng_state_all(cuda_state)
    cp_args = dict(init_cls=args["init_cls"], increment=args["increment"])
    stage = evaluate_stage(torch.cat(core_all), torch.cat(scan_all), torch.cat(tgt_all), task_ranges(cp_args, task + 1))
    stages.append(stage)
    summary = summarize(stages)
    entropy = next(r for r in stage["formulas"] if r["name"] == "entropy_core_prior_beta_4")
    logging.info("[core_prior] task=%d allscan=%.2f core_only=%.2f oracle=%.2f entropy_prior=%.2f", task + 1,
                 stage["baselines"]["allscan"]["acc_all"], stage["baselines"]["core_only"]["acc_all"],
                 stage["baselines"]["oracle_task_specific"]["acc_all"], entropy["acc_all"])
    out = Path(args["result_dir"]); out.mkdir(parents=True, exist_ok=True)
    (out / "core_prior.json").write_text(json.dumps(dict(seed=int(args["seed"]), summary=summary, stage_results=stages), indent=2))
