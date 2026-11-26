"""Continual trainer for FARAD.

This is intentionally independent from ECR-LoRA: the pretrained ViT is frozen,
there is no evolving Core, no task Residual suffix, and no ECR auxiliary loss.
The only learned continual state is an append-only atom dictionary plus frozen
per-task blocks of a global cosine classifier.
"""

from __future__ import annotations

import json
import logging
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from methods.base import BaseLearner
from models.net_farad import FARADNet


def _task_ids(class_ids, init_cls, increment):
    class_ids = torch.as_tensor(class_ids, dtype=torch.long, device=class_ids.device)
    output = torch.zeros_like(class_ids)
    later = class_ids >= int(init_cls)
    output[later] = 1 + torch.div(
        class_ids[later] - int(init_cls),
        int(increment),
        rounding_mode="floor",
    )
    return output


@torch.no_grad()
def _spherical_kmeans(features, clusters, iterations=25, seed=1729):
    features = F.normalize(torch.as_tensor(features).float(), dim=-1)
    clusters = int(clusters)
    if features.ndim != 2 or int(features.size(0)) < clusters:
        raise ValueError("spherical k-means needs at least one sample per cluster")
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    first = int(torch.randint(features.size(0), (1,), generator=generator).item())
    chosen = [first]
    minimum = 1.0 - features @ features[first]
    while len(chosen) < clusters:
        probability = minimum.clamp_min(1.0e-8).cpu()
        next_index = int(torch.multinomial(probability, 1, generator=generator).item())
        if next_index in chosen:
            next_index = int(minimum.argmax().item())
        chosen.append(next_index)
        minimum = torch.minimum(minimum, 1.0 - features @ features[next_index])
    centers = features[torch.tensor(chosen, device=features.device)].clone()
    for _ in range(int(iterations)):
        assignment = (features @ centers.transpose(0, 1)).argmax(dim=1)
        updated = []
        for cluster_id in range(clusters):
            rows = assignment == cluster_id
            if bool(rows.any().item()):
                center = features[rows].mean(dim=0)
            else:
                center = features[int(minimum.argmax().item())]
            updated.append(F.normalize(center, dim=0))
        new_centers = torch.stack(updated, dim=0)
        if torch.allclose(new_centers, centers, atol=1.0e-5, rtol=1.0e-5):
            centers = new_centers
            break
        centers = new_centers
    return centers


class FARAD(BaseLearner):
    """Forward-compatible adaptive residual atom dictionary learner."""

    def __init__(self, args):
        super().__init__(args)
        self.topk = 1
        self.network = FARADNet(args)
        self.projection_enabled = bool(args.get("farad_projection_enabled", True))
        self.projection_margin = float(args.get("farad_projection_margin", 0.1))
        self.projection_rounds = int(args.get("farad_projection_rounds", 3))
        self.projection_max_anchors = int(args.get("farad_projection_max_anchors", 256))
        self.warmup_ratio = float(args.get("farad_warmup_ratio", 0.2))
        self.anchors_per_class = int(args.get("farad_anchors_per_class", 8))
        self.adaptive_pruning = bool(args.get("farad_adaptive_pruning", False))
        self.pruning_energy = float(args.get("farad_pruning_energy", 0.95))
        self.pruning_max_drop = float(args.get("farad_pruning_max_drop", 0.3))
        self.query_kmeans_iterations = int(args.get("farad_kmeans_iterations", 25))
        self.query_loader_batch_size = int(args.get("farad_query_batch_size", self.batch_size))
        self.last_projection_violation = 0.0
        self.last_append_stats = {"retention": 1.0, "future_intrusion": 0.0, "count": 0}
        self.last_pruning_stats = {}
        self.last_routing_metrics = {}
        self.stage_records = []
        self._historical_contract_count = 0

    def before_task(self, data_manager):
        super().before_task(data_manager)
        # BaseLearner's legacy evaluator expects this attribute.  ImageNet-R
        # uses equal increments, while the custom task-aware path below still
        # handles a potentially different initial class count.
        self.class_num = int(self.increment)

    def _active_network(self):
        return self.network.module if isinstance(self.network, torch.nn.DataParallel) else self.network

    def _current_dataset(self, data_manager, mode="test"):
        return data_manager.get_dataset(
            np.arange(self.known_classes, self.total_classes),
            source="train",
            mode=mode,
        )

    def _loader(self, dataset, shuffle=False, batch_size=None):
        return DataLoader(
            dataset,
            batch_size=self.batch_size if batch_size is None else int(batch_size),
            shuffle=bool(shuffle),
            num_workers=self.num_workers,
            persistent_workers=(self.persistent_workers and self.num_workers > 0),
        )

    @torch.no_grad()
    def _collect_queries(self, loader):
        network = self._active_network()
        network.to(self.device)
        network.eval()
        queries, targets = [], []
        for _, inputs, labels in loader:
            inputs = inputs.to(self.device, non_blocking=True)
            queries.append(network.backbone.extract_query(inputs).cpu())
            targets.append(labels.cpu())
        return torch.cat(queries, dim=0), torch.cat(targets, dim=0)

    def incremental_train(self, data_manager):
        train_dataset = self._current_dataset(data_manager, mode="train")
        stable_dataset = self._current_dataset(data_manager, mode="test")
        self.train_loader = self._loader(train_dataset, shuffle=True)
        stable_loader = self._loader(
            stable_dataset,
            shuffle=False,
            batch_size=self.query_loader_batch_size,
        )
        logging.info(
            "FARAD task %d learning on class %d-%d",
            self.cur_task,
            self.known_classes,
            self.total_classes,
        )

        queries, _ = self._collect_queries(stable_loader)
        keys = _spherical_kmeans(
            queries,
            self._active_network().atoms_per_task,
            iterations=self.query_kmeans_iterations,
            seed=int(self.args["seed"]) * 1009 + int(self.cur_task),
        )
        network = self._active_network()
        self._historical_contract_count = int(network.contracts.size.item())
        network.begin_task(keys.to(self.device))
        if self.projection_enabled and self.cur_task > 0:
            self.last_projection_violation = network.backbone.project_new_keys_(
                margin=self.projection_margin,
                rounds=max(8, self.projection_rounds),
                max_anchors=None,
            )
        self.last_append_stats = network.backbone.support_retention()
        logging.info(
            "[farad][append] atoms=%d active=%d historical_contracts=%d "
            "retention=%.4f intrusion=%.4f violation=%.6g",
            network.total_atom_count(),
            network.active_atom_count(),
            int(network.contracts.size.item()),
            self.last_append_stats["retention"],
            self.last_append_stats["future_intrusion"],
            self.last_projection_violation,
        )

        self._train(self.train_loader)
        self._replace_current_classifier(stable_loader)
        if self.adaptive_pruning and self.cur_task > 0:
            self._adaptive_prune(stable_loader)
            self._replace_current_classifier(stable_loader)
        self.last_append_stats = network.backbone.support_retention(
            contract_limit=self._historical_contract_count,
        )
        logging.info(
            "[farad][append-final] task=%d historical_contracts=%d "
            "retention=%.4f intrusion=%.4f violation=%.6g",
            self.cur_task,
            self._historical_contract_count,
            self.last_append_stats["retention"],
            self.last_append_stats["future_intrusion"],
            self.last_projection_violation,
        )
        self._update_contracts(stable_loader)

    def freeze_network(self):
        self._active_network().freeze_for_current_task()

    def _train_function(self, train_loader, optimizer, scheduler):
        network = self.network
        warmup_epochs = int(round(float(self.epochs) * self.warmup_ratio))
        for epoch in range(self.epochs):
            network.train()
            loss_sum = 0.0
            correct = 0
            samples = 0
            force_new = epoch < warmup_epochs
            for _, inputs, targets in train_loader:
                inputs = inputs.to(self.device, non_blocking=True)
                targets = targets.to(self.device, non_blocking=True)
                output = network(inputs, force_new=force_new)
                loss = F.cross_entropy(output["logits"], targets)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                if self.projection_enabled and self.cur_task > 0:
                    active_network = self._active_network()
                    self.last_projection_violation = (
                        active_network.backbone.project_new_keys_(
                            margin=self.projection_margin,
                            rounds=self.projection_rounds,
                            max_anchors=self.projection_max_anchors,
                        )
                    )
                else:
                    self._active_network().backbone.project_new_keys_to_unit_ball_()
                loss_sum += float(loss.item()) * int(targets.size(0))
                correct += int((output["logits"].argmax(dim=1) == targets).sum().item())
                samples += int(targets.size(0))
            if self.projection_enabled and self.cur_task > 0:
                active_network = self._active_network()
                self.last_projection_violation = active_network.backbone.project_new_keys_(
                    margin=self.projection_margin,
                    rounds=max(8, self.projection_rounds),
                    max_anchors=None,
                )
            else:
                self._active_network().backbone.project_new_keys_to_unit_ball_()
            if scheduler is not None:
                scheduler.step()
            logging.info(
                "[farad][train] task=%d epoch=%d/%d force_new=%s loss=%.5f acc=%.2f "
                "violation=%.6g",
                self.cur_task,
                epoch + 1,
                self.epochs,
                force_new,
                loss_sum / max(1, samples),
                100.0 * correct / max(1, samples),
                self.last_projection_violation,
            )

    @torch.no_grad()
    def _collect_current_outputs(self, loader):
        network = self._active_network()
        network.eval()
        features, queries, targets, scores = [], [], [], []
        selected, weights = [], []
        for _, inputs, labels in loader:
            inputs = inputs.to(self.device, non_blocking=True)
            output = network(inputs, force_new=False)
            features.append(output["features"].cpu())
            queries.append(output["query"].cpu())
            targets.append(labels.cpu())
            scores.append(output["scores"].cpu())
            selected.append(output["selected"].cpu())
            weights.append(output["weights"].cpu())
        return {
            "features": torch.cat(features),
            "queries": torch.cat(queries),
            "targets": torch.cat(targets),
            "scores": torch.cat(scores),
            "selected": torch.cat(selected),
            "weights": torch.cat(weights),
        }

    @torch.no_grad()
    def _replace_current_classifier(self, loader):
        payload = self._collect_current_outputs(loader)
        prototypes = []
        for class_id in range(self.known_classes, self.total_classes):
            rows = payload["targets"] == int(class_id)
            prototypes.append(F.normalize(payload["features"][rows].mean(dim=0), dim=0))
        self._active_network().initialize_current_classifier(torch.stack(prototypes))
        return payload

    @torch.no_grad()
    def _current_accuracy(self, loader):
        network = self._active_network()
        network.eval()
        correct = total = 0
        for _, inputs, targets in loader:
            inputs = inputs.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)
            logits = network.interface(inputs)
            correct += int((logits.argmax(dim=1) == targets).sum().item())
            total += int(targets.numel())
        return 100.0 * correct / max(1, total)

    @torch.no_grad()
    def _adaptive_prune(self, loader):
        network = self._active_network()
        payload = self._collect_current_outputs(loader)
        mean_alpha2 = torch.zeros(network.total_atom_count())
        counts = torch.zeros(network.total_atom_count())
        for row_ids, row_weights in zip(payload["selected"], payload["weights"]):
            mean_alpha2.scatter_add_(0, row_ids, row_weights.square())
            counts.scatter_add_(0, row_ids, torch.ones_like(row_weights))
        mean_alpha2 = mean_alpha2 / max(1, int(payload["targets"].numel()))
        contribution = {}
        for atom_id in network.backbone.new_atom_ids:
            atom = network.atom_bank.atoms[int(atom_id)]
            operator_energy = (
                atom.lora_A.detach().float().square().sum(dim=-1)
                * atom.lora_B.detach().float().square().sum(dim=-1)
            ).sum()
            contribution[int(atom_id)] = float(mean_alpha2[int(atom_id)] * operator_energy.cpu())
        ranked = sorted(contribution, key=lambda atom_id: (-contribution[atom_id], atom_id))
        total_energy = sum(contribution.values())
        keep = []
        cumulative = 0.0
        for atom_id in ranked:
            keep.append(atom_id)
            cumulative += contribution[atom_id]
            if total_energy <= 0.0 or cumulative >= self.pruning_energy * total_energy:
                break
        keep = keep or ranked[:1]
        remove = [atom_id for atom_id in ranked if atom_id not in keep]
        before = self._current_accuracy(loader)
        network.deactivate_atoms(remove)
        after = self._current_accuracy(loader)
        restored = []
        if before - after > self.pruning_max_drop:
            for atom_id in remove:
                network.activate_atoms([atom_id])
                restored.append(atom_id)
                after = self._current_accuracy(loader)
                if before - after <= self.pruning_max_drop:
                    break
        self.last_pruning_stats = {
            "before_accuracy": float(before),
            "after_accuracy": float(after),
            "kept": [int(value) for value in keep],
            "removed": [int(value) for value in remove if value not in restored],
            "restored": [int(value) for value in restored],
            "contribution": {str(key): value for key, value in contribution.items()},
        }
        logging.info("[farad][prune] %s", json.dumps(self.last_pruning_stats, sort_keys=True))

    @torch.no_grad()
    def _update_contracts(self, loader):
        network = self._active_network()
        payload = self._collect_current_outputs(loader)
        for class_id in range(self.known_classes, self.total_classes):
            rows = payload["targets"] == int(class_id)
            network.backbone.add_class_contract(
                payload["queries"][rows],
                payload["scores"][rows],
                class_id=class_id,
                anchors_per_class=self.anchors_per_class,
            )
        network.freeze_current_task()
        logging.info(
            "[farad][contract] task=%d contracts=%d active_atoms=%d total_atoms=%d",
            self.cur_task,
            int(network.contracts.size.item()),
            network.active_atom_count(),
            network.total_atom_count(),
        )

    def _test(self, test_loader):
        network = self._active_network()
        network.eval()
        network.backbone.reset_forward_counters()
        y_pred, y_true, y_pred_with_task = [], [], []
        y_task_pred, y_task_true = [], []
        owner_hits = []
        selected_count = []
        if torch.cuda.is_available() and str(self.device).startswith("cuda"):
            torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        for _, inputs, targets in test_loader:
            inputs = inputs.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)
            with torch.no_grad():
                output = network(inputs, force_new=False)
            logits = output["logits"]
            predictions = logits.argmax(dim=1)
            true_tasks = _task_ids(targets, self.init_cls, self.increment)
            predicted_tasks = _task_ids(predictions, self.init_cls, self.increment)
            aware = torch.empty_like(targets)
            for task_id in true_tasks.unique(sorted=True).tolist():
                if int(task_id) == 0:
                    start, end = 0, self.init_cls
                else:
                    start = self.init_cls + (int(task_id) - 1) * self.increment
                    end = start + self.increment
                rows = true_tasks == int(task_id)
                aware[rows] = logits[rows, start:end].argmax(dim=1) + start
            owner_hits.append(network.backbone.owner_support(output["selected"], true_tasks).cpu())
            selected_count.append(torch.full((targets.size(0),), output["selected"].size(1)))
            y_pred.append(predictions.cpu().numpy())
            y_true.append(targets.cpu().numpy())
            y_pred_with_task.append(aware.cpu().numpy())
            y_task_pred.append(predicted_tasks.cpu())
            y_task_true.append(true_tasks.cpu())
        if torch.cuda.is_available() and str(self.device).startswith("cuda"):
            torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - started
        sample_count = sum(len(values) for values in y_true)
        self.last_routing_metrics = {
            "owner_support_coverage": float(torch.cat(owner_hits).float().mean().item()),
            "mean_active_atoms_per_sample": float(torch.cat(selected_count).float().mean().item()),
            "active_atom_count": int(network.active_atom_count()),
            "total_atom_count": int(network.total_atom_count()),
            "suffix_forward_calls": int(network.backbone.suffix_forward_calls),
            "batches": int(len(test_loader)),
            "seconds": float(elapsed),
            "milliseconds_per_sample": float(1000.0 * elapsed / max(1, sample_count)),
        }
        logging.info("[farad][eval] %s", json.dumps(self.last_routing_metrics, sort_keys=True))
        return (
            np.concatenate(y_pred),
            np.concatenate(y_pred_with_task),
            np.concatenate(y_true),
            torch.cat(y_task_pred),
            torch.cat(y_task_true),
        )

    def incremental_test(self, data_manager):
        result = super().incremental_test(data_manager)
        accy, task_aware, task_prediction = result
        record = {
            "task": int(self.cur_task),
            "faa": float(accy["top1"]),
            "task_aware": float(task_aware["top1"]),
            "task_prediction": float(task_prediction),
            "projection_enabled": bool(self.projection_enabled),
            "projection_violation": float(self.last_projection_violation),
            "append_support": dict(self.last_append_stats),
            "pruning": dict(self.last_pruning_stats),
            "routing": dict(self.last_routing_metrics),
        }
        self.stage_records.append(record)
        output_dir = self.args.get("logfilename", None)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            with open(
                os.path.join(output_dir, "farad_stage_summary.json"),
                "w",
                encoding="utf-8",
            ) as handle:
                json.dump(
                    {
                        "method": "farad",
                        "seed": int(self.args["seed"]),
                        "stages": self.stage_records,
                    },
                    handle,
                    indent=2,
                    sort_keys=True,
                )
        return result

    def after_task(self):
        self._active_network().freeze_current_task()
        super().after_task()
