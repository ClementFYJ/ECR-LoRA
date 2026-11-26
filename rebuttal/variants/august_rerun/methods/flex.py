"""Continual learner for task-free Functional LoRA Experts (FLEX).

FLEX is deliberately not an ECR/FARAD variant: there is no evolving Core,
task-indexed Residual, external routing key, or exact support contract.  The
frozen prefix defines a stable interface and LoRA-A directions jointly provide
the gate and the executed low-rank function.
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
from models.net_flex import FLEXNet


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
    clusters = min(int(clusters), int(features.size(0)))
    if features.ndim != 2 or clusters <= 0:
        raise ValueError("spherical k-means needs a non-empty feature matrix")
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
            center = features[rows].mean(dim=0) if bool(rows.any()) else features[0]
            updated.append(F.normalize(center, dim=0))
        new_centers = torch.stack(updated)
        if torch.allclose(new_centers, centers, atol=1.0e-5, rtol=1.0e-5):
            centers = new_centers
            break
        centers = new_centers
    return centers


class FLEX(BaseLearner):
    def __init__(self, args):
        super().__init__(args)
        self.topk = 1
        self.network = FLEXNet(args)
        self.plastic_slots = int(args.get("flex_plastic_slots", 2))
        self.plastic_warmup_ratio = float(args.get("flex_plastic_warmup_ratio", 0.5))
        self.dense_warmup = bool(args.get("flex_dense_warmup", False))
        self.responsibility_weight = float(args.get("flex_responsibility_weight", 0.0))
        self.responsibility_budget = float(args.get("flex_responsibility_budget", 0.25))
        self.anchor_batch_size = int(args.get("flex_anchor_batch_size", 256))
        self.anchors_per_class = int(args.get("flex_anchors_per_class", 8))
        self.kmeans_iterations = int(args.get("flex_kmeans_iterations", 25))
        self.support_quantile = float(args.get("flex_support_quantile", 0.10))
        self.ownership_weight = float(args.get("flex_ownership_weight", 0.0))
        self.ownership_margin = float(args.get("flex_ownership_margin", 2.0e-4))
        self.ownership_temperature = float(
            args.get("flex_ownership_temperature", 1.0e-3)
        )
        self.ownership_target_recall = float(
            args.get("flex_ownership_target_recall", 0.95)
        )
        self.novelty_birth = bool(args.get("flex_novelty_birth", False))
        self.novelty_min_fraction = float(args.get("flex_novelty_min_fraction", 0.10))
        self.adaptive_pruning = bool(args.get("flex_adaptive_pruning", True))
        self.pruning_max_drop = float(args.get("flex_pruning_max_drop", 0.3))
        self.pruning_max_loss = float(args.get("flex_pruning_max_loss", 0.02))
        self.query_batch_size = int(args.get("flex_query_batch_size", self.batch_size))
        self._historical_anchors = []
        self.last_pruning_stats = {}
        self.last_training_stats = {}
        self.last_routing_metrics = {}
        self.stage_records = []

    def before_task(self, data_manager):
        super().before_task(data_manager)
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
    def _collect_routing_features(self, loader):
        network = self._active_network().to(self.device).eval()
        features, targets = [], []
        for _, inputs, labels in loader:
            raw = network.backbone.extract_routing_feature(
                inputs.to(self.device, non_blocking=True)
            )
            stable = F.normalize(F.layer_norm(raw, (raw.size(-1),)), dim=-1)
            features.append(stable.cpu())
            targets.append(labels.cpu())
        return torch.cat(features), torch.cat(targets)

    def incremental_train(self, data_manager):
        train_dataset = self._current_dataset(data_manager, mode="train")
        stable_dataset = self._current_dataset(data_manager, mode="test")
        self.train_loader = self._loader(train_dataset, shuffle=True)
        stable_loader = self._loader(
            stable_dataset,
            shuffle=False,
            batch_size=self.query_batch_size,
        )
        routing_features, routing_targets = self._collect_routing_features(stable_loader)
        birth_features = routing_features
        novelty_fraction = 1.0
        if self.cur_task > 0 and self.novelty_birth:
            # Ask the existing task-free dictionary which current samples it
            # already explains. New capacity is born only around unexplained
            # functional regions, not once per task by construction.
            payload = self._replace_current_classifier(stable_loader)
            features = F.normalize(payload["features"], dim=-1)
            weight = F.normalize(
                self._active_network().classifier_blocks[-1].weight.detach().cpu(),
                dim=-1,
            )
            logits = self._active_network().logit_scale * features @ weight.transpose(0, 1)
            local_targets = payload["targets"] - int(self.known_classes)
            losses = F.cross_entropy(logits, local_targets, reduction="none")
            errors = logits.argmax(dim=1) != local_targets
            minimum = max(1, int(round(self.novelty_min_fraction * losses.numel())))
            if int(errors.sum()) < minimum:
                hard = torch.zeros_like(errors)
                hard[losses.topk(minimum).indices] = True
            else:
                hard = errors
            birth_features = routing_features[hard]
            novelty_fraction = float(hard.float().mean())
            logging.info(
                "[flex][functional-birth] stage=%d unexplained=%d/%d (%.2f%%)",
                self.cur_task,
                int(hard.sum()),
                int(hard.numel()),
                100.0 * novelty_fraction,
            )
        provisional_count = min(
            int(self._active_network().provisional_count),
            max(1, int(np.ceil(self._active_network().provisional_count * novelty_fraction))),
            int(birth_features.size(0)),
        )
        centers = _spherical_kmeans(
            birth_features,
            provisional_count,
            iterations=self.kmeans_iterations,
            seed=int(self.args["seed"]) * 1009 + int(self.cur_task),
        )
        similarity = F.normalize(birth_features, dim=-1) @ centers.transpose(0, 1)
        assignment = similarity.argmax(dim=1)
        support_thresholds = []
        for cluster_id in range(centers.size(0)):
            rows = assignment == int(cluster_id)
            values = similarity[rows, cluster_id]
            support_thresholds.append(
                torch.quantile(values, self.support_quantile)
                if values.numel()
                else similarity[:, cluster_id].min()
            )
        support_thresholds = torch.stack(support_thresholds)
        if self._active_network().expert_bank.gate_mode == "owned_function":
            # Semantic cosine thresholds do not live in the same coordinate as
            # LoRA-A response energy.  Start permissive, then calibrate the
            # function-embedded support after the function itself is trained.
            support_thresholds.zero_()
        self._active_network().begin_stage(
            centers.to(self.device),
            support_thresholds=support_thresholds.to(self.device),
        )
        logging.info(
            "FLEX stage %d: provisional=%d active=%d historical_anchors=%d",
            self.cur_task,
            len(self._active_network().backbone.provisional_ids),
            self._active_network().active_expert_count(),
            sum(int(value.size(0)) for value in self._historical_anchors),
        )
        self._train(self.train_loader)
        if self._active_network().expert_bank.gate_mode == "owned_function":
            self._calibrate_owned_support(stable_loader)
        self._replace_current_classifier(stable_loader)
        if self.adaptive_pruning:
            self._functional_prune(stable_loader)
            self._replace_current_classifier(stable_loader)
        self._add_current_anchors(routing_features, routing_targets)

    def freeze_network(self):
        self._active_network().freeze_for_current_stage()

    def _anchor_sample(self):
        if not self._historical_anchors:
            return None
        anchors = torch.cat(self._historical_anchors, dim=0)
        if anchors.size(0) > self.anchor_batch_size:
            ids = torch.randperm(anchors.size(0))[: self.anchor_batch_size]
            anchors = anchors[ids]
        return anchors.to(self.device, non_blocking=True)

    def _train_function(self, train_loader, optimizer, scheduler):
        warmup_epochs = int(round(self.epochs * self.plastic_warmup_ratio))
        last_budget_mass = 0.0
        for epoch in range(self.epochs):
            self.network.train()
            force_plastic = self.cur_task > 0 and epoch < warmup_epochs
            loss_sum = ce_sum = responsibility_sum = ownership_sum = 0.0
            correct = samples = 0
            for _, inputs, targets in train_loader:
                inputs = inputs.to(self.device, non_blocking=True)
                targets = targets.to(self.device, non_blocking=True)
                output = self.network(
                    inputs,
                    plastic_slots=(
                        self.plastic_slots
                        if force_plastic and not self.dense_warmup
                        else 0
                    ),
                    dense_route=bool(force_plastic and self.dense_warmup),
                )
                ce = F.cross_entropy(output["logits"], targets)
                responsibility = ce.new_zeros(())
                ownership = ce.new_zeros(())
                anchors = self._anchor_sample()
                if (
                    self.responsibility_weight > 0.0
                    and anchors is not None
                    and self.cur_task > 0
                ):
                    mass = self._active_network().backbone.provisional_responsibility(anchors)
                    responsibility = F.relu(
                        mass - self.responsibility_budget
                    ).square().mean()
                    last_budget_mass = float(mass.detach().mean().item())
                if (
                    self.ownership_weight > 0.0
                    and self._active_network().expert_bank.gate_mode
                    == "owned_function"
                ):
                    ownership = self._owned_function_loss(
                        output["routing_feature"], anchors
                    )
                loss = (
                    ce
                    + self.responsibility_weight * responsibility
                    + self.ownership_weight * ownership
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                batch = int(targets.size(0))
                loss_sum += float(loss.item()) * batch
                ce_sum += float(ce.item()) * batch
                responsibility_sum += float(responsibility.item()) * batch
                ownership_sum += float(ownership.item()) * batch
                correct += int((output["logits"].argmax(dim=1) == targets).sum().item())
                samples += batch
            if scheduler is not None:
                scheduler.step()
            logging.info(
                "[flex][train] stage=%d epoch=%d/%d plastic=%s loss=%.5f "
                "ce=%.5f resp=%.5f own=%.5f mass=%.4f acc=%.2f",
                self.cur_task,
                epoch + 1,
                self.epochs,
                force_plastic,
                loss_sum / max(1, samples),
                ce_sum / max(1, samples),
                responsibility_sum / max(1, samples),
                ownership_sum / max(1, samples),
                last_budget_mass,
                100.0 * correct / max(1, samples),
            )
        self.last_training_stats = {
            "warmup_epochs": int(warmup_epochs),
            "dense_warmup": bool(self.dense_warmup),
            "responsibility_weight": float(self.responsibility_weight),
            "responsibility_budget": float(self.responsibility_budget),
            "last_historical_new_mass": float(last_budget_mass),
            "ownership_weight": float(self.ownership_weight),
            "ownership_margin": float(self.ownership_margin),
            "ownership_temperature": float(self.ownership_temperature),
        }

    def _owned_function_loss(self, routing_feature, historical_anchors):
        """Make each provisional LoRA function own a separable local support.

        There is no external key or router.  The score is the exact response of
        the first LoRA-A rows that are later executed by the suffix.  Current
        samples assigned to a birth cell are positives; other current cells and
        stored historical descriptor anchors are hard negatives.
        """
        network = self._active_network()
        provisional = [int(value) for value in network.backbone.provisional_ids]
        if not provisional:
            return routing_feature.new_zeros(())
        stable = F.normalize(
            F.layer_norm(routing_feature, (routing_feature.size(-1),)), dim=-1
        )
        keys = torch.stack(
            [network.expert_bank.experts[value].semantic_key for value in provisional]
        ).to(stable)
        assignment = (
            stable @ F.normalize(keys, dim=-1).transpose(0, 1)
        ).argmax(dim=1)
        scores = network.expert_bank.response_scores(routing_feature)[:, provisional]
        anchor_scores = None
        if historical_anchors is not None and historical_anchors.numel() > 0:
            anchor_scores = network.expert_bank.response_scores(
                historical_anchors
            )[:, provisional]
        losses = []
        for local_id in range(len(provisional)):
            positive = scores[assignment == local_id, local_id]
            if positive.numel() == 0:
                continue
            negatives = [scores[assignment != local_id, local_id]]
            if anchor_scores is not None:
                negatives.append(anchor_scores[:, local_id])
            negative = torch.cat([value for value in negatives if value.numel()])
            if negative.numel() == 0:
                continue
            hard_count = min(max(1, int(positive.numel())), int(negative.numel()))
            hard_negative = negative.topk(hard_count).values.mean()
            losses.append(
                F.softplus(
                    (
                        self.ownership_margin
                        + hard_negative
                        - positive
                    )
                    / self.ownership_temperature
                ).mean()
            )
        if not losses:
            return routing_feature.new_zeros(())
        return torch.stack(losses).mean()

    @torch.no_grad()
    def _calibrate_owned_support(self, loader):
        """Calibrate compact supports from training descriptors only.

        The threshold is the largest empirical lower-tail cutoff that preserves
        the pre-registered current-domain recall.  Historical anchors are used
        only to report false support; they never tune against test labels.
        """
        network = self._active_network().eval()
        provisional = [int(value) for value in network.backbone.provisional_ids]
        all_features = []
        for _, inputs, _ in loader:
            all_features.append(
                network.backbone.extract_routing_feature(
                    inputs.to(self.device, non_blocking=True)
                ).cpu()
            )
        features = torch.cat(all_features).to(self.device)
        stable = F.normalize(F.layer_norm(features, (features.size(-1),)), dim=-1)
        keys = torch.stack(
            [network.expert_bank.experts[value].semantic_key for value in provisional]
        ).to(stable)
        assignment = (
            stable @ F.normalize(keys, dim=-1).transpose(0, 1)
        ).argmax(dim=1)
        current_scores = network.expert_bank.response_scores(features)[:, provisional]
        historical = self._anchor_sample()
        historical_scores = (
            None
            if historical is None
            else network.expert_bank.response_scores(historical)[:, provisional]
        )
        records = {}
        lower_quantile = max(0.0, min(1.0, 1.0 - self.ownership_target_recall))
        for local_id, expert_id in enumerate(provisional):
            positive = current_scores[assignment == local_id, local_id]
            if positive.numel() == 0:
                continue
            threshold = torch.quantile(positive, lower_quantile)
            network.expert_bank.experts[expert_id].support_threshold.copy_(
                threshold.to(
                    network.expert_bank.experts[expert_id].support_threshold
                )
            )
            old_fpr = 0.0
            if historical_scores is not None:
                old_fpr = float(
                    (historical_scores[:, local_id] >= threshold).float().mean().item()
                )
            records[str(expert_id)] = {
                "threshold": float(threshold.item()),
                "current_recall": float((positive >= threshold).float().mean().item()),
                "historical_anchor_fpr": old_fpr,
                "positive_count": int(positive.numel()),
            }
        self.last_training_stats["owned_support_calibration"] = records
        logging.info("[flex][owned-support] %s", json.dumps(records, sort_keys=True))

    @torch.no_grad()
    def _collect_current_outputs(self, loader):
        network = self._active_network().eval()
        features, targets, selected, weights = [], [], [], []
        for _, inputs, labels in loader:
            output = network(inputs.to(self.device, non_blocking=True), plastic_slots=0)
            features.append(output["features"].cpu())
            targets.append(labels.cpu())
            selected.append(output["selected"].cpu())
            weights.append(output["weights"].cpu())
        return {
            "features": torch.cat(features),
            "targets": torch.cat(targets),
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
    def _current_metrics(self, loader):
        network = self._active_network().eval()
        correct = samples = 0
        loss_sum = 0.0
        for _, inputs, targets in loader:
            inputs = inputs.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)
            logits = network.interface(inputs)
            loss_sum += float(F.cross_entropy(logits, targets, reduction="sum").item())
            correct += int((logits.argmax(dim=1) == targets).sum().item())
            samples += int(targets.numel())
        return 100.0 * correct / max(1, samples), loss_sum / max(1, samples)

    @torch.no_grad()
    def _functional_prune(self, loader):
        network = self._active_network()
        provisional = [
            int(value) for value in network.backbone.provisional_ids
            if bool(network.expert_bank.experts[int(value)].active.item())
        ]
        full_acc, full_loss = self._current_metrics(loader)
        individual = {}
        for expert_id in provisional:
            if network.active_expert_count() <= network.backbone.topk:
                individual[expert_id] = {"loss_increase": float("inf"), "acc_drop": float("inf")}
                continue
            network.deactivate_experts([expert_id])
            ablated_acc, ablated_loss = self._current_metrics(loader)
            network.activate_experts([expert_id])
            individual[expert_id] = {
                "loss_increase": float(ablated_loss - full_loss),
                "acc_drop": float(full_acc - ablated_acc),
            }
        order = sorted(
            provisional,
            key=lambda value: (
                individual[value]["loss_increase"],
                individual[value]["acc_drop"],
                value,
            ),
        )
        removed = []
        for expert_id in order:
            if network.active_expert_count() <= network.backbone.topk:
                break
            network.deactivate_experts([expert_id])
            accuracy, loss = self._current_metrics(loader)
            acceptable = (
                accuracy >= full_acc - self.pruning_max_drop
                and loss <= full_loss + self.pruning_max_loss
            )
            if acceptable:
                removed.append(expert_id)
            else:
                network.activate_experts([expert_id])
        final_acc, final_loss = self._current_metrics(loader)
        self.last_pruning_stats = {
            "full_accuracy": float(full_acc),
            "full_loss": float(full_loss),
            "final_accuracy": float(final_acc),
            "final_loss": float(final_loss),
            "provisional": provisional,
            "removed": removed,
            "retained": [value for value in provisional if value not in removed],
            "individual": {str(key): value for key, value in individual.items()},
            "active_after": int(network.active_expert_count()),
        }
        logging.info("[flex][reuse-or-append] %s", json.dumps(self.last_pruning_stats, sort_keys=True))

    @torch.no_grad()
    def _add_current_anchors(self, features, targets):
        for class_id in range(self.known_classes, self.total_classes):
            rows = targets == int(class_id)
            centers = _spherical_kmeans(
                features[rows],
                min(self.anchors_per_class, int(rows.sum())),
                iterations=self.kmeans_iterations,
                seed=int(self.args["seed"]) * 2027 + int(class_id),
            )
            self._historical_anchors.append(centers.cpu())
        self._active_network().freeze_current_stage()

    def _test(self, test_loader):
        network = self._active_network().eval()
        network.backbone.reset_forward_counters()
        y_pred, y_true, y_pred_with_task = [], [], []
        y_task_pred, y_task_true = [], []
        cross_creation = future_creation = historical_reuse = selected_total = 0
        effective_selected_total = effective_sample_total = 0
        if torch.cuda.is_available() and str(self.device).startswith("cuda"):
            torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        with torch.no_grad():
            for _, inputs, targets in test_loader:
                inputs = inputs.to(self.device, non_blocking=True)
                targets = targets.to(self.device, non_blocking=True)
                output = network(inputs, plastic_slots=0)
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
                created = network.expert_bank.created_stage_tensor().to(self.device)
                selected_created = created[output["selected"]]
                reference = true_tasks[:, None]
                effective = output["weights"].abs() > 1.0e-8
                cross_creation += int(((selected_created != reference) & effective).sum().item())
                future_creation += int(((selected_created > reference) & effective).sum().item())
                historical_reuse += int(((selected_created < reference) & effective).sum().item())
                selected_total += int(effective.sum().item())
                effective_selected_total += int(effective.sum().item())
                effective_sample_total += int(targets.numel())
                y_pred.append(predictions.cpu().numpy())
                y_true.append(targets.cpu().numpy())
                y_pred_with_task.append(aware.cpu().numpy())
                y_task_pred.append(predicted_tasks.cpu())
                y_task_true.append(true_tasks.cpu())
        if torch.cuda.is_available() and str(self.device).startswith("cuda"):
            torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - started
        sample_count = sum(len(value) for value in y_true)
        self.last_routing_metrics = {
            "active_experts": int(network.active_expert_count()),
            "total_experts": int(network.total_expert_count()),
            "mean_active_experts_per_sample": float(
                effective_selected_total / max(1, effective_sample_total)
            ),
            "cross_creation_selection_rate": float(cross_creation / max(1, selected_total)),
            "historical_reuse_selection_rate": float(historical_reuse / max(1, selected_total)),
            "future_creation_selection_rate": float(future_creation / max(1, selected_total)),
            "suffix_forward_calls": int(network.backbone.suffix_forward_calls),
            "batches": int(len(test_loader)),
            "seconds": float(elapsed),
            "milliseconds_per_sample": float(1000.0 * elapsed / max(1, sample_count)),
        }
        logging.info("[flex][eval] %s", json.dumps(self.last_routing_metrics, sort_keys=True))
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
            "stage": int(self.cur_task),
            "faa": float(accy["top1"]),
            "task_aware": float(task_aware["top1"]),
            "task_prediction": float(task_prediction),
            "training": dict(self.last_training_stats),
            "pruning": dict(self.last_pruning_stats),
            "routing": dict(self.last_routing_metrics),
        }
        self.stage_records.append(record)
        output_dir = self.args.get("logfilename")
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            with open(
                os.path.join(output_dir, "flex_stage_summary.json"),
                "w",
                encoding="utf-8",
            ) as handle:
                json.dump(
                    {"method": "flex", "seed": int(self.args["seed"]), "stages": self.stage_records},
                    handle,
                    indent=2,
                    sort_keys=True,
                )
        return result

    def after_task(self):
        self._active_network().freeze_current_stage()
        super().after_task()
