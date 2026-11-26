"""Continual learner for the independent unified additive GE-SIER host.

The learner intentionally uses only task-local CE.  It has no ECR Core merge,
Residual bank, replay, routing, CA, Fisher, SAR, CER, or mixture loss.  Its sole
experimental variable is how the temporary LoRA-A row space is initialized.
"""
from __future__ import annotations

import json
import logging
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from methods.base import BaseLearner
from models.net_unified_ge_sier import UnifiedGESIERNet
from models.unified_ge_sier import (
    activation_metric_rows,
    functional_risk_rows,
    gradient_metric_rows,
)


class UnifiedGESIER(BaseLearner):
    def __init__(self, args):
        super().__init__(args)
        self.topk = 1
        self.network = UnifiedGESIERNet(args)
        self.variant = str(
            args.get("unified_ge_variant", "functional_risk_ge")
        ).lower().replace("-", "_")
        self.candidate_rank = int(args.get("unified_ge_candidate_rank", 40))
        self.ridge = float(args.get("unified_ge_ridge", 0.05))
        self.max_observation_batches = int(args.get("unified_ge_max_batches", 8))
        self.row_norm = float(args.get("unified_ge_a_row_norm", 1.0))
        self.collect_functional_risk = bool(
            args.get("unified_ge_collect_functional_risk", True)
        )
        if not self.collect_functional_risk:
            raise ValueError(
                "the Functional-Risk v2 host requires causal risk collection"
            )
        if self.candidate_rank < int(args.get("rank", 10)):
            raise ValueError("unified GE candidate rank must cover the LoRA rank")
        if self.ridge <= 0.0 or self.row_norm <= 0.0:
            raise ValueError("unified GE ridge and row norm must be positive")
        self._pending_commit = False
        self.stage_records = []

    def before_task(self, data_manager):
        super().before_task(data_manager)
        self.class_num = int(self.increment)

    def _active_network(self):
        return self.network.module if isinstance(self.network, torch.nn.DataParallel) else self.network

    def _current_dataset(self, data_manager, mode):
        return data_manager.get_dataset(
            np.arange(self.known_classes, self.total_classes),
            source="train",
            mode=mode,
        )

    def _loader(self, dataset, shuffle):
        generator = torch.Generator().manual_seed(
            20260831 + 1009 * int(self.args.get("seed", 0)) + int(self.cur_task)
        )
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=bool(shuffle),
            num_workers=self.num_workers,
            persistent_workers=(self.persistent_workers and self.num_workers > 0),
            generator=generator,
        )

    @torch.no_grad()
    def _collect_observations(self, loader):
        network = self._active_network()
        network.to(self.device)
        was_training = bool(network.training)
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        torch_state = torch.random.get_rng_state()
        cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        chunks = [[] for _ in range(network.backbone.depth)]
        network.eval()
        try:
            for batch_index, (_, inputs, _) in enumerate(loader):
                if self.max_observation_batches > 0 and batch_index >= self.max_observation_batches:
                    break
                inputs = inputs.to(self.device, non_blocking=True)
                _, observations = network.backbone.forward_features(
                    inputs, return_observations=True
                )
                for layer, values in enumerate(observations):
                    chunks[layer].append(values.detach().cpu())
        finally:
            network.train(was_training)
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            torch.random.set_rng_state(torch_state)
            if cuda_states is not None:
                torch.cuda.set_rng_state_all(cuda_states)
        if any(not layer_chunks for layer_chunks in chunks):
            raise RuntimeError("unified GE-SIER failed to observe every layer")
        return [torch.cat(layer_chunks, dim=0) for layer_chunks in chunks]

    def _collect_functional_statistics(self, loader):
        """Collect causal activation, gradient, and risk rows for one task.

        Labels belong only to the currently available task.  The resulting
        fixed-rank moments are stored after the task and become historical
        statistics for future tasks; no old image or per-example feature is
        retained.
        """
        network = self._active_network()
        network.to(self.device)
        was_training = bool(network.training)
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        torch_state = torch.random.get_rng_state()
        cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        activation_chunks = [[] for _ in range(network.backbone.depth)]
        risk_chunks = [[] for _ in range(network.backbone.depth)]
        gradient_chunks = [[] for _ in range(network.backbone.depth)]
        network.eval()
        try:
            for batch_index, (_, inputs, targets) in enumerate(loader):
                if self.max_observation_batches > 0 and batch_index >= self.max_observation_batches:
                    break
                inputs = inputs.to(self.device, non_blocking=True)
                targets = targets.to(self.device, non_blocking=True)
                with torch.enable_grad():
                    features, traces = network.backbone.forward_features_with_risk_trace(inputs)
                    logits = network.classifier_logits(features)
                    # Sum reduction preserves per-sample loss gradients instead
                    # of shrinking the metric when the batch size changes.
                    loss = F.cross_entropy(logits, targets, reduction="sum")
                    gradients = torch.autograd.grad(
                        loss,
                        traces,
                        retain_graph=False,
                        create_graph=False,
                        allow_unused=False,
                    )
                for layer, (tokens, grad) in enumerate(zip(traces, gradients)):
                    activation_chunks[layer].append(
                        activation_metric_rows(tokens.detach(), network.backbone.token_mode).cpu()
                    )
                    risk_chunks[layer].append(
                        functional_risk_rows(
                            tokens.detach(), grad.detach(), network.backbone.token_mode
                        ).cpu()
                    )
                    gradient_chunks[layer].append(
                        gradient_metric_rows(grad.detach(), network.backbone.token_mode).cpu()
                    )
        finally:
            network.train(was_training)
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            torch.random.set_rng_state(torch_state)
            if cuda_states is not None:
                torch.cuda.set_rng_state_all(cuda_states)
        if any(not chunks for chunks in activation_chunks + risk_chunks + gradient_chunks):
            raise RuntimeError("functional-risk collection missed a Transformer layer")
        return {
            "activation": [torch.cat(chunks, dim=0) for chunks in activation_chunks],
            "risk": [torch.cat(chunks, dim=0) for chunks in risk_chunks],
            "gradient": [torch.cat(chunks, dim=0) for chunks in gradient_chunks],
        }

    def incremental_train(self, data_manager):
        train_dataset = self._current_dataset(data_manager, mode="train")
        stable_dataset = self._current_dataset(data_manager, mode="test")
        self.train_loader = self._loader(train_dataset, shuffle=True)
        stable_loader = self._loader(stable_dataset, shuffle=False)
        logging.info(
            "Unified GE-SIER task %d learning on class %d-%d variant=%s",
            self.cur_task,
            self.known_classes,
            self.total_classes,
            self.variant,
        )

        pretrain_observations = self._collect_observations(stable_loader)
        current_risk_observations = None
        if self.variant == "functional_utility_risk_ge":
            current_risk_observations = self._collect_functional_statistics(stable_loader)["risk"]
        init_records = self._active_network().begin_task(
            pretrain_observations,
            mode=self.variant,
            candidate_rank=self.candidate_rank,
            ridge=self.ridge,
            seed=1741 + 1009 * int(self.args.get("seed", 0)) + 17 * int(self.cur_task),
            row_norm=self.row_norm,
            current_risk_observations=current_risk_observations,
        )
        logging.info(
            "[unified-ge][init] task=%d records=%s",
            self.cur_task,
            json.dumps(init_records, sort_keys=True),
        )
        self._train(self.train_loader)

        deployed = self._collect_functional_statistics(stable_loader)
        sketch_records = self._active_network().update_historical_sketch(
            deployed["activation"],
            task=self.cur_task,
            seed=int(self.args.get("seed", 0)),
        )
        functional_records = self._active_network().update_functional_sketches(
            deployed["risk"],
            deployed["gradient"],
            task=self.cur_task,
            seed=int(self.args.get("seed", 0)),
        )
        self._pending_commit = True
        record = {
            "task": int(self.cur_task),
            "variant": self.variant,
            "sketch_ranks": [int(item["rank"]) for item in sketch_records],
            "risk_sketch_ranks": [
                int(item["rank"]) for item in functional_records["risk"]
            ],
            "gradient_sketch_ranks": [
                int(item["rank"]) for item in functional_records["gradient"]
            ],
        }
        self.stage_records.append(record)
        logging.info("[unified-ge][sketch] %s", json.dumps(record, sort_keys=True))

    def freeze_network(self):
        self._active_network().freeze_for_current_task()

    def _train_function(self, train_loader, optimizer, scheduler):
        for epoch in range(self.epochs):
            self.network.train()
            total_loss, correct, samples = 0.0, 0, 0
            for _, inputs, targets in train_loader:
                inputs = inputs.to(self.device, non_blocking=True)
                targets = targets.to(self.device, non_blocking=True)
                output = self.network(inputs)
                loss = F.cross_entropy(output["logits"], targets)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item()) * int(targets.size(0))
                correct += int((output["logits"].argmax(dim=1) == targets).sum().item())
                samples += int(targets.size(0))
            if scheduler is not None:
                scheduler.step()
            logging.info(
                "Unified GE task=%d epoch=%d/%d loss=%.4f train_acc=%.2f",
                self.cur_task,
                epoch + 1,
                self.epochs,
                total_loss / max(1, samples),
                100.0 * correct / max(1, samples),
            )

    def after_task(self):
        if not self._pending_commit:
            raise RuntimeError("unified GE task ended without a pending additive update")
        records = self._active_network().commit_current_task()
        self._active_network().freeze_current_task()
        self._pending_commit = False
        logging.info(
            "[unified-ge][commit] task=%d records=%s",
            self.cur_task,
            json.dumps(records, sort_keys=True),
        )
        super().after_task()
