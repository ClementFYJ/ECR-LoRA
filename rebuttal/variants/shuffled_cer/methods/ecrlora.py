import os
import json
import copy
import time
from experiment_audit import perturb, event, core_snapshot, epoch_end
import logging

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from methods.base import BaseLearner
from models.net_ecrlora import ECRLoRANet
from utils.toolkit import accuracy, tensor2numpy
from utils.toolkit import restore_worker_affinity


class ECRLoRA(BaseLearner):
    """ECR-LoRA continual learner."""

    def __init__(self, args):
        super().__init__(args)
        self.topk = 1
        self.network = ECRLoRANet(args)
        self.msa = args["msa"]

        self.seed_A_from_core = bool(args.get("seed_A_from_core", True))
        self.freeze_A_new = bool(args.get("freeze_A_new", True))
        self.residual_gamma_trainable = bool(args.get("residual_gamma_trainable", True))
        self.freeze_A_new_task0 = bool(args.get("freeze_A_new_task0", self.freeze_A_new))
        self.freeze_A_specific = bool(args.get("freeze_A_specific", False))
        self.shared_new_freeze_layers = self._parse_int_set(args.get("shared_new_freeze_layers", []))

        self.sar_lambda = float(args.get("sar_lambda", 0.0))
        self.sar_warmup = int(args.get("sar_warmup", 0))

        self.fisher_damping = float(args.get("fisher_damping", 1e-3))
        self.fisher_precision_rho = float(args.get("fisher_precision_rho", 0.90))
        self.fisher_batches = int(args.get("fisher_batches", 4))
        self.evaluate_merged = bool(args.get("evaluate_merged", True))

        self.cer_lambda = float(args.get("cer_lambda", 0.0))
        self.cer_warmup_ratio = float(args.get("cer_warmup_ratio", 0.0))
        self.cer_temperature = float(args.get("cer_temperature", 1.0))
        self.cer_mode = str(args.get("cer_mode", "entropy")).lower()
        self.cer_variant = str(args.get("cer_variant", "weighted")).lower()
        self.cer_floor = float(args.get("cer_floor", 0.0))
        self.cer_normalize = bool(args.get("cer_normalize", True))
        self.cer_apply_task0 = bool(args.get("cer_apply_task0", True))
        self.cer_use_new_for_weight = bool(
            args.get("cer_use_new_for_weight", True)
        )

        self.mix_lambda = float(args.get("mix_lambda", 0.0))
        self.mix_warmup_ratio = float(args.get("mix_warmup_ratio", 0.0))
        self.mix_num_old = int(args.get("mix_num_old", 1))
        self.mix_alpha_min = float(args.get("mix_alpha_min", 0.5))
        self.mix_alpha_max = float(args.get("mix_alpha_max", 1.0))

        self.cer_source = args.get("cer_source", "core")
        self.rmc_direction = args.get("rmc_direction", "historical")
        assert self.cer_source in ("core", "full_path")
        assert self.rmc_direction in ("historical", "norm_matched_random", "random")
        self._precision_ready = False

    @staticmethod
    def _parse_int_set(value):
        if value is None:
            return set()
        if isinstance(value, (int, float)):
            return {int(value)}
        if isinstance(value, str):
            return {int(item) for item in value.replace(";", ",").split(",") if item.strip()}
        return {int(item) for item in value}

    def _active_network(self):
        return self.network.module if isinstance(self.network, nn.DataParallel) else self.network

    def before_task(self, data_manager):
        super().before_task(data_manager)
        self._precision_ready = False

    def incremental_train(self, data_manager):
        super().incremental_train(data_manager)
        self.build_train_loader_for_protonet(data_manager)
        self.network.replace_fc(self.train_loader_for_protonet)

    def build_train_loader_for_protonet(self, data_manager):
        train_dataset = data_manager.get_dataset(
            np.arange(self.known_classes, self.total_classes),
            source="train",
            mode="test",
        )
        self.train_loader_for_protonet = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            worker_init_fn=restore_worker_affinity,
        )

    def after_task(self):
        if not self._precision_ready:
            self._estimate_current_precision()

        core_snapshot(self, "pre_merge")
        super().after_task()
        merge_stats = self.network.merge_shared_new_into_core(
            damping=self.fisher_damping,
            rho=self.fisher_precision_rho,
            update_precision=True,
            reset_new=True,
        )
        core_snapshot(self, "post_merge")
        event(self.args, "merge", task=self.cur_task, stats=merge_stats)
        logging.info("[ecrlora][merge] task=%d stats=%s", self.cur_task, json.dumps(merge_stats))
        if hasattr(self, "train_loader_for_protonet"):
            self.network.replace_fc(self.train_loader_for_protonet)
        self.network.save_old_shared_lora()
        self.network.invalidate_sar_basis()
        self._precision_ready = False

    def _scheduled_weight(self, base_weight, warmup_ratio, epoch, total_epochs):
        base_weight = float(base_weight)
        if base_weight <= 0.0:
            return 0.0
        warmup_ratio = max(0.0, float(warmup_ratio))
        if warmup_ratio <= 0.0:
            return base_weight
        warmup_epochs = max(1, int(round(float(total_epochs) * warmup_ratio)))
        return base_weight * min(1.0, float(epoch + 1) / float(warmup_epochs))

    def _cer_weight(self, epoch, total_epochs):
        return self._scheduled_weight(
            self.cer_lambda,
            self.cer_warmup_ratio,
            epoch,
            total_epochs,
        )

    def _mix_weight(self, epoch, total_epochs):
        return self._scheduled_weight(
            self.mix_lambda,
            self.mix_warmup_ratio,
            epoch,
            total_epochs,
        )

    def _compute_aux_core_features(self, inputs, epoch, total_epochs):
        need_cer = (
            self._cer_weight(epoch, total_epochs) > 0.0
            and self.cer_use_new_for_weight
        )
        need_mix = self._mix_weight(epoch, total_epochs) > 0.0 and self.cur_task > 0
        if not (need_cer or need_mix):
            return None
        with torch.no_grad():
            return self._active_network().forward_core_features(inputs, use_new=True).detach()

    def _compute_cer_features(self, inputs, core_features, epoch, total_epochs):
        if self._cer_weight(epoch, total_epochs) <= 0.0:
            return None
        if self.cer_use_new_for_weight:
            if core_features is not None:
                return core_features
            with torch.no_grad():
                return self._active_network().forward_core_features(inputs, use_new=True).detach()
        with torch.no_grad():
            return self._active_network().forward_core_features(inputs, use_new=False).detach()

    def _compute_cer_loss(self, targets, current_logits, core_features, epoch, total_epochs):
        """Reweight current-task errors using confidence from the shared core."""
        if self.cur_task <= 0 and not self.cer_apply_task0:
            return None, None
        weight = self._cer_weight(epoch, total_epochs)
        if weight <= 0.0 or core_features is None:
            return None, None

        network = self._active_network()
        temp = max(float(self.cer_temperature), 1e-6)
        with torch.no_grad():
            core_logits = (current_logits.detach() if self.cer_source == "full_path"
                           else network.proxy_fc(core_features)) / temp
            probs = torch.softmax(core_logits, dim=1)
            true_prob = probs.gather(1, targets.view(-1, 1)).squeeze(1)
            core_pred = probs.argmax(dim=1)
            core_acc = (core_pred == targets).float().mean()
            num_classes = max(1, int(probs.size(1)))

            if self.cer_mode in {"wrong", "error", "mistake", "hard_wrong"}:
                sample_weight = (core_pred != targets).float()
            elif self.cer_mode in {"true_prob", "prob", "inverse_prob", "1-p"}:
                sample_weight = 1.0 - true_prob
            elif self.cer_mode in {"margin", "inverse_margin"}:
                top_values = torch.topk(probs, k=min(2, num_classes), dim=1).values
                sample_weight = 1.0 - (
                    top_values[:, 0] - top_values[:, 1] if num_classes > 1 else top_values[:, 0]
                )
            else:
                entropy = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=1)
                sample_weight = entropy / np.log(float(max(2, num_classes)))

            if self.cer_floor > 0.0:
                sample_weight = self.cer_floor + (
                    1.0 - self.cer_floor
                ) * sample_weight
            sample_weight = sample_weight.clamp(min=0.0)
            if os.environ.get("ECR_CER_SHUFFLE") == "1":
                sample_weight = sample_weight[torch.randperm(sample_weight.numel(), device=sample_weight.device)]
            raw_sample_weight_mean = sample_weight.mean()
            if self.cer_normalize:
                sample_weight = sample_weight / sample_weight.mean().clamp_min(1e-6)
            sample_weight = sample_weight.detach()

        ce_per_sample = F.cross_entropy(current_logits, targets, reduction="none")
        if self.cer_variant in {"centered", "center", "delta", "zero_mean"}:
            raw_loss = ((sample_weight - 1.0) * ce_per_sample).mean()
        else:
            raw_loss = (sample_weight * ce_per_sample).mean()
        return weight * raw_loss, {
            "loss": float(raw_loss.detach().item()),
            "sample_weight": float(raw_sample_weight_mean.detach().item()),
            "core_acc": float(core_acc.detach().item()),
        }

    def _compute_mix_loss(
        self,
        inputs,
        targets,
        current_features,
        core_features,
        epoch,
        total_epochs,
    ):
        """Regularize predictions under residual shifts from previous tasks."""
        if self.cur_task <= 0 or current_features is None or core_features is None:
            return None, None
        weight = self._mix_weight(epoch, total_epochs)
        if weight <= 0.0:
            return None, None

        network = self._active_network()
        num_old = max(1, min(int(self.mix_num_old), int(self.cur_task)))
        old_task_ids = torch.randperm(self.cur_task, device=inputs.device)[:num_old].tolist()
        old_residuals = []
        with torch.no_grad():
            for old_task in old_task_ids:
                old_features = network.encode_task_features(inputs, int(old_task), use_new=True).detach()
                old_residuals.append(old_features - core_features)
        if not old_residuals:
            return None, None

        old_residual = torch.stack(old_residuals, dim=0).mean(dim=0)
        alpha_min = max(0.0, float(self.mix_alpha_min))
        alpha_max = max(alpha_min, float(self.mix_alpha_max))
        if alpha_max > alpha_min:
            alpha = torch.empty(
                current_features.size(0),
                1,
                device=current_features.device,
                dtype=current_features.dtype,
            ).uniform_(alpha_min, alpha_max)
        else:
            alpha = torch.full(
                (current_features.size(0), 1),
                alpha_min,
                device=current_features.device,
                dtype=current_features.dtype,
            )

        old_residual = perturb(self, old_residual)
        mixed_features = current_features + alpha * old_residual.detach()
        raw_loss = F.cross_entropy(network.proxy_fc(mixed_features), targets)
        return weight * raw_loss, {
            "loss": float(raw_loss.detach().item()),
            "alpha": float(alpha.detach().mean().item()),
            "old_count": float(num_old),
        }

    def _train_function(self, train_loader, optimizer, scheduler):
        effective_epochs = int(self.epochs)
        prog_bar = tqdm(range(effective_epochs))
        if self.cur_task >= self.sar_warmup and self.sar_lambda > 0.0:
            self._active_network().prepare_sar_basis()

        for epoch in prog_bar:
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            epoch_started = time.perf_counter()
            self.network.train()
            total_loss = correct = total = 0
            ce_sum = sar_sum = cer_sum = mix_sum = 0.0
            cer_count = mix_count = 0

            for _, inputs, targets in train_loader:
                inputs = inputs.to(self.device, non_blocking=True)
                targets = targets.to(self.device, non_blocking=True)
                mask = (targets >= self.known_classes).nonzero().view(-1)
                if mask.numel() == 0:
                    continue
                inputs = torch.index_select(inputs, 0, mask)
                targets = torch.index_select(targets, 0, mask) - self.known_classes

                optimizer.zero_grad(set_to_none=True)
                outputs = self.network(inputs, self.cur_task)
                logits = outputs["logits"]
                features = outputs.get("features")

                ce_loss = F.cross_entropy(logits, targets)
                loss = ce_loss

                core_features = self._compute_aux_core_features(inputs, epoch, effective_epochs)
                cer_features = self._compute_cer_features(
                    inputs,
                    core_features,
                    epoch,
                    effective_epochs,
                )
                cer_loss, cer_meta = self._compute_cer_loss(
                    targets,
                    logits,
                    cer_features,
                    epoch,
                    effective_epochs,
                )
                if cer_loss is not None:
                    loss = loss + cer_loss
                    cer_sum += float(cer_meta["loss"])
                    cer_count += 1

                mix_loss, mix_meta = self._compute_mix_loss(
                    inputs,
                    targets,
                    features,
                    core_features,
                    epoch,
                    effective_epochs,
                )
                if mix_loss is not None:
                    loss = loss + mix_loss
                    mix_sum += float(mix_meta["loss"])
                    mix_count += 1

                if self.cur_task >= self.sar_warmup and self.sar_lambda > 0.0:
                    sar_loss = self._active_network().compute_sar_loss()
                    loss = loss + self.sar_lambda * sar_loss
                    sar_sum += float(sar_loss.detach().item())

                loss.backward()
                optimizer.step()

                batch_size = targets.size(0)
                total_loss += float(loss.detach().item()) * batch_size
                ce_sum += float(ce_loss.detach().item()) * batch_size
                correct += int((logits.argmax(dim=1) == targets).sum().item())
                total += int(batch_size)

            if scheduler is not None:
                scheduler.step()
            acc = 100.0 * correct / max(1, total)
            prog_bar.set_description(
                "Task {}, Epoch {}/{} => Loss {:.3f}, CE {:.3f}, Train_accy {:.2f}".format(
                    self.cur_task,
                    epoch + 1,
                    effective_epochs,
                    total_loss / max(1, total),
                    ce_sum / max(1, total),
                    acc,
                )
            )
            logging.info(
                "[ecrlora][train] task=%d epoch=%d/%d loss=%.4f ce=%.4f sar=%.4f cer=%.4f mix=%.4f acc=%.2f",
                self.cur_task,
                epoch + 1,
                effective_epochs,
                total_loss / max(1, total),
                ce_sum / max(1, total),
                sar_sum / max(1, len(train_loader)),
                cer_sum / max(1, cer_count),
                mix_sum / max(1, mix_count),
                acc,
            )

            epoch_end(self, epoch, epoch_started)

        self._estimate_current_precision()

    def _estimate_current_precision(self):
        network = self._active_network()
        if not getattr(network, "shared_attn_modules", []):
            network.reset_task_precision()
            network.finalize_task_precision(0)
            network.zero_grad(set_to_none=True)
            self._precision_ready = True
            return

        if self.fisher_batches <= 0 or not hasattr(self, "train_loader"):
            network.reset_task_precision()
            network.finalize_task_precision(0)
            self._precision_ready = True
            return

        network.to(self.device)
        network.train()
        original_requires_grad = [(p, p.requires_grad) for p in network.parameters()]
        for p in network.parameters():
            p.requires_grad_(False)
        for module in network.shared_attn_modules:
            for _, branch in module.iter_named_shared_branches():
                branch.new.lora_B.weight.requires_grad_(True)

        network.reset_task_precision()
        seen = 0
        for _, inputs, targets in self.train_loader:
            if seen >= self.fisher_batches:
                break
            inputs = inputs.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)
            mask = (targets >= self.known_classes).nonzero().view(-1)
            if mask.numel() == 0:
                continue
            inputs = torch.index_select(inputs, 0, mask)
            targets = torch.index_select(targets, 0, mask) - self.known_classes

            network.zero_grad(set_to_none=True)
            logits = network(inputs, self.cur_task)["logits"]
            F.cross_entropy(logits, targets).backward()
            network.accumulate_task_precision()
            seen += 1

        network.finalize_task_precision(seen)
        network.zero_grad(set_to_none=True)
        for param, requires_grad in original_requires_grad:
            param.requires_grad_(requires_grad)
        logging.info(
            "[ecrlora][fisher] task=%d estimated from %d batches",
            self.cur_task,
            seen,
        )
        self._precision_ready = True

    def freeze_network(self):
        network = self._active_network()
        for _, param in network.named_parameters():
            param.requires_grad_(False)

        trainable_proj = [
            proj for proj, enabled in zip(["q", "k", "v"], self.msa) if enabled
        ]
        freeze_shared_A = self.freeze_A_new_task0 if self.cur_task == 0 else self.freeze_A_new
        for name, param in network.named_parameters():
            is_current_specific = any(
                f"lora_{proj}.{self.cur_task}." in name for proj in trainable_proj
            )
            is_shared_new = any(
                f"shared_{proj}.new.lora_" in name for proj in trainable_proj
            )
            is_residual_gamma = name == f"image_encoder.residual_gamma_raw.{self.cur_task}"
            is_proxy = name.startswith("proxy_fc.")

            if is_current_specific:
                if ".lora_A." in name and self.freeze_A_specific:
                    continue
                param.requires_grad_(True)
            elif is_shared_new:
                if ".lora_A." in name and freeze_shared_A:
                    continue
                if any(f"blocks.{idx}." in name for idx in self.shared_new_freeze_layers):
                    continue
                param.requires_grad_(True)
            elif is_residual_gamma:
                if self.residual_gamma_trainable:
                    param.requires_grad_(True)
            elif is_proxy:
                param.requires_grad_(True)

    def _test(self, test_loader):
        restore_shared = None
        fc_state = None
        network = self._active_network()
        if self.evaluate_merged:
            if not self._precision_ready:
                self._estimate_current_precision()
            restore_shared = network.backup_shared_state()
            fc_state = copy.deepcopy(network.fc.state_dict()) if getattr(network, "fc", None) is not None else None
            network.merge_shared_new_into_core(
                damping=self.fisher_damping,
                rho=self.fisher_precision_rho,
                update_precision=False,
                reset_new=True,
            )
            if hasattr(self, "train_loader_for_protonet"):
                network.replace_fc(self.train_loader_for_protonet)

        self.network.eval()
        y_pred, y_true = [], []
        y_pred_with_task = []
        y_task_pred, y_task_true = [], []
        self.class_num = self.increment if self.init_cls == self.increment else self.increment

        try:
            for _, inputs, targets in test_loader:
                inputs = inputs.to(self.device, non_blocking=True)
                targets = targets.to(self.device, non_blocking=True)
                with torch.no_grad():
                    outputs = network.interface(inputs)

                predicts = torch.topk(outputs, k=self.topk, dim=1, largest=True, sorted=True)[1]
                y_pred.append(tensor2numpy(predicts.view(-1)))
                y_true.append(tensor2numpy(targets))

                task_pred = torch.div(predicts.view(-1), self.class_num, rounding_mode="trunc")
                task_true = torch.div(targets, self.class_num, rounding_mode="trunc")
                y_task_pred.append(task_pred.cpu())
                y_task_true.append(task_true.cpu())

                task_logits = torch.zeros_like(outputs)[:, : self.class_num]
                for idx, task_id in enumerate(task_true):
                    start = self.class_num * int(task_id)
                    end = start + self.class_num
                    task_logits[idx] = outputs[idx, start:end]
                task_aware = task_logits.argmax(dim=1) + task_true * self.class_num
                y_pred_with_task.append(tensor2numpy(task_aware))
        finally:
            if restore_shared is not None:
                network.restore_shared_state(restore_shared)
            if fc_state is not None:
                network.fc.load_state_dict(fc_state)

        return (
            np.concatenate(y_pred),
            np.concatenate(y_pred_with_task),
            np.concatenate(y_true),
            torch.cat(y_task_pred),
            torch.cat(y_task_true),
        )

    def _evaluate(self, y_pred, y_true):
        grouped = accuracy(y_pred, y_true, self.known_classes, self.class_num)
        return {"grouped": grouped, "top1": grouped["total"]}
