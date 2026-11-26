import copy
import logging

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from methods.base import BaseLearner
from models.net_cslora import Net
from utils.toolkit import accuracy, tensor2numpy


def _block_weight_orthogonality_loss(previous, current, epsilon=1e-8):
    loss = 0.0
    current_norm = torch.norm(current.flatten())
    current_normalized = current.flatten() / (current_norm + epsilon)

    for weights in previous:
        previous_norm = torch.norm(weights.flatten())
        previous_normalized = weights.flatten() / (previous_norm + epsilon)
        dot_product = torch.abs(torch.sum(previous_normalized * current_normalized))
        loss += dot_product

    if len(previous) > 0:
        loss /= len(previous)
    return loss


class ECRLoRA(BaseLearner):
    """Main continual learner."""

    def __init__(self, args):
        super().__init__(args)
        self.topk = 1
        self.network = Net(args)
        self.msa = args["msa"]

        self.seed_A_from_core = bool(args.get("seed_A_from_core", True))
        self.freeze_A_new = bool(args.get("freeze_A_new", True))
        self.freeze_A_new_task0 = bool(args.get("freeze_A_new_task0", self.freeze_A_new))
        self.freeze_A_specific = bool(args.get("freeze_A_specific", False))
        self.shared_new_freeze_layers = self._parse_int_set(args.get("shared_new_freeze_layers", []))

        self.wsar_lambda = float(args.get("wsar_lambda", 0.0))
        self.wsar_warmup = int(args.get("wsar_warmup", 0))

        self.fisher_variant = str(args.get("fisher_variant", "closed")).lower()
        self.fisher_damping = float(args.get("fisher_damping", 1e-3))
        self.fisher_precision_rho = float(args.get("fisher_precision_rho", 0.90))
        self.fisher_batches = int(args.get("fisher_batches", 4))
        merge_weight = args.get("merge_weight", args.get("coma_weight", None))
        self.merge_weight = None if merge_weight is None else float(merge_weight)
        self.evaluate_merged = bool(args.get("evaluate_merged", True))

        self.disable_learned_block_weight = bool(args.get("disable_learned_block_weight", False))
        self.freeze_block_weight = bool(args.get("freeze_block_weight", False))
        self.block_weight_clamp_min = self._maybe_float(args.get("block_weight_clamp_min", None))
        self.block_weight_clamp_max = self._maybe_float(args.get("block_weight_clamp_max", None))
        self.block_weight_orth_lambda = float(args.get("block_weight_orth_lambda", 0.0))

        self.core_error_specific_lambda = float(args.get("core_error_specific_lambda", 0.0))
        self.core_error_specific_warmup_ratio = float(args.get("core_error_specific_warmup_ratio", 0.0))
        self.core_error_specific_temperature = float(args.get("core_error_specific_temperature", 1.0))
        self.core_error_specific_mode = str(args.get("core_error_specific_mode", "entropy")).lower()
        self.core_error_specific_variant = str(args.get("core_error_specific_variant", "weighted")).lower()
        self.core_error_specific_floor = float(args.get("core_error_specific_floor", 0.0))
        self.core_error_specific_normalize = bool(args.get("core_error_specific_normalize", True))
        self.core_error_specific_apply_task0 = bool(args.get("core_error_specific_apply_task0", True))
        self.core_error_specific_use_new_for_weight = bool(
            args.get("core_error_specific_use_new_for_weight", True)
        )

        self.residual_mix_consistency_lambda = float(
            args.get("residual_mix_consistency_lambda", 0.0)
        )
        self.residual_mix_consistency_warmup_ratio = float(
            args.get("residual_mix_consistency_warmup_ratio", 0.0)
        )
        self.residual_mix_consistency_num_old = int(
            args.get("residual_mix_consistency_num_old", 1)
        )
        self.residual_mix_consistency_alpha_min = float(
            args.get("residual_mix_consistency_alpha_min", 0.5)
        )
        self.residual_mix_consistency_alpha_max = float(
            args.get("residual_mix_consistency_alpha_max", 1.0)
        )

        self._precision_ready = False

    @staticmethod
    def _maybe_float(value):
        return None if value is None else float(value)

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
        self._force_current_block_weights_identity()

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
        )

    def after_task(self):
        if not self._precision_ready:
            self._estimate_current_precision()

        super().after_task()
        self.network.merge_shared_new_into_core(
            variant=self.fisher_variant,
            damping=self.fisher_damping,
            rho=self.fisher_precision_rho,
            merge_weight=self.merge_weight,
            task_index=self.cur_task + 1,
            update_precision=True,
            reset_new=True,
        )
        if hasattr(self, "train_loader_for_protonet"):
            self.network.replace_fc(self.train_loader_for_protonet)
        self.network.save_old_shared_lora()
        self.network.invalidate_wsar_basis()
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

    def _core_error_specific_weight(self, epoch, total_epochs):
        return self._scheduled_weight(
            self.core_error_specific_lambda,
            self.core_error_specific_warmup_ratio,
            epoch,
            total_epochs,
        )

    def _residual_mix_consistency_weight(self, epoch, total_epochs):
        return self._scheduled_weight(
            self.residual_mix_consistency_lambda,
            self.residual_mix_consistency_warmup_ratio,
            epoch,
            total_epochs,
        )

    def _compute_aux_core_features(self, inputs, epoch, total_epochs):
        need_c = (
            self._core_error_specific_weight(epoch, total_epochs) > 0.0
            and self.core_error_specific_use_new_for_weight
        )
        need_e = self._residual_mix_consistency_weight(epoch, total_epochs) > 0.0 and self.cur_task > 0
        if not (need_c or need_e):
            return None
        with torch.no_grad():
            return self._active_network().forward_core_features(inputs, use_new=True).detach()

    def _compute_core_error_specific_features(self, inputs, core_features, epoch, total_epochs):
        if self._core_error_specific_weight(epoch, total_epochs) <= 0.0:
            return None
        if self.core_error_specific_use_new_for_weight:
            if core_features is not None:
                return core_features
            with torch.no_grad():
                return self._active_network().forward_core_features(inputs, use_new=True).detach()
        with torch.no_grad():
            return self._active_network().forward_core_features(inputs, use_new=False).detach()

    def _compute_core_error_specific_loss(self, targets, current_logits, core_features, epoch, total_epochs):
        if self.cur_task <= 0 and not self.core_error_specific_apply_task0:
            return None, None
        weight = self._core_error_specific_weight(epoch, total_epochs)
        if weight <= 0.0 or core_features is None:
            return None, None

        network = self._active_network()
        temp = max(float(self.core_error_specific_temperature), 1e-6)
        with torch.no_grad():
            core_logits = network.proxy_fc(core_features) / temp
            probs = torch.softmax(core_logits, dim=1)
            true_prob = probs.gather(1, targets.view(-1, 1)).squeeze(1)
            core_pred = probs.argmax(dim=1)
            core_acc = (core_pred == targets).float().mean()
            num_classes = max(1, int(probs.size(1)))

            if self.core_error_specific_mode in {"wrong", "error", "mistake", "hard_wrong"}:
                sample_weight = (core_pred != targets).float()
            elif self.core_error_specific_mode in {"true_prob", "prob", "inverse_prob", "1-p"}:
                sample_weight = 1.0 - true_prob
            elif self.core_error_specific_mode in {"margin", "inverse_margin"}:
                top_values = torch.topk(probs, k=min(2, num_classes), dim=1).values
                sample_weight = 1.0 - (
                    top_values[:, 0] - top_values[:, 1] if num_classes > 1 else top_values[:, 0]
                )
            else:
                entropy = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=1)
                sample_weight = entropy / np.log(float(max(2, num_classes)))

            if self.core_error_specific_floor > 0.0:
                sample_weight = self.core_error_specific_floor + (
                    1.0 - self.core_error_specific_floor
                ) * sample_weight
            sample_weight = sample_weight.clamp(min=0.0)
            raw_sample_weight_mean = sample_weight.mean()
            if self.core_error_specific_normalize:
                sample_weight = sample_weight / sample_weight.mean().clamp_min(1e-6)
            sample_weight = sample_weight.detach()

        ce_per_sample = F.cross_entropy(current_logits, targets, reduction="none")
        if self.core_error_specific_variant in {"centered", "center", "delta", "zero_mean"}:
            raw_loss = ((sample_weight - 1.0) * ce_per_sample).mean()
        else:
            raw_loss = (sample_weight * ce_per_sample).mean()
        return weight * raw_loss, {
            "loss": float(raw_loss.detach().item()),
            "sample_weight": float(raw_sample_weight_mean.detach().item()),
            "core_acc": float(core_acc.detach().item()),
        }

    def _compute_residual_mix_consistency_loss(
        self,
        inputs,
        targets,
        current_features,
        core_features,
        epoch,
        total_epochs,
    ):
        if self.cur_task <= 0 or current_features is None or core_features is None:
            return None, None
        weight = self._residual_mix_consistency_weight(epoch, total_epochs)
        if weight <= 0.0:
            return None, None

        network = self._active_network()
        num_old = max(1, min(int(self.residual_mix_consistency_num_old), int(self.cur_task)))
        old_task_ids = torch.randperm(self.cur_task, device=inputs.device)[:num_old].tolist()
        old_residuals = []
        with torch.no_grad():
            for old_task in old_task_ids:
                old_features = network.encode_task_features(inputs, int(old_task), use_new=True).detach()
                old_residuals.append(old_features - core_features)
        if not old_residuals:
            return None, None

        old_residual = torch.stack(old_residuals, dim=0).mean(dim=0)
        alpha_min = max(0.0, float(self.residual_mix_consistency_alpha_min))
        alpha_max = max(alpha_min, float(self.residual_mix_consistency_alpha_max))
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
        if self.cur_task >= self.wsar_warmup and self.wsar_lambda > 0.0:
            self._active_network().prepare_wsar_basis()

        for epoch in prog_bar:
            self.network.train()
            total_loss = correct = total = 0
            ce_sum = wsar_sum = c_sum = e_sum = 0.0
            c_count = e_count = 0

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
                c_features = self._compute_core_error_specific_features(
                    inputs,
                    core_features,
                    epoch,
                    effective_epochs,
                )
                c_loss, c_meta = self._compute_core_error_specific_loss(
                    targets,
                    logits,
                    c_features,
                    epoch,
                    effective_epochs,
                )
                if c_loss is not None:
                    loss = loss + c_loss
                    c_sum += float(c_meta["loss"])
                    c_count += 1

                e_loss, e_meta = self._compute_residual_mix_consistency_loss(
                    inputs,
                    targets,
                    features,
                    core_features,
                    epoch,
                    effective_epochs,
                )
                if e_loss is not None:
                    loss = loss + e_loss
                    e_sum += float(e_meta["loss"])
                    e_count += 1

                if self.cur_task > 0 and self.block_weight_orth_lambda > 0.0:
                    block_weights = self._active_network().image_encoder.block_weights
                    loss = loss + self.block_weight_orth_lambda * _block_weight_orthogonality_loss(
                        block_weights[: self.cur_task],
                        block_weights[self.cur_task],
                    )

                if self.cur_task >= self.wsar_warmup and self.wsar_lambda > 0.0:
                    wsar_loss = self._active_network().compute_wsar_loss()
                    loss = loss + self.wsar_lambda * wsar_loss
                    wsar_sum += float(wsar_loss.detach().item())

                loss.backward()
                optimizer.step()
                self._clamp_current_block_weights()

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
                "[ecrlora][train] task=%d epoch=%d/%d loss=%.4f ce=%.4f wsar=%.4f C=%.4f mix=%.4f acc=%.2f",
                self.cur_task,
                epoch + 1,
                effective_epochs,
                total_loss / max(1, total),
                ce_sum / max(1, total),
                wsar_sum / max(1, len(train_loader)),
                c_sum / max(1, c_count),
                e_sum / max(1, e_count),
                acc,
            )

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
            "[ecrlora][fisher] task=%d estimated from %d batches variant=%s",
            self.cur_task,
            seen,
            self.fisher_variant,
        )
        self._precision_ready = True

    def _current_block_weights(self):
        return self._active_network().image_encoder.block_weights[self.cur_task]

    def _force_current_block_weights_identity(self):
        if not self.disable_learned_block_weight:
            return
        encoder = getattr(self._active_network(), "image_encoder", None)
        raw_value = 1.0
        if (
            encoder is not None
            and hasattr(encoder, "uses_bounded_residual")
            and encoder.uses_bounded_residual()
            and hasattr(encoder, "uses_bounded_residual_unified_gamma")
            and encoder.uses_bounded_residual_unified_gamma()
        ):
            upper = max(float(getattr(encoder, "bounded_residual_gamma_upper", 1.0)), 1e-6)
            target = max(1e-4, min(1.0, upper - 1e-4))
            frac = max(1e-4, min(1.0 - 1e-4, target / upper))
            raw_value = float(np.log(frac / (1.0 - frac)))
        with torch.no_grad():
            self._current_block_weights().fill_(raw_value)

    def _clamp_current_block_weights(self):
        if self.disable_learned_block_weight:
            self._force_current_block_weights_identity()
            return
        if self.block_weight_clamp_min is None and self.block_weight_clamp_max is None:
            return
        with torch.no_grad():
            self._current_block_weights().clamp_(
                min=self.block_weight_clamp_min,
                max=self.block_weight_clamp_max,
            )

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
            is_block_weight = f"block_weights.{self.cur_task}" in name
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
            elif is_block_weight:
                param.requires_grad_(not (self.freeze_block_weight or self.disable_learned_block_weight))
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
                variant=self.fisher_variant,
                damping=self.fisher_damping,
                rho=self.fisher_precision_rho,
                merge_weight=self.merge_weight,
                task_index=self.cur_task + 1,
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


CSLoRA = ECRLoRA
