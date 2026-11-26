import copy
import logging
import numpy as np

import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from methods.base import BaseLearner
from models.net_cllora_hybrid import Net
from utils.function import KD_loss, Orthogonality_loss
from utils.toolkit import accuracy, tensor2numpy


class _TensorTripletDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image, target = self.samples[index]
        return index, image, target


class CLLoRAHybrid(BaseLearner):
    def __init__(self, args):
        super().__init__(args)

        self.topk = 1
        self.network = Net(args)

        self.msa = args["msa"]
        self.shared_pos = args["shared_pos"]
        self.kd_ratio = float(args["kd_ratio"])
        self.temperature = float(args["temperature"])
        self.router_mode = str(args.get("router_mode", "all")).lower()
        self.router_topk = int(args.get("router_topk", 0))
        self.prefix_diag_enabled = bool(args.get("prefix_diag_enabled", False))
        self.prefix_diag_source = str(args.get("prefix_diag_source", "prefix_mean")).lower()
        self.prefix_diag_max_samples = int(args.get("prefix_diag_max_samples", 2000))
        self.prefix_diag_normalize = bool(args.get("prefix_diag_normalize", True))

        self.seed_A_from_core = bool(args.get("seed_A_from_core", True))
        self.freeze_A_new = bool(args.get("freeze_A_new", True))
        self.freeze_A_new_task0 = bool(args.get("freeze_A_new_task0", self.freeze_A_new))
        shared_new_freeze_layers = args.get("shared_new_freeze_layers", [])
        if shared_new_freeze_layers is None:
            shared_new_freeze_layers = []
        if isinstance(shared_new_freeze_layers, (int, float)):
            shared_new_freeze_layers = [int(shared_new_freeze_layers)]
        elif isinstance(shared_new_freeze_layers, str):
            shared_new_freeze_layers = [
                int(item)
                for item in shared_new_freeze_layers.replace(";", ",").split(",")
                if item.strip()
            ]
        self.shared_new_freeze_layers = {int(layer) for layer in shared_new_freeze_layers}
        self.wsar_lambda = float(args.get("wsar_lambda", 0.0))
        self.wsar_warmup = int(args.get("wsar_warmup", 0))
        self.fisher_variant = str(args.get("fisher_variant", "closed")).lower()
        self.fisher_damping = float(args.get("fisher_damping", 1e-3))
        self.fisher_precision_rho = float(args.get("fisher_precision_rho", 0.90))
        self.fisher_batches = int(args.get("fisher_batches", 4))
        self.merge_weight = args.get("merge_weight", args.get("coma_weight", None))
        self.merge_weight = None if self.merge_weight is None else float(self.merge_weight)
        self.evaluate_merged = bool(args.get("evaluate_merged", True))
        self.output_drift_gate_enabled = bool(
            args.get("output_drift_gate_enabled", "drift" in self.fisher_variant)
        )
        self.output_drift_rank = int(args.get("output_drift_rank", 16))
        self.output_drift_bank_rank = int(args.get("output_drift_bank_rank", 32))
        self.output_drift_max_batches = int(args.get("output_drift_max_batches", 4))
        self.output_drift_center = bool(args.get("output_drift_center", True))
        self.output_drift_gate_threshold = float(args.get("output_drift_gate_threshold", 0.35))
        self.output_drift_gate_eta = float(args.get("output_drift_gate_eta", 0.5))
        self.output_drift_gate_min = float(args.get("output_drift_gate_min", 0.5))
        self.output_drift_gate_max = float(args.get("output_drift_gate_max", 1.5))
        self.output_drift_gate_default = float(args.get("output_drift_gate_default", 1.0))
        self.output_drift_report_path = args.get("output_drift_report_path", None)
        self._output_drift_shared_bank = None
        self._output_drift_last_stats = None
        self.shared_update_mode = str(args.get("shared_update_mode", "merge")).lower()
        self.block_weight_clamp_min = args.get("block_weight_clamp_min", None)
        self.block_weight_clamp_max = args.get("block_weight_clamp_max", None)
        self.block_weight_clamp_min = (
            None if self.block_weight_clamp_min is None else float(self.block_weight_clamp_min)
        )
        self.block_weight_clamp_max = (
            None if self.block_weight_clamp_max is None else float(self.block_weight_clamp_max)
        )
        self.block_weight_calibration_epochs = int(args.get("block_weight_calibration_epochs", 0))
        self.block_weight_calibration_lr = float(args.get("block_weight_calibration_lr", 0.005))
        self.block_weight_calibration_weight_decay = float(
            args.get("block_weight_calibration_weight_decay", 0.0)
        )
        self.block_weight_calibration_l2 = float(args.get("block_weight_calibration_l2", 0.0))
        self.block_weight_calibration_momentum = float(args.get("block_weight_calibration_momentum", 0.9))
        self.tier_reuse_epochs_t0 = int(args.get("tier_reuse_epochs_t0", 0))
        self.ctnla_stop_block_weight_grad = bool(
            args.get("ctnla_stop_block_weight_grad", args.get("freeze_block_weight", False))
        )
        self.disable_learned_block_weight = bool(args.get("disable_learned_block_weight", False))
        self.care_lite_loss_weight = float(args.get("care_lite_loss_weight", 0.0))
        self.bounded_residual_anchor_lambda = float(args.get("bounded_residual_anchor_lambda", 0.0))
        self.bounded_residual_orthogonal_lambda = float(args.get("bounded_residual_orthogonal_lambda", 0.0))
        self.bounded_residual_norm_lambda = float(args.get("bounded_residual_norm_lambda", 0.0))
        self.fisher_b_orth_enabled = bool(args.get("fisher_b_orth_enabled", False))
        self.fisher_b_orth_lambda = float(args.get("fisher_b_orth_lambda", 0.0))
        self.fisher_b_orth_source = str(args.get("fisher_b_orth_source", "core")).lower()
        self.fisher_b_orth_max_basis = int(args.get("fisher_b_orth_max_basis", 32))
        self.fisher_b_orth_eps = float(args.get("fisher_b_orth_eps", 1e-8))
        self.fisher_b_orth_normalize_b = bool(args.get("fisher_b_orth_normalize_b", True))
        self.fisher_b_orth_warmup_task = int(args.get("fisher_b_orth_warmup_task", 1))
        self.fisher_b_orth_specific_gamma_weight = bool(
            args.get("fisher_b_orth_specific_gamma_weight", True)
        )
        self.fisher_b_orth_specific_fisher_weight = bool(
            args.get("fisher_b_orth_specific_fisher_weight", False)
        )
        self.fisher_b_orth_specific_fisher_batches = int(
            args.get("fisher_b_orth_specific_fisher_batches", self.fisher_batches)
        )
        self.fisher_b_orth_specific_fisher_normalize = bool(
            args.get("fisher_b_orth_specific_fisher_normalize", True)
        )
        self.block_weight_orth_lambda = float(args.get("block_weight_orth_lambda", 0.0))
        self.core_error_specific_lambda = float(args.get("core_error_specific_lambda", 0.0))
        self.core_error_specific_warmup_ratio = float(args.get("core_error_specific_warmup_ratio", 0.0))
        self.core_error_specific_mode = str(args.get("core_error_specific_mode", "entropy")).lower()
        self.core_error_specific_floor = float(args.get("core_error_specific_floor", 0.0))
        self.core_error_specific_temperature = float(args.get("core_error_specific_temperature", 1.0))
        self.core_error_specific_normalize = bool(args.get("core_error_specific_normalize", True))
        self.core_error_specific_apply_task0 = bool(args.get("core_error_specific_apply_task0", False))
        self.core_error_specific_variant = str(
            args.get(
                "core_error_specific_variant",
                "centered" if bool(args.get("core_error_specific_centered", False)) else "additive",
            )
        ).lower()
        self.core_error_specific_use_new_for_weight = bool(
            args.get("core_error_specific_use_new_for_weight", True)
        )
        self.residual_mix_consistency_lambda = float(args.get("residual_mix_consistency_lambda", 0.0))
        self.residual_mix_consistency_warmup_ratio = float(
            args.get("residual_mix_consistency_warmup_ratio", 0.0)
        )
        self.residual_mix_consistency_alpha_min = float(args.get("residual_mix_consistency_alpha_min", 0.05))
        self.residual_mix_consistency_alpha_max = float(args.get("residual_mix_consistency_alpha_max", 0.20))
        self.residual_mix_consistency_num_old = int(args.get("residual_mix_consistency_num_old", 1))
        self.core_full_cycle_bi_lambda = float(args.get("core_full_cycle_bi_lambda", 0.0))
        self.core_full_cycle_cyc_lambda = float(args.get("core_full_cycle_cyc_lambda", 0.0))
        self.core_full_cycle_warmup_ratio = float(args.get("core_full_cycle_warmup_ratio", 0.2))
        self.old_new_cycle_bi_lambda = float(args.get("old_new_cycle_bi_lambda", 0.0))
        self.old_new_cycle_cyc_lambda = float(args.get("old_new_cycle_cyc_lambda", 0.0))
        self.old_new_cycle_warmup_ratio = float(args.get("old_new_cycle_warmup_ratio", 0.2))
        self.old_new_cycle_min_task = int(args.get("old_new_cycle_min_task", 1))
        self.interface_cycle_bi_lambda = float(args.get("interface_cycle_bi_lambda", 0.0))
        self.interface_cycle_cyc_lambda = float(args.get("interface_cycle_cyc_lambda", 0.0))
        self.interface_cycle_warmup_ratio = float(args.get("interface_cycle_warmup_ratio", 0.2))
        self.interface_cycle_min_task = int(args.get("interface_cycle_min_task", 1))
        self.mtdc_feature_source = str(args.get("mtdc_feature_source", "core")).lower()
        self.proto_fa_feature_source = str(args.get("proto_fa_feature_source", "shared")).lower()
        self.allscan_consistency_lambda = float(args.get("allscan_consistency_lambda", 0.0))
        self.allscan_consistency_warmup_ratio = float(args.get("allscan_consistency_warmup_ratio", 0.0))
        self.allscan_consistency_temperature = float(args.get("allscan_consistency_temperature", 1.0))
        self.allscan_consistency_band_lambda = float(args.get("allscan_consistency_band_lambda", 0.0))
        self.allscan_consistency_margin_low = float(args.get("allscan_consistency_margin_low", 0.5))
        self.allscan_consistency_margin_high = float(args.get("allscan_consistency_margin_high", 2.0))
        self.allscan_consistency_selection_only = bool(args.get("allscan_consistency_selection_only", False))
        self.allscan_consistency_lower_only = bool(args.get("allscan_consistency_lower_only", False))
        self.feature_alignment_lambda = float(args.get("feature_alignment_lambda", 0.0))
        self.feature_alignment_warmup_ratio = float(args.get("feature_alignment_warmup_ratio", 0.0))
        self.feature_alignment_temperature = float(args.get("feature_alignment_temperature", 0.05))
        self.feature_alignment_num_prev = int(args.get("feature_alignment_num_prev", 1))
        self.feature_alignment_prev_strategy = str(args.get("feature_alignment_prev_strategy", "uniform")).lower()
        self.feature_alignment_detach_old = bool(args.get("feature_alignment_detach_old", True))
        self.feature_alignment_symmetric = bool(args.get("feature_alignment_symmetric", True))
        self.class_stat_ca_enabled = bool(args.get("class_stat_ca_enabled", False))
        self.class_stat_ca_feature_source = str(args.get("class_stat_ca_feature_source", "task_concat")).lower()
        self.class_stat_ca_cov = str(args.get("class_stat_ca_cov", "diag")).lower()
        self.class_stat_ca_samples_per_class = int(args.get("class_stat_ca_samples_per_class", 64))
        self.class_stat_ca_epochs = int(args.get("class_stat_ca_epochs", 3))
        self.class_stat_ca_lr = float(args.get("class_stat_ca_lr", 0.01))
        self.class_stat_ca_weight_decay = float(args.get("class_stat_ca_weight_decay", 0.0))
        self.class_stat_ca_batch_size = int(args.get("class_stat_ca_batch_size", 256))
        self.class_stat_ca_var_floor = float(args.get("class_stat_ca_var_floor", 1e-5))
        self.class_stat_ca_std_scale = float(args.get("class_stat_ca_std_scale", 1.0))
        self.class_stat_ca_train_sigma = bool(args.get("class_stat_ca_train_sigma", True))
        class_stat_ca_logit_norm = args.get("class_stat_ca_logit_norm", None)
        self.class_stat_ca_logit_norm = (
            None
            if class_stat_ca_logit_norm is None or str(class_stat_ca_logit_norm).lower() == "none"
            else float(class_stat_ca_logit_norm)
        )
        self.class_stat_ca_full_cov_jitter = float(args.get("class_stat_ca_full_cov_jitter", 1e-3))
        self.class_stat_ca_shrink_alpha_diag = float(args.get("class_stat_ca_shrink_alpha_diag", 10.0))
        self.class_stat_ca_shrink_alpha_offdiag = float(args.get("class_stat_ca_shrink_alpha_offdiag", 10.0))
        self._class_stat_ca_stats = {}
        self.logit_calib_memory_per_class = int(args.get("logit_calib_memory_per_class", 0))
        self._logit_calib_memory = {}

        self._precision_ready = False

    def before_task(self, data_manager):
        super().before_task(data_manager)
        self._precision_ready = False
        network = self._active_network()
        if network.uses_sema():
            sema_dataset = data_manager.get_dataset(
                np.arange(self.known_classes, self.total_classes),
                source="train",
                mode="test",
            )
            sema_loader = DataLoader(
                sema_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
            )
            self.network.to(self.device)
            network.assign_sema_adapter(sema_loader, self.cur_task)
            self.sema_probe_loader = sema_loader
        if network.uses_tier_reuse():
            tier_dataset = data_manager.get_dataset(
                np.arange(self.known_classes, self.total_classes),
                source="train",
                mode="test",
            )
            tier_loader = DataLoader(
                tier_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
            )
            self.network.to(self.device)
            network.assign_tier_reuse_adapter(tier_loader, self.cur_task)
            self.tier_reuse_probe_loader = tier_loader
        if network.uses_specific_reuse():
            reuse_dataset = data_manager.get_dataset(
                np.arange(self.known_classes, self.total_classes),
                source="train",
                mode="test",
            )
            reuse_loader = DataLoader(
                reuse_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
            )
            self.network.to(self.device)
            network.assign_specific_reuse_adapter(reuse_loader, self.cur_task)
            self.specific_reuse_probe_loader = reuse_loader
        self._force_current_block_weights_identity()

    def incremental_train(self, data_manager):
        super().incremental_train(data_manager)
        self.build_train_loader_for_protonet(data_manager)
        self._update_logit_calib_memory(self.train_loader_for_protonet)
        self.network.replace_fc(self.train_loader_for_protonet)
        self.network.refresh_proto_expert_bank(self.train_loader_for_protonet, self.cur_task)
        self.network.refresh_tuna_ref_bank(self.train_loader_for_protonet, self.cur_task)
        self.network.refresh_ease_lite_bank(self.train_loader_for_protonet, self.cur_task)
        self.network.refresh_residual_anchor_bank(self.train_loader_for_protonet, self.cur_task)
        self.network.refresh_router_bank(self.train_loader_for_protonet, self.cur_task)
        self.network.refresh_adapter_prior_bank(self.train_loader_for_protonet, self.cur_task)
        self.network.refresh_shared_router_bank(self.train_loader_for_protonet, self.cur_task)
        self._refresh_logit_calibration_bank(use_new=True)
        self.network.refresh_sema_feature_bank(self.train_loader_for_protonet, self.cur_task)
        self.network.refresh_sema_rd_bank(self.train_loader_for_protonet, self.cur_task)
        self.network.refresh_sema_proto_router_bank(self.train_loader_for_protonet, self.cur_task)
        self.network.refresh_tier_reuse_bank(self.train_loader_for_protonet, self.cur_task)
        self.network.rebuild_shadow_groups()
        self.network.train_router_distiller(self.train_loader_for_protonet, self.cur_task)
        if not self.evaluate_merged:
            self.network.refresh_feature_replay_router_bank(self.train_loader_for_protonet, self.cur_task)
            self.network.train_feature_replay_router(self.train_loader_for_protonet, self.cur_task)
        if not self.evaluate_merged:
            self.network.train_router_candidate_calibrator(self.train_loader_for_protonet, self.cur_task)

    def build_train_loader_for_protonet(self, data_manager):
        train_dataset_for_protonet = data_manager.get_dataset(
            np.arange(self.known_classes, self.total_classes),
            source="train",
            mode="test",
        )
        self.train_loader_for_protonet = DataLoader(
            train_dataset_for_protonet,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
        )

    def _uses_fborth_specific_fisher(self):
        return bool(self.fisher_b_orth_specific_fisher_weight) and "specific" in self.fisher_b_orth_source

    def _uses_output_drift_gate(self):
        return (
            bool(self.output_drift_gate_enabled)
            and "drift" in str(self.fisher_variant).lower()
            and hasattr(self, "train_loader_for_protonet")
        )

    def _append_output_drift_report(self, stats):
        if not self.output_drift_report_path:
            return
        import json
        from pathlib import Path

        path = Path(self.output_drift_report_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            json.dump(stats, f, sort_keys=True)
            f.write("\n")

    def _collect_output_drift_matrix(self):
        network = self._active_network()
        was_training = network.training
        network.eval()
        drifts = []
        max_batches = int(self.output_drift_max_batches)

        with torch.no_grad():
            for batch_idx, (_, inputs, _) in enumerate(self.train_loader_for_protonet):
                if max_batches > 0 and batch_idx >= max_batches:
                    break
                inputs = inputs.to(self.device, non_blocking=True)
                feat_new = network.encode_task_features(inputs, self.cur_task, use_new=True).detach().float()
                feat_core = network.encode_task_features(inputs, self.cur_task, use_new=False).detach().float()
                drifts.append((feat_new - feat_core).cpu())

        if was_training:
            network.train()
        if not drifts:
            return None

        drift = torch.cat(drifts, dim=0).float()
        if bool(self.output_drift_center):
            drift = drift - drift.mean(dim=0, keepdim=True)
        return drift

    def _update_output_drift_bank(self, directions):
        if directions is None or directions.numel() == 0 or self.output_drift_bank_rank <= 0:
            return
        directions = F.normalize(directions.detach().float().cpu(), dim=1)
        if self._output_drift_shared_bank is None or self._output_drift_shared_bank.numel() == 0:
            candidates = directions
        else:
            candidates = torch.cat([self._output_drift_shared_bank.float().cpu(), directions], dim=0)
        try:
            q, _ = torch.linalg.qr(candidates.t(), mode="reduced")
            bank = F.normalize(q.t().contiguous(), dim=1)
        except RuntimeError:
            bank = F.normalize(candidates, dim=1)
        self._output_drift_shared_bank = bank[: int(self.output_drift_bank_rank)].cpu()

    def _estimate_output_drift_gate(self, update_bank=False):
        if not self._uses_output_drift_gate():
            return self.merge_weight

        drift = self._collect_output_drift_matrix()
        if drift is None or drift.numel() == 0 or float(drift.norm().item()) <= 1e-8:
            multiplier = float(self.output_drift_gate_default)
            stats = {
                "task": int(self.cur_task),
                "status": "empty",
                "merge_multiplier": multiplier,
                "shared_score": 0.0,
                "specific_energy": 0.0,
                "samples": 0,
                "rank": 0,
                "bank_rank": int(self._output_drift_shared_bank.size(0))
                if self._output_drift_shared_bank is not None
                else 0,
            }
            self._output_drift_last_stats = stats
            if update_bank:
                self._append_output_drift_report(stats)
            return multiplier

        try:
            _, s, vh = torch.linalg.svd(drift, full_matrices=False)
        except RuntimeError:
            drift = drift + 1e-6 * torch.randn_like(drift)
            _, s, vh = torch.linalg.svd(drift, full_matrices=False)

        rank = max(1, min(int(self.output_drift_rank), int(vh.size(0))))
        directions = F.normalize(vh[:rank].float(), dim=1)
        sigma2 = s[:rank].float().pow(2)
        energy = sigma2 / torch.clamp(s.float().pow(2).sum(), min=1e-12)
        energy_mass = float(energy.sum().item())

        if self._output_drift_shared_bank is None or self._output_drift_shared_bank.numel() == 0:
            sharedness = torch.full_like(energy, float(self.output_drift_gate_default))
            bank_rank = 0
        else:
            bank = F.normalize(self._output_drift_shared_bank.to(directions.device).float(), dim=1)
            sharedness = directions.matmul(bank.t()).pow(2).sum(dim=1).clamp(0.0, 1.0)
            bank_rank = int(bank.size(0))

        shared_score = float((energy * sharedness).sum().item() / max(energy_mass, 1e-12))
        specific_energy = float((energy * (1.0 - sharedness)).sum().item())
        multiplier = 1.0 + float(self.output_drift_gate_eta) * (
            shared_score - float(self.output_drift_gate_threshold)
        )
        multiplier = max(float(self.output_drift_gate_min), min(float(self.output_drift_gate_max), multiplier))

        stats = {
            "task": int(self.cur_task),
            "status": "ok",
            "merge_multiplier": float(multiplier),
            "shared_score": shared_score,
            "specific_energy": specific_energy,
            "energy_mass": energy_mass,
            "samples": int(drift.size(0)),
            "feature_dim": int(drift.size(1)),
            "rank": int(rank),
            "bank_rank": int(bank_rank),
            "top_energy": [float(x) for x in energy[: min(rank, 8)].tolist()],
            "top_sharedness": [float(x) for x in sharedness[: min(rank, 8)].tolist()],
        }
        self._output_drift_last_stats = stats
        logging.info(
            "[cllora_hybrid][output_drift_gate] task=%d shared=%.4f specific=%.4f "
            "energy_mass=%.4f multiplier=%.4f rank=%d bank_rank=%d samples=%d",
            self.cur_task,
            shared_score,
            specific_energy,
            energy_mass,
            float(multiplier),
            int(rank),
            int(bank_rank),
            int(drift.size(0)),
        )
        if update_bank:
            self._append_output_drift_report(stats)
            self._update_output_drift_bank(directions)
        return float(multiplier)

    def after_task(self):
        if self._uses_fborth_specific_fisher():
            self._estimate_current_specific_b_precision()

        if self.shared_update_mode in {"cllora", "cllora_no_merge", "no_merge"}:
            super().after_task()
            self.network.save_new_as_old_shared_lora()
            if hasattr(self, "train_loader_for_protonet"):
                self._refresh_logit_calibration_bank(use_new=True)
                self.network.refresh_proto_expert_bank(self.train_loader_for_protonet, self.cur_task, use_new=True)
                self.network.refresh_tuna_ref_bank(self.train_loader_for_protonet, self.cur_task, use_new=True)
                self.network.refresh_ease_lite_bank(self.train_loader_for_protonet, self.cur_task, use_new=True)
                self.network.refresh_residual_anchor_bank(self.train_loader_for_protonet, self.cur_task, use_new=True)
                self.network.refresh_specific_reuse_bank(self.train_loader_for_protonet, self.cur_task, use_new=True)
                self.network.refresh_sema_rd_bank(self.train_loader_for_protonet, self.cur_task, use_new=True)
                self.network.refresh_sema_proto_router_bank(self.train_loader_for_protonet, self.cur_task, use_new=True)
                self.network.refresh_ctnla_anchor_bank(self.train_loader_for_protonet, self.cur_task, use_new=True)
                self.network.refresh_feature_replay_router_bank(self.train_loader_for_protonet, self.cur_task, use_new=True)
                self.network.train_feature_replay_router(self.train_loader_for_protonet, self.cur_task, use_new=True)
            self.network.invalidate_wsar_basis()
            self._precision_ready = False
            return

        if not self._precision_ready:
            self._estimate_current_precision()

        drift_merge_weight = self.merge_weight
        if self._uses_output_drift_gate():
            drift_merge_weight = self._estimate_output_drift_gate(update_bank=True)

        pre_logit_calib = None
        if self._uses_logit_calib_drift() and hasattr(self, "train_loader_for_protonet"):
            pre_logit_calib = self.network.collect_logit_calibration_snapshot(
                self.train_loader_for_protonet,
                use_new=True,
            )
        pre_sema_drift = None
        if self.network.uses_sema_drift() and hasattr(self, "train_loader_for_protonet"):
            pre_sema_drift = self.network.collect_sema_drift_snapshot(
                self.train_loader_for_protonet,
                use_new=True,
            )
        pre_tier_reuse_drift = None
        if self.network.uses_tier_reuse_drift() and hasattr(self, "train_loader_for_protonet"):
            pre_tier_reuse_drift = self.network.collect_tier_reuse_drift_snapshot(
                self.train_loader_for_protonet,
                use_new=True,
            )
        pre_shared_router_drift = None
        if self.network.uses_shared_router_drift() and hasattr(self, "train_loader_for_protonet"):
            pre_shared_router_drift = self.network.collect_shared_router_drift_snapshot(
                self.train_loader_for_protonet,
                use_new=True,
            )
        pre_router_drift = None
        if self.network.uses_router_drift() and hasattr(self, "train_loader_for_protonet"):
            pre_router_drift = self.network.collect_router_drift_snapshot(
                self.train_loader_for_protonet,
                use_new=True,
            )
        pre_router_distill_drift = None
        if self.network.uses_router_distill_drift() and hasattr(self, "train_loader_for_protonet"):
            pre_router_distill_drift = self.network.collect_router_distill_drift_snapshot(
                self.train_loader_for_protonet,
                use_new=True,
            )
        pre_feature_replay_drift = None
        if self.network.uses_feature_replay_router_drift() and hasattr(self, "train_loader_for_protonet"):
            pre_feature_replay_drift = self.network.collect_feature_replay_router_drift_snapshot(
                self.train_loader_for_protonet,
                use_new=True,
            )
        pre_ctnla_drift = None
        if self.network.uses_ctnla_drift() and hasattr(self, "train_loader_for_protonet"):
            pre_ctnla_drift = self.network.collect_ctnla_drift_snapshot(
                self.train_loader_for_protonet,
                self.cur_task,
                use_new=True,
            )
        pre_fc_drift = None
        if self.network.uses_fc_drift_refresh() and hasattr(self, "train_loader_for_protonet"):
            pre_fc_drift = self.network.collect_fc_drift_snapshot(
                self.train_loader_for_protonet,
                use_new=True,
            )

        # MTDC: cache (x, f_old) anchors before merge. By default this uses the
        # task-agnostic full core path; interface-space pilots can switch it to
        # the shared prefix via `mtdc_feature_source=interface`.
        mtdc_bank = getattr(self.network, "mtdc", None)
        if (
            mtdc_bank is not None
            and mtdc_bank.enabled
            and hasattr(self, "train_loader_for_protonet")
        ):
            self.network.image_encoder.eval()
            mtdc_bank.collect_pre_merge_anchors(
                encode_fn=lambda x: self._mtdc_encode_features(x, use_new=True),
                loader=self.train_loader_for_protonet,
                device=self.device,
                basis_fn=lambda: self.network.mtdc_stable_basis(
                    max_dim=getattr(mtdc_bank, "stable_basis_dim", 128)
                ),
            )

        super().after_task()
        self.network.merge_shared_new_into_core(
            variant=self.fisher_variant,
            damping=self.fisher_damping,
            rho=self.fisher_precision_rho,
            merge_weight=drift_merge_weight,
            task_index=self.cur_task + 1,
            update_precision=True,
            reset_new=True,
        )
        if self.network.uses_absorption():
            absorption_stats = self.network.absorb_specific_mean(self.cur_task)
            logging.info(
                "[cllora_hybrid][absorption] task=%d stats=%s",
                self.cur_task,
                absorption_stats,
            )

        # MTDC: drift-transfer all old-class prototypes to the new shared space,
        # then refresh current task prototypes in the new shared space
        if (
            mtdc_bank is not None
            and mtdc_bank.enabled
            and hasattr(self, "train_loader_for_protonet")
        ):
            self.network.image_encoder.eval()
            drift_stats = mtdc_bank.apply_drift_after_merge(
                encode_fn=lambda x: self._mtdc_encode_features(x, use_new=True),
                device=self.device,
                basis_fn=lambda: self.network.mtdc_stable_basis(
                    max_dim=getattr(mtdc_bank, "stable_basis_dim", 128)
                ),
            )
            start_cls, end_cls = self.network._task_class_range(self.cur_task)
            refresh_stats = mtdc_bank.refresh_task_prototypes(
                encode_fn=lambda x: self._mtdc_encode_features(x, use_new=True),
                loader=self.train_loader_for_protonet,
                task_id=self.cur_task,
                class_range=(start_cls, end_cls),
                device=self.device,
            )
            logging.info(
                "[cllora_hybrid][mtdc] task=%d drift_updated=%s refresh=%s",
                self.cur_task,
                drift_stats,
                refresh_stats,
            )
            # Router-hit diagnostic: how well does the (drift-compensated)
            # prototype bank route samples to the correct task?
            if getattr(self, "test_loader", None) is not None:
                from utils.mtdc_proto import router_hit_at_k
                hit_stats = router_hit_at_k(
                    bank=mtdc_bank,
                    encode_fn=lambda x: self._mtdc_encode_features(x, use_new=True),
                    loader=self.test_loader,
                    device=self.device,
                    ks=(1, 2, 3),
                )
                if hit_stats is not None:
                    logging.info(
                        "[cllora_hybrid][mtdc_router_hit] task=%d hit@1=%.4f hit@2=%.4f hit@3=%.4f total=%d",
                        self.cur_task,
                        hit_stats["hit@1"],
                        hit_stats["hit@2"],
                        hit_stats["hit@3"],
                        hit_stats["total"],
                    )
                    logging.info(
                        "[cllora_hybrid][mtdc_router_hit_per_task] task=%d %s",
                        self.cur_task,
                        {t: f"{v:.3f}" for t, v in hit_stats["per_task_hit@1"].items()},
                    )
                stable_basis = getattr(mtdc_bank, "stable_basis", None)
                svd_alpha = float(getattr(mtdc_bank, "svd_score_alpha", 0.0))
                if stable_basis is not None and svd_alpha > 0.0:
                    hit_svd = router_hit_at_k(
                        bank=mtdc_bank,
                        encode_fn=lambda x: self._mtdc_encode_features(x, use_new=True),
                        loader=self.test_loader,
                        device=self.device,
                        ks=(1, 2, 3),
                        basis=stable_basis,
                        basis_alpha=svd_alpha,
                    )
                    if hit_svd is not None:
                        logging.info(
                            "[cllora_hybrid][mtdc_router_hit_svd] task=%d alpha=%.2f hit@1=%.4f hit@2=%.4f hit@3=%.4f total=%d",
                            self.cur_task,
                            svd_alpha,
                            hit_svd["hit@1"],
                            hit_svd["hit@2"],
                            hit_svd["hit@3"],
                            hit_svd["total"],
                        )
        if hasattr(self, "train_loader_for_protonet"):
            if self.network.uses_sema_drift():
                post_sema_drift = self.network.collect_sema_drift_snapshot(
                    self.train_loader_for_protonet,
                    use_new=True,
                )
                self.network.apply_sema_drift_transport(
                    pre_sema_drift,
                    post_sema_drift,
                    current_task=self.cur_task,
                )
            if self.network.uses_tier_reuse_drift():
                post_tier_reuse_drift = self.network.collect_tier_reuse_drift_snapshot(
                    self.train_loader_for_protonet,
                    use_new=True,
                )
                self.network.apply_tier_reuse_drift_transport(
                    pre_tier_reuse_drift,
                    post_tier_reuse_drift,
                    current_task=self.cur_task,
                )
            if self.network.uses_shared_router_drift():
                post_shared_router_drift = self.network.collect_shared_router_drift_snapshot(
                    self.train_loader_for_protonet,
                    use_new=True,
                )
                self.network.apply_shared_router_drift_transport(
                    pre_shared_router_drift,
                    post_shared_router_drift,
                    current_task=self.cur_task,
                )
            if self.network.uses_router_drift():
                post_router_drift = self.network.collect_router_drift_snapshot(
                    self.train_loader_for_protonet,
                    use_new=True,
                )
                self.network.apply_router_drift_transport(
                    pre_router_drift,
                    post_router_drift,
                    current_task=self.cur_task,
                )
            if self.network.uses_router_distill_drift():
                post_router_distill_drift = self.network.collect_router_distill_drift_snapshot(
                    self.train_loader_for_protonet,
                    use_new=True,
                )
                self.network.apply_router_distill_drift_transport(
                    pre_router_distill_drift,
                    post_router_distill_drift,
                    current_task=self.cur_task,
                )
            if self.network.uses_feature_replay_router_drift():
                post_feature_replay_drift = self.network.collect_feature_replay_router_drift_snapshot(
                    self.train_loader_for_protonet,
                    use_new=True,
                )
                self.network.apply_feature_replay_router_drift_transport(
                    pre_feature_replay_drift,
                    post_feature_replay_drift,
                    current_task=self.cur_task,
                )
            if self.network.uses_ctnla_drift():
                post_ctnla_drift = self.network.collect_ctnla_drift_snapshot(
                    self.train_loader_for_protonet,
                    self.cur_task,
                    use_new=True,
                )
                self.network.apply_ctnla_drift_transport(
                    pre_ctnla_drift,
                    post_ctnla_drift,
                    current_task=self.cur_task,
                )
            post_fc_drift = None
            if self.network.uses_fc_drift_refresh():
                post_fc_drift = self.network.collect_fc_drift_snapshot(
                    self.train_loader_for_protonet,
                    use_new=True,
                )
            self.network.replace_fc(self.train_loader_for_protonet)
            if self.network.uses_fc_drift_refresh():
                self.network.apply_fc_drift_refresh(
                    pre_fc_drift,
                    post_fc_drift,
                    current_task=self.cur_task,
                )
            self.network.refresh_proto_expert_bank(self.train_loader_for_protonet, self.cur_task, use_new=True)
            self.network.refresh_tuna_ref_bank(self.train_loader_for_protonet, self.cur_task, use_new=True)
            self.network.refresh_ease_lite_bank(self.train_loader_for_protonet, self.cur_task, use_new=True)
            self.network.refresh_residual_anchor_bank(self.train_loader_for_protonet, self.cur_task, use_new=True)
            self.network.refresh_specific_reuse_bank(self.train_loader_for_protonet, self.cur_task, use_new=True)
            self.network.refresh_router_bank(self.train_loader_for_protonet, self.cur_task)
            self.network.refresh_adapter_prior_bank(self.train_loader_for_protonet, self.cur_task)
            self.network.refresh_shared_router_bank(self.train_loader_for_protonet, self.cur_task)
            self.network.refresh_sema_feature_bank(self.train_loader_for_protonet, self.cur_task)
            self.network.refresh_sema_rd_bank(self.train_loader_for_protonet, self.cur_task, use_new=True)
            self.network.refresh_sema_proto_router_bank(self.train_loader_for_protonet, self.cur_task, use_new=True)
            self.network.refresh_ctnla_anchor_bank(self.train_loader_for_protonet, self.cur_task, use_new=True)
            self.network.refresh_feature_replay_router_bank(self.train_loader_for_protonet, self.cur_task, use_new=True)
            self.network.rebuild_shadow_groups()
            self.network.train_router_distiller(self.train_loader_for_protonet, self.cur_task)
            self.network.train_feature_replay_router(self.train_loader_for_protonet, self.cur_task, use_new=True)
            if self._uses_logit_calib_drift():
                post_logit_calib = self.network.collect_logit_calibration_snapshot(
                    self.train_loader_for_protonet,
                    use_new=True,
                )
                self.network.apply_logit_calibration_drift(pre_logit_calib, post_logit_calib)
            if self._uses_logit_calibration():
                self._refresh_logit_calibration_bank(use_new=True)
        self.network.save_old_shared_lora()
        self.network.invalidate_wsar_basis()
        self._precision_ready = False

    def _train_function(self, train_loader, optimizer, scheduler):
        tier_feature_frozen = self._active_network().is_tier_reuse_feature_frozen(self.cur_task)
        effective_epochs = int(self.epochs)
        if tier_feature_frozen and self.tier_reuse_epochs_t0 > 0:
            effective_epochs = max(1, min(effective_epochs, int(self.tier_reuse_epochs_t0)))
            logging.info(
                "[cllora_hybrid][tier_reuse] task=%d T0 feature path frozen; "
                "using %d/%d training epochs",
                self.cur_task,
                effective_epochs,
                self.epochs,
            )
        prog_bar = tqdm(range(effective_epochs))
        use_wsar = (self.cur_task >= self.wsar_warmup) and (self.wsar_lambda > 0) and not tier_feature_frozen
        use_fborth = (
            self.fisher_b_orth_enabled
            and self.fisher_b_orth_lambda > 0.0
            and self.cur_task >= self.fisher_b_orth_warmup_task
            and not tier_feature_frozen
        )

        if use_wsar:
            self.network.prepare_wsar_basis()
        if use_fborth:
            self.network.prepare_fisher_b_orth_basis(
                task_id=self.cur_task,
                source=self.fisher_b_orth_source,
                max_basis=self.fisher_b_orth_max_basis,
                eps=self.fisher_b_orth_eps,
            )

        for _, epoch in enumerate(prog_bar):
            self.network.train()
            ce_losses = 0.0
            wsar_losses = 0.0
            care_lite_losses = 0.0
            ctnla_losses = 0.0
            bounded_anchor_losses = 0.0
            bounded_orthogonal_losses = 0.0
            bounded_norm_losses = 0.0
            bounded_norm_ratio_sum = 0.0
            bounded_anchor_batches = 0
            bounded_orthogonal_batches = 0
            bounded_norm_batches = 0
            bounded_norm_ratio_batches = 0
            bounded_beta_sum = 0.0
            bounded_beta_batches = 0
            fborth_losses = 0.0
            fborth_batches = 0
            core_error_specific_losses = 0.0
            core_error_specific_weight_sum = 0.0
            core_error_specific_core_acc_sum = 0.0
            core_error_specific_batches = 0
            residual_mix_losses = 0.0
            residual_mix_alpha_sum = 0.0
            residual_mix_old_count_sum = 0.0
            residual_mix_batches = 0
            core_full_cycle_bi_losses = 0.0
            core_full_cycle_cyc_losses = 0.0
            core_full_cycle_cos_sum = 0.0
            core_full_cycle_batches = 0
            old_new_cycle_bi_losses = 0.0
            old_new_cycle_cyc_losses = 0.0
            old_new_cycle_cos_sum = 0.0
            old_new_cycle_batches = 0
            interface_cycle_bi_losses = 0.0
            interface_cycle_cyc_losses = 0.0
            interface_cycle_cos_sum = 0.0
            interface_cycle_batches = 0
            ctnla_active_batches = 0
            ctnla_violation = 0.0
            ctnla_weights = 0.0
            acs_losses = 0.0
            acs_ce_losses = 0.0
            acs_band_losses = 0.0
            acs_margins = 0.0
            acs_old_max = 0.0
            acs_weight_sum = 0.0
            acs_batches = 0
            fa_losses = 0.0
            fa_weight_sum = 0.0
            fa_prev_count_sum = 0.0
            fa_batches = 0
            mtdc_losses = 0.0
            mtdc_batches = 0
            layer_gate_losses = 0.0
            layer_gate_budget_losses = 0.0
            layer_gate_overlap_losses = 0.0
            layer_gate_binary_losses = 0.0
            layer_gate_core_sum = 0.0
            layer_gate_residual_sum = 0.0
            layer_gate_batches = 0
            correct, total = 0, 0

            for _, inputs, targets in train_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                mask = (targets >= self.known_classes).nonzero().view(-1)
                inputs = torch.index_select(inputs, 0, mask)
                targets = torch.index_select(targets, 0, mask) - self.known_classes

                if self.cur_task > 0 and self.kd_ratio > 0:
                    logits_kd, logits_teacher = self.network.forward_kd(inputs)
                    loss_kd = self.kd_ratio * KD_loss(logits_kd, logits_teacher, T=self.temperature)
                    optimizer.zero_grad()
                    loss_kd.backward()
                    self._apply_gradient_reassignment()
                    optimizer.step()
                    self._clamp_current_block_weights()

                outputs = self.network(inputs, self.cur_task)
                logits = outputs["logits"]
                loss_ce = F.cross_entropy(logits, targets)
                loss = loss_ce
                aux_core_features = self._compute_aux_core_features(
                    inputs,
                    epoch=epoch,
                    total_epochs=effective_epochs,
                )
                ces_core_features = self._compute_core_error_specific_features(
                    inputs,
                    aux_core_features,
                    epoch=epoch,
                    total_epochs=effective_epochs,
                )
                ces_term, ces_meta = self._compute_core_error_specific_loss(
                    targets,
                    logits,
                    ces_core_features,
                    epoch=epoch,
                    total_epochs=effective_epochs,
                )
                if ces_term is not None:
                    loss = loss + ces_term
                    core_error_specific_losses += float(ces_meta["loss"])
                    core_error_specific_weight_sum += float(ces_meta["sample_weight"])
                    core_error_specific_core_acc_sum += float(ces_meta["core_acc"])
                    core_error_specific_batches += 1
                rmc_term, rmc_meta = self._compute_residual_mix_consistency_loss(
                    inputs,
                    targets,
                    outputs.get("features", None),
                    aux_core_features,
                    epoch=epoch,
                    total_epochs=effective_epochs,
                )
                if rmc_term is not None:
                    loss = loss + rmc_term
                    residual_mix_losses += float(rmc_meta["loss"])
                    residual_mix_alpha_sum += float(rmc_meta["alpha"])
                    residual_mix_old_count_sum += float(rmc_meta["old_count"])
                    residual_mix_batches += 1
                cfc_term, cfc_meta = self._compute_core_full_cycle_loss(
                    outputs.get("features", None),
                    aux_core_features,
                    epoch=epoch,
                    total_epochs=effective_epochs,
                )
                if cfc_term is not None:
                    loss = loss + cfc_term
                    core_full_cycle_bi_losses += float(cfc_meta["bi"])
                    core_full_cycle_cyc_losses += float(cfc_meta["cycle"])
                    core_full_cycle_cos_sum += float(cfc_meta["cos"])
                    core_full_cycle_batches += 1
                onc_term, onc_meta = self._compute_old_new_cycle_loss(
                    inputs,
                    outputs.get("features", None),
                    epoch=epoch,
                    total_epochs=effective_epochs,
                )
                if onc_term is not None:
                    loss = loss + onc_term
                    old_new_cycle_bi_losses += float(onc_meta["bi"])
                    old_new_cycle_cyc_losses += float(onc_meta["cycle"])
                    old_new_cycle_cos_sum += float(onc_meta["cos"])
                    old_new_cycle_batches += 1
                ic_term, ic_meta = self._compute_interface_cycle_loss(
                    inputs,
                    epoch=epoch,
                    total_epochs=effective_epochs,
                )
                if ic_term is not None:
                    loss = loss + ic_term
                    interface_cycle_bi_losses += float(ic_meta["bi"])
                    interface_cycle_cyc_losses += float(ic_meta["cycle"])
                    interface_cycle_cos_sum += float(ic_meta["cos"])
                    interface_cycle_batches += 1
                acs_term, acs_meta = self._compute_allscan_consistency_loss(
                    inputs,
                    targets,
                    logits,
                    epoch=epoch,
                    total_epochs=effective_epochs,
                )
                if acs_term is not None:
                    if not self.allscan_consistency_selection_only:
                        loss = loss + acs_term
                    acs_losses += float(acs_term.detach().item())
                    acs_ce_losses += float(acs_meta["ce"])
                    acs_band_losses += float(acs_meta["band"])
                    acs_margins += float(acs_meta["margin"])
                    acs_old_max += float(acs_meta["old_max"])
                    acs_weight_sum += float(acs_meta["weight"])
                    acs_batches += 1
                fa_term, fa_meta = self._compute_feature_alignment_loss(
                    inputs,
                    targets,
                    outputs.get("features", None),
                    epoch=epoch,
                    total_epochs=effective_epochs,
                )
                if fa_term is not None:
                    loss = loss + fa_term
                    fa_losses += float(fa_meta["loss"])
                    fa_weight_sum += float(fa_meta["weight"])
                    fa_prev_count_sum += float(fa_meta["prev_count"])
                    fa_batches += 1
                ctnla_term = None
                bounded_anchor = outputs.get("bounded_residual_anchor_loss", None)
                if (
                    bounded_anchor is not None
                    and self.bounded_residual_anchor_lambda > 0.0
                    and getattr(bounded_anchor, "requires_grad", False)
                ):
                    loss = loss + self.bounded_residual_anchor_lambda * bounded_anchor
                    bounded_anchor_losses += float(bounded_anchor.detach().item())
                    bounded_anchor_batches += 1
                bounded_orthogonal = outputs.get("bounded_residual_orthogonal_loss", None)
                if (
                    bounded_orthogonal is not None
                    and self.bounded_residual_orthogonal_lambda > 0.0
                    and getattr(bounded_orthogonal, "requires_grad", False)
                ):
                    loss = loss + self.bounded_residual_orthogonal_lambda * bounded_orthogonal
                    bounded_orthogonal_losses += float(bounded_orthogonal.detach().item())
                    bounded_orthogonal_batches += 1
                bounded_norm = outputs.get("bounded_residual_norm_loss", None)
                if (
                    bounded_norm is not None
                    and self.bounded_residual_norm_lambda > 0.0
                    and getattr(bounded_norm, "requires_grad", False)
                ):
                    loss = loss + self.bounded_residual_norm_lambda * bounded_norm
                    bounded_norm_losses += float(bounded_norm.detach().item())
                    bounded_norm_batches += 1
                bounded_norm_ratio = outputs.get("bounded_residual_norm_ratio", None)
                if bounded_norm_ratio is not None:
                    bounded_norm_ratio_sum += float(bounded_norm_ratio.detach().item())
                    bounded_norm_ratio_batches += 1
                if "bounded_residual_beta" in outputs:
                    bounded_beta_sum += float(outputs["bounded_residual_beta"].detach().item())
                    bounded_beta_batches += 1
                if use_fborth:
                    fborth_loss = self.network.compute_fisher_b_orth_loss(
                        self.cur_task,
                        normalize_b=self.fisher_b_orth_normalize_b,
                        eps=self.fisher_b_orth_eps,
                    )
                    if getattr(fborth_loss, "requires_grad", False):
                        loss = loss + self.fisher_b_orth_lambda * fborth_loss
                        fborth_losses += float(fborth_loss.detach().item())
                        fborth_batches += 1

                active_network = self.network.module if isinstance(self.network, nn.DataParallel) else self.network
                layer_gate_term, layer_gate_meta = active_network.compute_layer_gate_loss()
                if layer_gate_term is not None:
                    loss = loss + layer_gate_term
                    layer_gate_losses += float(layer_gate_meta.get("loss", 0.0))
                    layer_gate_budget_losses += float(layer_gate_meta.get("budget", 0.0))
                    layer_gate_overlap_losses += float(layer_gate_meta.get("overlap", 0.0))
                    layer_gate_binary_losses += float(layer_gate_meta.get("binary", 0.0))
                    layer_gate_core_sum += float(layer_gate_meta.get("core_sum", 0.0))
                    layer_gate_residual_sum += float(layer_gate_meta.get("residual_sum", 0.0))
                    layer_gate_batches += 1
                ctnla_weight = 0.0
                if active_network.uses_ctnla():
                    ctnla_weight = active_network.ctnla_effective_weight(
                        task_id=self.cur_task,
                        epoch=epoch + 1,
                        total_epochs=effective_epochs,
                    )
                if ctnla_weight > 0.0:
                    ctnla_loss, ctnla_meta = active_network.compute_ctnla_loss(
                        outputs.get("features", None),
                        logits,
                        targets,
                        self.cur_task,
                    )
                    ctnla_term = ctnla_weight * ctnla_loss
                    if not self.ctnla_stop_block_weight_grad:
                        loss = loss + ctnla_term
                    if ctnla_meta.get("active", 0.0) > 0.0:
                        ctnla_losses += ctnla_loss.item()
                        ctnla_violation += float(ctnla_meta.get("violation", 0.0))
                        ctnla_weights += ctnla_weight
                        ctnla_active_batches += 1

                if self.care_lite_loss_weight > 0.0 and active_network.uses_care_lite():
                    care_lite_loss = active_network.care_lite_router_loss(inputs, self.cur_task, targets)
                    loss = loss + self.care_lite_loss_weight * care_lite_loss
                    care_lite_losses += care_lite_loss.item()

                if self.cur_task > 0 and not tier_feature_frozen and self.block_weight_orth_lambda > 0.0:
                    blk_weights = self.network.image_encoder.block_weights
                    loss_orth = Orthogonality_loss(blk_weights[: self.cur_task], blk_weights[self.cur_task])
                    loss = loss + self.block_weight_orth_lambda * loss_orth

                # Prototype-anchored FA loss (uses MTDC bank as anchors).
                # Guarded by `len(bank) > 0` so task 0 (empty bank) skips the
                # extra forward entirely — preserves bit-exact comparability
                # with the baseline up until the FA loss has anything to do.
                proto_fa = getattr(self.network, "proto_fa", None)
                if (
                    proto_fa is not None
                    and proto_fa.enabled
                    and proto_fa.loss_weight(epoch, effective_epochs) > 0.0
                    and len(proto_fa.bank.bank) > 0
                ):
                    shared_feats = self._proto_fa_encode_features(inputs, use_new=True)
                    targets_global = targets + self.known_classes
                    proto_loss = proto_fa.contrast_loss(
                        shared_feats, targets_global, self.device,
                    )
                    if proto_loss is not None:
                        w_pf = proto_fa.loss_weight(epoch, effective_epochs)
                        loss = loss + w_pf * proto_loss
                        mtdc_losses += float(proto_loss.detach().item())
                        mtdc_batches += 1

                if use_wsar:
                    wsar_loss = self.network.compute_wsar_loss()
                    loss = loss + self.wsar_lambda * wsar_loss
                    wsar_losses += wsar_loss.item()

                optimizer.zero_grad()
                acs_selection_grads = None
                if (
                    self.allscan_consistency_selection_only
                    and acs_term is not None
                    and getattr(acs_term, "requires_grad", False)
                ):
                    acs_selection_grads = self._capture_current_selection_grads(acs_term)
                    optimizer.zero_grad()

                stop_ctnla_bw_grad = (
                    self.ctnla_stop_block_weight_grad
                    and ctnla_term is not None
                    and getattr(ctnla_term, "requires_grad", False)
                )
                if stop_ctnla_bw_grad:
                    loss.backward(retain_graph=True)
                    block_weights = self._current_block_weights()
                    block_weight_grad = (
                        None if block_weights.grad is None else block_weights.grad.detach().clone()
                    )
                    ctnla_term.backward()
                    if block_weight_grad is None:
                        block_weights.grad = None
                    elif block_weights.grad is None:
                        block_weights.grad = block_weight_grad
                    else:
                        block_weights.grad.copy_(block_weight_grad)
                else:
                    loss.backward()
                if acs_selection_grads:
                    self._add_selection_grads(acs_selection_grads)
                optimizer.step()
                self._clamp_current_block_weights()

                ce_losses += loss_ce.item()
                _, preds = torch.max(logits, dim=1)
                correct += preds.eq(targets.expand_as(preds)).cpu().sum()
                total += len(targets)

            scheduler.step()
            active_network = self._active_network()
            if active_network.uses_sema():
                sema_applied = active_network.maybe_apply_sema_probe_blend(
                    getattr(self, "sema_probe_loader", train_loader),
                    self.cur_task,
                    epoch + 1,
                    use_new=True,
                )
                if sema_applied:
                    optimizer.state.clear()
                    self._clamp_current_block_weights()
            train_acc = np.around(tensor2numpy(correct) * 100 / total, decimals=2)

            if use_wsar:
                info = (
                    f"Task {self.cur_task}, Epoch {epoch + 1}/{effective_epochs} => "
                    f"CE {ce_losses / len(train_loader):.3f}, "
                    f"WSAR {wsar_losses / len(train_loader):.4f}, "
                    f"CTNLA {ctnla_losses / max(ctnla_active_batches, 1):.4f}, "
                    f"CTNLA_v {ctnla_violation / max(ctnla_active_batches, 1):.3f}, "
                    f"CTNLA_w {ctnla_weights / max(ctnla_active_batches, 1):.4f}, "
                    f"Care {care_lite_losses / len(train_loader):.4f}, "
                    f"BRAnchor {bounded_anchor_losses / max(bounded_anchor_batches, 1):.4f}, "
                    f"BROrth {bounded_orthogonal_losses / max(bounded_orthogonal_batches, 1):.4f}, "
                    f"BRNorm {bounded_norm_losses / max(bounded_norm_batches, 1):.4f}, "
                    f"BRRatio {bounded_norm_ratio_sum / max(bounded_norm_ratio_batches, 1):.4f}, "
                    f"BRBeta {bounded_beta_sum / max(bounded_beta_batches, 1):.4f}, "
                    f"FBOrth {fborth_losses / max(fborth_batches, 1):.4f}, "
                    f"CES {core_error_specific_losses / max(core_error_specific_batches, 1):.4f}, "
                    f"CESw {core_error_specific_weight_sum / max(core_error_specific_batches, 1):.3f}, "
                    f"CEScore {core_error_specific_core_acc_sum / max(core_error_specific_batches, 1):.3f}, "
                    f"RMC {residual_mix_losses / max(residual_mix_batches, 1):.4f}, "
                    f"RMCa {residual_mix_alpha_sum / max(residual_mix_batches, 1):.3f}, "
                    f"RMCk {residual_mix_old_count_sum / max(residual_mix_batches, 1):.1f}, "
                    f"CFCbi {core_full_cycle_bi_losses / max(core_full_cycle_batches, 1):.4f}, "
                    f"CFCcyc {core_full_cycle_cyc_losses / max(core_full_cycle_batches, 1):.4f}, "
                    f"CFCcos {core_full_cycle_cos_sum / max(core_full_cycle_batches, 1):.3f}, "
                    f"ONCbi {old_new_cycle_bi_losses / max(old_new_cycle_batches, 1):.4f}, "
                    f"ONCcyc {old_new_cycle_cyc_losses / max(old_new_cycle_batches, 1):.4f}, "
                    f"ONCcos {old_new_cycle_cos_sum / max(old_new_cycle_batches, 1):.3f}, "
                    f"ICbi {interface_cycle_bi_losses / max(interface_cycle_batches, 1):.4f}, "
                    f"ICcyc {interface_cycle_cyc_losses / max(interface_cycle_batches, 1):.4f}, "
                    f"ICcos {interface_cycle_cos_sum / max(interface_cycle_batches, 1):.3f}, "
                    f"ACS {acs_losses / max(acs_batches, 1):.4f}, "
                    f"ACSce {acs_ce_losses / max(acs_batches, 1):.4f}, "
                    f"ACSband {acs_band_losses / max(acs_batches, 1):.4f}, "
                    f"ACSm {acs_margins / max(acs_batches, 1):.4f}, "
                    f"ACSw {acs_weight_sum / max(acs_batches, 1):.3f}, "
                    f"FA {fa_losses / max(fa_batches, 1):.4f}, "
                    f"FAw {fa_weight_sum / max(fa_batches, 1):.3f}, "
                    f"FAk {fa_prev_count_sum / max(fa_batches, 1):.1f}, "
                    f"MTDC {mtdc_losses / max(mtdc_batches, 1):.4f}, "
                    f"LGate {layer_gate_losses / max(layer_gate_batches, 1):.4f}, "
                    f"LGb {layer_gate_budget_losses / max(layer_gate_batches, 1):.4f}, "
                    f"LGov {layer_gate_overlap_losses / max(layer_gate_batches, 1):.4f}, "
                    f"LGbin {layer_gate_binary_losses / max(layer_gate_batches, 1):.4f}, "
                    f"LGc {layer_gate_core_sum / max(layer_gate_batches, 1):.2f}, "
                    f"LGr {layer_gate_residual_sum / max(layer_gate_batches, 1):.2f}, "
                    f"Train_accy {train_acc:.2f}"
                )
            else:
                info = (
                    f"Task {self.cur_task}, Epoch {epoch + 1}/{effective_epochs} => "
                    f"Loss {ce_losses / len(train_loader):.3f}, "
                    f"CTNLA {ctnla_losses / max(ctnla_active_batches, 1):.4f}, "
                    f"CTNLA_v {ctnla_violation / max(ctnla_active_batches, 1):.3f}, "
                    f"CTNLA_w {ctnla_weights / max(ctnla_active_batches, 1):.4f}, "
                    f"Care {care_lite_losses / len(train_loader):.4f}, "
                    f"BRAnchor {bounded_anchor_losses / max(bounded_anchor_batches, 1):.4f}, "
                    f"BROrth {bounded_orthogonal_losses / max(bounded_orthogonal_batches, 1):.4f}, "
                    f"BRNorm {bounded_norm_losses / max(bounded_norm_batches, 1):.4f}, "
                    f"BRRatio {bounded_norm_ratio_sum / max(bounded_norm_ratio_batches, 1):.4f}, "
                    f"BRBeta {bounded_beta_sum / max(bounded_beta_batches, 1):.4f}, "
                    f"FBOrth {fborth_losses / max(fborth_batches, 1):.4f}, "
                    f"CES {core_error_specific_losses / max(core_error_specific_batches, 1):.4f}, "
                    f"CESw {core_error_specific_weight_sum / max(core_error_specific_batches, 1):.3f}, "
                    f"CEScore {core_error_specific_core_acc_sum / max(core_error_specific_batches, 1):.3f}, "
                    f"RMC {residual_mix_losses / max(residual_mix_batches, 1):.4f}, "
                    f"RMCa {residual_mix_alpha_sum / max(residual_mix_batches, 1):.3f}, "
                    f"RMCk {residual_mix_old_count_sum / max(residual_mix_batches, 1):.1f}, "
                    f"CFCbi {core_full_cycle_bi_losses / max(core_full_cycle_batches, 1):.4f}, "
                    f"CFCcyc {core_full_cycle_cyc_losses / max(core_full_cycle_batches, 1):.4f}, "
                    f"CFCcos {core_full_cycle_cos_sum / max(core_full_cycle_batches, 1):.3f}, "
                    f"ONCbi {old_new_cycle_bi_losses / max(old_new_cycle_batches, 1):.4f}, "
                    f"ONCcyc {old_new_cycle_cyc_losses / max(old_new_cycle_batches, 1):.4f}, "
                    f"ONCcos {old_new_cycle_cos_sum / max(old_new_cycle_batches, 1):.3f}, "
                    f"ICbi {interface_cycle_bi_losses / max(interface_cycle_batches, 1):.4f}, "
                    f"ICcyc {interface_cycle_cyc_losses / max(interface_cycle_batches, 1):.4f}, "
                    f"ICcos {interface_cycle_cos_sum / max(interface_cycle_batches, 1):.3f}, "
                    f"ACS {acs_losses / max(acs_batches, 1):.4f}, "
                    f"ACSce {acs_ce_losses / max(acs_batches, 1):.4f}, "
                    f"ACSband {acs_band_losses / max(acs_batches, 1):.4f}, "
                    f"ACSm {acs_margins / max(acs_batches, 1):.4f}, "
                    f"ACSw {acs_weight_sum / max(acs_batches, 1):.3f}, "
                    f"FA {fa_losses / max(fa_batches, 1):.4f}, "
                    f"FAw {fa_weight_sum / max(fa_batches, 1):.3f}, "
                    f"FAk {fa_prev_count_sum / max(fa_batches, 1):.1f}, "
                    f"MTDC {mtdc_losses / max(mtdc_batches, 1):.4f}, "
                    f"LGate {layer_gate_losses / max(layer_gate_batches, 1):.4f}, "
                    f"LGb {layer_gate_budget_losses / max(layer_gate_batches, 1):.4f}, "
                    f"LGov {layer_gate_overlap_losses / max(layer_gate_batches, 1):.4f}, "
                    f"LGbin {layer_gate_binary_losses / max(layer_gate_batches, 1):.4f}, "
                    f"LGc {layer_gate_core_sum / max(layer_gate_batches, 1):.2f}, "
                    f"LGr {layer_gate_residual_sum / max(layer_gate_batches, 1):.2f}, "
                    f"Train_accy {train_acc:.2f}"
                )
            prog_bar.set_description(info)

        logging.info(info)
        self._active_network().log_bounded_residual_state(self.cur_task)
        self._active_network().log_layer_gate_state(self.cur_task)
        self._calibrate_current_block_weights(train_loader)
        self._estimate_current_precision()

    def _active_network(self):
        return self.network.module if isinstance(self.network, nn.DataParallel) else self.network

    def _uses_class_stat_ca(self):
        return (
            bool(self.class_stat_ca_enabled)
            and self.class_stat_ca_samples_per_class > 0
            and self.class_stat_ca_epochs > 0
        )

    def _class_stat_ca_features(self, inputs, use_new=True):
        if self.class_stat_ca_feature_source not in {"task_concat", "concat", "all_tasks"}:
            raise ValueError(
                f"Unsupported class_stat_ca_feature_source: {self.class_stat_ca_feature_source}"
            )
        network = self._active_network()
        features = [
            network.encode_task_features(inputs, task_id, use_new=use_new).detach().float()
            for task_id in range(self.cur_task + 1)
        ]
        return torch.cat(features, dim=1)

    def _update_class_stat_ca_stats(self, train_loader, use_new=True):
        if not self._uses_class_stat_ca() or train_loader is None:
            return 0
        cov_mode = str(self.class_stat_ca_cov).lower()
        if cov_mode in {"local_full", "full", "local_shrink", "shrink", "shrink_full"}:
            return self._update_class_stat_ca_local_full_stats(train_loader, use_new=use_new)
        if cov_mode not in {"diag", "diagonal"}:
            logging.info(
                "[cllora_hybrid][class_stat_ca] cov=%s requested; using diagonal covariance",
                self.class_stat_ca_cov,
            )

        network = self._active_network()
        was_training = network.training
        network.eval()
        sums, sq_sums, counts = {}, {}, {}

        with torch.no_grad():
            for _, inputs, targets in train_loader:
                inputs = inputs.to(self.device)
                targets_cpu = targets.detach().cpu().long()
                features = self._class_stat_ca_features(inputs, use_new=use_new).detach().cpu()
                for cls in torch.unique(targets_cpu).tolist():
                    cls = int(cls)
                    mask = targets_cpu == cls
                    if not bool(mask.any().item()):
                        continue
                    cls_features = features[mask].float()
                    cls_sum = cls_features.sum(dim=0)
                    cls_sq_sum = cls_features.pow(2).sum(dim=0)
                    if cls not in sums:
                        sums[cls] = cls_sum
                        sq_sums[cls] = cls_sq_sum
                        counts[cls] = int(cls_features.size(0))
                    else:
                        sums[cls] += cls_sum
                        sq_sums[cls] += cls_sq_sum
                        counts[cls] += int(cls_features.size(0))

        updated = 0
        for cls in sorted(sums):
            count = max(1, int(counts[cls]))
            mean = sums[cls] / float(count)
            var = sq_sums[cls] / float(count) - mean.pow(2)
            var = var.clamp_min(float(self.class_stat_ca_var_floor))
            self._class_stat_ca_stats[int(cls)] = {
                "mean": mean.cpu(),
                "var": var.cpu(),
                "count": count,
                "task_id": int(self.cur_task),
                "num_tasks": int(self.cur_task + 1),
                "cov_kind": "diag",
            }
            updated += 1

        if was_training:
            network.train()
        logging.info(
            "[cllora_hybrid][class_stat_ca] task=%d updated_classes=%d total_stats=%d feature_dim=%d",
            self.cur_task,
            updated,
            len(self._class_stat_ca_stats),
            int((self.cur_task + 1) * network.feature_dim),
        )
        return updated

    def _class_stat_ca_shrink_cov(self, cov):
        alpha_diag = float(self.class_stat_ca_shrink_alpha_diag)
        alpha_offdiag = float(self.class_stat_ca_shrink_alpha_offdiag)
        diag_mean = torch.diagonal(cov).mean()
        off_diag = cov.clone()
        off_diag.fill_diagonal_(0.0)
        mask = off_diag != 0.0
        if bool(mask.any().item()):
            off_diag_mean = (off_diag * mask).sum() / mask.sum().clamp_min(1)
        else:
            off_diag_mean = cov.new_tensor(0.0)
        eye = torch.eye(cov.size(0), device=cov.device, dtype=cov.dtype)
        return cov + alpha_diag * diag_mean * eye + alpha_offdiag * off_diag_mean * (1.0 - eye)

    def _update_class_stat_ca_local_full_stats(self, train_loader, use_new=True):
        network = self._active_network()
        was_training = network.training
        network.eval()
        cov_mode = str(self.class_stat_ca_cov).lower()
        use_shrink = cov_mode in {"local_shrink", "shrink", "shrink_full"}
        feature_lists = {}

        with torch.no_grad():
            for _, inputs, targets in train_loader:
                inputs = inputs.to(self.device)
                targets_cpu = targets.detach().cpu().long()
                features = (
                    network.encode_task_features(inputs, self.cur_task, use_new=use_new)
                    .detach()
                    .cpu()
                    .float()
                )
                for cls in torch.unique(targets_cpu).tolist():
                    cls = int(cls)
                    mask = targets_cpu == cls
                    if not bool(mask.any().item()):
                        continue
                    feature_lists.setdefault(cls, []).append(features[mask].contiguous())

        updated = 0
        eye = None
        for cls in sorted(feature_lists):
            vectors = torch.cat(feature_lists[cls], dim=0).float()
            count = int(vectors.size(0))
            mean = vectors.mean(dim=0)
            dim = int(mean.numel())
            if eye is None or int(eye.size(0)) != dim:
                eye = torch.eye(dim, dtype=torch.float64)
            if count > 1:
                centered = vectors.double() - mean.double().unsqueeze(0)
                cov = centered.t().matmul(centered) / float(count - 1)
            else:
                cov = eye * float(self.class_stat_ca_var_floor)
            if use_shrink:
                cov = self._class_stat_ca_shrink_cov(cov)
            cov = cov + eye * float(self.class_stat_ca_full_cov_jitter)
            cov = cov.float().cpu()
            var = torch.diagonal(cov).float().clamp_min(float(self.class_stat_ca_var_floor))
            self._class_stat_ca_stats[int(cls)] = {
                "mean": mean.cpu(),
                "var": var.cpu(),
                "cov": cov,
                "count": count,
                "task_id": int(self.cur_task),
                "num_tasks": int(self.cur_task + 1),
                "cov_kind": "local_shrink" if use_shrink else "local_full",
            }
            updated += 1

        if was_training:
            network.train()
        logging.info(
            "[cllora_hybrid][class_stat_ca] task=%d updated_classes=%d total_stats=%d "
            "feature_dim=%d cov=%s shrink=%s",
            self.cur_task,
            updated,
            len(self._class_stat_ca_stats),
            int(network.feature_dim),
            "local_shrink" if use_shrink else "local_full",
            bool(use_shrink),
        )
        return updated

    def _class_stat_ca_cov_factor(self, cov, device):
        cov = cov.float().to(device=device, non_blocking=True)
        eye = torch.eye(cov.size(0), device=device, dtype=cov.dtype)
        jitter = max(float(self.class_stat_ca_full_cov_jitter), float(self.class_stat_ca_var_floor))
        for _ in range(5):
            factor, info = torch.linalg.cholesky_ex(cov + eye * jitter)
            if int(info.max().item()) == 0:
                return factor
            jitter *= 10.0
        diag = torch.diagonal(cov).clamp_min(float(self.class_stat_ca_var_floor)).sqrt()
        return torch.diag(diag)

    def _class_stat_ca_prepare_stats(self, classes, total_dim, device):
        prepared = {}
        floor = float(self.class_stat_ca_var_floor)
        for cls in classes:
            entry = self._class_stat_ca_stats.get(int(cls), None)
            if entry is None:
                continue
            mean = entry["mean"].float()
            var = entry["var"].float().clamp_min(floor)
            cov_kind = str(entry.get("cov_kind", "diag")).lower()
            if cov_kind in {"local_full", "local_shrink"} and "cov" in entry:
                prepared[int(cls)] = {
                    "kind": cov_kind,
                    "task_id": int(entry.get("task_id", 0)),
                    "mean": mean.to(device=device, non_blocking=True),
                    "factor": self._class_stat_ca_cov_factor(entry["cov"], device),
                }
                continue
            if mean.numel() < total_dim:
                pad_dim = total_dim - int(mean.numel())
                mean = torch.cat([mean, torch.zeros(pad_dim, dtype=mean.dtype)], dim=0)
                var = torch.cat([var, torch.full((pad_dim,), floor, dtype=var.dtype)], dim=0)
            elif mean.numel() > total_dim:
                mean = mean[:total_dim]
                var = var[:total_dim]
            prepared[int(cls)] = {
                "kind": "diag",
                "mean": mean.to(device=device, non_blocking=True),
                "std": var.sqrt().mul(float(self.class_stat_ca_std_scale)).to(device=device, non_blocking=True),
            }
        return prepared

    def _sample_class_stat_ca_batch(self, labels, prepared_stats, total_dim, device):
        features = torch.zeros((labels.numel(), total_dim), device=device, dtype=torch.float32)
        for cls in torch.unique(labels).detach().cpu().tolist():
            cls = int(cls)
            mask = labels == cls
            stats = prepared_stats[cls]
            if stats["kind"] == "diag":
                mean, std = stats["mean"], stats["std"]
                noise = torch.randn((int(mask.sum().item()), total_dim), device=device, dtype=torch.float32)
                features[mask] = mean.unsqueeze(0) + noise * std.unsqueeze(0)
                continue
            mean, factor = stats["mean"], stats["factor"]
            local_dim = int(mean.numel())
            task_id = int(stats["task_id"])
            start = task_id * local_dim
            end = start + local_dim
            noise = torch.randn((int(mask.sum().item()), local_dim), device=device, dtype=torch.float32)
            local_features = mean.unsqueeze(0) + noise.matmul(factor.t()) * float(self.class_stat_ca_std_scale)
            features[mask, start:end] = local_features
        return features

    def _class_stat_ca_logits(self, task_concat_features):
        network = self._active_network()
        fc = network.fc
        logits = []
        feature_dim = int(network.feature_dim)
        for task_id in range(self.cur_task + 1):
            start_cls, end_cls = network._task_class_range(task_id)
            start_feat = task_id * feature_dim
            end_feat = start_feat + feature_dim
            local_features = task_concat_features[:, start_feat:end_feat]
            weight = fc.weight[start_cls:end_cls, start_feat:end_feat]
            local_logits = F.linear(
                F.normalize(local_features, p=2, dim=1),
                F.normalize(weight, p=2, dim=1),
            )
            if getattr(fc, "sigma", None) is not None:
                local_logits = fc.sigma * local_logits
            logits.append(local_logits)
        return torch.cat(logits, dim=1)

    def _class_stat_ca_loss_logits(self, logits, labels):
        if self.class_stat_ca_logit_norm is None or float(self.class_stat_ca_logit_norm) <= 0.0:
            return F.cross_entropy(logits, labels), logits

        network = self._active_network()
        per_task_norm = []
        for task_id in range(self.cur_task + 1):
            start_cls, end_cls = network._task_class_range(task_id)
            task_logits = logits[:, start_cls:end_cls]
            per_task_norm.append(torch.norm(task_logits, p=2, dim=-1, keepdim=True) + 1e-7)
        norms = torch.cat(per_task_norm, dim=-1).mean(dim=-1, keepdim=True)
        decoupled_logits = torch.div(logits, norms) / float(self.class_stat_ca_logit_norm)
        return F.cross_entropy(decoupled_logits, labels), decoupled_logits

    def _run_class_stat_classifier_alignment(self, train_loader, use_new=True):
        if not self._uses_class_stat_ca() or train_loader is None:
            return
        network = self._active_network()
        if network.fc is None:
            return

        self._update_class_stat_ca_stats(train_loader, use_new=use_new)
        total_classes = int(network.fc.out_features)
        classes = [
            int(cls)
            for cls in sorted(self._class_stat_ca_stats)
            if 0 <= int(cls) < total_classes
        ]
        if not classes:
            return

        total_dim = int(network.fc.weight.size(1))
        prepared_stats = self._class_stat_ca_prepare_stats(classes, total_dim, self.device)
        classes = [cls for cls in classes if cls in prepared_stats]
        if not classes:
            return

        was_training = network.training
        requires_grad_state = [(param, param.requires_grad) for param in network.parameters()]
        for param in network.parameters():
            param.requires_grad_(False)
        for param in network.fc.parameters():
            param.requires_grad_(True)
        if not self.class_stat_ca_train_sigma and getattr(network.fc, "sigma", None) is not None:
            network.fc.sigma.requires_grad_(False)

        params = [param for param in network.fc.parameters() if param.requires_grad]
        if not params:
            for param, requires_grad in requires_grad_state:
                param.requires_grad_(requires_grad)
            return

        network.fc.train()
        optimizer = torch.optim.SGD(
            params,
            lr=float(self.class_stat_ca_lr),
            momentum=0.9,
            weight_decay=float(self.class_stat_ca_weight_decay),
        )

        labels_cpu = torch.tensor(
            [
                cls
                for cls in classes
                for _ in range(int(self.class_stat_ca_samples_per_class))
            ],
            dtype=torch.long,
        )
        batch_size = max(1, int(self.class_stat_ca_batch_size))
        final_loss, final_acc = 0.0, 0.0
        for epoch in range(int(self.class_stat_ca_epochs)):
            perm = torch.randperm(labels_cpu.numel())
            loss_sum, correct, total = 0.0, 0, 0
            for start in range(0, labels_cpu.numel(), batch_size):
                batch_labels = labels_cpu[perm[start : start + batch_size]].to(self.device)
                batch_features = self._sample_class_stat_ca_batch(
                    batch_labels,
                    prepared_stats,
                    total_dim,
                    self.device,
                )
                logits = self._class_stat_ca_logits(batch_features)
                loss, train_logits = self._class_stat_ca_loss_logits(logits, batch_labels)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                loss_sum += float(loss.detach().item()) * int(batch_labels.numel())
                correct += int((train_logits.argmax(dim=1) == batch_labels).sum().item())
                total += int(batch_labels.numel())
            final_loss = loss_sum / max(1, total)
            final_acc = 100.0 * correct / max(1, total)

        for param, requires_grad in requires_grad_state:
            param.requires_grad_(requires_grad)
        if was_training:
            network.train()
        else:
            network.eval()
        logging.info(
            "[cllora_hybrid][class_stat_ca] task=%d classes=%d samples_per_class=%d epochs=%d "
            "loss=%.4f synth_acc=%.2f sigma=%.4f cov=%s logit_norm=%s train_sigma=%s",
            self.cur_task,
            len(classes),
            int(self.class_stat_ca_samples_per_class),
            int(self.class_stat_ca_epochs),
            final_loss,
            final_acc,
            float(network.fc.sigma.detach().item()) if getattr(network.fc, "sigma", None) is not None else 0.0,
            str(self.class_stat_ca_cov),
            "none" if self.class_stat_ca_logit_norm is None else f"{float(self.class_stat_ca_logit_norm):.4g}",
            bool(self.class_stat_ca_train_sigma),
        )

    def _mtdc_encode_features(self, inputs, use_new=True):
        source = str(getattr(self, "mtdc_feature_source", "core")).lower()
        return self._encode_features_by_source(inputs, source=source, use_new=use_new)

    def _proto_fa_encode_features(self, inputs, use_new=True):
        source = str(getattr(self, "proto_fa_feature_source", "shared")).lower()
        return self._encode_features_by_source(inputs, source=source, use_new=use_new)

    def _encode_features_by_source(self, inputs, source, use_new=True):
        source = str(source).lower()
        network = self._active_network()
        if source in {"shared", "prefix", "interface", "shared_prefix"}:
            return network.forward_shared_features(inputs, use_new=use_new)
        return network.forward_core_features(inputs, use_new=use_new)

    def _scheduled_weight(self, base_weight, warmup_ratio, epoch, total_epochs):
        base_weight = float(base_weight)
        if base_weight <= 0.0:
            return 0.0
        warmup_ratio = max(0.0, float(warmup_ratio))
        if warmup_ratio <= 0.0:
            return base_weight
        warmup_epochs = max(1, int(round(float(total_epochs) * warmup_ratio)))
        scale = min(1.0, float(epoch + 1) / float(warmup_epochs))
        return base_weight * scale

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

    def _core_full_cycle_weights(self, epoch, total_epochs):
        bi_weight = self._scheduled_weight(
            self.core_full_cycle_bi_lambda,
            self.core_full_cycle_warmup_ratio,
            epoch,
            total_epochs,
        )
        cyc_weight = self._scheduled_weight(
            self.core_full_cycle_cyc_lambda,
            self.core_full_cycle_warmup_ratio,
            epoch,
            total_epochs,
        )
        return bi_weight, cyc_weight

    def _old_new_cycle_weights(self, epoch, total_epochs):
        bi_weight = self._scheduled_weight(
            self.old_new_cycle_bi_lambda,
            self.old_new_cycle_warmup_ratio,
            epoch,
            total_epochs,
        )
        cyc_weight = self._scheduled_weight(
            self.old_new_cycle_cyc_lambda,
            self.old_new_cycle_warmup_ratio,
            epoch,
            total_epochs,
        )
        return bi_weight, cyc_weight

    def _interface_cycle_weights(self, epoch, total_epochs):
        bi_weight = self._scheduled_weight(
            self.interface_cycle_bi_lambda,
            self.interface_cycle_warmup_ratio,
            epoch,
            total_epochs,
        )
        cyc_weight = self._scheduled_weight(
            self.interface_cycle_cyc_lambda,
            self.interface_cycle_warmup_ratio,
            epoch,
            total_epochs,
        )
        return bi_weight, cyc_weight

    def _compute_aux_core_features(self, inputs, epoch, total_epochs):
        need_core_error = (
            self._core_error_specific_weight(epoch, total_epochs) > 0.0
            and self.core_error_specific_use_new_for_weight
        )
        need_mix = self._residual_mix_consistency_weight(epoch, total_epochs) > 0.0 and self.cur_task > 0
        network = self._active_network()
        cfc_bi_weight, cfc_cyc_weight = self._core_full_cycle_weights(epoch, total_epochs)
        need_core_full_cycle = (
            network.uses_core_full_cycle()
            and (cfc_bi_weight > 0.0 or cfc_cyc_weight > 0.0)
        )
        if not (need_core_error or need_mix or need_core_full_cycle):
            return None

        with torch.no_grad():
            return network.forward_core_features(inputs, use_new=True).detach()

    def _compute_core_error_specific_features(self, inputs, shared_core_features, epoch, total_epochs):
        if self._core_error_specific_weight(epoch, total_epochs) <= 0.0:
            return None
        if self.core_error_specific_use_new_for_weight:
            if shared_core_features is not None:
                return shared_core_features
            network = self._active_network()
            with torch.no_grad():
                return network.forward_core_features(inputs, use_new=True).detach()

        network = self._active_network()
        with torch.no_grad():
            return network.forward_core_features(inputs, use_new=False).detach()

    def _compute_core_full_cycle_loss(self, full_features, core_features, epoch, total_epochs):
        bi_weight, cyc_weight = self._core_full_cycle_weights(epoch, total_epochs)
        if bi_weight <= 0.0 and cyc_weight <= 0.0:
            return None, None
        if full_features is None or core_features is None:
            return None, None
        network = self._active_network()
        if not network.uses_core_full_cycle():
            return None, None
        losses = network.compute_core_full_cycle_loss(full_features, core_features)
        if losses is None:
            return None, None
        term = bi_weight * losses["bi"] + cyc_weight * losses["cycle"]
        return term, {
            "bi": float(losses["bi"].detach().item()),
            "cycle": float(losses["cycle"].detach().item()),
            "cos": float(losses.get("base_full_cos", 0.0)),
            "bi_weight": float(bi_weight),
            "cyc_weight": float(cyc_weight),
        }

    def _compute_old_new_cycle_loss(self, inputs, new_features, epoch, total_epochs):
        if self.cur_task < int(self.old_new_cycle_min_task):
            return None, None
        bi_weight, cyc_weight = self._old_new_cycle_weights(epoch, total_epochs)
        if bi_weight <= 0.0 and cyc_weight <= 0.0:
            return None, None
        if new_features is None:
            return None, None
        network = self._active_network()
        if not network.uses_old_new_cycle():
            return None, None
        with torch.no_grad():
            old_features = network.forward_shared_features(inputs, use_new=False).detach()
        losses = network.compute_old_new_cycle_loss(new_features, old_features)
        if losses is None:
            return None, None
        term = bi_weight * losses["bi"] + cyc_weight * losses["cycle"]
        return term, {
            "bi": float(losses["bi"].detach().item()),
            "cycle": float(losses["cycle"].detach().item()),
            "cos": float(losses.get("old_new_cos", 0.0)),
            "bi_weight": float(bi_weight),
            "cyc_weight": float(cyc_weight),
        }

    def _compute_interface_cycle_loss(self, inputs, epoch, total_epochs):
        if self.cur_task < int(self.interface_cycle_min_task):
            return None, None
        bi_weight, cyc_weight = self._interface_cycle_weights(epoch, total_epochs)
        if bi_weight <= 0.0 and cyc_weight <= 0.0:
            return None, None
        network = self._active_network()
        if not network.uses_interface_cycle():
            return None, None
        with torch.no_grad():
            old_interface = network.forward_shared_features(inputs, use_new=False).detach()
        new_interface = network.forward_shared_features(inputs, use_new=True)
        losses = network.compute_interface_cycle_loss(new_interface, old_interface)
        if losses is None:
            return None, None
        term = bi_weight * losses["bi"] + cyc_weight * losses["cycle"]
        return term, {
            "bi": float(losses["bi"].detach().item()),
            "cycle": float(losses["cycle"].detach().item()),
            "cos": float(losses.get("interface_cos", 0.0)),
            "bi_weight": float(bi_weight),
            "cyc_weight": float(cyc_weight),
        }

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
            num_classes = max(1, int(probs.size(1)))
            true_prob = probs.gather(1, targets.view(-1, 1)).squeeze(1)
            core_pred = probs.argmax(dim=1)
            core_acc = (core_pred == targets).float().mean()
            mode = self.core_error_specific_mode
            if mode in {"wrong", "error", "mistake", "hard_wrong"}:
                sample_weight = (core_pred != targets).float()
            elif mode in {"true_prob", "prob", "inverse_prob", "1-p"}:
                sample_weight = 1.0 - true_prob
            elif mode in {"margin", "inverse_margin"}:
                top_values = torch.topk(probs, k=min(2, num_classes), dim=1, largest=True).values
                if num_classes > 1:
                    margin = top_values[:, 0] - top_values[:, 1]
                    sample_weight = 1.0 - margin
                else:
                    sample_weight = 1.0 - top_values[:, 0]
            else:
                entropy = -(probs * torch.log(torch.clamp(probs, min=1e-8))).sum(dim=1)
                sample_weight = entropy / np.log(float(max(2, num_classes)))

            floor = float(self.core_error_specific_floor)
            if floor > 0.0:
                sample_weight = floor + (1.0 - floor) * sample_weight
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
        meta = {
            "loss": float(raw_loss.detach().item()),
            "sample_weight": float(raw_sample_weight_mean.detach().item()),
            "core_acc": float(core_acc.detach().item()),
            "variant": self.core_error_specific_variant,
        }
        return weight * raw_loss, meta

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
        mixed_logits = network.proxy_fc(mixed_features)
        raw_loss = F.cross_entropy(mixed_logits, targets)
        meta = {
            "loss": float(raw_loss.detach().item()),
            "alpha": float(alpha.detach().mean().item()),
            "old_count": float(num_old),
        }
        return weight * raw_loss, meta

    def _feature_alignment_weight(self, epoch, total_epochs):
        if self.feature_alignment_lambda <= 0.0:
            return 0.0
        warmup_ratio = max(0.0, float(self.feature_alignment_warmup_ratio))
        if warmup_ratio <= 0.0:
            return float(self.feature_alignment_lambda)
        warmup_epochs = max(1, int(round(float(total_epochs) * warmup_ratio)))
        scale = min(1.0, float(epoch + 1) / float(warmup_epochs))
        return float(self.feature_alignment_lambda) * scale

    def _feature_alignment_prev_tasks(self, device):
        if self.cur_task <= 0:
            return []

        num_prev = int(self.feature_alignment_num_prev)
        if num_prev <= 0 or self.feature_alignment_prev_strategy in {"all", "full"}:
            return list(range(self.cur_task))

        num_prev = max(1, min(num_prev, self.cur_task))
        strategy = self.feature_alignment_prev_strategy
        if strategy in {"recent", "last"}:
            return list(range(self.cur_task - num_prev, self.cur_task))

        if strategy in {"uniform_unique", "random_unique"} and num_prev < self.cur_task:
            perm = torch.randperm(self.cur_task, device=device)[:num_prev]
            return [int(t.item()) for t in perm]

        tasks = torch.randint(self.cur_task, (num_prev,), device=device)
        return [int(t.item()) for t in tasks]

    def _cross_adapter_supcon_loss(self, anchor_features, contrast_features, targets):
        if anchor_features is None or contrast_features is None:
            return None
        if anchor_features.shape[0] == 0 or contrast_features.shape[0] == 0:
            return None

        temperature = max(float(self.feature_alignment_temperature), 1e-6)
        anchor = F.normalize(anchor_features.float(), dim=1)
        contrast = F.normalize(contrast_features.float(), dim=1)
        logits = torch.matmul(anchor, contrast.t()) / temperature
        labels = targets.view(-1)
        positive_mask = labels.view(-1, 1).eq(labels.view(1, -1))
        if positive_mask.shape != logits.shape:
            return None

        logits = logits - logits.max(dim=1, keepdim=True).values.detach()
        exp_logits = torch.exp(logits)
        mask = positive_mask.to(dtype=exp_logits.dtype, device=exp_logits.device)
        numerator = (exp_logits * mask).sum(dim=1)
        denominator = exp_logits.sum(dim=1)
        valid = numerator > 0
        if valid.sum().item() == 0:
            return None
        loss = -torch.log((numerator[valid] + 1e-12) / (denominator[valid] + 1e-12))
        return loss.mean()

    def _compute_feature_alignment_loss(self, inputs, targets, current_features, epoch, total_epochs):
        if self.cur_task <= 0:
            return None, None
        weight = self._feature_alignment_weight(epoch, total_epochs)
        if weight <= 0.0:
            return None, None
        if current_features is None:
            return None, None

        prev_tasks = self._feature_alignment_prev_tasks(inputs.device)
        if not prev_tasks:
            return None, None

        network = self._active_network()
        prefix_tokens = None
        if (
            hasattr(network, "image_encoder")
            and hasattr(network.image_encoder, "routing_split_index")
            and network.image_encoder.routing_split_index() is not None
        ):
            if self.feature_alignment_detach_old:
                with torch.no_grad():
                    prefix_tokens = network.image_encoder.forward_prefix_tokens(inputs, use_new=True)
            else:
                prefix_tokens = network.image_encoder.forward_prefix_tokens(inputs, use_new=True)

        losses = []
        for prev_task in prev_tasks:
            if self.feature_alignment_detach_old:
                with torch.no_grad():
                    old_features = network.encode_task_features(
                        inputs,
                        prev_task,
                        use_new=True,
                        prefix_tokens=prefix_tokens,
                    )
                old_features = old_features.detach()
            else:
                old_features = network.encode_task_features(
                    inputs,
                    prev_task,
                    use_new=True,
                    prefix_tokens=prefix_tokens,
                )

            loss_forward = self._cross_adapter_supcon_loss(current_features, old_features, targets)
            if loss_forward is not None:
                losses.append(loss_forward)
            if self.feature_alignment_symmetric:
                loss_backward = self._cross_adapter_supcon_loss(old_features, current_features, targets)
                if loss_backward is not None:
                    losses.append(loss_backward)

        if not losses:
            return None, None

        raw_loss = torch.stack(losses).mean()
        meta = {
            "loss": float(raw_loss.detach().item()),
            "weight": weight,
            "prev_count": float(len(prev_tasks)),
        }
        return weight * raw_loss, meta

    def _allscan_consistency_weight(self, epoch, total_epochs):
        if self.allscan_consistency_lambda <= 0.0:
            return 0.0
        warmup_ratio = max(0.0, float(self.allscan_consistency_warmup_ratio))
        if warmup_ratio <= 0.0:
            return float(self.allscan_consistency_lambda)
        warmup_epochs = max(1, int(round(float(total_epochs) * warmup_ratio)))
        scale = min(1.0, float(epoch + 1) / float(warmup_epochs))
        return float(self.allscan_consistency_lambda) * scale

    def _compute_allscan_consistency_loss(self, inputs, targets, current_logits, epoch, total_epochs):
        if self.cur_task <= 0:
            return None, None
        weight = self._allscan_consistency_weight(epoch, total_epochs)
        band_weight = float(self.allscan_consistency_band_lambda)
        if weight <= 0.0 and band_weight <= 0.0:
            return None, None

        network = self._active_network()
        if getattr(network, "fc", None) is None:
            return None, None

        old_logits = []
        with torch.no_grad():
            prefix_tokens = None
            if (
                hasattr(network, "image_encoder")
                and hasattr(network.image_encoder, "routing_split_index")
                and network.image_encoder.routing_split_index() is not None
            ):
                prefix_tokens = network.image_encoder.forward_prefix_tokens(inputs, use_new=True)
            for old_task in range(self.cur_task):
                old_features = network.encode_task_features(
                    inputs,
                    old_task,
                    use_new=True,
                    prefix_tokens=prefix_tokens,
                )
                task_logits = network.fc.forward_all(
                    old_features,
                    old_task,
                    inc=network.increment,
                    feature_dim=network.feature_dim,
                )
                task_logits = network._apply_logit_calibration(task_logits, old_task)
                old_logits.append(task_logits.detach())

        if not old_logits:
            return None, None

        old_logits = torch.cat(old_logits, dim=1)
        temp = max(float(self.allscan_consistency_temperature), 1e-6)
        global_logits = torch.cat([old_logits, current_logits], dim=1) / temp
        global_targets = targets + int(self.known_classes)
        acs_ce = F.cross_entropy(global_logits, global_targets)

        correct_current = current_logits.gather(1, targets.view(-1, 1)).squeeze(1)
        old_max = old_logits.max(dim=1).values
        margin = correct_current - old_max
        low = float(self.allscan_consistency_margin_low)
        high = float(self.allscan_consistency_margin_high)
        band_loss = torch.zeros((), device=current_logits.device, dtype=current_logits.dtype)
        if band_weight > 0.0:
            lower = F.relu(low - margin).pow(2)
            if self.allscan_consistency_lower_only:
                band_loss = lower.mean()
            else:
                upper = F.relu(margin - high).pow(2)
                band_loss = (lower + upper).mean()

        total = weight * acs_ce + band_weight * band_loss
        meta = {
            "weight": weight,
            "ce": float(acs_ce.detach().item()),
            "band": float(band_loss.detach().item()),
            "margin": float(margin.detach().mean().item()),
            "old_max": float(old_max.detach().mean().item()),
        }
        return total, meta

    def _current_selection_parameters(self):
        params = []
        block_weights = self._current_block_weights()
        if (not self.disable_learned_block_weight) and getattr(block_weights, "requires_grad", False):
            params.append(block_weights)

        network = self._active_network()
        beta_raw = getattr(getattr(network, "image_encoder", None), "bounded_residual_beta_raw", None)
        if beta_raw is not None and getattr(beta_raw, "requires_grad", False):
            params.append(beta_raw)
        return params

    def _capture_current_selection_grads(self, loss):
        selection_params = self._current_selection_parameters()
        if not selection_params:
            return []
        loss.backward(retain_graph=True)
        grads = []
        for param in selection_params:
            if param.grad is not None:
                grads.append((param, param.grad.detach().clone()))
        return grads

    def _add_selection_grads(self, grads):
        for param, grad in grads:
            if param.grad is None:
                param.grad = grad.clone()
            else:
                param.grad.add_(grad.to(device=param.grad.device, dtype=param.grad.dtype))

    def _uses_logit_calibration(self):
        return self._active_network().uses_logit_calibration()

    def _uses_logit_calib_drift(self):
        network = self._active_network()
        return network.uses_logit_calibration() and float(getattr(network, "logit_calib_drift_beta", 0.0)) > 0.0

    def _update_logit_calib_memory(self, train_loader):
        if self.logit_calib_memory_per_class <= 0 or not self._uses_logit_calibration():
            return

        per_class = max(1, int(self.logit_calib_memory_per_class))
        before = sum(len(samples) for samples in self._logit_calib_memory.values())
        for _, inputs, targets in train_loader:
            inputs = inputs.detach().cpu()
            targets = targets.detach().cpu()
            for image, target in zip(inputs, targets):
                cls = int(target.item())
                samples = self._logit_calib_memory.setdefault(cls, [])
                if len(samples) >= per_class:
                    continue
                samples.append((image.clone(), cls))

        after = sum(len(samples) for samples in self._logit_calib_memory.values())
        logging.info(
            "[cllora_hybrid][logit_calib_memory] per_class=%d classes=%d samples=%d added=%d",
            per_class,
            len(self._logit_calib_memory),
            after,
            after - before,
        )

    def _build_logit_calib_loader(self):
        if self.logit_calib_memory_per_class <= 0 or not self._logit_calib_memory:
            return None

        samples = []
        for cls in sorted(self._logit_calib_memory):
            samples.extend(self._logit_calib_memory[cls])
        if not samples:
            return None

        return DataLoader(
            _TensorTripletDataset(samples),
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0,
        )

    def _refresh_logit_calibration_bank(self, use_new=True):
        if not self._uses_logit_calibration() or not hasattr(self, "train_loader_for_protonet"):
            return

        memory_loader = self._build_logit_calib_loader()
        network = self._active_network()
        if memory_loader is not None:
            network.refresh_logit_calibration_bank(memory_loader, task_id=None, use_new=use_new)
            return
        network.refresh_logit_calibration_bank(
            self.train_loader_for_protonet,
            task_id=self.cur_task,
            use_new=use_new,
        )

    def _current_block_weights(self):
        network = self._active_network()
        return network.image_encoder.block_weights[self.cur_task]

    def _force_current_block_weights_identity(self):
        if not self.disable_learned_block_weight:
            return
        network = self._active_network()
        encoder = getattr(network, "image_encoder", None)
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

    def _log_current_block_weights(self, prefix):
        with torch.no_grad():
            weights = self._current_block_weights().detach()
            if weights.numel() == 0:
                logging.info(
                    "[cllora_hybrid][block_weights][%s] task=%d empty (no specific branch)",
                    prefix,
                    self.cur_task,
                )
                return
            logging.info(
                "[cllora_hybrid][block_weights][%s] task=%d min=%.4f max=%.4f mean=%.4f std=%.4f",
                prefix,
                self.cur_task,
                float(weights.min().item()),
                float(weights.max().item()),
                float(weights.mean().item()),
                float(weights.std().item()) if weights.numel() > 1 else 0.0,
            )

    def _calibrate_current_block_weights(self, train_loader):
        block_weights = self._current_block_weights()
        if block_weights.numel() == 0:
            self._log_current_block_weights("post_train")
            return
        if self.block_weight_calibration_epochs <= 0:
            self._log_current_block_weights("post_train")
            return

        self.network.to(self.device)
        network = self._active_network()
        original_requires_grad = [(p, p.requires_grad) for p in network.parameters()]
        for param in network.parameters():
            param.requires_grad_(False)

        block_weights.requires_grad_(True)
        optimizer = torch.optim.SGD(
            [block_weights],
            lr=self.block_weight_calibration_lr,
            momentum=self.block_weight_calibration_momentum,
            weight_decay=self.block_weight_calibration_weight_decay,
        )

        self._log_current_block_weights("calib_before")
        for epoch in range(self.block_weight_calibration_epochs):
            network.train()
            ce_losses = 0.0
            correct, total = 0, 0

            for _, inputs, targets in train_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                mask = (targets >= self.known_classes).nonzero().view(-1)
                if mask.numel() == 0:
                    continue
                inputs = torch.index_select(inputs, 0, mask)
                targets = torch.index_select(targets, 0, mask) - self.known_classes

                logits = network(inputs, self.cur_task)["logits"]
                loss_ce = F.cross_entropy(logits, targets)
                loss = loss_ce
                if self.block_weight_calibration_l2 > 0.0:
                    loss = loss + self.block_weight_calibration_l2 * (block_weights - 1.0).pow(2).mean()

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                self._clamp_current_block_weights()

                ce_losses += loss_ce.item()
                _, preds = torch.max(logits, dim=1)
                correct += preds.eq(targets.expand_as(preds)).cpu().sum()
                total += len(targets)

            train_acc = np.around(tensor2numpy(correct) * 100 / max(total, 1), decimals=2)
            logging.info(
                "[cllora_hybrid][block_weights][calib] task=%d epoch=%d/%d CE=%.4f Train_accy=%.2f",
                self.cur_task,
                epoch + 1,
                self.block_weight_calibration_epochs,
                ce_losses / max(len(train_loader), 1),
                train_acc,
            )

        self._log_current_block_weights("calib_after")
        network.zero_grad(set_to_none=True)
        for param, requires_grad in original_requires_grad:
            param.requires_grad_(requires_grad)

    def _apply_gradient_reassignment(self):
        with torch.no_grad():
            for module in self.network.shared_attn_modules:
                for _, branch in module.iter_named_shared_branches():
                    old_B = branch.old.lora_B.weight.detach()
                    if old_B.abs().sum().item() <= 1e-12:
                        continue
                    scale = torch.norm(old_B, dim=1)
                    scale_sum = torch.sum(scale)
                    if scale_sum.item() <= 1e-12:
                        continue
                    scale = len(scale) * scale / scale_sum
                    if branch.new.lora_B.weight.grad is not None:
                        branch.new.lora_B.weight.grad.mul_(scale.unsqueeze(1))

    def _estimate_current_precision(self):
        if not getattr(self.network, "shared_attn_modules", []):
            self.network.reset_task_precision()
            self.network.finalize_task_precision(0)
            self.network.zero_grad(set_to_none=True)
            logging.info(
                "[cllora_hybrid][fisher][task=%d] skipped: no shared core modules",
                self.cur_task,
            )
            self._precision_ready = True
            return

        if self.fisher_batches <= 0 or not hasattr(self, "train_loader"):
            self.network.reset_task_precision()
            self.network.finalize_task_precision(0)
            self._precision_ready = True
            return

        self.network.to(self.device)
        self.network.train()
        original_requires_grad = [(p, p.requires_grad) for p in self.network.parameters()]

        for p in self.network.parameters():
            p.requires_grad_(False)
        for module in self.network.shared_attn_modules:
            for _, branch in module.iter_named_shared_branches():
                branch.new.lora_B.weight.requires_grad_(True)

        self.network.reset_task_precision()
        seen = 0
        for _, inputs, targets in self.train_loader:
            if seen >= self.fisher_batches:
                break

            inputs, targets = inputs.to(self.device), targets.to(self.device)
            mask = (targets >= self.known_classes).nonzero().view(-1)
            if mask.numel() == 0:
                continue
            inputs = torch.index_select(inputs, 0, mask)
            targets = torch.index_select(targets, 0, mask) - self.known_classes

            self.network.zero_grad(set_to_none=True)
            logits = self.network(inputs, self.cur_task)["logits"]
            loss = F.cross_entropy(logits, targets)
            loss.backward()

            self.network.accumulate_task_precision()
            seen += 1

        self.network.finalize_task_precision(seen)
        self.network.zero_grad(set_to_none=True)
        for param, requires_grad in original_requires_grad:
            param.requires_grad_(requires_grad)

        logging.info(
            "[cllora_hybrid][fisher][task=%d] estimated from %d batches variant=%s",
            self.cur_task,
            seen,
            self.fisher_variant,
        )
        self._precision_ready = True

    def _estimate_current_specific_b_precision(self):
        if not hasattr(self.network, "reset_fisher_b_orth_specific_task_precision"):
            return

        max_batches = int(getattr(self, "fisher_b_orth_specific_fisher_batches", self.fisher_batches))
        if max_batches <= 0 or not hasattr(self, "train_loader"):
            self.network.reset_fisher_b_orth_specific_task_precision()
            stats = self.network.finalize_fisher_b_orth_specific_task_precision(
                self.cur_task,
                0,
                normalize=self.fisher_b_orth_specific_fisher_normalize,
                eps=self.fisher_b_orth_eps,
            )
            logging.info(
                "[cllora_hybrid][fborth_specific_fisher][task=%d] skipped estimation stats=%s",
                self.cur_task,
                stats,
            )
            return

        self.network.to(self.device)
        self.network.train()
        original_requires_grad = [(p, p.requires_grad) for p in self.network.parameters()]
        seen = 0
        enabled_modules = 0
        stats = {}

        try:
            for p in self.network.parameters():
                p.requires_grad_(False)

            adapter_id = self.network.active_adapter_id(self.cur_task)
            for proj in ["q", "k", "v"]:
                for _, modules, _ in self.network._iter_specific_lora_modules_for_proj(proj):
                    if adapter_id < 0 or adapter_id >= len(modules):
                        continue
                    modules[adapter_id].lora_B.weight.requires_grad_(True)
                    enabled_modules += 1

            self.network.reset_fisher_b_orth_specific_task_precision()
            if enabled_modules <= 0:
                stats = self.network.finalize_fisher_b_orth_specific_task_precision(
                    self.cur_task,
                    0,
                    normalize=self.fisher_b_orth_specific_fisher_normalize,
                    eps=self.fisher_b_orth_eps,
                )
                logging.info(
                    "[cllora_hybrid][fborth_specific_fisher][task=%d] no specific B modules stats=%s",
                    self.cur_task,
                    stats,
                )
                return

            for _, inputs, targets in self.train_loader:
                if seen >= max_batches:
                    break

                inputs, targets = inputs.to(self.device), targets.to(self.device)
                mask = (targets >= self.known_classes).nonzero().view(-1)
                if mask.numel() == 0:
                    continue
                inputs = torch.index_select(inputs, 0, mask)
                targets = torch.index_select(targets, 0, mask) - self.known_classes

                self.network.zero_grad(set_to_none=True)
                logits = self.network(inputs, self.cur_task)["logits"]
                loss = F.cross_entropy(logits, targets)
                loss.backward()

                self.network.accumulate_fisher_b_orth_specific_task_precision(self.cur_task)
                seen += 1

            stats = self.network.finalize_fisher_b_orth_specific_task_precision(
                self.cur_task,
                seen,
                normalize=self.fisher_b_orth_specific_fisher_normalize,
                eps=self.fisher_b_orth_eps,
            )
        finally:
            self.network.zero_grad(set_to_none=True)
            for param, requires_grad in original_requires_grad:
                param.requires_grad_(requires_grad)

        logging.info(
            "[cllora_hybrid][fborth_specific_fisher][task=%d] estimated from %d batches modules=%d stats=%s",
            self.cur_task,
            seen,
            enabled_modules,
            stats,
        )

    def _test(self, test_loader):
        restore_shared = None
        restore_fc = None
        restore_router = None
        restore_logit_calib = None
        restore_tuna_ref = None
        restore_ease_lite = None
        restore_residual_anchor = None
        restore_sema_rd = None
        restore_sema_proto_router = None
        pre_logit_calib = None
        pre_shared_router_drift = None
        pre_router_drift = None
        pre_router_distill_drift = None
        pre_feature_replay_drift = None
        router_stats = []

        if self.evaluate_merged:
            if not self._precision_ready:
                self._estimate_current_precision()
            drift_merge_weight = self.merge_weight
            if self._uses_output_drift_gate():
                drift_merge_weight = self._estimate_output_drift_gate(update_bank=False)
            restore_shared = self.network.backup_shared_state()
            restore_fc = copy.deepcopy(self.network.fc.state_dict()) if self.network.fc is not None else None
            restore_router = self.network.backup_router_state()
            restore_logit_calib = self.network.backup_logit_calibration_state()
            restore_tuna_ref = self.network.backup_tuna_ref_state()
            restore_ease_lite = self.network.backup_ease_lite_state()
            restore_residual_anchor = self.network.backup_residual_anchor_state()
            restore_sema_rd = self.network.backup_sema_rd_state()
            restore_sema_proto_router = self.network.backup_sema_proto_router_state()
            if self._uses_logit_calib_drift() and hasattr(self, "train_loader_for_protonet"):
                pre_logit_calib = self.network.collect_logit_calibration_snapshot(
                    self.train_loader_for_protonet,
                    use_new=True,
                )
            if self.network.uses_shared_router_drift() and hasattr(self, "train_loader_for_protonet"):
                pre_shared_router_drift = self.network.collect_shared_router_drift_snapshot(
                    self.train_loader_for_protonet,
                    use_new=True,
                )
            if self.network.uses_router_drift() and hasattr(self, "train_loader_for_protonet"):
                pre_router_drift = self.network.collect_router_drift_snapshot(
                    self.train_loader_for_protonet,
                    use_new=True,
                )
            if self.network.uses_router_distill_drift() and hasattr(self, "train_loader_for_protonet"):
                pre_router_distill_drift = self.network.collect_router_distill_drift_snapshot(
                    self.train_loader_for_protonet,
                    use_new=True,
                )
            if self.network.uses_feature_replay_router_drift() and hasattr(self, "train_loader_for_protonet"):
                pre_feature_replay_drift = self.network.collect_feature_replay_router_drift_snapshot(
                    self.train_loader_for_protonet,
                    use_new=True,
                )
            self.network.merge_shared_new_into_core(
                variant=self.fisher_variant,
                damping=self.fisher_damping,
                rho=self.fisher_precision_rho,
                merge_weight=drift_merge_weight,
                task_index=self.cur_task + 1,
                update_precision=False,
                reset_new=True,
            )
            if hasattr(self, "train_loader_for_protonet"):
                self.network.replace_fc(self.train_loader_for_protonet)
                if self.network.uses_router_drift():
                    post_router_drift = self.network.collect_router_drift_snapshot(
                        self.train_loader_for_protonet,
                        use_new=True,
                    )
                    self.network.apply_router_drift_transport(
                        pre_router_drift,
                        post_router_drift,
                        current_task=self.cur_task,
                    )
                self.network.refresh_router_bank(self.train_loader_for_protonet, self.cur_task)
                self.network.refresh_adapter_prior_bank(self.train_loader_for_protonet, self.cur_task)
                self.network.refresh_tuna_ref_bank(self.train_loader_for_protonet, self.cur_task, use_new=True)
                self.network.refresh_ease_lite_bank(self.train_loader_for_protonet, self.cur_task, use_new=True)
                self.network.refresh_residual_anchor_bank(self.train_loader_for_protonet, self.cur_task, use_new=True)
                self.network.refresh_sema_rd_bank(self.train_loader_for_protonet, self.cur_task, use_new=True)
                self.network.refresh_sema_proto_router_bank(self.train_loader_for_protonet, self.cur_task, use_new=True)
                if self.network.uses_shared_router_drift():
                    post_shared_router_drift = self.network.collect_shared_router_drift_snapshot(
                        self.train_loader_for_protonet,
                        use_new=True,
                    )
                    self.network.apply_shared_router_drift_transport(
                        pre_shared_router_drift,
                        post_shared_router_drift,
                        current_task=self.cur_task,
                    )
                if self.network.uses_router_distill_drift():
                    post_router_distill_drift = self.network.collect_router_distill_drift_snapshot(
                        self.train_loader_for_protonet,
                        use_new=True,
                    )
                    self.network.apply_router_distill_drift_transport(
                        pre_router_distill_drift,
                        post_router_distill_drift,
                        current_task=self.cur_task,
                    )
                if self.network.uses_feature_replay_router_drift():
                    post_feature_replay_drift = self.network.collect_feature_replay_router_drift_snapshot(
                        self.train_loader_for_protonet,
                        use_new=True,
                    )
                    self.network.apply_feature_replay_router_drift_transport(
                        pre_feature_replay_drift,
                        post_feature_replay_drift,
                        current_task=self.cur_task,
                    )
                self.network.refresh_shared_router_bank(self.train_loader_for_protonet, self.cur_task)
                self.network.refresh_feature_replay_router_bank(self.train_loader_for_protonet, self.cur_task)
                self.network.rebuild_shadow_groups()
                self.network.train_router_distiller(self.train_loader_for_protonet, self.cur_task)
                self.network.train_feature_replay_router(self.train_loader_for_protonet, self.cur_task)
                self.network.train_router_candidate_calibrator(self.train_loader_for_protonet, self.cur_task)
                if self._uses_logit_calib_drift():
                    post_logit_calib = self.network.collect_logit_calibration_snapshot(
                        self.train_loader_for_protonet,
                        use_new=True,
                    )
                    self.network.apply_logit_calibration_drift(pre_logit_calib, post_logit_calib)
                if self._uses_logit_calibration():
                    self._refresh_logit_calibration_bank(use_new=True)

        if self._uses_class_stat_ca() and hasattr(self, "train_loader_for_protonet"):
            self._run_class_stat_classifier_alignment(self.train_loader_for_protonet, use_new=True)

        self.network.eval()

        y_pred, y_true = [], []
        y_pred_with_task = []
        y_task_pred, y_task_true = [], []
        prefix_diag_features, prefix_diag_targets = [], []
        if self.init_cls == self.increment:
            self.class_num = self.increment

        try:
            for _, (_, inputs, targets) in enumerate(test_loader):
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                target_task_ids = self._targets_to_task_ids(targets)

                with torch.no_grad():
                    if isinstance(self.network, nn.DataParallel):
                        outputs, batch_router = self.network.module.interface(
                            inputs,
                            target_task_ids=target_task_ids,
                            target_labels=targets,
                            return_router_info=True,
                        )
                    else:
                        outputs, batch_router = self.network.interface(
                            inputs,
                            target_task_ids=target_task_ids,
                            target_labels=targets,
                            return_router_info=True,
                        )
                    if self.prefix_diag_enabled:
                        active_network = self._active_network()
                        diag_features = active_network._feature_source_features(
                            self.prefix_diag_source,
                            inputs,
                            use_new=True,
                        )
                        prefix_diag_features.append(diag_features.detach().float().cpu())
                        prefix_diag_targets.append(targets.detach().cpu())
                if batch_router is not None and batch_router.get("mode", "all") != "all":
                    router_stats.append(batch_router)

                predicts = torch.topk(outputs, k=self.topk, dim=1, largest=True, sorted=True)[1]
                y_pred.append(predicts.view(-1).cpu().numpy())
                y_true.append(targets.cpu().numpy())

                y_task_pred.append(self._targets_to_task_ids(predicts.view(-1)).cpu())
                y_task_true.append(target_task_ids.cpu())

                outputs_with_task = torch.zeros_like(outputs)[:, : self.class_num]
                for idx, task_id in enumerate(target_task_ids):
                    end, begin = self.class_num * (task_id + 1), self.class_num * task_id
                    outputs_with_task[idx] = outputs[idx, begin:end]

                predicts_with_task = outputs_with_task.argmax(dim=1)
                predicts_with_task = predicts_with_task + target_task_ids * self.class_num
                y_pred_with_task.append(predicts_with_task.cpu().numpy())
        finally:
            if restore_shared is not None:
                self.network.restore_shared_state(restore_shared)
            if restore_fc is not None and self.network.fc is not None:
                self.network.fc.load_state_dict(restore_fc)
            if restore_router is not None:
                self.network.restore_router_state(restore_router)
            if restore_logit_calib is not None:
                self.network.restore_logit_calibration_state(restore_logit_calib)
            if restore_tuna_ref is not None:
                self.network.restore_tuna_ref_state(restore_tuna_ref)
            if restore_ease_lite is not None:
                self.network.restore_ease_lite_state(restore_ease_lite)
            if restore_residual_anchor is not None:
                self.network.restore_residual_anchor_state(restore_residual_anchor)
            if restore_sema_rd is not None:
                self.network.restore_sema_rd_state(restore_sema_rd)
            if restore_sema_proto_router is not None:
                self.network.restore_sema_proto_router_state(restore_sema_proto_router)

        if self.prefix_diag_enabled and prefix_diag_features:
            self._log_prefix_diagnostic(
                torch.cat(prefix_diag_features, dim=0),
                torch.cat(prefix_diag_targets, dim=0),
            )

        if router_stats:
            metric_keys = sorted({key for stats in router_stats for key in stats.keys() if key not in {"mode"}})
            summary = {}
            for key in metric_keys:
                values = [stats[key] for stats in router_stats if key in stats]
                if values:
                    summary[key] = float(np.mean(values))
            mode = router_stats[0].get("mode", self.router_mode)
            if mode == "all_adapter_prior":
                network_for_log = self.network.module if isinstance(self.network, nn.DataParallel) else self.network
                logging.info(
                    (
                        "[cllora_hybrid][adapter_prior] source=%s energy=%s prior_mode=%s seen=%.2f "
                        "prior_tasks=%.2f alpha_cfg=%.3f "
                        "alpha_mean=%.4f alpha_max=%.4f temp=%.4f gate=%.0f center=%.0f top_prob=%.4f "
                        "uniform_gap=%.4f prob_margin=%.4f score_margin=%.4f score_std=%.4f "
                        "score_mean=%.4f raw_std=%.4f raw_mean=%.4f stat=%.1f missing=%.1f "
                        "entropy=%.4f bias_abs=%.4f bias_min=%.4f bias_max=%.4f prior_topk=%.1f "
                        "penalty_frac=%.4f soft_floor=%.3f soft_alpha=%.3f soft_min=%.4f soft_mean=%.4f"
                    ),
                    getattr(network_for_log, "adapter_prior_source", "unknown"),
                    getattr(network_for_log, "adapter_prior_energy", "unknown"),
                    getattr(network_for_log, "adapter_prior_mode", "unknown"),
                    summary.get("num_seen_tasks", 0.0),
                    summary.get("adapter_prior_bank_size", 0.0),
                    summary.get("adapter_prior_alpha_cfg", 0.0),
                    summary.get("adapter_prior_alpha_mean", 0.0),
                    summary.get("adapter_prior_alpha_max", 0.0),
                    summary.get("adapter_prior_temperature", 0.0),
                    summary.get("adapter_prior_entropy_gate_cfg", 0.0),
                    summary.get("adapter_prior_center_log_prior_cfg", 0.0),
                    summary.get("adapter_prior_top_prob", 0.0),
                    summary.get("adapter_prior_uniform_gap", 0.0),
                    summary.get("adapter_prior_prob_margin", 0.0),
                    summary.get("adapter_prior_score_margin", 0.0),
                    summary.get("adapter_prior_score_std", 0.0),
                    summary.get("adapter_prior_score_mean", 0.0),
                    summary.get("adapter_prior_raw_score_std", 0.0),
                    summary.get("adapter_prior_raw_score_mean", 0.0),
                    summary.get("adapter_prior_energy_stat_count", 0.0),
                    summary.get("adapter_prior_energy_missing_count", 0.0),
                    summary.get("mean_entropy", 0.0),
                    summary.get("adapter_prior_bias_abs", 0.0),
                    summary.get("adapter_prior_bias_min", 0.0),
                    summary.get("adapter_prior_bias_max", 0.0),
                    summary.get("adapter_prior_mode_topk", 0.0),
                    summary.get("adapter_prior_penalty_fraction", 0.0),
                    summary.get("adapter_prior_soft_gate_floor", 0.0),
                    summary.get("adapter_prior_soft_gate_alpha", 0.0),
                    summary.get("adapter_prior_soft_gate_min", 0.0),
                    summary.get("adapter_prior_soft_gate_mean", 0.0),
                )
            else:
                log_mode = mode if mode in {
                    "care_lite",
                    "shadow_group",
                    "all_logit_calib",
                    "adapter_prior_router",
                    "class_soft_router",
                    "proto_expert_router",
                    "tuna_ref",
                    "ease_lite",
                    "residual_anchor",
                    "pas_router",
                    "sema_rd",
                    "sema_proto",
                    "oracle_soft_fusion",
                    "self_eval_router",
                    "shared_router",
                    "shared_specific_fusion",
                    "tier_reuse_all",
                } else self.router_mode
                logging.info(
                    (
                        "[cllora_hybrid][router] mode=%s topk=%.2f seen=%.2f hit@k=%.4f "
                        "hit1=%.4f hit2=%.4f hit3=%.4f miss=%.4f "
                        "fallback=%.4f avg_spec=%.2f rel_cost=%.4f margin=%.4f entropy=%.4f "
                        "student=%.2f reject=%.4f g0=%.4f spec=%.4f "
                        "rematch=%.0f direct=%.0f topm=%.1f weighted=%.0f keep=%.4f switch=%.4f sel_hit=%.4f "
                        "union_acc=%.4f rematch_acc=%.4f oracle_acc=%.4f oracle_gap=%.4f "
                        "layer_hit=%.4f care_acc=%.4f prior=%.3f "
                        "groups=%.1f shadow_acc=%.4f shadow_alpha=%.3f shadow_score_std=%.4f "
                        "logit_calib=%.0f logit_tasks=%.1f logit_beta=%.3f "
                        "prior_router_topk=%.1f prior_router_fallback=%.4f prior_router_final_hit=%.4f "
                        "prior_router_selected_forwards=%.2f prior_router_all_acc=%.4f prior_router_acc=%.4f "
                        "prior_router_top_prob=%.4f prior_router_score_std=%.4f "
                        "prior_router_pred_change=%.4f prior_router_task_change=%.4f "
                        "prior_router_all_winner_selected=%.4f prior_router_nonfallback_pred_change=%.4f "
                        "class_soft_alpha=%.3f class_soft_floor=%.3f class_soft_adapt=%.0f "
                        "class_soft_thr=%.4f class_soft_sel_k=%.1f class_soft_sel_hit=%.4f "
                        "class_soft_top_prob=%.4f "
                        "class_soft_bias_abs=%.4f class_soft_bias_min=%.4f class_soft_bias_max=%.4f "
                        "class_soft_active=%.4f class_soft_pred_change=%.4f "
                        "class_soft_rerank_k=%.1f class_soft_rerank_accept=%.4f "
                        "class_soft_rerank_good=%.4f class_soft_rerank_bad=%.4f "
                        "class_soft_base_acc=%.4f class_soft_acc=%.4f class_soft_active_acc=%.4f "
                        "class_soft_active_hit3=%.4f "
                        "ssf_beta=%.3f ssf_gamma=%.4f ssf_gamma_min=%.4f ssf_gamma_max=%.4f "
                        "ssf_shared_conf=%.4f ssf_specific_conf=%.4f ssf_prior_conf=%.4f "
                        "ssf_shared_acc=%.4f ssf_specific_acc=%.4f ssf_fused_acc=%.4f "
                        "ssf_change_spec=%.4f ssf_change_shared=%.4f "
                        "shared_router_top_prob=%.4f shared_router_score_std=%.4f "
                        "shared_router_final_hit=%.4f shared_router_all_acc=%.4f shared_router_acc=%.4f "
                        "shared_router_pred_change=%.4f shared_router_winner_selected=%.4f "
                        "shared_router_drift_beta=%.3f"
                    ),
                    log_mode,
                    summary.get("topk", 0.0),
                    summary.get("num_seen_tasks", 0.0),
                    summary.get("hit_rate", 0.0),
                    summary.get("hit_at_1", 0.0),
                    summary.get("hit_at_2", 0.0),
                    summary.get("hit_at_3", 0.0),
                    summary.get("missed_true_task_rate", 0.0),
                    summary.get("fallback_rate", 0.0),
                    summary.get("avg_specific_forwards", 0.0),
                    summary.get("relative_specific_cost", 0.0),
                    summary.get("mean_margin", 0.0),
                    summary.get("mean_entropy", 0.0),
                    summary.get("student_blend", 0.0),
                    summary.get("reject_rate", 0.0),
                    summary.get("mean_g0", 0.0),
                    summary.get("spec_mass", 0.0),
                    summary.get("rematch_enabled", 0.0),
                    summary.get("rematch_direct", 0.0),
                    summary.get("rematch_topm", 0.0),
                    summary.get("rematch_weighted", 0.0),
                    summary.get("rematch_direct_keep_rate", 0.0),
                    summary.get("rematch_switch_rate", 0.0),
                    summary.get("rematch_selected_task_hit", 0.0),
                    summary.get("rematch_union_acc", 0.0),
                    summary.get("rematch_acc", 0.0),
                    summary.get("rematch_oracle_acc", 0.0),
                    summary.get("rematch_oracle_gap", 0.0),
                    summary.get("layer_hit_rate", 0.0),
                    summary.get("care_lite_acc", 0.0),
                    summary.get("care_lite_prior_alpha", 0.0),
                    summary.get("shadow_groups", 0.0),
                    summary.get("shadow_group_acc", 0.0),
                    summary.get("shadow_alpha", 0.0),
                    summary.get("shadow_group_score_std", 0.0),
                    summary.get("logit_calib_enabled", 0.0),
                    summary.get("logit_calib_tasks", 0.0),
                    summary.get("logit_calib_drift_beta", 0.0),
                    summary.get("adapter_prior_router_topk", 0.0),
                    summary.get("adapter_prior_router_fallback_rate", 0.0),
                    summary.get("adapter_prior_router_final_hit", 0.0),
                    summary.get("adapter_prior_router_selected_forwards", 0.0),
                    summary.get("adapter_prior_router_all_prior_acc", 0.0),
                    summary.get("adapter_prior_router_acc", 0.0),
                    summary.get("adapter_prior_router_top_prob", 0.0),
                    summary.get("adapter_prior_router_score_std", 0.0),
                    summary.get("adapter_prior_router_pred_change_rate", 0.0),
                    summary.get("adapter_prior_router_task_change_rate", 0.0),
                    summary.get("adapter_prior_router_all_winner_selected", 0.0),
                    summary.get("adapter_prior_router_nonfallback_pred_change", 0.0),
                    summary.get("class_soft_router_alpha", 0.0),
                    summary.get("class_soft_router_floor", 0.0),
                    summary.get("class_soft_router_adaptive_gate", 0.0),
                    summary.get("class_soft_router_gate_threshold", 0.0),
                    summary.get("class_soft_router_selector_topk", 0.0),
                    summary.get("class_soft_router_selector_hit", 0.0),
                    summary.get("class_soft_router_top_prob", 0.0),
                    summary.get("class_soft_router_bias_abs", 0.0),
                    summary.get("class_soft_router_bias_min", 0.0),
                    summary.get("class_soft_router_bias_max", 0.0),
                    summary.get("class_soft_router_active_rate", 0.0),
                    summary.get("class_soft_router_pred_change_rate", 0.0),
                    summary.get("class_soft_router_rerank_topk", 0.0),
                    summary.get("class_soft_router_rerank_accept_rate", 0.0),
                    summary.get("class_soft_router_rerank_changed_to_correct", 0.0),
                    summary.get("class_soft_router_rerank_changed_to_wrong", 0.0),
                    summary.get("class_soft_router_base_acc", 0.0),
                    summary.get("class_soft_router_acc", 0.0),
                    summary.get("class_soft_router_active_acc", 0.0),
                    summary.get("class_soft_router_active_hit_at_3", 0.0),
                    summary.get("shared_specific_beta", 0.0),
                    summary.get("shared_specific_gamma_mean", 0.0),
                    summary.get("shared_specific_gamma_min", 0.0),
                    summary.get("shared_specific_gamma_max", 0.0),
                    summary.get("shared_specific_shared_conf", 0.0),
                    summary.get("shared_specific_specific_conf", 0.0),
                    summary.get("shared_specific_prior_conf", 0.0),
                    summary.get("shared_specific_shared_acc", 0.0),
                    summary.get("shared_specific_specific_acc", 0.0),
                    summary.get("shared_specific_fused_acc", 0.0),
                    summary.get("shared_specific_change_from_specific", 0.0),
                    summary.get("shared_specific_change_from_shared", 0.0),
                    summary.get("shared_router_top_prob", 0.0),
                    summary.get("shared_router_score_std", 0.0),
                    summary.get("shared_router_final_hit", 0.0),
                    summary.get("shared_router_all_acc", 0.0),
                    summary.get("shared_router_acc", 0.0),
                    summary.get("shared_router_pred_change_rate", 0.0),
                    summary.get("shared_router_all_winner_selected", 0.0),
                    summary.get("shared_router_drift_beta", 0.0),
                )
                if log_mode == "proto_expert_router":
                    logging.info(
                        (
                            "[cllora_hybrid][proto_expert_diag] acc=%.4f rerank=%.0f "
                            "rerank_hit=%.4f class_margin=%.4f score_std=%.4f "
                            "sim=%.0f sim_alpha=%.3f raw_hit=%.4f "
                            "sim_rescue=%.4f sim_hurt=%.4f sim_delta=%.4f sim_neighbor=%.4f"
                        ),
                        summary.get("proto_expert_acc", 0.0),
                        summary.get("proto_expert_rerank", 0.0),
                        summary.get("proto_expert_rerank_hit", 0.0),
                        summary.get("proto_expert_class_margin", 0.0),
                        summary.get("proto_expert_router_score_std", 0.0),
                        summary.get("proto_expert_similarity", 0.0),
                        summary.get("proto_expert_similarity_alpha", 0.0),
                        summary.get("proto_expert_raw_hit", 0.0),
                        summary.get("proto_expert_similarity_rescue", 0.0),
                        summary.get("proto_expert_similarity_hurt", 0.0),
                        summary.get("proto_expert_similarity_delta", 0.0),
                        summary.get("proto_expert_similarity_neighbor_mass", 0.0),
                    )
                    if summary.get("proto_expert_task_conditioned", 0.0) > 0.0:
                        logging.info(
                            (
                                "[cllora_hybrid][proto_expert_tc] enabled=%.0f "
                                "task_temp=%.3f local_temp=%.3f prior_w=%.3f local_w=%.3f "
                                "prior_margin=%.4f best_local=%.4f selected_hit=%.4f "
                                "pred_task_hit=%.4f acc=%.4f"
                            ),
                            summary.get("proto_expert_task_conditioned", 0.0),
                            summary.get("proto_expert_tc_task_temp", 0.0),
                            summary.get("proto_expert_tc_local_temp", 0.0),
                            summary.get("proto_expert_tc_prior_weight", 0.0),
                            summary.get("proto_expert_tc_local_weight", 0.0),
                            summary.get("proto_expert_tc_prior_margin", 0.0),
                            summary.get("proto_expert_tc_best_local", 0.0),
                            summary.get("proto_expert_tc_selected_hit", 0.0),
                            summary.get("proto_expert_tc_pred_task_hit", 0.0),
                            summary.get("proto_expert_acc", 0.0),
                        )
                        if summary.get("proto_expert_tc_local_calib", 0.0) > 0.0:
                            logging.info(
                                (
                                    "[cllora_hybrid][proto_expert_tc_calib] enabled=%.0f "
                                    "tasks=%.1f temp_mean=%.4f temp_std=%.4f "
                                    "bias_mean=%.4f bias_abs=%.4f bias_min=%.4f bias_max=%.4f "
                                    "ref_margin=%.4f ref_std=%.4f ref_maxlp=%.4f"
                                ),
                                summary.get("proto_expert_tc_local_calib", 0.0),
                                summary.get("proto_expert_tc_calib_tasks", 0.0),
                                summary.get("proto_expert_tc_calib_temp_mean", 0.0),
                                summary.get("proto_expert_tc_calib_temp_std", 0.0),
                                summary.get("proto_expert_tc_calib_bias_mean", 0.0),
                                summary.get("proto_expert_tc_calib_bias_abs", 0.0),
                                summary.get("proto_expert_tc_calib_bias_min", 0.0),
                                summary.get("proto_expert_tc_calib_bias_max", 0.0),
                                summary.get("proto_expert_tc_calib_ref_margin", 0.0),
                                summary.get("proto_expert_tc_calib_ref_std", 0.0),
                                summary.get("proto_expert_tc_calib_ref_maxlp", 0.0),
                            )
                        if summary.get("proto_expert_tc_online_conf", 0.0) > 0.0:
                            logging.info(
                                (
                                    "[cllora_hybrid][proto_expert_tc_online_conf] enabled=%.0f "
                                    "weight=%.3f clip=%.3f score_id=%.0f offset_abs=%.4f offset_std=%.4f "
                                    "offset_min=%.4f offset_max=%.4f evidence_std=%.4f "
                                    "margin=%.4f norm_margin=%.4f local_std=%.4f entropy=%.4f"
                                ),
                                summary.get("proto_expert_tc_online_conf", 0.0),
                                summary.get("proto_expert_tc_online_conf_weight", 0.0),
                                summary.get("proto_expert_tc_online_conf_clip", 0.0),
                                summary.get("proto_expert_tc_online_conf_score_id", 0.0),
                                summary.get("proto_expert_tc_online_conf_offset_abs", 0.0),
                                summary.get("proto_expert_tc_online_conf_offset_std", 0.0),
                                summary.get("proto_expert_tc_online_conf_offset_min", 0.0),
                                summary.get("proto_expert_tc_online_conf_offset_max", 0.0),
                                summary.get("proto_expert_tc_online_conf_evidence_std", 0.0),
                                summary.get("proto_expert_tc_online_conf_margin", 0.0),
                                summary.get("proto_expert_tc_online_conf_norm_margin", 0.0),
                                summary.get("proto_expert_tc_online_conf_local_std", 0.0),
                                summary.get("proto_expert_tc_online_conf_entropy", 0.0),
                            )
                    if summary.get("proto_expert_default_guard", 0.0) > 0.0:
                        logging.info(
                            (
                                "[cllora_hybrid][proto_expert_guard] default_anchor=%.0f "
                                "accept=%.4f override=%.4f disagree=%.4f "
                                "delta=%.4f accept_delta=%.4f thr=%.4f "
                                "proto_conf=%.4f default_conf=%.4f "
                                "default_acc=%.4f ungated_acc=%.4f final_acc=%.4f "
                                "rescue=%.4f hurt=%.4f net=%.4f"
                            ),
                            summary.get("proto_expert_default_guard", 0.0),
                            summary.get("proto_expert_default_guard_accept", 0.0),
                            summary.get("proto_expert_default_guard_override", 0.0),
                            summary.get("proto_expert_default_guard_disagree", 0.0),
                            summary.get("proto_expert_default_guard_delta", 0.0),
                            summary.get("proto_expert_default_guard_accept_delta", 0.0),
                            summary.get("proto_expert_default_guard_margin", 0.0),
                            summary.get("proto_expert_default_guard_proto_conf", 0.0),
                            summary.get("proto_expert_default_guard_default_conf", 0.0),
                            summary.get("proto_expert_default_guard_default_acc", 0.0),
                            summary.get("proto_expert_default_guard_ungated_acc", 0.0),
                            summary.get("proto_expert_acc", 0.0),
                            summary.get("proto_expert_default_guard_rescue", 0.0),
                            summary.get("proto_expert_default_guard_hurt", 0.0),
                            summary.get("proto_expert_default_guard_net", 0.0),
                        )
                if log_mode == "ease_lite":
                    logging.info(
                        (
                            "[cllora_hybrid][ease_lite] acc=%.4f alpha=%.3f temp=%.3f "
                            "comp=%.0f complemented=%.1f classes=%.1f subspaces=%.1f "
                            "valid=%.4f missing=%.1f"
                        ),
                        summary.get("ease_lite_acc", 0.0),
                        summary.get("ease_lite_alpha", 0.0),
                        summary.get("ease_lite_temperature", 0.0),
                        summary.get("ease_lite_complement", 0.0),
                        summary.get("ease_lite_complemented", 0.0),
                        summary.get("ease_lite_bank_classes", 0.0),
                        summary.get("ease_lite_bank_subspaces", 0.0),
                        summary.get("ease_lite_valid_rate", 0.0),
                        summary.get("ease_lite_missing_classes", 0.0),
                    )
                if log_mode == "residual_anchor":
                    logging.info(
                        (
                            "[cllora_hybrid][residual_anchor] acc=%.4f core_acc=%.4f res_acc=%.4f "
                            "hit=%.4f core_hit=%.4f res_hit=%.4f "
                            "core_w=%.3f res_w=%.3f core_tau=%.3f res_tau=%.3f zscore=%.0f "
                            "margin=%.4f valid=%.4f classes=%.1f"
                        ),
                        summary.get("residual_anchor_acc", 0.0),
                        summary.get("residual_anchor_core_acc", 0.0),
                        summary.get("residual_anchor_residual_acc", 0.0),
                        summary.get("hit_rate", 0.0),
                        summary.get("residual_anchor_core_hit", 0.0),
                        summary.get("residual_anchor_residual_hit", 0.0),
                        summary.get("residual_anchor_core_weight", 0.0),
                        summary.get("residual_anchor_residual_weight", 0.0),
                        summary.get("residual_anchor_core_temperature", 0.0),
                        summary.get("residual_anchor_residual_temperature", 0.0),
                        summary.get("residual_anchor_zscore", 0.0),
                        summary.get("residual_anchor_margin", 0.0),
                        summary.get("residual_anchor_valid_rate", 0.0),
                        summary.get("residual_anchor_bank_classes", 0.0),
                    )
                if log_mode == "tuna_ref":
                    logging.info(
                        (
                            "[cllora_hybrid][tuna_ref] acc=%.4f uni_acc=%.4f spec_acc=%.4f "
                            "topk=%.1f hit=%.4f beta=%.4f beta_cfg=%.3f gate=%.0f "
                            "router_top=%.4f router_margin=%.4f spec_margin=%.4f "
                            "spec_conf=%.4f pred_change=%.4f classes=%.1f"
                        ),
                        summary.get("tuna_ref_acc", 0.0),
                        summary.get("tuna_ref_universal_acc", 0.0),
                        summary.get("tuna_ref_specific_acc", 0.0),
                        summary.get("topk", 0.0),
                        summary.get("hit_rate", 0.0),
                        summary.get("tuna_ref_beta", 0.0),
                        summary.get("tuna_ref_beta_cfg", 0.0),
                        summary.get("tuna_ref_mode_id", 0.0),
                        summary.get("tuna_ref_router_top_score", 0.0),
                        summary.get("tuna_ref_router_score_margin", 0.0),
                        summary.get("tuna_ref_specific_margin", 0.0),
                        summary.get("tuna_ref_specific_conf", 0.0),
                        summary.get("tuna_ref_pred_change_from_universal", 0.0),
                        summary.get("tuna_ref_bank_classes", 0.0),
                    )
                if log_mode == "sema_rd":
                    logging.info(
                        (
                            "[cllora_hybrid][sema_rd] acc=%.4f mode_id=%.0f tasks=%.1f "
                            "topk=%.1f hit=%.4f top_prob=%.4f margin=%.4f entropy=%.4f "
                            "score_std=%.4f loss=%.6f z=%.4f func_beta=%.3f func_std=%.4f "
                            "alpha=%.3f temp=%.3f"
                        ),
                        summary.get("sema_rd_acc", 0.0),
                        summary.get("sema_rd_mode_id", 0.0),
                        summary.get("sema_rd_bank_tasks", 0.0),
                        summary.get("topk", 0.0),
                        summary.get("hit_rate", 0.0),
                        summary.get("sema_rd_top_prob", 0.0),
                        summary.get("mean_margin", 0.0),
                        summary.get("mean_entropy", 0.0),
                        summary.get("sema_rd_score_std", 0.0),
                        summary.get("sema_rd_loss_mean", 0.0),
                        summary.get("sema_rd_z_mean", 0.0),
                        summary.get("sema_rd_func_score_beta", 0.0),
                        summary.get("sema_rd_func_score_std", 0.0),
                        summary.get("sema_rd_prior_alpha", 0.0),
                        summary.get("sema_rd_temperature", 0.0),
                    )
                if log_mode == "sema_proto":
                    logging.info(
                        (
                            "[cllora_hybrid][sema_proto] acc=%.4f mode_id=%.0f classes=%.1f "
                            "topk=%.1f hit=%.4f hit1=%.4f hit3=%.4f class_acc=%.4f "
                            "top_prob=%.4f margin=%.4f entropy=%.4f score_std=%.4f "
                            "alpha=%.3f temp=%.3f"
                        ),
                        summary.get("sema_proto_acc", 0.0),
                        summary.get("sema_proto_mode_id", 0.0),
                        summary.get("sema_proto_bank_classes", 0.0),
                        summary.get("topk", 0.0),
                        summary.get("hit_rate", 0.0),
                        summary.get("hit_at_1", 0.0),
                        summary.get("hit_at_3", 0.0),
                        summary.get("sema_proto_class_acc", 0.0),
                        summary.get("sema_proto_top_prob", 0.0),
                        summary.get("mean_margin", 0.0),
                        summary.get("mean_entropy", 0.0),
                        summary.get("sema_proto_score_std", 0.0),
                        summary.get("sema_proto_prior_alpha", 0.0),
                        summary.get("sema_proto_temperature", 0.0),
                    )
                if log_mode == "oracle_soft_fusion":
                    logging.info(
                        (
                            "[cllora_hybrid][oracle_soft_fusion] acc=%.4f mode_id=%.0f "
                            "topk=%.1f hit=%.4f hit1=%.4f hit3=%.4f top_prob=%.4f "
                            "margin=%.4f entropy=%.4f smoothing=%.3f alpha=%.3f"
                        ),
                        summary.get("oracle_soft_fusion_acc", 0.0),
                        summary.get("oracle_soft_mode_id", 0.0),
                        summary.get("topk", 0.0),
                        summary.get("hit_rate", 0.0),
                        summary.get("hit_at_1", 0.0),
                        summary.get("hit_at_3", 0.0),
                        summary.get("oracle_soft_top_prob", 0.0),
                        summary.get("mean_margin", 0.0),
                        summary.get("mean_entropy", 0.0),
                        summary.get("oracle_soft_smoothing", 0.0),
                        summary.get("oracle_soft_prior_alpha", 0.0),
                    )
                if log_mode == "self_eval_router":
                    logging.info(
                        (
                            "[cllora_hybrid][self_eval] acc=%.4f mode_id=%.0f score_id=%.0f "
                            "topk=%.1f hit=%.4f hit1=%.4f hit3=%.4f top_prob=%.4f "
                            "margin=%.4f entropy=%.4f score_std=%.4f prob_margin=%.4f "
                            "local_entropy=%.4f temp=%.3f logit_temp=%.3f alpha=%.3f calibrated=%.0f"
                        ),
                        summary.get("self_eval_router_acc", 0.0),
                        summary.get("self_eval_mode_id", 0.0),
                        summary.get("self_eval_score_id", 0.0),
                        summary.get("topk", 0.0),
                        summary.get("hit_rate", 0.0),
                        summary.get("hit_at_1", 0.0),
                        summary.get("hit_at_3", 0.0),
                        summary.get("self_eval_top_prob", 0.0),
                        summary.get("mean_margin", 0.0),
                        summary.get("mean_entropy", 0.0),
                        summary.get("self_eval_score_std", 0.0),
                        summary.get("self_eval_prob_margin", 0.0),
                        summary.get("self_eval_entropy_norm", 0.0),
                        summary.get("self_eval_temperature", 0.0),
                        summary.get("self_eval_logit_temperature", 0.0),
                        summary.get("self_eval_prior_alpha", 0.0),
                        summary.get("self_eval_score_calibrated", 0.0),
                    )
                if summary.get("class_soft_potential_enabled", 0.0) > 0.0:
                    logging.info(
                        (
                            "[cllora_hybrid][router_potential] seen=%.2f topk=%.1f "
                            "base_acc=%.4f task_hit=%.4f active_task_hit=%.4f "
                            "oracle_rescue=%.4f raw_acc=%.4f raw_good=%.4f raw_bad=%.4f raw_net=%.4f "
                            "calib_acc=%.4f calib_good=%.4f calib_bad=%.4f calib_net=%.4f "
                            "raw_tol=%.2f "
                            "t_m050 a/g/b/net=%.4f/%.4f/%.4f/%.4f "
                            "t_p000 a/g/b/net=%.4f/%.4f/%.4f/%.4f "
                            "t_p025 a/g/b/net=%.4f/%.4f/%.4f/%.4f "
                            "t_p050 a/g/b/net=%.4f/%.4f/%.4f/%.4f "
                            "t_p075 a/g/b/net=%.4f/%.4f/%.4f/%.4f "
                            "t_p100 a/g/b/net=%.4f/%.4f/%.4f/%.4f"
                        ),
                        summary.get("num_seen_tasks", 0.0),
                        summary.get("class_soft_potential_topk", 0.0),
                        summary.get("class_soft_potential_base_acc", 0.0),
                        summary.get("class_soft_potential_task_hit", 0.0),
                        summary.get("class_soft_potential_active_task_hit", 0.0),
                        summary.get("class_soft_potential_oracle_rescue", 0.0),
                        summary.get("class_soft_potential_raw_candidate_acc", 0.0),
                        summary.get("class_soft_potential_raw_good", 0.0),
                        summary.get("class_soft_potential_raw_bad", 0.0),
                        summary.get("class_soft_potential_raw_net", 0.0),
                        summary.get("class_soft_potential_calib_candidate_acc", 0.0),
                        summary.get("class_soft_potential_calib_good", 0.0),
                        summary.get("class_soft_potential_calib_bad", 0.0),
                        summary.get("class_soft_potential_calib_net", 0.0),
                        summary.get("class_soft_potential_raw_tolerance", 0.0),
                        summary.get("class_soft_potential_m050_accept", 0.0),
                        summary.get("class_soft_potential_m050_good", 0.0),
                        summary.get("class_soft_potential_m050_bad", 0.0),
                        summary.get("class_soft_potential_m050_net", 0.0),
                        summary.get("class_soft_potential_p000_accept", 0.0),
                        summary.get("class_soft_potential_p000_good", 0.0),
                        summary.get("class_soft_potential_p000_bad", 0.0),
                        summary.get("class_soft_potential_p000_net", 0.0),
                        summary.get("class_soft_potential_p025_accept", 0.0),
                        summary.get("class_soft_potential_p025_good", 0.0),
                        summary.get("class_soft_potential_p025_bad", 0.0),
                        summary.get("class_soft_potential_p025_net", 0.0),
                        summary.get("class_soft_potential_p050_accept", 0.0),
                        summary.get("class_soft_potential_p050_good", 0.0),
                        summary.get("class_soft_potential_p050_bad", 0.0),
                        summary.get("class_soft_potential_p050_net", 0.0),
                        summary.get("class_soft_potential_p075_accept", 0.0),
                        summary.get("class_soft_potential_p075_good", 0.0),
                        summary.get("class_soft_potential_p075_bad", 0.0),
                        summary.get("class_soft_potential_p075_net", 0.0),
                        summary.get("class_soft_potential_p100_accept", 0.0),
                        summary.get("class_soft_potential_p100_good", 0.0),
                        summary.get("class_soft_potential_p100_bad", 0.0),
                        summary.get("class_soft_potential_p100_net", 0.0),
                    )

        return (
            np.concatenate(y_pred),
            np.concatenate(y_pred_with_task),
            np.concatenate(y_true),
            torch.cat(y_task_pred),
            torch.cat(y_task_true),
        )

    def _prefix_diag_select(self, features, targets):
        max_samples = int(self.prefix_diag_max_samples)
        if max_samples <= 0 or features.size(0) <= max_samples:
            return features, targets

        targets = targets.long()
        labels = torch.unique(targets, sorted=True)
        if labels.numel() == 0:
            return features[:max_samples], targets[:max_samples]

        per_class = max(1, int(np.ceil(float(max_samples) / float(labels.numel()))))
        selected = []
        for label in labels:
            class_idx = torch.nonzero(targets == label, as_tuple=False).view(-1)
            if class_idx.numel() > per_class:
                take = torch.linspace(0, class_idx.numel() - 1, steps=per_class).round().long()
                class_idx = class_idx[take]
            selected.append(class_idx)
        selected = torch.cat(selected, dim=0)
        if selected.numel() > max_samples:
            take = torch.linspace(0, selected.numel() - 1, steps=max_samples).round().long()
            selected = selected[take]
        selected = selected.sort().values
        return features[selected], targets[selected]

    def _centroid_silhouette(self, features, labels):
        labels = labels.long()
        groups = torch.unique(labels, sorted=True)
        stats = {
            "groups": float(groups.numel()),
            "silhouette": 0.0,
            "ncm_acc": 0.0,
            "margin": 0.0,
        }
        if features.numel() == 0 or groups.numel() == 0:
            return stats
        if groups.numel() == 1:
            stats["ncm_acc"] = 1.0
            return stats

        features = features.float()
        if self.prefix_diag_normalize:
            features = F.normalize(features, dim=1)
        centroids = []
        label_positions = torch.empty(labels.size(0), dtype=torch.long)
        for pos, group in enumerate(groups):
            mask = labels == group
            centroid = features[mask].mean(dim=0)
            centroids.append(centroid)
            label_positions[mask] = int(pos)
        centroids = F.normalize(torch.stack(centroids, dim=0), dim=1)
        sims = features @ centroids.t()
        row_ids = torch.arange(labels.size(0))
        own_sim = sims[row_ids, label_positions]
        other_sims = sims.clone()
        other_sims[row_ids, label_positions] = -1e6
        best_other = other_sims.max(dim=1).values
        own_dist = 1.0 - own_sim
        other_dist = 1.0 - best_other
        denom = torch.maximum(own_dist, other_dist).clamp_min(1e-6)
        silhouette = ((other_dist - own_dist) / denom).mean()
        ncm_acc = (sims.argmax(dim=1) == label_positions).float().mean()
        margin = (own_sim - best_other).mean()
        stats.update(
            {
                "silhouette": float(silhouette.item()),
                "ncm_acc": float(ncm_acc.item()),
                "margin": float(margin.item()),
            }
        )
        return stats

    def _log_prefix_diagnostic(self, features, targets):
        if features.numel() == 0:
            return
        features, targets = self._prefix_diag_select(features.cpu(), targets.cpu().long())
        task_ids = self._targets_to_task_ids(targets).cpu().long()
        class_stats = self._centroid_silhouette(features, targets)
        task_stats = self._centroid_silhouette(features, task_ids)
        logging.info(
            (
                "[cllora_hybrid][prefix_diag] task=%d source=%s samples=%d "
                "classes=%.0f tasks=%.0f class_sil=%.4f task_sil=%.4f "
                "class_ncm=%.4f task_ncm=%.4f class_margin=%.4f task_margin=%.4f"
            ),
            self.cur_task,
            self.prefix_diag_source,
            int(features.size(0)),
            class_stats.get("groups", 0.0),
            task_stats.get("groups", 0.0),
            class_stats.get("silhouette", 0.0),
            task_stats.get("silhouette", 0.0),
            class_stats.get("ncm_acc", 0.0),
            task_stats.get("ncm_acc", 0.0),
            class_stats.get("margin", 0.0),
            task_stats.get("margin", 0.0),
        )

    def _targets_to_task_ids(self, targets):
        if self.init_cls == self.increment:
            return torch.div(targets, self.increment, rounding_mode="trunc")

        task_ids = torch.zeros_like(targets)
        later_mask = targets >= self.init_cls
        task_ids[later_mask] = torch.div(
            targets[later_mask] - self.init_cls,
            self.increment,
            rounding_mode="trunc",
        ) + 1
        return task_ids

    def _evaluate(self, y_pred, y_true):
        ret = {}
        grouped = accuracy(y_pred, y_true, self.known_classes, self.class_num)
        ret["grouped"] = grouped
        ret["top1"] = grouped["total"]
        return ret

    def freeze_network(self):
        trainable_proj = [proj for proj, enabled in zip(["q", "k", "v"], self.msa) if enabled]
        network = self._active_network()
        adapter_id = network.active_adapter_id(self.cur_task)
        tier_feature_frozen = network.is_tier_reuse_feature_frozen(self.cur_task)
        train_adapter = (
            not tier_feature_frozen
            and ((adapter_id == self.cur_task) or bool(getattr(network, "sema_reuse_trainable", False)))
        )
        current_task_keys = (
            [f"lora_{proj}.{adapter_id}." for proj in trainable_proj]
            if train_adapter
            else []
        )
        care_lite_layers = len(getattr(self.network, "care_lite_heads", []))
        care_lite_keys = [f"care_lite_heads.{layer_idx}.{self.cur_task}." for layer_idx in range(care_lite_layers)]
        shared_new_keys = [] if tier_feature_frozen else [f"shared_{proj}.new.lora_B" for proj in trainable_proj]
        cur_freeze_A = self.freeze_A_new_task0 if self.cur_task == 0 else self.freeze_A_new
        if not cur_freeze_A and not tier_feature_frozen:
            shared_new_keys.extend([f"shared_{proj}.new.lora_A" for proj in trainable_proj])

        for name, param in self.network.named_parameters():
            trainable = any(key in name for key in current_task_keys)
            trainable = trainable or any(key in name for key in shared_new_keys)
            if trainable and self.shared_new_freeze_layers and ".attn.shared_" in name and ".new.lora_" in name:
                parts = name.split(".")
                if "blocks" in parts:
                    block_idx_pos = parts.index("blocks") + 1
                    if block_idx_pos < len(parts):
                        try:
                            block_idx = int(parts[block_idx_pos])
                        except ValueError:
                            block_idx = None
                        if block_idx in self.shared_new_freeze_layers:
                            trainable = False
            trainable = trainable or any(key in name for key in care_lite_keys)
            trainable = trainable or "proxy_fc" in name
            if (
                network.uses_bounded_residual()
                and not network.uses_bounded_residual_unified_gamma()
                and "bounded_residual_beta_raw" in name
            ):
                trainable = True
            if (
                not self.disable_learned_block_weight
                and not tier_feature_frozen
                and name.endswith(f"block_weights.{self.cur_task}")
            ):
                trainable = True
            if not tier_feature_frozen and (
                name.endswith("core_gate_raw")
                or name.endswith("residual_gate_raw")
                or name.endswith("core_gate_cut_raw")
                or name.endswith("residual_gate_cut_raw")
            ):
                trainable = True
            param.requires_grad_(trainable)
        if tier_feature_frozen:
            logging.info(
                "[cllora_hybrid][tier_reuse] task=%d T0 feature path frozen; training proxy_fc only",
                self.cur_task,
            )
