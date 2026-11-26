import copy
import logging
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models import vit as frozen_vit
from models.modules.linears import CosineLinear
from models.vit_cllora_hybrid import (
    Attention_LoRA,
    PatchEmbed,
    VisionTransformer,
    _create_vision_transformer,
)


def _backbone_spec(variant):
    specs = {
        "vit_tiny": (192, 12, 3),
        "vit_small": (384, 12, 6),
        "vit_base": (768, 12, 12),
        "vit_large": (1024, 24, 16),
    }
    for prefix, spec in specs.items():
        if str(variant).startswith(prefix):
            return spec
    return specs["vit_base"]


class ViT(VisionTransformer):
    def __init__(
        self,
        img_size=224,
        patch_size=16,
        in_chans=3,
        num_classes=1000,
        global_pool="token",
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4.0,
        qkv_bias=True,
        representation_size=None,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        weight_init="",
        init_values=None,
        embed_layer=PatchEmbed,
        norm_layer=None,
        act_layer=None,
        block_fn=None,
        n_tasks=10,
        rank=64,
        msa=None,
        shared_pos=None,
        specific_pos=None,
        seed_A_from_core=True,
        absorption_enabled=False,
        absorption_rank=None,
    ):
        super().__init__(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            num_classes=num_classes,
            global_pool=global_pool,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            representation_size=representation_size,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path_rate=drop_path_rate,
            weight_init=weight_init,
            init_values=init_values,
            embed_layer=embed_layer,
            norm_layer=norm_layer,
            act_layer=act_layer,
            block_fn=block_fn,
            n_tasks=n_tasks,
            rank=rank,
            msa=msa,
            shared_pos=shared_pos,
            specific_pos=specific_pos,
            seed_A_from_core=seed_A_from_core,
            absorption_enabled=absorption_enabled,
            absorption_rank=absorption_rank,
        )

    def forward(self, x, task_id=None, shared=False, use_new=False):
        x = self.patch_embed(x)
        x = torch.cat((self.cls_token.expand(x.shape[0], -1, -1), x), dim=1)
        x = x + self.pos_embed[:, : x.size(1), :]
        x = self.pos_drop(x)

        if shared:
            x = self.forward_shared(x, use_new)
        else:
            x = self.forward_feature(x, task_id, use_new)

        x = self.norm(x)
        return x

    def forward_shared(self, x, use_new=False):
        for pos in self.shared_pos:
            x = self.blocks[pos](x, use_new=use_new)
        return x

    def forward_feature(self, x, task_id, use_new=False):
        block_weight = self.block_weights[task_id]
        for i, blk in enumerate(self.blocks):
            if i in self.specific_pos:
                blk_weight = block_weight[self.specific_pos.index(i)]
            else:
                blk_weight = None
            x = blk(x, task_id, blk_weight, use_new)
        return x


class SemaRDAutoEncoder(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        hidden_dim = max(1, int(hidden_dim))
        self.encoder = nn.Linear(dim, hidden_dim)
        self.decoder = nn.Linear(hidden_dim, dim)

    def forward(self, x):
        return self.decoder(F.relu(self.encoder(x)))

    def reconstruction_loss(self, x):
        recon = self.forward(x)
        return (recon.float() - x.float()).pow(2).mean(dim=1)


class LowRankResidualProjector(nn.Module):
    def __init__(self, dim, rank=64, scale=0.1):
        super().__init__()
        rank = max(1, min(int(rank), int(dim)))
        self.norm = nn.LayerNorm(dim)
        self.down = nn.Linear(dim, rank, bias=False)
        self.up = nn.Linear(rank, dim, bias=False)
        self.scale = float(scale)
        nn.init.kaiming_uniform_(self.down.weight, a=5 ** 0.5)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return x + self.scale * self.up(F.gelu(self.down(self.norm(x))))


class Net(nn.Module):
    def __init__(self, args):
        super(Net, self).__init__()

        self.init_cls = args["init_cls"]
        self.increment = args["increment"]
        self.fc = None
        self.shared_fc = None
        self.seed_A_from_core = bool(args.get("seed_A_from_core", True))
        self.reinit_shared_new_each_task = bool(args.get("reinit_shared_new_each_task", True))
        self.universal_fusion_beta = float(args.get("universal_fusion_beta", 0.0))
        self.shared_specific_fusion_enabled = bool(args.get("shared_specific_fusion_enabled", False))
        self.shared_specific_fusion_mode = str(args.get("shared_specific_fusion_mode", "fixed")).lower()
        self.shared_specific_beta = float(args.get("shared_specific_beta", 0.0))
        self.shared_specific_gamma_min = float(args.get("shared_specific_gamma_min", 0.0))
        self.shared_specific_gamma_max = float(
            args.get("shared_specific_gamma_max", args.get("shared_specific_beta", 0.0))
        )
        self.shared_specific_temperature = float(args.get("shared_specific_temperature", 0.05))
        self.shared_specific_threshold = float(args.get("shared_specific_threshold", 0.0))
        self.shared_specific_conf_metric = str(args.get("shared_specific_conf_metric", "max_prob")).lower()
        self.shared_specific_gate_source = str(args.get("shared_specific_gate_source", "logit_conf")).lower()
        self.shared_specific_residual_norm = str(
            args.get("shared_specific_residual_norm", "slice_center")
        ).lower()
        self.shared_specific_residual_temperature = float(
            args.get("shared_specific_residual_temperature", 1.0)
        )
        self.shared_specific_residual_clip = float(args.get("shared_specific_residual_clip", 0.0))
        self.bounded_residual_enabled = bool(args.get("bounded_residual_enabled", False))
        self.bounded_residual_anchor_lambda = float(args.get("bounded_residual_anchor_lambda", 0.0))
        self.bounded_residual_beta_init = float(args.get("bounded_residual_beta_init", 0.2))
        self.bounded_residual_beta_raw_init = args.get("bounded_residual_beta_raw_init", None)
        self.bounded_residual_clamp_upper = float(args.get("bounded_residual_clamp_upper", 0.5))
        self.bounded_residual_block_weight_softmax = bool(
            args.get("bounded_residual_block_weight_softmax", True)
        )
        self.bounded_residual_unified_gamma = bool(args.get("bounded_residual_unified_gamma", False))
        self.bounded_residual_gamma_upper = float(args.get("bounded_residual_gamma_upper", 1.5))
        self.bounded_residual_gamma_init = float(args.get("bounded_residual_gamma_init", 1.0))
        self.bounded_residual_gamma_raw_init = args.get("bounded_residual_gamma_raw_init", None)
        self.layer_gate_enabled = bool(args.get("layer_gate_enabled", False))
        self.layer_gate_init = float(args.get("layer_gate_init", 0.5))
        self.layer_gate_core_init = args.get("layer_gate_core_init", None)
        self.layer_gate_residual_init = args.get("layer_gate_residual_init", None)
        self.layer_gate_temperature = float(args.get("layer_gate_temperature", 1.0))
        self.layer_gate_mode = str(args.get("layer_gate_mode", "free")).lower()
        self.layer_gate_core_cut_init = args.get("layer_gate_core_cut_init", None)
        self.layer_gate_residual_cut_init = args.get("layer_gate_residual_cut_init", None)
        self.layer_gate_core_budget = float(args.get("layer_gate_core_budget", 6.0))
        self.layer_gate_residual_budget = float(args.get("layer_gate_residual_budget", 6.0))
        self.layer_gate_budget_lambda = float(args.get("layer_gate_budget_lambda", 0.0))
        self.layer_gate_sparse_lambda = float(args.get("layer_gate_sparse_lambda", 0.0))
        self.layer_gate_overlap_lambda = float(args.get("layer_gate_overlap_lambda", 0.0))
        self.layer_gate_binary_lambda = float(
            args.get("layer_gate_binary_lambda", args.get("layer_gate_entropy_lambda", 0.0))
        )
        self.layer_gate_report_topk = int(args.get("layer_gate_report_topk", 6))
        self.bounded_residual_norm_target = float(args.get("bounded_residual_norm_target", 0.0))
        self.bounded_residual_norm_eps = float(args.get("bounded_residual_norm_eps", 1e-6))
        self.absorption_enabled = bool(args.get("absorption_enabled", False))
        self.absorption_rank = int(args.get("absorption_rank", args.get("rank", 10)))
        self.absorption_residual_rank = int(
            args.get("absorption_residual_rank", args.get("rank", 10))
        )
        self.absorption_min_tasks = max(1, int(args.get("absorption_min_tasks", 2)))
        self.absorption_eps = float(args.get("absorption_eps", 1e-6))
        self.absorption_update_mode = str(args.get("absorption_update_mode", "rewrite_all")).lower()
        self.absorption_update_rho = float(args.get("absorption_update_rho", 0.2))
        self.absorption_scale = float(args.get("absorption_scale", 1.0))
        self.absorption_branches = tuple(
            str(branch).lower()
            for branch in args.get("absorption_branches", ["q", "v"])
        )
        self.cycle_projector_rank = int(args.get("cycle_projector_rank", 64))
        self.cycle_projector_scale = float(args.get("cycle_projector_scale", 0.1))
        self.cycle_feature_normalize = bool(args.get("cycle_feature_normalize", True))
        self.core_full_cycle_enabled = bool(args.get("core_full_cycle_enabled", False))
        self.old_new_cycle_enabled = bool(args.get("old_new_cycle_enabled", False))
        self.interface_cycle_enabled = bool(args.get("interface_cycle_enabled", False))
        self.fisher_b_orth_specific_gamma_weight = bool(
            args.get("fisher_b_orth_specific_gamma_weight", True)
        )
        self.fisher_b_orth_specific_fisher_weight = bool(
            args.get("fisher_b_orth_specific_fisher_weight", False)
        )
        self.fisher_b_orth_specific_fisher_normalize = bool(
            args.get("fisher_b_orth_specific_fisher_normalize", True)
        )
        self._fisher_b_orth_specific_precision = {}
        self._fisher_b_orth_specific_task_precision = {}
        self.fc_drift_refresh_enabled = bool(args.get("fc_drift_refresh_enabled", False))
        self.fc_drift_refresh_mode = str(args.get("fc_drift_refresh_mode", "affine")).lower()
        self.fc_drift_refresh_beta = float(args.get("fc_drift_refresh_beta", 1.0))
        self.fc_drift_refresh_eps = float(args.get("fc_drift_refresh_eps", 1e-6))
        self.fc_drift_refresh_clip = float(args.get("fc_drift_refresh_clip", 2.0))
        self.fc_drift_refresh_max_batches = int(args.get("fc_drift_refresh_max_batches", 0))
        self.router_mode = str(args.get("router_mode", "all")).lower()
        self.router_topk = int(args.get("router_topk", 0))
        self.router_metric = str(args.get("router_metric", "cosine")).lower()
        self.router_reject_tau = float(args.get("router_reject_tau", 10.0))
        self.router_reject_percentile = float(args.get("router_reject_percentile", 0.95))
        router_reject_delta = args.get("router_reject_delta", None)
        self.router_reject_delta = None if router_reject_delta is None else float(router_reject_delta)
        self.router_eps = float(args.get("router_eps", 1e-6))
        self.router_temperature = float(args.get("router_temperature", self.router_reject_tau))
        self.router_fallback_threshold = float(args.get("router_fallback_threshold", 0.0))
        self.router_fallback_entropy_threshold = args.get("router_fallback_entropy_threshold", None)
        self.router_fallback_entropy_threshold = (
            None
            if self.router_fallback_entropy_threshold is None
            else float(self.router_fallback_entropy_threshold)
        )
        self.router_fallback_use_delta = bool(args.get("router_fallback_use_delta", True))
        self.router_entropy_distill = bool(args.get("router_entropy_distill", False))
        self.router_distill_epochs = int(args.get("router_distill_epochs", 0))
        self.router_distill_lr = float(args.get("router_distill_lr", 1e-3))
        self.router_distill_weight_decay = float(args.get("router_distill_weight_decay", 1e-4))
        self.router_entropy_teacher_tau = float(args.get("router_entropy_teacher_tau", 1.0))
        self.router_distill_temperature = float(args.get("router_distill_temperature", 1.0))
        self.router_distill_kl_weight = float(args.get("router_distill_kl_weight", 1.0))
        self.router_distill_hard_weight = float(args.get("router_distill_hard_weight", 0.2))
        self.router_distill_proto_weight = float(args.get("router_distill_proto_weight", 0.2))
        self.router_distill_memory_weight = float(args.get("router_distill_memory_weight", 0.5))
        self.router_distill_score_blend = float(args.get("router_distill_score_blend", 1.0))
        self.router_distill_max_batches = int(args.get("router_distill_max_batches", 0))
        self.router_distill_teacher = str(args.get("router_distill_teacher", "entropy")).lower()
        self.router_distill_teacher_temperature = float(
            args.get("router_distill_teacher_temperature", self.router_entropy_teacher_tau)
        )
        self.router_distill_teacher_smoothing = float(args.get("router_distill_teacher_smoothing", 0.0))
        self.router_distill_functional_negative_weight = float(
            args.get("router_distill_functional_negative_weight", 1.0)
        )
        self.router_distill_functional_score = str(
            args.get("router_distill_functional_score", "neg_ce")
        ).lower()
        self.router_distill_drift_alpha = float(args.get("router_distill_drift_alpha", 0.5))
        self.router_distill_drift_enabled = bool(args.get("router_distill_drift_enabled", False))
        self.router_distill_drift_mode = str(args.get("router_distill_drift_mode", "affine")).lower()
        self.router_distill_drift_beta = float(args.get("router_distill_drift_beta", 0.5))
        self.router_distill_drift_eps = float(args.get("router_distill_drift_eps", 1e-6))
        self.router_distill_drift_clip = float(args.get("router_distill_drift_clip", 2.0))
        self.router_distill_drift_max_batches = int(args.get("router_distill_drift_max_batches", 0))
        self.router_source = str(args.get("router_source", "shared")).lower()
        self.router_depth = int(args.get("router_depth", 4))
        self.router_granularity = str(args.get("router_granularity", "task")).lower()
        self.router_retrieval_topm_classes = int(args.get("router_retrieval_topm_classes", max(4, self.router_topk * 4)))
        self.router_class_score_agg = str(args.get("router_class_score_agg", "logsumexp")).lower()
        self.router_coverage_threshold = float(args.get("router_coverage_threshold", 0.0))
        self.router_coverage_min_k = int(args.get("router_coverage_min_k", 1))
        self.router_coverage_max_k = int(args.get("router_coverage_max_k", 0))
        self.router_coverage_fallback = bool(args.get("router_coverage_fallback", True))
        self.router_candidate_alpha = float(args.get("router_candidate_alpha", 0.0))
        self.router_candidate_shared_beta = float(args.get("router_candidate_shared_beta", 0.0))
        self.router_candidate_use_calibration = bool(args.get("router_candidate_use_calibration", False))
        self.router_candidate_calibration_epochs = int(args.get("router_candidate_calibration_epochs", 0))
        self.router_candidate_calibration_lr = float(args.get("router_candidate_calibration_lr", 1e-2))
        self.router_candidate_calibration_weight_decay = float(
            args.get("router_candidate_calibration_weight_decay", 0.0)
        )
        self.router_candidate_calibration_max_batches = int(args.get("router_candidate_calibration_max_batches", 0))
        self.router_include_shared = bool(args.get("router_include_shared", self.router_mode == "reject"))
        self.router_rematch_mode = str(args.get("router_rematch_mode", "none")).lower()
        self.router_rematch_score = str(args.get("router_rematch_score", "max_prob")).lower()
        self.router_rematch_energy = str(args.get("router_rematch_energy", args.get("adapter_prior_energy", "logsumexp"))).lower()
        self.router_rematch_use_energy_norm = bool(args.get("router_rematch_use_energy_norm", False))
        self.router_rematch_topm = int(args.get("router_rematch_topm", 1))
        self.router_rematch_temperature = float(args.get("router_rematch_temperature", 1.0))
        self.router_bank = {}
        self.router_encoder = None
        self.router_student = None
        self.router_student_steps = 0
        self.router_task_log_temperature = None
        self.router_task_bias = None
        self.router_drift_enabled = bool(args.get("router_drift_enabled", False))
        self.router_drift_mode = str(args.get("router_drift_mode", "affine")).lower()
        self.router_drift_beta = float(args.get("router_drift_beta", 0.5))
        self.router_drift_eps = float(args.get("router_drift_eps", 1e-6))
        self.router_drift_clip = float(args.get("router_drift_clip", 2.0))
        self.router_drift_max_batches = int(args.get("router_drift_max_batches", 0))
        self.class_soft_router_enabled = bool(args.get("class_soft_router_enabled", False))
        self.class_soft_router_alpha = float(args.get("class_soft_router_alpha", 0.05))
        self.class_soft_router_temperature = float(
            args.get("class_soft_router_temperature", args.get("router_temperature", 0.1))
        )
        self.class_soft_router_floor = float(args.get("class_soft_router_floor", 0.70))
        self.class_soft_router_bias_clip = float(args.get("class_soft_router_bias_clip", 0.05))
        self.class_soft_router_center = bool(args.get("class_soft_router_center", True))
        self.class_soft_router_score_source = str(args.get("class_soft_router_score_source", "prototype")).lower()
        self.class_soft_router_functional_metric = str(
            args.get("class_soft_router_functional_metric", "margin")
        ).lower()
        self.class_soft_router_prototype_weight = float(args.get("class_soft_router_prototype_weight", 1.0))
        self.class_soft_router_functional_weight = float(args.get("class_soft_router_functional_weight", 1.0))
        self.class_soft_router_lr_feature_weight = float(
            args.get("class_soft_router_lr_feature_weight", self.class_soft_router_prototype_weight)
        )
        self.class_soft_router_lr_functional_weight = float(
            args.get("class_soft_router_lr_functional_weight", self.class_soft_router_functional_weight)
        )
        self.class_soft_router_lr_background = str(args.get("class_soft_router_lr_background", "logmeanexp")).lower()
        self.class_soft_router_conf_gate = bool(args.get("class_soft_router_conf_gate", False))
        self.class_soft_router_gate_metric = str(args.get("class_soft_router_gate_metric", "prob_margin")).lower()
        self.class_soft_router_gate_threshold = float(args.get("class_soft_router_gate_threshold", 0.0))
        self.class_soft_router_adaptive_gate = bool(args.get("class_soft_router_adaptive_gate", False))
        self.class_soft_router_adaptive_gate_margin = float(
            args.get("class_soft_router_adaptive_gate_margin", 0.0)
        )
        self.class_soft_router_selector_topk = int(args.get("class_soft_router_selector_topk", 0))
        self.class_soft_router_selector_penalty = float(args.get("class_soft_router_selector_penalty", 0.0))
        self.class_soft_router_selector_mode = str(args.get("class_soft_router_selector_mode", "replace")).lower()
        self.class_soft_router_rerank_mode = str(args.get("class_soft_router_rerank_mode", "none")).lower()
        self.class_soft_router_rerank_topk = int(args.get("class_soft_router_rerank_topk", 0))
        self.class_soft_router_rerank_penalty = float(args.get("class_soft_router_rerank_penalty", 0.0))
        self.class_soft_router_rerank_bonus = float(args.get("class_soft_router_rerank_bonus", 0.0))
        self.class_soft_router_rerank_margin = float(args.get("class_soft_router_rerank_margin", 0.0))
        self.class_soft_router_rerank_use_gate = bool(args.get("class_soft_router_rerank_use_gate", True))
        self.class_soft_router_rerank_calibration = str(
            args.get("class_soft_router_rerank_calibration", "zscore")
        ).lower()
        self.class_soft_router_rerank_prior_weight = float(
            args.get("class_soft_router_rerank_prior_weight", 0.0)
        )
        self.class_soft_router_rerank_fusion_weight = float(
            args.get("class_soft_router_rerank_fusion_weight", 0.0)
        )
        self.class_soft_router_potential_enabled = bool(
            args.get("class_soft_router_potential_enabled", False)
        )
        self.class_soft_router_potential_topk = int(
            args.get("class_soft_router_potential_topk", 3)
        )
        self.class_soft_router_potential_raw_tolerance = float(
            args.get("class_soft_router_potential_raw_tolerance", 0.10)
        )
        self.feature_replay_router_enabled = bool(args.get("feature_replay_router_enabled", False))
        self.feature_replay_router_mode = str(args.get("feature_replay_router_mode", "synthetic")).lower()
        self.feature_replay_router_hidden_dim = int(args.get("feature_replay_router_hidden_dim", 256))
        self.feature_replay_router_epochs = int(args.get("feature_replay_router_epochs", 5))
        self.feature_replay_router_lr = float(args.get("feature_replay_router_lr", 1e-3))
        self.feature_replay_router_weight_decay = float(args.get("feature_replay_router_weight_decay", 1e-4))
        self.feature_replay_router_max_batches = int(args.get("feature_replay_router_max_batches", 0))
        self.feature_replay_router_samples_per_task = int(args.get("feature_replay_router_samples_per_task", 32))
        self.feature_replay_router_replay_weight = float(args.get("feature_replay_router_replay_weight", 1.0))
        self.feature_replay_router_noise_scale = float(args.get("feature_replay_router_noise_scale", 1.5))
        self.feature_replay_router_reset_each_task = bool(args.get("feature_replay_router_reset_each_task", True))
        self.feature_replay_router_consistency_weight = float(
            args.get("feature_replay_router_consistency_weight", 0.0)
        )
        self.feature_replay_router_consistency_temperature = float(
            args.get("feature_replay_router_consistency_temperature", 1.0)
        )
        self.feature_replay_router_orthogonal_project = bool(
            args.get("feature_replay_router_orthogonal_project", False)
        )
        self.feature_replay_router_orthogonal_max_basis = int(
            args.get("feature_replay_router_orthogonal_max_basis", 128)
        )
        self.feature_replay_router_grad_clip = float(args.get("feature_replay_router_grad_clip", 0.0))
        self.feature_replay_router_drift_enabled = bool(args.get("feature_replay_router_drift_enabled", False))
        self.feature_replay_router_drift_mode = str(args.get("feature_replay_router_drift_mode", "affine")).lower()
        self.feature_replay_router_drift_beta = float(args.get("feature_replay_router_drift_beta", 0.5))
        self.feature_replay_router_drift_eps = float(args.get("feature_replay_router_drift_eps", 1e-6))
        self.feature_replay_router_drift_clip = float(args.get("feature_replay_router_drift_clip", 2.0))
        self.feature_replay_router_drift_max_batches = int(args.get("feature_replay_router_drift_max_batches", 0))
        self.feature_replay_router_bank = {}
        self.feature_replay_router_steps = 0
        self.pdr_enabled = bool(args.get("pdr_enabled", False))
        self.pdr_mode = str(args.get("pdr_mode", "uniform")).lower()
        self.pdr_within_task_temperature = float(args.get("pdr_within_task_temperature", 1.0))
        self.pdr_prior_floor = float(args.get("pdr_prior_floor", 0.0))
        self.pdr_lse_lambda = float(args.get("pdr_lse_lambda", 1.0))
        self.pdr_safe_fallback = bool(args.get("pdr_safe_fallback", False))
        self.adapter_prior_enabled = bool(args.get("adapter_prior_enabled", False))
        self.adapter_prior_source = str(args.get("adapter_prior_source", "frozen")).lower()
        self.adapter_prior_alpha = float(args.get("adapter_prior_alpha", 0.0))
        self.adapter_prior_temperature = float(args.get("adapter_prior_temperature", 0.1))
        self.adapter_prior_entropy_gate = bool(args.get("adapter_prior_entropy_gate", True))
        self.adapter_prior_center_log_prior = bool(args.get("adapter_prior_center_log_prior", True))
        self.adapter_prior_mode = str(args.get("adapter_prior_mode", "log_prior")).lower()
        self.adapter_prior_topk = int(args.get("adapter_prior_topk", 1))
        self.adapter_prior_bounded_rho = float(args.get("adapter_prior_bounded_rho", 0.0))
        self.adapter_prior_bounded_alpha = float(args.get("adapter_prior_bounded_alpha", 1.0))
        self.adapter_prior_soft_gate_floor = float(args.get("adapter_prior_soft_gate_floor", 0.20))
        self.adapter_prior_soft_gate_alpha = float(args.get("adapter_prior_soft_gate_alpha", 0.0))
        self.adapter_prior_metric = str(args.get("adapter_prior_metric", "cosine")).lower()
        self.adapter_prior_energy = str(args.get("adapter_prior_energy", "logsumexp")).lower()
        self.adapter_prior_energy_stat_eps = float(args.get("adapter_prior_energy_stat_eps", 1e-6))
        self.adapter_prior_energy_clip = float(args.get("adapter_prior_energy_clip", 0.0))
        self.adapter_prior_depth = int(args.get("adapter_prior_depth", self.router_depth))
        self.adapter_prior_bank = {}
        self.adapter_prior_energy_bank = {}
        self.adapter_prior_router_enabled = bool(args.get("adapter_prior_router_enabled", False))
        self.adapter_prior_router_mode = str(args.get("adapter_prior_router_mode", "margin_fallback")).lower()
        self.adapter_prior_router_topk = int(args.get("adapter_prior_router_topk", 1))
        self.adapter_prior_router_margin = float(args.get("adapter_prior_router_margin", 0.0))
        self.adapter_prior_router_margin_type = str(args.get("adapter_prior_router_margin_type", "prob")).lower()
        self.adapter_prior_router_temperature = float(
            args.get("adapter_prior_router_temperature", args.get("adapter_prior_temperature", 1.0))
        )
        self.adapter_prior_router_use_log_weights = bool(args.get("adapter_prior_router_use_log_weights", True))
        self.adapter_prior_router_fallback = str(args.get("adapter_prior_router_fallback", "all_prior")).lower()
        self.shared_router_enabled = bool(args.get("shared_router_enabled", False))
        self.shared_router_mode = str(args.get("shared_router_mode", "margin_fallback_top2_fusion")).lower()
        self.shared_router_topk = int(args.get("shared_router_topk", 2))
        self.shared_router_margin = float(args.get("shared_router_margin", 0.003))
        self.shared_router_margin_type = str(args.get("shared_router_margin_type", "prob")).lower()
        self.shared_router_temperature = float(args.get("shared_router_temperature", 0.05))
        self.shared_router_metric = str(args.get("shared_router_metric", "cosine")).lower()
        self.shared_router_use_log_weights = bool(args.get("shared_router_use_log_weights", True))
        self.shared_router_drift_enabled = bool(args.get("shared_router_drift_enabled", self.shared_router_enabled))
        self.shared_router_drift_mode = str(args.get("shared_router_drift_mode", "affine")).lower()
        self.shared_router_drift_beta = float(args.get("shared_router_drift_beta", 0.5))
        self.shared_router_drift_eps = float(args.get("shared_router_drift_eps", 1e-6))
        self.shared_router_drift_clip = float(args.get("shared_router_drift_clip", 2.0))
        self.shared_router_drift_max_batches = int(args.get("shared_router_drift_max_batches", 0))
        self.shared_router_bank = {}
        self.pas_router_enabled = bool(args.get("pas_router_enabled", False))
        self.pas_router_inference = bool(args.get("pas_router_inference", self.pas_router_enabled))
        self.pas_router_topk = int(args.get("pas_router_topk", 3))
        self.pas_router_temperature = float(args.get("pas_router_temperature", 0.5))
        self.pas_router_mode = str(args.get("pas_router_mode", "topk_logprior")).lower()
        self.pas_router_token_pool = str(args.get("pas_router_token_pool", "mean")).lower()
        self.pas_router_branches = str(args.get("pas_router_branches", "qv")).lower()
        self.pas_router_normalize_a = bool(args.get("pas_router_normalize_a", True))
        self.pas_router_use_b_weight = bool(args.get("pas_router_use_b_weight", True))
        self.pas_router_b_weight_norm = str(args.get("pas_router_b_weight_norm", "mean")).lower()
        self.pas_router_score_norm = str(args.get("pas_router_score_norm", "sqrt_mean_square")).lower()
        self.pas_router_fallback_margin = float(args.get("pas_router_fallback_margin", 0.0))
        self.pas_router_logit_weight = bool(args.get("pas_router_logit_weight", True))
        self.proto_expert_enabled = bool(args.get("proto_expert_enabled", False))
        self.proto_expert_mode = str(args.get("proto_expert_mode", "router_ncm")).lower()
        self.proto_expert_topk = int(args.get("proto_expert_topk", 1))
        self.proto_expert_metric = str(args.get("proto_expert_metric", "cosine")).lower()
        self.proto_expert_task_score = str(args.get("proto_expert_task_score", "max")).lower()
        self.proto_expert_raw_drop_value = float(args.get("proto_expert_raw_drop_value", -20.0))
        self.proto_expert_logit_scale = float(args.get("proto_expert_logit_scale", 1.0))
        self.proto_expert_fallback_enabled = bool(args.get("proto_expert_fallback_enabled", False))
        self.proto_expert_router_margin = float(args.get("proto_expert_router_margin", 0.0))
        self.proto_expert_class_margin = float(args.get("proto_expert_class_margin", 0.0))
        self.proto_expert_fallback_target = str(args.get("proto_expert_fallback_target", "default")).lower()
        self.proto_expert_similarity_enabled = bool(args.get("proto_expert_similarity_enabled", False))
        self.proto_expert_similarity_alpha = float(args.get("proto_expert_similarity_alpha", 0.25))
        self.proto_expert_similarity_topk = int(args.get("proto_expert_similarity_topk", 3))
        self.proto_expert_default_guard_enabled = bool(args.get("proto_expert_default_guard_enabled", False))
        self.proto_expert_default_guard_mode = str(
            args.get("proto_expert_default_guard_mode", "disagree_advantage")
        ).lower()
        self.proto_expert_default_guard_confidence = str(
            args.get("proto_expert_default_guard_confidence", "norm_margin")
        ).lower()
        self.proto_expert_default_guard_margin = float(args.get("proto_expert_default_guard_margin", 0.20))
        self.proto_expert_default_guard_router_margin = float(
            args.get("proto_expert_default_guard_router_margin", 0.0)
        )
        self.proto_expert_default_guard_class_margin = float(
            args.get("proto_expert_default_guard_class_margin", 0.0)
        )
        self.proto_expert_task_prior_temperature = float(
            args.get("proto_expert_task_prior_temperature", 1.0)
        )
        self.proto_expert_local_temperature = float(args.get("proto_expert_local_temperature", 1.0))
        self.proto_expert_task_prior_norm = str(args.get("proto_expert_task_prior_norm", "zscore")).lower()
        self.proto_expert_task_prior_weight = float(args.get("proto_expert_task_prior_weight", 1.0))
        self.proto_expert_local_weight = float(args.get("proto_expert_local_weight", 1.0))
        self.proto_expert_tc_local_calib_enabled = bool(
            args.get("proto_expert_tc_local_calib_enabled", False)
        )
        self.proto_expert_tc_local_calib_scale_stat = str(
            args.get("proto_expert_tc_local_calib_scale_stat", "margin")
        ).lower()
        self.proto_expert_tc_local_calib_blend = float(
            args.get("proto_expert_tc_local_calib_blend", 0.5)
        )
        self.proto_expert_tc_local_calib_bias_blend = float(
            args.get(
                "proto_expert_tc_local_calib_bias_blend",
                args.get("proto_expert_tc_local_calib_blend", 0.5),
            )
        )
        self.proto_expert_tc_local_calib_min_temp = float(
            args.get("proto_expert_tc_local_calib_min_temp", 0.75)
        )
        self.proto_expert_tc_local_calib_max_temp = float(
            args.get("proto_expert_tc_local_calib_max_temp", 1.50)
        )
        self.proto_expert_tc_local_calib_bias_clip = float(
            args.get("proto_expert_tc_local_calib_bias_clip", 0.25)
        )
        self.proto_expert_tc_local_calib_eps = float(
            args.get("proto_expert_tc_local_calib_eps", 1.0e-6)
        )
        self.proto_expert_tc_online_conf_enabled = bool(
            args.get("proto_expert_tc_online_conf_enabled", False)
        )
        self.proto_expert_tc_online_conf_weight = float(
            args.get("proto_expert_tc_online_conf_weight", 0.20)
        )
        self.proto_expert_tc_online_conf_clip = float(
            args.get("proto_expert_tc_online_conf_clip", 0.15)
        )
        self.proto_expert_tc_online_conf_score = str(
            args.get("proto_expert_tc_online_conf_score", "margin")
        ).lower()
        self.proto_expert_tc_online_conf_eps = float(
            args.get("proto_expert_tc_online_conf_eps", 1.0e-6)
        )
        self.proto_expert_tc_online_conf_margin_weight = float(
            args.get("proto_expert_tc_online_conf_margin_weight", 1.0)
        )
        self.proto_expert_tc_online_conf_entropy_weight = float(
            args.get("proto_expert_tc_online_conf_entropy_weight", 0.0)
        )
        self.proto_expert_core_bank = {}
        self.proto_expert_full_bank = {}
        self.proto_expert_tc_local_calib_stats = {}
        self.tuna_ref_enabled = bool(args.get("tuna_ref_enabled", False))
        self.tuna_ref_inference = bool(args.get("tuna_ref_inference", self.tuna_ref_enabled))
        self.tuna_ref_mode = str(args.get("tuna_ref_mode", "v1_fixed")).lower()
        self.tuna_ref_source = str(args.get("tuna_ref_source", "frozen")).lower()
        self.tuna_ref_depth = int(args.get("tuna_ref_depth", 0))
        self.tuna_ref_topk = int(args.get("tuna_ref_topk", 2))
        self.tuna_ref_beta = float(args.get("tuna_ref_beta", 0.35))
        self.tuna_ref_router_temperature = float(args.get("tuna_ref_router_temperature", 0.07))
        self.tuna_ref_universal_temperature = float(args.get("tuna_ref_universal_temperature", 1.0))
        self.tuna_ref_specific_temperature = float(args.get("tuna_ref_specific_temperature", 1.0))
        self.tuna_ref_gate_margin = float(args.get("tuna_ref_gate_margin", 0.03))
        self.tuna_ref_gate_temperature = float(args.get("tuna_ref_gate_temperature", 0.05))
        self.tuna_ref_zscore_specific = bool(args.get("tuna_ref_zscore_specific", True))
        self.tuna_ref_bank = {}
        self.tuna_universal_bank = {}
        self.tuna_specific_bank = {}
        self.tuna_ref_proto_matrix = None
        self.tuna_ref_valid_matrix = None
        self.tuna_universal_proto_matrix = None
        self.tuna_universal_valid_matrix = None
        self.tuna_specific_proto_matrix = None
        self.tuna_specific_valid_matrix = None
        self.ease_lite_enabled = bool(args.get("ease_lite_enabled", False))
        self.ease_lite_inference = bool(args.get("ease_lite_inference", self.ease_lite_enabled))
        self.ease_lite_alpha = float(args.get("ease_lite_alpha", 0.10))
        self.ease_lite_temperature = float(args.get("ease_lite_temperature", 1.0))
        self.ease_lite_complement = bool(args.get("ease_lite_complement", True))
        self.ease_lite_complement_temperature = float(args.get("ease_lite_complement_temperature", 0.10))
        self.ease_lite_complement_topk = int(args.get("ease_lite_complement_topk", 0))
        self.ease_lite_observed_bank = {}
        self.ease_lite_completed_bank = {}
        self.ease_lite_proto_matrix = None
        self.ease_lite_valid_matrix = None
        self.ease_lite_seen_task_count = 0
        self.ease_lite_last_complemented = 0
        self.residual_anchor_enabled = bool(args.get("residual_anchor_enabled", False))
        self.residual_anchor_inference = bool(args.get("residual_anchor_inference", self.residual_anchor_enabled))
        self.residual_anchor_core_weight = float(args.get("residual_anchor_core_weight", 0.5))
        self.residual_anchor_residual_weight = float(args.get("residual_anchor_residual_weight", 1.0))
        self.residual_anchor_core_temperature = float(args.get("residual_anchor_core_temperature", 1.0))
        self.residual_anchor_residual_temperature = float(args.get("residual_anchor_residual_temperature", 1.0))
        self.residual_anchor_zscore_residual = bool(args.get("residual_anchor_zscore_residual", True))
        self.residual_anchor_core_bank = {}
        self.residual_anchor_residual_bank = {}
        self.residual_anchor_core_proto_matrix = None
        self.residual_anchor_core_valid_matrix = None
        self.residual_anchor_residual_proto_matrix = None
        self.residual_anchor_residual_valid_matrix = None
        self.care_lite_enabled = bool(args.get("care_lite_enabled", False))
        self.care_lite_inference = bool(args.get("care_lite_inference", self.care_lite_enabled))
        self.care_lite_temperature = float(args.get("care_lite_temperature", 1.0))
        self.care_lite_route_score = str(args.get("care_lite_route_score", "entropy")).lower()
        self.care_lite_prior_alpha = float(args.get("care_lite_prior_alpha", 0.0))
        self.care_lite_heads = nn.ModuleList()
        self.shadow_group_enabled = bool(args.get("shadow_group_enabled", False))
        self.shadow_group_num_groups = int(args.get("shadow_group_num_groups", 0))
        self.shadow_group_max_group_size = int(args.get("shadow_group_max_group_size", 2))
        self.shadow_group_metric = str(args.get("shadow_group_metric", "adapter_delta")).lower()
        self.shadow_group_score = str(args.get("shadow_group_score", "max_prob")).lower()
        self.shadow_group_energy = str(args.get("shadow_group_energy", "max")).lower()
        self.shadow_group_mode = str(args.get("shadow_group_mode", "topk_penalty")).lower()
        self.shadow_group_topk = int(args.get("shadow_group_topk", 1))
        self.shadow_group_alpha = float(args.get("shadow_group_alpha", 0.02))
        self.shadow_group_temperature = float(args.get("shadow_group_temperature", 1.0))
        self.shadow_group_task_to_group = []
        self.shadow_group_groups = []
        self.shadow_group_similarity = None
        self.logit_calib_enabled = bool(args.get("logit_calib_enabled", False))
        self.logit_calib_mode = str(args.get("logit_calib_mode", "mean_center")).lower()
        self.logit_calib_drift_beta = float(args.get("logit_calib_drift_beta", 0.0))
        self.logit_calib_eps = float(args.get("logit_calib_eps", 1e-6))
        self.logit_calib_max_batches = int(args.get("logit_calib_max_batches", 0))
        self.logit_calib_stats = {}
        self.cross_slice_calibration_enabled = bool(args.get("cross_slice_calibration_enabled", False))
        self.cross_slice_calibration_blend = float(args.get("cross_slice_calibration_blend", 1.0))
        self.cross_slice_calibration_eps = float(args.get("cross_slice_calibration_eps", 1e-8))
        self.ctnla_enabled = bool(args.get("ctnla_enabled", False))
        self.ctnla_weight = float(args.get("ctnla_weight", 0.0))
        self.ctnla_weight_schedule = str(args.get("ctnla_weight_schedule", "constant")).lower()
        self.ctnla_off_last_epochs = int(args.get("ctnla_off_last_epochs", 0))
        self.ctnla_min_weight = float(args.get("ctnla_min_weight", 0.0))
        self.ctnla_margin = float(args.get("ctnla_margin", 0.05))
        self.ctnla_topk = int(args.get("ctnla_topk", 1))
        self.ctnla_loss_mode = str(args.get("ctnla_loss_mode", "hinge")).lower()
        self.ctnla_anchor_granularity = str(args.get("ctnla_anchor_granularity", "class")).lower()
        self.ctnla_max_anchors = int(args.get("ctnla_max_anchors", 0))
        self.ctnla_router_aware = bool(args.get("ctnla_router_aware", False))
        self.ctnla_router_alpha = float(args.get("ctnla_router_alpha", 0.0))
        self.ctnla_router_temp = float(args.get("ctnla_router_temp", 1.0))
        self.ctnla_router_topm = int(args.get("ctnla_router_topm", 3))
        self.ctnla_router_mode = str(args.get("ctnla_router_mode", "softmax")).lower()
        self.ctnla_router_detach = bool(args.get("ctnla_router_detach", True))
        self.ctnla_drift_enabled = bool(args.get("ctnla_drift_enabled", False))
        self.ctnla_drift_mode = str(args.get("ctnla_drift_mode", "affine")).lower()
        self.ctnla_drift_beta = float(args.get("ctnla_drift_beta", 0.5))
        self.ctnla_drift_eps = float(args.get("ctnla_drift_eps", 1e-6))
        self.ctnla_drift_clip = float(args.get("ctnla_drift_clip", 2.0))
        self.ctnla_drift_max_batches = int(args.get("ctnla_drift_max_batches", 0))
        self.ctnla_anchor_bank = {}
        self.sema_enabled = bool(args.get("sema_enabled", False))
        self.sema_mode = str(args.get("sema_mode", "hard_reuse")).lower()
        self.sema_similarity = str(args.get("sema_similarity", "mean")).lower()
        self.sema_threshold = float(args.get("sema_threshold", 0.85))
        self.sema_min_reuse_task = int(args.get("sema_min_reuse_task", 1))
        self.sema_reuse_trainable = bool(args.get("sema_reuse_trainable", False))
        self.sema_proto_topk = int(args.get("sema_proto_topk", 10))
        self.sema_center_prototypes = bool(args.get("sema_center_prototypes", True))
        self.sema_copy_adapter = bool(args.get("sema_copy_adapter", True))
        self.sema_copy_block_weights = bool(args.get("sema_copy_block_weights", True))
        self.sema_copy_blend = float(args.get("sema_copy_blend", 1.0))
        self.sema_probe_epochs = int(args.get("sema_probe_epochs", 0))
        self.sema_probe_blend = float(args.get("sema_probe_blend", 0.25))
        self.sema_probe_delta_threshold = float(args.get("sema_probe_delta_threshold", -1.0))
        self.sema_functional_candidate_topk = int(args.get("sema_functional_candidate_topk", 3))
        self.sema_functional_max_batches = int(args.get("sema_functional_max_batches", 4))
        self.sema_functional_min_delta = float(args.get("sema_functional_min_delta", 0.0))
        self.sema_drift_enabled = bool(args.get("sema_drift_enabled", False))
        self.sema_drift_mode = str(args.get("sema_drift_mode", "affine")).lower()
        self.sema_drift_beta = float(args.get("sema_drift_beta", 0.5))
        self.sema_drift_eps = float(args.get("sema_drift_eps", 1e-6))
        self.sema_drift_clip = float(args.get("sema_drift_clip", 2.0))
        self.sema_drift_max_batches = int(args.get("sema_drift_max_batches", 0))
        sema_functional_alphas = args.get("sema_functional_alphas", [0.05, 0.10, 0.20])
        if isinstance(sema_functional_alphas, str):
            sema_functional_alphas = [
                float(value.strip())
                for value in sema_functional_alphas.split(",")
                if value.strip()
            ]
        parsed_functional_alphas = []
        for alpha in sema_functional_alphas:
            alpha = float(alpha)
            if alpha > 0.0:
                parsed_functional_alphas.append(float(max(0.0, min(1.0, alpha))))
        self.sema_functional_alphas = parsed_functional_alphas
        self.sema_task_to_adapter = []
        self.sema_feature_bank = {}
        self.sema_proto_bank = {}
        self.sema_assignments = {}
        self.sema_probe_done = {}
        self.sema_rd_enabled = bool(args.get("sema_rd_enabled", False))
        self.sema_rd_inference = bool(args.get("sema_rd_inference", False))
        self.sema_rd_mode = str(args.get("sema_rd_mode", "diagnostic")).lower()
        self.sema_rd_source = str(args.get("sema_rd_source", "core_mean")).lower()
        self.sema_rd_dim = int(args.get("sema_rd_dim", 64))
        self.sema_rd_epochs = int(args.get("sema_rd_epochs", 3))
        self.sema_rd_lr = float(args.get("sema_rd_lr", 1e-3))
        self.sema_rd_weight_decay = float(args.get("sema_rd_weight_decay", 1e-4))
        self.sema_rd_max_batches = int(args.get("sema_rd_max_batches", 0))
        self.sema_rd_temperature = float(args.get("sema_rd_temperature", 1.0))
        self.sema_rd_topk = int(args.get("sema_rd_topk", 3))
        self.sema_rd_prior_alpha = float(args.get("sema_rd_prior_alpha", 0.0))
        self.sema_rd_use_zscore = bool(args.get("sema_rd_use_zscore", True))
        self.sema_rd_func_score_beta = float(args.get("sema_rd_func_score_beta", 0.0))
        self.sema_rd_eps = float(args.get("sema_rd_eps", 1e-6))
        self.sema_rd_preserve_rng = bool(args.get("sema_rd_preserve_rng", True))
        self.sema_rd_modules = nn.ModuleDict()
        self.sema_rd_bank = {}
        self.sema_proto_router_enabled = bool(args.get("sema_proto_router_enabled", False))
        self.sema_proto_router_inference = bool(
            args.get("sema_proto_router_inference", self.sema_proto_router_enabled)
        )
        self.sema_proto_router_mode = str(args.get("sema_proto_router_mode", "diagnostic")).lower()
        self.sema_proto_router_source = str(args.get("sema_proto_router_source", "prefix_mean")).lower()
        self.sema_proto_router_temperature = float(args.get("sema_proto_router_temperature", 0.1))
        self.sema_proto_router_topk = int(args.get("sema_proto_router_topk", 3))
        self.sema_proto_router_task_score = str(args.get("sema_proto_router_task_score", "max")).lower()
        self.sema_proto_router_class_topk = int(args.get("sema_proto_router_class_topk", 3))
        self.sema_proto_router_prior_alpha = float(args.get("sema_proto_router_prior_alpha", 1.0))
        self.sema_proto_router_eps = float(args.get("sema_proto_router_eps", 1e-6))
        self.sema_class_proto_bank = {}
        self.sema_class_proto_matrix = None
        self.sema_class_proto_valid = None
        self.oracle_soft_fusion_enabled = bool(args.get("oracle_soft_fusion_enabled", False))
        self.oracle_soft_fusion_mode = str(args.get("oracle_soft_fusion_mode", "feature_residual_mix")).lower()
        self.oracle_soft_fusion_smoothing = float(args.get("oracle_soft_fusion_smoothing", 0.0))
        self.oracle_soft_fusion_prior_alpha = float(args.get("oracle_soft_fusion_prior_alpha", 1.0))
        self.self_eval_router_enabled = bool(args.get("self_eval_router_enabled", False))
        self.self_eval_router_mode = str(args.get("self_eval_router_mode", "local_logprob")).lower()
        self.self_eval_score = str(args.get("self_eval_score", "prob_margin")).lower()
        self.self_eval_temperature = float(args.get("self_eval_temperature", 0.10))
        self.self_eval_topk = int(args.get("self_eval_topk", 0))
        self.self_eval_prior_alpha = float(args.get("self_eval_prior_alpha", 1.0))
        self.self_eval_logit_temperature = float(args.get("self_eval_logit_temperature", 1.0))
        self.self_eval_score_calibrated = bool(args.get("self_eval_score_calibrated", True))
        self.self_eval_eps = float(args.get("self_eval_eps", 1e-6))
        self.specific_reuse_enabled = bool(args.get("specific_reuse_enabled", False))
        self.specific_reuse_similarity = str(args.get("specific_reuse_similarity", "class_proto")).lower()
        self.specific_reuse_blend = float(args.get("specific_reuse_blend", 1.0))
        self.specific_reuse_min_task = int(args.get("specific_reuse_min_task", 1))
        self.specific_reuse_proto_topk = int(args.get("specific_reuse_proto_topk", 10))
        self.specific_reuse_center_prototypes = bool(args.get("specific_reuse_center_prototypes", True))
        self.specific_reuse_copy_adapter = bool(args.get("specific_reuse_copy_adapter", True))
        self.specific_reuse_copy_block_weights = bool(args.get("specific_reuse_copy_block_weights", True))
        self.specific_reuse_feature_bank = {}
        self.specific_reuse_proto_bank = {}
        self.specific_reuse_assignments = {}
        self.tier_reuse_enabled = bool(args.get("tier_reuse_enabled", False))
        self.tier_reuse_mode = str(args.get("tier_reuse_mode", "diagnostic")).lower()
        self.tier_reuse_similarity = str(args.get("tier_reuse_similarity", "class_proto")).lower()
        self.tier_reuse_t0_threshold = float(args.get("tier_reuse_t0_threshold", 0.90))
        self.tier_reuse_min_task = int(args.get("tier_reuse_min_task", 1))
        self.tier_reuse_original_owner_only = bool(args.get("tier_reuse_original_owner_only", True))
        self.tier_reuse_reuse_block_weights = bool(args.get("tier_reuse_reuse_block_weights", True))
        self.tier_reuse_unique_inference = bool(args.get("tier_reuse_unique_inference", True))
        self.tier_reuse_center_prototypes = bool(args.get("tier_reuse_center_prototypes", True))
        self.tier_reuse_proto_topk = int(args.get("tier_reuse_proto_topk", 1))
        self.tier_reuse_proto_reduce = str(args.get("tier_reuse_proto_reduce", "max")).lower()
        self.tier_reuse_drift_enabled = bool(args.get("tier_reuse_drift_enabled", False))
        self.tier_reuse_drift_mode = str(args.get("tier_reuse_drift_mode", "affine")).lower()
        self.tier_reuse_drift_beta = float(args.get("tier_reuse_drift_beta", 0.50))
        self.tier_reuse_drift_eps = float(args.get("tier_reuse_drift_eps", 1e-6))
        self.tier_reuse_drift_clip = float(args.get("tier_reuse_drift_clip", 2.0))
        self.tier_reuse_drift_max_batches = int(args.get("tier_reuse_drift_max_batches", 0))
        self.tier_task_to_adapter = []
        self.tier_task_to_path = []
        self.tier_assignments = {}
        self.tier_feature_bank = {}
        self.tier_proto_bank = {}

        inferred_embed_dim, inferred_depth, inferred_num_heads = _backbone_spec(args["load"])
        backbone_embed_dim = int(args.get("backbone_embed_dim", inferred_embed_dim))
        backbone_depth = int(args.get("backbone_depth", inferred_depth))
        backbone_num_heads = int(args.get("backbone_num_heads", inferred_num_heads))
        backbone_patch_size = int(args.get("backbone_patch_size", 16))
        positions = [int(pos) for pos in args["shared_pos"] + args["specific_pos"]]
        invalid_positions = [pos for pos in positions if pos < 0 or pos >= backbone_depth]
        if invalid_positions:
            raise ValueError(
                f"Adapter block positions {invalid_positions} are outside backbone depth "
                f"{backbone_depth} for {args['load']}"
            )

        model_kwargs = dict(
            patch_size=backbone_patch_size,
            embed_dim=backbone_embed_dim,
            depth=backbone_depth,
            num_heads=backbone_num_heads,
            n_tasks=args["sessions"],
            rank=args["rank"],
            msa=args["msa"],
            shared_pos=args["shared_pos"],
            specific_pos=args["specific_pos"],
            seed_A_from_core=self.seed_A_from_core,
            bounded_residual_enabled=self.bounded_residual_enabled,
            bounded_residual_beta_init=self.bounded_residual_beta_init,
            bounded_residual_beta_raw_init=self.bounded_residual_beta_raw_init,
            bounded_residual_clamp_upper=self.bounded_residual_clamp_upper,
            bounded_residual_block_weight_softmax=self.bounded_residual_block_weight_softmax,
            bounded_residual_unified_gamma=self.bounded_residual_unified_gamma,
            bounded_residual_gamma_upper=self.bounded_residual_gamma_upper,
            bounded_residual_gamma_init=self.bounded_residual_gamma_init,
            bounded_residual_gamma_raw_init=self.bounded_residual_gamma_raw_init,
            bounded_residual_norm_target=self.bounded_residual_norm_target,
            bounded_residual_norm_eps=self.bounded_residual_norm_eps,
            absorption_enabled=self.absorption_enabled,
            absorption_rank=self.absorption_rank,
            absorption_scale=self.absorption_scale,
            layer_gate_enabled=self.layer_gate_enabled,
            layer_gate_init=self.layer_gate_init,
            layer_gate_core_init=self.layer_gate_core_init,
            layer_gate_residual_init=self.layer_gate_residual_init,
            layer_gate_temperature=self.layer_gate_temperature,
            layer_gate_mode=self.layer_gate_mode,
            layer_gate_core_cut_init=self.layer_gate_core_cut_init,
            layer_gate_residual_cut_init=self.layer_gate_residual_cut_init,
        )

        self.image_encoder = _create_vision_transformer(args["load"], pretrained=True, **model_kwargs)
        logging.info(
            "[backbone] variant=%s patch=%d embed=%d depth=%d heads=%d core=%d residual=%d",
            args["load"],
            backbone_patch_size,
            backbone_embed_dim,
            backbone_depth,
            backbone_num_heads,
            len(args["shared_pos"]),
            len(args["specific_pos"]),
        )

        if isinstance(getattr(self.image_encoder, "head", None), nn.Linear):
            self.image_encoder.head = nn.Identity()

        for module in self.image_encoder.modules():
            if isinstance(module, Attention_LoRA):
                module.init_param()

        self._cur_task = -1
        self._device = args["device"][0]
        self.shared_attn_modules = [
            module
            for module in self.image_encoder.modules()
            if isinstance(module, Attention_LoRA) and module.is_shared
        ]
        self._fisher_b_orth_basis = {}
        self._fisher_b_orth_meta = {}
        self.core_base_to_full_projector = None
        self.core_full_to_base_projector = None
        self.old_to_new_projector = None
        self.new_to_old_projector = None
        self.interface_old_to_new_projector = None
        self.interface_new_to_old_projector = None
        if self.core_full_cycle_enabled:
            self.core_base_to_full_projector = LowRankResidualProjector(
                self.feature_dim,
                rank=self.cycle_projector_rank,
                scale=self.cycle_projector_scale,
            )
            self.core_full_to_base_projector = LowRankResidualProjector(
                self.feature_dim,
                rank=self.cycle_projector_rank,
                scale=self.cycle_projector_scale,
            )
        if self.old_new_cycle_enabled:
            self.old_to_new_projector = LowRankResidualProjector(
                self.feature_dim,
                rank=self.cycle_projector_rank,
                scale=self.cycle_projector_scale,
            )
            self.new_to_old_projector = LowRankResidualProjector(
                self.feature_dim,
                rank=self.cycle_projector_rank,
                scale=self.cycle_projector_scale,
            )
        if self.interface_cycle_enabled:
            self.interface_old_to_new_projector = LowRankResidualProjector(
                self.feature_dim,
                rank=self.cycle_projector_rank,
                scale=self.cycle_projector_scale,
            )
            self.interface_new_to_old_projector = LowRankResidualProjector(
                self.feature_dim,
                rank=self.cycle_projector_rank,
                scale=self.cycle_projector_scale,
            )

        # Merge-Time Drift Compensation (bank maintenance only)
        from utils.mtdc_proto import MTDCBank, ProtoFA
        self.mtdc = MTDCBank(
            enabled=bool(args.get("mtdc_enabled", False)),
            anchor_count=int(args.get("mtdc_anchor_count", 256)),
            drift_temperature=float(args.get("mtdc_drift_temperature", 0.1)),
            transport_mode=str(args.get("mtdc_transport_mode", "translation")),
            ldc_ridge=float(args.get("mtdc_ldc_ridge", 1.0)),
            ldc_rank=int(args.get("mtdc_ldc_rank", 64)),
            ldc_beta=float(args.get("mtdc_ldc_beta", 1.0)),
            sg_beta=float(args.get("mtdc_sg_beta", 0.5)),
            stable_basis_dim=int(args.get("mtdc_stable_basis_dim", 128)),
            svd_score_alpha=float(args.get("mtdc_svd_score_alpha", 0.0)),
        )
        # Prototype-anchored FA loss (reads the bank, no shared state)
        self.proto_fa = ProtoFA(
            bank=self.mtdc,
            lambda_=float(args.get("proto_fa_lambda", 0.0)),
            temperature=float(args.get("proto_fa_temperature", 0.05)),
            warmup_ratio=float(args.get("proto_fa_warmup_ratio", 0.0)),
        )
        self.care_lite_num_layers = len(getattr(self.image_encoder, "specific_pos", []))
        if self.care_lite_enabled:
            self.care_lite_heads = nn.ModuleList(
                [
                    nn.ModuleList(
                        [
                            nn.Linear(self.feature_dim, self._task_class_count(task_id))
                            for task_id in range(args["sessions"])
                        ]
                    )
                    for _ in range(self.care_lite_num_layers)
                ]
            )

        if self.is_router_enabled() and self.router_entropy_distill:
            self.router_student = nn.Sequential(
                nn.LayerNorm(self.feature_dim),
                nn.Linear(self.feature_dim, args["sessions"]),
            )

        if self.is_router_enabled():
            self.router_task_log_temperature = nn.Parameter(torch.zeros(args["sessions"]))
            self.router_task_bias = nn.Parameter(torch.zeros(args["sessions"]))

        self.feature_replay_router = None
        if self.feature_replay_router_enabled:
            if self.feature_replay_router_hidden_dim > 0:
                self.feature_replay_router = nn.Sequential(
                    nn.LayerNorm(self.feature_dim),
                    nn.Linear(self.feature_dim, self.feature_replay_router_hidden_dim),
                    nn.GELU(),
                    nn.Linear(self.feature_replay_router_hidden_dim, args["sessions"]),
                )
            else:
                self.feature_replay_router = nn.Sequential(
                    nn.LayerNorm(self.feature_dim),
                    nn.Linear(self.feature_dim, args["sessions"]),
                )

        needs_frozen_router = (
            self.is_router_enabled()
            and self.router_source.startswith("frozen")
        ) or (
            self.uses_class_soft_router()
            and self.router_source.startswith("frozen")
        ) or (
            self.uses_adapter_prior()
            and self.adapter_prior_source.startswith("frozen")
        ) or (
            bool(self.tuna_ref_enabled)
            and self.tuna_ref_source.startswith("frozen")
        ) or (
            bool(self.sema_rd_enabled)
            and self.sema_rd_source.startswith("frozen")
        ) or (
            bool(self.sema_proto_router_enabled)
            and self.sema_proto_router_source.startswith("frozen")
        )
        if needs_frozen_router:
            router_load = str(args.get("router_load", args["load"]))
            router_ctor = getattr(frozen_vit, router_load, None)
            if router_ctor is None:
                raise ValueError(f"Unsupported router backbone: {router_load}")
            self.router_encoder = router_ctor(pretrained=True, num_classes=0)
            if isinstance(getattr(self.router_encoder, "head", None), nn.Linear):
                self.router_encoder.head = nn.Identity()
            self.router_encoder.eval()
            for param in self.router_encoder.parameters():
                param.requires_grad_(False)
            self.router_depth = max(1, min(self.router_depth, len(self.router_encoder.blocks)))
            self.adapter_prior_depth = max(1, min(self.adapter_prior_depth, len(self.router_encoder.blocks)))
            if self.tuna_ref_depth <= 0:
                self.tuna_ref_depth = len(self.router_encoder.blocks)
            else:
                self.tuna_ref_depth = max(1, min(self.tuna_ref_depth, len(self.router_encoder.blocks)))

    @property
    def feature_dim(self):
        return self.image_encoder.out_dim

    def is_router_enabled(self):
        return self.router_mode != "all" and self.router_topk > 0

    def uses_class_soft_router(self):
        rerank_enabled = (
            self.class_soft_router_rerank_mode not in {"", "none", "off", "false"}
            and self.class_soft_router_rerank_topk > 0
            and (
                self.class_soft_router_rerank_penalty > 0.0
                or self.class_soft_router_rerank_bonus > 0.0
                or self.class_soft_router_rerank_fusion_weight > 0.0
            )
        )
        return self.class_soft_router_enabled and (
            self.pdr_enabled
            or
            self.class_soft_router_alpha > 0.0
            or (
                self.class_soft_router_selector_topk > 0
                and self.class_soft_router_selector_penalty > 0.0
            )
            or rerank_enabled
            or self.class_soft_router_potential_enabled
        )

    def uses_pdr_router(self):
        return self.pdr_enabled

    def uses_router_distill_drift(self):
        return (
            self.is_router_enabled()
            and self.router_entropy_distill
            and self.router_distill_drift_enabled
            and self.router_distill_drift_beta > 0.0
        )

    def uses_router_drift(self):
        return (
            (self.is_router_enabled() or self.uses_class_soft_router())
            and self.router_drift_enabled
            and self.router_drift_beta > 0.0
        )

    def uses_universal_fusion(self):
        return self.universal_fusion_beta > 0.0

    def uses_shared_specific_fusion(self):
        if not self.shared_specific_fusion_enabled:
            return False
        return max(self.shared_specific_beta, self.shared_specific_gamma_max) > 0.0

    def uses_bounded_residual(self):
        return bool(self.bounded_residual_enabled) and bool(
            getattr(self.image_encoder, "uses_bounded_residual", lambda: False)()
        )

    def uses_bounded_residual_unified_gamma(self):
        return bool(self.bounded_residual_unified_gamma) and bool(
            getattr(self.image_encoder, "uses_bounded_residual_unified_gamma", lambda: False)()
        )

    def uses_fc_drift_refresh(self):
        return (
            bool(self.fc_drift_refresh_enabled)
            and self.fc is not None
            and self._cur_task > 0
            and float(self.fc_drift_refresh_beta) > 0.0
        )

    def uses_proto_expert_router(self):
        if not bool(self.proto_expert_enabled):
            return False
        if self.proto_expert_mode in {"", "none", "off", "false"}:
            return False
        return len(self.proto_expert_core_bank) > 0 and len(self.proto_expert_full_bank) > 0

    def uses_ease_lite(self):
        return (
            bool(self.ease_lite_enabled)
            and bool(self.ease_lite_inference)
            and self.ease_lite_proto_matrix is not None
            and self.ease_lite_valid_matrix is not None
            and bool(self.ease_lite_valid_matrix.any().item())
        )

    def uses_residual_anchor(self):
        return (
            bool(self.residual_anchor_enabled)
            and bool(self.residual_anchor_inference)
            and self.residual_anchor_core_proto_matrix is not None
            and self.residual_anchor_core_valid_matrix is not None
            and self.residual_anchor_residual_proto_matrix is not None
            and self.residual_anchor_residual_valid_matrix is not None
            and bool(self.residual_anchor_core_valid_matrix.any().item())
            and bool(self.residual_anchor_residual_valid_matrix.any().item())
        )

    def uses_pas_router(self):
        return bool(self.pas_router_enabled) and bool(self.pas_router_inference) and int(self.pas_router_topk) > 0

    def uses_tuna_ref(self):
        return (
            bool(self.tuna_ref_enabled)
            and bool(self.tuna_ref_inference)
            and self.tuna_ref_proto_matrix is not None
            and self.tuna_universal_proto_matrix is not None
            and self.tuna_specific_proto_matrix is not None
            and bool(self.tuna_ref_valid_matrix.any().item())
            and bool(self.tuna_universal_valid_matrix.any().item())
            and bool(self.tuna_specific_valid_matrix.any().item())
        )

    def bounded_residual_anchor_loss(self):
        if not self.uses_bounded_residual():
            return None
        return getattr(self.image_encoder, "_last_bounded_residual_anchor_loss", None)

    def bounded_residual_orthogonal_loss(self):
        if not self.uses_bounded_residual():
            return None
        return getattr(self.image_encoder, "_last_bounded_residual_orthogonal_loss", None)

    def bounded_residual_norm_loss(self):
        if not self.uses_bounded_residual():
            return None
        return getattr(self.image_encoder, "_last_bounded_residual_norm_loss", None)

    def bounded_residual_norm_ratio(self):
        if not self.uses_bounded_residual():
            return None
        return getattr(self.image_encoder, "_last_bounded_residual_norm_ratio", None)

    def bounded_residual_beta_values(self, max_task=None):
        if not hasattr(self.image_encoder, "bounded_residual_beta_values"):
            return None
        return self.image_encoder.bounded_residual_beta_values(max_task=max_task)

    def bounded_residual_gamma_values(self, max_task=None):
        if not hasattr(self.image_encoder, "bounded_residual_gamma_values"):
            return None
        return self.image_encoder.bounded_residual_gamma_values(max_task=max_task)

    def log_bounded_residual_state(self, task_id=None):
        if not self.uses_bounded_residual():
            return
        max_task = self._cur_task if task_id is None else int(task_id)
        betas = self.bounded_residual_beta_values(max_task=max_task)
        if betas is None or betas.numel() == 0:
            return
        beta_list = ",".join(f"{float(v):.4f}" for v in betas.detach().cpu().tolist())
        logging.info(
            "[cllora_hybrid][bounded_residual] tasks=0-%d beta=[%s] mean=%.4f min=%.4f max=%.4f "
            "clamp=%.4f anchor_lambda=%.4f softmax_bw=%d unified_gamma=%d gamma_upper=%.4f norm_target=%.4f",
            max_task,
            beta_list,
            float(betas.mean().item()),
            float(betas.min().item()),
            float(betas.max().item()),
            float(self.bounded_residual_clamp_upper),
            float(self.bounded_residual_anchor_lambda),
            int(self.bounded_residual_block_weight_softmax),
            int(self.uses_bounded_residual_unified_gamma()),
            float(self.bounded_residual_gamma_upper),
            float(self.bounded_residual_norm_target),
        )
        gammas = self.bounded_residual_gamma_values(max_task=max_task)
        if gammas is not None and gammas.numel() > 0:
            logging.info(
                "[cllora_hybrid][unified_gamma] tasks=0-%d shape=%s mean=%.4f std=%.4f min=%.4f max=%.4f",
                max_task,
                tuple(gammas.shape),
                float(gammas.mean().item()),
                float(gammas.std().item()) if gammas.numel() > 1 else 0.0,
                float(gammas.min().item()),
                float(gammas.max().item()),
            )

    def uses_layer_gates(self):
        return bool(getattr(self.image_encoder, "layer_gate_enabled", False))

    def layer_gate_values(self, detach=False):
        if not self.uses_layer_gates() or not hasattr(self.image_encoder, "layer_gate_values"):
            return None, None
        return self.image_encoder.layer_gate_values(detach=detach)

    def compute_layer_gate_loss(self):
        core, residual = self.layer_gate_values(detach=False)
        if core is None or residual is None:
            return None, {}

        depth = max(1, int(core.numel()))
        loss = core.new_zeros(())
        budget_loss = ((core.sum() - float(self.layer_gate_core_budget)) / depth).pow(2)
        budget_loss = budget_loss + ((residual.sum() - float(self.layer_gate_residual_budget)) / depth).pow(2)
        sparse_loss = core.mean() + residual.mean()
        overlap_loss = (core * residual).mean()
        binary_loss = (core * (1.0 - core)).mean() + (residual * (1.0 - residual)).mean()

        if self.layer_gate_budget_lambda > 0.0:
            loss = loss + float(self.layer_gate_budget_lambda) * budget_loss
        if self.layer_gate_sparse_lambda > 0.0:
            loss = loss + float(self.layer_gate_sparse_lambda) * sparse_loss
        if self.layer_gate_overlap_lambda > 0.0:
            loss = loss + float(self.layer_gate_overlap_lambda) * overlap_loss
        if self.layer_gate_binary_lambda > 0.0:
            loss = loss + float(self.layer_gate_binary_lambda) * binary_loss

        if not getattr(loss, "requires_grad", False):
            return None, {}
        meta = {
            "loss": float(loss.detach().item()),
            "budget": float(budget_loss.detach().item()),
            "sparse": float(sparse_loss.detach().item()),
            "overlap": float(overlap_loss.detach().item()),
            "binary": float(binary_loss.detach().item()),
            "core_sum": float(core.detach().sum().item()),
            "residual_sum": float(residual.detach().sum().item()),
            "core_mean": float(core.detach().mean().item()),
            "residual_mean": float(residual.detach().mean().item()),
        }
        return loss, meta

    @torch.no_grad()
    def log_layer_gate_state(self, task_id=None):
        core, residual = self.layer_gate_values(detach=True)
        if core is None or residual is None:
            return
        topk = max(1, min(int(self.layer_gate_report_topk), int(core.numel())))
        core_vals, core_idx = torch.topk(core.cpu(), topk)
        residual_vals, residual_idx = torch.topk(residual.cpu(), topk)
        core_top = ",".join(f"{int(i)}:{float(v):.3f}" for i, v in zip(core_idx.tolist(), core_vals.tolist()))
        residual_top = ",".join(
            f"{int(i)}:{float(v):.3f}" for i, v in zip(residual_idx.tolist(), residual_vals.tolist())
        )
        logging.info(
            "[cllora_hybrid][layer_gate] task=%s core_sum=%.3f residual_sum=%.3f overlap=%.4f "
            "core_top%d=[%s] residual_top%d=[%s]",
            "none" if task_id is None else str(int(task_id)),
            float(core.sum().item()),
            float(residual.sum().item()),
            float((core * residual).mean().item()),
            topk,
            core_top,
            topk,
            residual_top,
        )

    def uses_adapter_prior(self):
        if not self.adapter_prior_enabled:
            return False
        if self.adapter_prior_alpha > 0.0:
            return True
        bounded_modes = {
            "bounded_log_prior",
            "bounded_soft",
            "bounded_soft_reweight",
            "soft_reweight",
            "log_prior_plus_bounded",
            "bounded_plus_log_prior",
            "combined",
        }
        soft_gate_modes = {
            "soft_gate",
            "relative_soft_gate",
            "soft_gate_only",
            "downweight",
            "log_prior_plus_soft_gate",
            "soft_gate_plus_log_prior",
            "dctp_soft_gate",
            "sg_dctp",
            "dctp_downweight",
        }
        if self.adapter_prior_mode in bounded_modes and self.adapter_prior_bounded_alpha > 0.0:
            return True
        return self.adapter_prior_mode in soft_gate_modes and self.adapter_prior_soft_gate_alpha > 0.0

    def uses_care_lite(self):
        return self.care_lite_enabled and len(self.care_lite_heads) > 0

    def uses_shadow_grouping(self):
        return self.shadow_group_enabled and self._cur_task >= 1

    def uses_sema(self):
        return self.sema_enabled

    def uses_specific_reuse(self):
        return bool(self.specific_reuse_enabled)

    def uses_sema_rd(self):
        return bool(self.sema_rd_enabled)

    def uses_sema_rd_inference(self):
        return bool(self.sema_rd_enabled) and bool(self.sema_rd_inference)

    def uses_sema_proto_router(self):
        return bool(self.sema_proto_router_enabled)

    def uses_sema_proto_router_inference(self):
        return (
            bool(self.sema_proto_router_enabled)
            and bool(self.sema_proto_router_inference)
            and self.sema_class_proto_matrix is not None
            and self.sema_class_proto_valid is not None
            and bool(self.sema_class_proto_valid.any().item())
        )

    def uses_oracle_soft_fusion(self):
        return bool(self.oracle_soft_fusion_enabled)

    def uses_self_eval_router(self):
        return bool(self.self_eval_router_enabled)

    def uses_sema_drift(self):
        return self.sema_enabled and self.sema_drift_enabled

    def uses_logit_calibration(self):
        return self.logit_calib_enabled and self.logit_calib_mode not in {
            "",
            "none",
            "off",
            "false",
        }

    def uses_ctnla(self):
        return self.ctnla_enabled and self.ctnla_weight > 0.0

    def ctnla_effective_weight(self, task_id=None, epoch=None, total_epochs=None):
        if not self.uses_ctnla():
            return 0.0

        task_id = self._cur_task if task_id is None else int(task_id)
        if task_id <= 0:
            return 0.0

        if (
            epoch is not None
            and total_epochs is not None
            and int(self.ctnla_off_last_epochs) > 0
            and int(epoch) > int(total_epochs) - int(self.ctnla_off_last_epochs)
        ):
            return 0.0

        weight = float(self.ctnla_weight)
        schedule = str(self.ctnla_weight_schedule).lower()
        if schedule in {"sqrt_old_tasks", "sqrt_old", "old_tasks_sqrt", "sqrt"}:
            weight = weight / (float(max(1, task_id)) ** 0.5)
        elif schedule in {"linear_old_tasks", "old_tasks", "linear"}:
            weight = weight / float(max(1, task_id))

        if self.ctnla_min_weight > 0.0:
            weight = max(weight, float(self.ctnla_min_weight))
        return max(0.0, float(weight))

    def uses_ctnla_drift(self):
        return self.ctnla_enabled and self.ctnla_drift_enabled and self.ctnla_drift_beta > 0.0

    def uses_tier_reuse(self):
        return bool(self.tier_reuse_enabled)

    def uses_tier_reuse_drift(self):
        return self.uses_tier_reuse() and bool(self.tier_reuse_drift_enabled) and self.tier_reuse_drift_beta > 0.0

    def _ensure_tier_reuse_mapping(self, task_id):
        task_id = int(task_id)
        while len(self.tier_task_to_adapter) <= task_id:
            self.tier_task_to_adapter.append(len(self.tier_task_to_adapter))
        while len(self.tier_task_to_path) <= task_id:
            self.tier_task_to_path.append(len(self.tier_task_to_path))

    def uses_feature_replay_router(self):
        return self.feature_replay_router_enabled and self.feature_replay_router is not None

    def uses_feature_replay_direct_router(self):
        return (
            self.uses_feature_replay_router()
            and self.router_mode
            in {
                "feature_replay",
                "feature_replay_router",
                "moe_feature_replay",
                "rf_moe_lite",
                "subspace_moe",
                "subspace_moe_router",
            }
            and self.router_topk > 0
        )

    def uses_feature_replay_router_drift(self):
        return (
            self.uses_feature_replay_router()
            and self.feature_replay_router_drift_enabled
            and self.feature_replay_router_drift_beta > 0.0
        )

    def _task_class_count(self, task_id):
        return self.init_cls if task_id == 0 else self.increment

    def active_adapter_id(self, task_id):
        task_id = int(task_id)
        if self.uses_tier_reuse() and task_id < len(self.tier_task_to_adapter):
            return int(self.tier_task_to_adapter[task_id])
        if self.sema_enabled and task_id < len(self.sema_task_to_adapter):
            return int(self.sema_task_to_adapter[task_id])
        return task_id

    def feature_path_task_id(self, task_id):
        task_id = int(task_id)
        if self.uses_tier_reuse() and task_id < len(self.tier_task_to_path):
            return int(self.tier_task_to_path[task_id])
        return task_id

    def is_tier_reuse_feature_frozen(self, task_id):
        if not self.uses_tier_reuse():
            return False
        task_id = int(task_id)
        if task_id >= len(self.tier_task_to_adapter) or task_id >= len(self.tier_task_to_path):
            return False
        assignment = self.tier_assignments.get(task_id, {})
        return bool(assignment.get("reused", False)) and str(assignment.get("tier", "")).upper() == "T0"

    def encode_task_features_with_path(self, image, path_task_id, adapter_id, use_new=True, prefix_tokens=None):
        path_task_id = int(path_task_id)
        adapter_id = int(adapter_id)
        if prefix_tokens is not None:
            if adapter_id == path_task_id:
                return self.image_encoder.forward_feature_from_prefix_tokens(
                    prefix_tokens,
                    path_task_id,
                    use_new=use_new,
                )[:, 0, :]
            return self.image_encoder.forward_feature_from_prefix_tokens_with_adapter(
                prefix_tokens,
                path_task_id,
                adapter_id,
                use_new=use_new,
            )[:, 0, :]
        if adapter_id == path_task_id:
            return self.image_encoder(image, path_task_id, use_new=use_new)[:, 0, :]
        return self.image_encoder.forward_features_with_adapter(
            image,
            task_id=path_task_id,
            adapter_id=adapter_id,
            use_new=use_new,
        )[:, 0, :]

    def encode_task_features(self, image, task_id, use_new=True, prefix_tokens=None):
        task_id = int(task_id)
        adapter_id = self.active_adapter_id(task_id)
        path_task_id = self.feature_path_task_id(task_id)
        return self.encode_task_features_with_path(
            image,
            path_task_id=path_task_id,
            adapter_id=adapter_id,
            use_new=use_new,
            prefix_tokens=prefix_tokens,
        )

    def uses_logit_energy_adapter_prior(self):
        return self.uses_adapter_prior() and self.adapter_prior_source in {
            "energy",
            "logit",
            "logits",
            "logit_energy",
            "logits_energy",
            "allscan_energy",
            "normalized_energy",
            "norm_energy",
            "task_normalized_energy",
            "logit_energy_norm",
            "logits_energy_norm",
        }

    def uses_normalized_energy_adapter_prior(self):
        return self.uses_adapter_prior() and self.adapter_prior_source in {
            "normalized_energy",
            "norm_energy",
            "task_normalized_energy",
            "logit_energy_norm",
            "logits_energy_norm",
        }

    def uses_adapter_prior_router(self):
        return self.adapter_prior_router_enabled and self.uses_adapter_prior()

    def uses_shared_router(self):
        return self.shared_router_enabled and self.shared_router_topk > 0

    def uses_shared_router_drift(self):
        return self.uses_shared_router() and self.shared_router_drift_enabled

    def _task_class_range(self, task_id):
        if self.init_cls == self.increment:
            start = task_id * self.increment
            end = start + self.increment
            return start, end

        if task_id == 0:
            return 0, self.init_cls

        start = self.init_cls + (task_id - 1) * self.increment
        end = start + self.increment
        return start, end

    def forward_shared_features(self, image, use_new=True):
        return self.image_encoder(image, shared=True, use_new=use_new)[:, 0, :]

    def forward_core_features(self, image, use_new=True):
        """12-layer CLS with all specific LoRA dropped (γ→0 via raw=−20).

        Same feature space used by ``online proto expert A``'s core_features:
        walks the full ViT-B/16 backbone, but every specific block's task
        adapter is temporarily disabled so the output is task-agnostic.
        Used by MTDC for prototype storage / drift compensation.

        Must be called inside ``torch.no_grad()`` — modifies block_weights
        in-place and restores them on exit.
        """
        backups = self._proto_expert_drop_all_seen()
        try:
            task_id = max(0, int(self._cur_task))
            return self.encode_task_features(image, task_id, use_new=use_new)
        finally:
            self._proto_expert_restore_dropped(backups)

    def uses_core_full_cycle(self):
        return (
            bool(getattr(self, "core_full_cycle_enabled", False))
            and self.core_base_to_full_projector is not None
            and self.core_full_to_base_projector is not None
        )

    def uses_old_new_cycle(self):
        return (
            bool(getattr(self, "old_new_cycle_enabled", False))
            and self.old_to_new_projector is not None
            and self.new_to_old_projector is not None
        )

    def uses_interface_cycle(self):
        return (
            bool(getattr(self, "interface_cycle_enabled", False))
            and self.interface_old_to_new_projector is not None
            and self.interface_new_to_old_projector is not None
        )

    def _cycle_feature(self, features):
        features = features.float()
        if bool(getattr(self, "cycle_feature_normalize", True)):
            features = F.normalize(features, dim=-1)
        return features

    def _cycle_distance(self, pred, target):
        return (pred.float() - target.float()).pow(2).sum(dim=1).mean()

    def _bidirectional_cycle_loss(self, source, target, source_to_target, target_to_source):
        source = self._cycle_feature(source)
        target = self._cycle_feature(target)

        pred_source = target_to_source(target)
        pred_target = source_to_target(source.detach())
        bi_loss = self._cycle_distance(pred_source, source.detach()) + self._cycle_distance(
            pred_target,
            target.detach(),
        )

        cycle_target = source_to_target(target_to_source(target.detach()))
        cycle_source = target_to_source(source_to_target(source.detach()))
        cycle_loss = self._cycle_distance(cycle_target, target.detach()) + self._cycle_distance(
            cycle_source,
            source.detach(),
        )
        return bi_loss, cycle_loss

    def compute_core_full_cycle_loss(self, full_features, base_features):
        if not self.uses_core_full_cycle() or full_features is None or base_features is None:
            return None
        bi_loss, cycle_loss = self._bidirectional_cycle_loss(
            base_features,
            full_features,
            self.core_base_to_full_projector,
            self.core_full_to_base_projector,
        )
        return {
            "bi": bi_loss,
            "cycle": cycle_loss,
            "base_full_cos": float(
                (
                    F.normalize(base_features.detach().float(), dim=-1)
                    * F.normalize(full_features.detach().float(), dim=-1)
                )
                .sum(dim=1)
                .mean()
                .item()
            ),
        }

    def compute_old_new_cycle_loss(self, new_features, old_features):
        if not self.uses_old_new_cycle() or new_features is None or old_features is None:
            return None
        bi_loss, cycle_loss = self._bidirectional_cycle_loss(
            old_features,
            new_features,
            self.old_to_new_projector,
            self.new_to_old_projector,
        )
        return {
            "bi": bi_loss,
            "cycle": cycle_loss,
            "old_new_cos": float(
                (
                    F.normalize(old_features.detach().float(), dim=-1)
                    * F.normalize(new_features.detach().float(), dim=-1)
                )
                .sum(dim=1)
                .mean()
                .item()
            ),
        }

    def compute_interface_cycle_loss(self, new_interface_features, old_interface_features):
        if (
            not self.uses_interface_cycle()
            or new_interface_features is None
            or old_interface_features is None
        ):
            return None
        bi_loss, cycle_loss = self._bidirectional_cycle_loss(
            old_interface_features,
            new_interface_features,
            self.interface_old_to_new_projector,
            self.interface_new_to_old_projector,
        )
        return {
            "bi": bi_loss,
            "cycle": cycle_loss,
            "interface_cos": float(
                (
                    F.normalize(old_interface_features.detach().float(), dim=-1)
                    * F.normalize(new_interface_features.detach().float(), dim=-1)
                )
                .sum(dim=1)
                .mean()
                .item()
            ),
        }

    def forward_router_features(self, image, use_new=True):
        if self.router_encoder is None:
            return self.forward_shared_features(image, use_new=use_new)

        x = self.router_encoder.patch_embed(image)
        x = torch.cat((self.router_encoder.cls_token.expand(x.shape[0], -1, -1), x), dim=1)
        x = self.router_encoder.pos_drop(x + self.router_encoder.pos_embed[:, : x.size(1), :])

        for depth_idx in range(self.router_depth):
            x = self.router_encoder.blocks[depth_idx](x)

        return F.layer_norm(x[:, 0, :], (x.shape[-1],))

    def forward_adapter_prior_features(self, image, use_new=True):
        if not self.adapter_prior_source.startswith("frozen") or self.router_encoder is None:
            return self.forward_shared_features(image, use_new=use_new)

        x = self.router_encoder.patch_embed(image)
        x = torch.cat((self.router_encoder.cls_token.expand(x.shape[0], -1, -1), x), dim=1)
        x = self.router_encoder.pos_drop(x + self.router_encoder.pos_embed[:, : x.size(1), :])

        for depth_idx in range(self.adapter_prior_depth):
            x = self.router_encoder.blocks[depth_idx](x)

        return F.layer_norm(x[:, 0, :], (x.shape[-1],))

    def forward_tuna_ref_features(self, image, use_new=True):
        if not self.tuna_ref_source.startswith("frozen") or self.router_encoder is None:
            return self.forward_shared_features(image, use_new=use_new)

        x = self.router_encoder.patch_embed(image)
        x = torch.cat((self.router_encoder.cls_token.expand(x.shape[0], -1, -1), x), dim=1)
        x = self.router_encoder.pos_drop(x + self.router_encoder.pos_embed[:, : x.size(1), :])

        depth = int(self.tuna_ref_depth) if int(self.tuna_ref_depth) > 0 else len(self.router_encoder.blocks)
        depth = max(1, min(depth, len(self.router_encoder.blocks)))
        for depth_idx in range(depth):
            x = self.router_encoder.blocks[depth_idx](x)

        return F.layer_norm(x[:, 0, :], (x.shape[-1],))

    def forward(self, image, task_id):
        image_features = self.encode_task_features(image, task_id, use_new=True)
        logits = self.proxy_fc(image_features)
        outputs = {
            "logits": logits,
            "features": image_features,
        }
        if self.uses_bounded_residual():
            anchor_loss = self.bounded_residual_anchor_loss()
            if anchor_loss is not None:
                outputs["bounded_residual_anchor_loss"] = anchor_loss
            orthogonal_loss = self.bounded_residual_orthogonal_loss()
            if orthogonal_loss is not None:
                outputs["bounded_residual_orthogonal_loss"] = orthogonal_loss
            norm_loss = self.bounded_residual_norm_loss()
            if norm_loss is not None:
                outputs["bounded_residual_norm_loss"] = norm_loss
            norm_ratio = self.bounded_residual_norm_ratio()
            if norm_ratio is not None:
                outputs["bounded_residual_norm_ratio"] = norm_ratio
            beta_values = self.bounded_residual_beta_values(max_task=task_id)
            if beta_values is not None:
                outputs["bounded_residual_beta"] = beta_values[int(task_id)]
        return outputs

    def _care_lite_select_task_ids(self, layer_idx, cls_features):
        num_tasks = self._cur_task + 1
        if num_tasks <= 1:
            task_ids = torch.zeros(cls_features.size(0), device=cls_features.device, dtype=torch.long)
            scores = torch.zeros(cls_features.size(0), 1, device=cls_features.device, dtype=cls_features.dtype)
            return task_ids, scores

        temperature = max(self.care_lite_temperature, self.router_eps)
        task_scores = []
        for task_id in range(num_tasks):
            logits = self.care_lite_heads[layer_idx][task_id](cls_features) / temperature
            probs = torch.softmax(logits, dim=1)
            entropy = -(probs * torch.log(torch.clamp(probs, min=self.router_eps))).sum(dim=1)

            if self.care_lite_route_score in {"confidence", "max_prob", "prob"}:
                score = probs.max(dim=1).values
            elif self.care_lite_route_score in {"margin", "prob_margin"}:
                top_values = torch.topk(probs, k=min(2, probs.size(1)), dim=1, largest=True).values
                score = top_values[:, 0] - top_values[:, 1] if probs.size(1) > 1 else top_values[:, 0]
            else:
                score = -entropy
            task_scores.append(score)

        scores = torch.stack(task_scores, dim=1)
        task_ids = scores.argmax(dim=1).to(dtype=torch.long)
        return task_ids, scores

    def _care_lite_block_weights(self, task_ids, layer_idx, device, dtype):
        weights = torch.stack(
            [
                self.image_encoder.block_weights[task_id][layer_idx]
                for task_id in range(self._cur_task + 1)
            ],
            dim=0,
        ).to(device=device, dtype=dtype)
        return weights.index_select(0, task_ids.to(device=device, dtype=torch.long))

    def forward_care_lite_features(self, image, use_new=True, return_router_info=False):
        if not self.uses_care_lite():
            features = self.image_encoder(image, 0, use_new=use_new)[:, 0, :]
            if return_router_info:
                return features, None
            return features

        encoder = self.image_encoder
        x = encoder.prepare_tokens(image)
        selected_layers = []
        layer_scores = []

        for block_idx, blk in enumerate(encoder.blocks):
            if block_idx not in encoder.adapt_pos:
                x = blk(x)
            elif block_idx in encoder.shared_pos:
                x = blk(x, use_new=use_new)
            else:
                layer_idx = encoder.specific_pos.index(block_idx)
                task_ids, scores = self._care_lite_select_task_ids(layer_idx, x[:, 0, :])
                blk_weight = self._care_lite_block_weights(task_ids, layer_idx, x.device, x.dtype)
                x = blk(x, task_ids, blk_weight, use_new=use_new)
                selected_layers.append(task_ids)
                layer_scores.append(scores)

        features = encoder.norm(x)[:, 0, :]
        if not return_router_info:
            return features

        num_tasks = self._cur_task + 1
        if selected_layers:
            selected_task_ids = torch.stack(selected_layers, dim=1)
            vote_probs = F.one_hot(selected_task_ids, num_classes=num_tasks).to(dtype=features.dtype).mean(dim=1)
            score_probs = torch.stack(
                [torch.softmax(scores, dim=1) for scores in layer_scores],
                dim=1,
            ).mean(dim=1)
            task_probs = 0.5 * vote_probs + 0.5 * score_probs
        else:
            selected_task_ids = torch.zeros(
                features.size(0),
                1,
                device=features.device,
                dtype=torch.long,
            )
            task_probs = torch.ones(features.size(0), num_tasks, device=features.device, dtype=features.dtype)
            task_probs = task_probs / max(1, num_tasks)

        task_probs = task_probs / torch.clamp(task_probs.sum(dim=1, keepdim=True), min=self.router_eps)
        final_task_ids = task_probs.argmax(dim=1)
        route_entropy = -(task_probs * torch.log(torch.clamp(task_probs, min=self.router_eps))).sum(dim=1)
        top_probs = torch.topk(task_probs, k=min(2, num_tasks), dim=1, largest=True).values
        if num_tasks > 1:
            route_margin = top_probs[:, 0] - top_probs[:, 1]
        else:
            route_margin = torch.ones(features.size(0), device=features.device, dtype=features.dtype)

        return features, {
            "selected_task_ids": selected_task_ids,
            "final_task_ids": final_task_ids,
            "task_probs": task_probs,
            "route_entropy": route_entropy,
            "route_margin": route_margin,
        }

    def care_lite_router_loss(self, image, task_id, targets, use_new=True):
        if not self.uses_care_lite():
            return torch.zeros((), device=image.device)

        encoder = self.image_encoder
        cls_features = []
        with torch.no_grad():
            x = encoder.prepare_tokens(image)
            block_weight = encoder.block_weights[int(task_id)]
            for block_idx, blk in enumerate(encoder.blocks):
                if block_idx not in encoder.adapt_pos:
                    x = blk(x)
                elif block_idx in encoder.shared_pos:
                    x = blk(x, use_new=use_new)
                else:
                    layer_idx = encoder.specific_pos.index(block_idx)
                    cls_features.append(x[:, 0, :].detach())
                    x = blk(x, int(task_id), block_weight[layer_idx], use_new=use_new)

        losses = []
        for layer_idx, features in enumerate(cls_features):
            logits = self.care_lite_heads[layer_idx][int(task_id)](features)
            losses.append(F.cross_entropy(logits, targets))

        if not losses:
            return torch.zeros((), device=image.device)
        return torch.stack(losses).mean()

    def interface_care_lite(self, image, use_new=True, target_task_ids=None, target_labels=None):
        if self._cur_task < 0 or not self.uses_care_lite():
            outputs = self._interface_all_tasks(image, use_new=use_new)
            return outputs, {"mode": "all", "topk": self._cur_task + 1, "num_seen_tasks": self._cur_task + 1}

        image_features, route_info = self.forward_care_lite_features(
            image,
            use_new=use_new,
            return_router_info=True,
        )

        shared_logits = None
        if self.uses_universal_fusion() and self.shared_fc is not None:
            shared_logits = self.classify_shared(self.forward_shared_features(image, use_new=use_new))

        logits = []
        for task_id in range(self._cur_task + 1):
            task_logits = self.fc.forward_all(
                image_features,
                task_id,
                inc=self.increment,
                feature_dim=self.feature_dim,
            )
            if shared_logits is not None:
                start_cls, end_cls = self._task_class_range(task_id)
                task_logits = task_logits + self.universal_fusion_beta * shared_logits[:, start_cls:end_cls]
            if self.care_lite_prior_alpha != 0.0 and route_info is not None:
                log_prior = torch.log(torch.clamp(route_info["task_probs"][:, task_id], min=self.router_eps))
                task_logits = task_logits + self.care_lite_prior_alpha * log_prior.unsqueeze(1)
            logits.append(task_logits)

        outputs = torch.cat(logits, dim=1)
        num_seen_tasks = self._cur_task + 1
        router_meta = {
            "mode": "care_lite",
            "topk": 1,
            "num_seen_tasks": int(num_seen_tasks),
            "avg_specific_forwards": 1.0,
            "relative_specific_cost": float(1.0 / max(1, num_seen_tasks)),
            "mean_margin": float(route_info["route_margin"].detach().mean().item()) if route_info else 0.0,
            "mean_entropy": float(route_info["route_entropy"].detach().mean().item()) if route_info else 0.0,
            "care_lite_prior_alpha": float(self.care_lite_prior_alpha),
        }
        if target_task_ids is not None and route_info is not None:
            target_task_ids = target_task_ids.to(image.device)
            final_hit = route_info["final_task_ids"] == target_task_ids
            layer_hit = route_info["selected_task_ids"] == target_task_ids.unsqueeze(1)
            router_meta["hit_rate"] = float(final_hit.float().mean().item())
            router_meta["layer_hit_rate"] = float(layer_hit.float().mean().item())
        if target_labels is not None:
            target_labels = target_labels.to(image.device)
            router_meta["care_lite_acc"] = float((outputs.argmax(dim=1) == target_labels).float().mean().item())

        return outputs, router_meta

    def forward_kd(self, image):
        image_features = self.forward_shared_features(image, use_new=True)
        image_features_teacher = self.forward_shared_features(image, use_new=False)
        logits = self.proxy_fc(image_features)
        logits_teacher = self.proxy_fc(image_features_teacher)
        return logits, logits_teacher

    def _energy_from_task_logits(self, logits):
        energy_kind = self.adapter_prior_energy
        if energy_kind in {"max", "top1"}:
            return logits.max(dim=1).values
        if energy_kind in {"mean", "avg"}:
            return logits.mean(dim=1)
        return torch.logsumexp(logits, dim=1)

    def _scores_to_adapter_prior(self, scores, task_ids):
        temperature = max(self.adapter_prior_temperature, self.router_eps)
        task_probs = torch.softmax(scores / temperature, dim=1)
        log_prior = torch.log(torch.clamp(task_probs, min=self.router_eps))
        if self.adapter_prior_center_log_prior:
            log_prior = log_prior - log_prior.max(dim=1, keepdim=True).values

        num_tasks = max(1, len(task_ids))
        bounded_rho = max(0.0, min(1.0, float(self.adapter_prior_bounded_rho)))
        uniform_prob = 1.0 / float(num_tasks)
        bounded_probs = (1.0 - bounded_rho) * uniform_prob + bounded_rho * task_probs
        bounded_log_prior = torch.log(torch.clamp(bounded_probs, min=self.router_eps))
        if self.adapter_prior_center_log_prior:
            bounded_log_prior = bounded_log_prior - bounded_log_prior.max(dim=1, keepdim=True).values

        soft_gate_floor = max(0.0, min(1.0, float(self.adapter_prior_soft_gate_floor)))
        top_task_prob = torch.clamp(task_probs.max(dim=1, keepdim=True).values, min=self.router_eps)
        relative_task_prob = torch.clamp(task_probs / top_task_prob, min=0.0, max=1.0)
        soft_gate = soft_gate_floor + (1.0 - soft_gate_floor) * relative_task_prob
        soft_gate_log = torch.log(torch.clamp(soft_gate, min=self.router_eps))
        if self.adapter_prior_center_log_prior:
            soft_gate_log = soft_gate_log - soft_gate_log.max(dim=1, keepdim=True).values

        entropy = -(task_probs * torch.log(torch.clamp(task_probs, min=self.router_eps))).sum(dim=1)
        entropy_norm = entropy / np.log(max(2, len(task_ids)))

        alpha = torch.full(
            (scores.size(0),),
            self.adapter_prior_alpha,
            device=scores.device,
            dtype=log_prior.dtype,
        )
        if self.adapter_prior_entropy_gate:
            alpha = alpha * torch.clamp(1.0 - entropy_norm, min=0.0, max=1.0)

        topk = min(max(1, self.adapter_prior_topk), len(task_ids))
        topk_indices = torch.topk(scores, k=topk, dim=1, largest=True).indices
        keep_mask = torch.zeros_like(scores, dtype=torch.bool)
        keep_mask.scatter_(1, topk_indices, True)

        if self.adapter_prior_mode in {"topk_penalty", "non_topk_penalty", "topk_soft_penalty"}:
            penalty_mask = (~keep_mask).to(dtype=log_prior.dtype)
            bias = -alpha.unsqueeze(1) * penalty_mask
        elif self.adapter_prior_mode in {
            "bounded_log_prior",
            "bounded_soft",
            "bounded_soft_reweight",
            "soft_reweight",
        }:
            penalty_mask = torch.zeros_like(log_prior)
            bias = float(self.adapter_prior_bounded_alpha) * bounded_log_prior
        elif self.adapter_prior_mode in {"log_prior_plus_bounded", "bounded_plus_log_prior", "combined"}:
            penalty_mask = torch.zeros_like(log_prior)
            bias = alpha.unsqueeze(1) * log_prior + float(self.adapter_prior_bounded_alpha) * bounded_log_prior
        elif self.adapter_prior_mode in {
            "soft_gate",
            "relative_soft_gate",
            "soft_gate_only",
            "downweight",
        }:
            penalty_mask = (soft_gate < (1.0 - self.router_eps)).to(dtype=log_prior.dtype)
            bias = float(self.adapter_prior_soft_gate_alpha) * soft_gate_log
        elif self.adapter_prior_mode in {
            "log_prior_plus_soft_gate",
            "soft_gate_plus_log_prior",
            "dctp_soft_gate",
            "sg_dctp",
            "dctp_downweight",
        }:
            penalty_mask = (soft_gate < (1.0 - self.router_eps)).to(dtype=log_prior.dtype)
            bias = alpha.unsqueeze(1) * log_prior + float(self.adapter_prior_soft_gate_alpha) * soft_gate_log
        else:
            penalty_mask = torch.zeros_like(log_prior)
            bias = alpha.unsqueeze(1) * log_prior

        top_probs = torch.topk(task_probs, k=min(2, len(task_ids)), dim=1, largest=True).values
        top_scores = torch.topk(scores, k=min(2, len(task_ids)), dim=1, largest=True).values
        if len(task_ids) > 1:
            prob_margin = top_probs[:, 0] - top_probs[:, 1]
            score_margin = top_scores[:, 0] - top_scores[:, 1]
        else:
            prob_margin = torch.ones(scores.size(0), device=scores.device, dtype=task_probs.dtype)
            score_margin = torch.ones(scores.size(0), device=scores.device, dtype=scores.dtype)

        return {
            "task_ids": task_ids,
            "bias": bias,
            "task_probs": task_probs,
            "alpha": alpha,
            "entropy_norm": entropy_norm,
            "margin": prob_margin,
            "score_margin": score_margin,
            "scores": scores,
            "prior_mode": self.adapter_prior_mode,
            "prior_topk": topk,
            "penalty_fraction": penalty_mask.detach().mean(),
            "bounded_rho": bounded_rho,
            "bounded_alpha": float(self.adapter_prior_bounded_alpha),
            "bounded_top_prob": bounded_probs.detach().max(dim=1).values,
            "soft_gate_floor": soft_gate_floor,
            "soft_gate_alpha": float(self.adapter_prior_soft_gate_alpha),
            "soft_gate_min": soft_gate.detach().min(dim=1).values,
            "soft_gate_mean": soft_gate.detach().mean(dim=1),
        }

    def _compute_adapter_prior(self, image, use_new=True):
        if self.uses_logit_energy_adapter_prior() or not self.uses_adapter_prior() or len(self.adapter_prior_bank) <= 1:
            return None

        task_ids = sorted(task_id for task_id in self.adapter_prior_bank.keys() if task_id <= self._cur_task)
        if len(task_ids) <= 1:
            return None

        prior_features = self.forward_adapter_prior_features(image, use_new=use_new)
        means = torch.stack([self.adapter_prior_bank[task_id]["mean"] for task_id in task_ids], dim=0).to(
            device=prior_features.device,
            dtype=prior_features.dtype,
        )

        if self.adapter_prior_metric == "mahalanobis":
            vars_ = torch.stack([self.adapter_prior_bank[task_id]["var"] for task_id in task_ids], dim=0).to(
                device=prior_features.device,
                dtype=prior_features.dtype,
            )
            diff = prior_features.unsqueeze(1) - means.unsqueeze(0)
            scores = -(diff.pow(2) / torch.clamp(vars_.unsqueeze(0), min=self.router_eps)).sum(dim=-1)
        else:
            scores = F.normalize(prior_features, p=2, dim=1) @ F.normalize(means, p=2, dim=1).T

        return self._scores_to_adapter_prior(scores, task_ids)

    def _build_class_soft_router_prior_from_scores(
        self,
        task_scores,
        task_ids_tensor,
        target_task_ids=None,
        source="prototype",
        raw_scores=None,
    ):
        if task_scores is None or int(task_scores.size(1)) <= 1:
            return None

        temperature = max(float(self.class_soft_router_temperature), self.router_eps)
        task_probs = torch.softmax(task_scores / temperature, dim=1)

        floor = max(0.0, min(1.0, float(self.class_soft_router_floor)))
        top_prob = torch.clamp(task_probs.max(dim=1, keepdim=True).values, min=self.router_eps)
        relative_prob = torch.clamp(task_probs / top_prob, min=0.0, max=1.0)
        gate = floor + (1.0 - floor) * relative_prob
        bias = float(self.class_soft_router_alpha) * torch.log(torch.clamp(gate, min=self.router_eps))
        if self.class_soft_router_center:
            bias = bias - bias.max(dim=1, keepdim=True).values
        if self.class_soft_router_bias_clip > 0.0:
            clip = float(self.class_soft_router_bias_clip)
            bias = torch.clamp(bias, min=-clip, max=clip)

        top_probs = torch.topk(task_probs, k=min(2, int(task_ids_tensor.numel())), dim=1, largest=True).values
        top_scores = torch.topk(task_scores, k=min(2, int(task_ids_tensor.numel())), dim=1, largest=True).values
        if int(task_ids_tensor.numel()) > 1:
            prob_margin = top_probs[:, 0] - top_probs[:, 1]
            score_margin = top_scores[:, 0] - top_scores[:, 1]
        else:
            prob_margin = torch.ones(task_probs.size(0), device=task_probs.device, dtype=task_probs.dtype)
            score_margin = torch.ones(task_scores.size(0), device=task_scores.device, dtype=task_scores.dtype)

        entropy = -(task_probs * torch.log(torch.clamp(task_probs, min=self.router_eps))).sum(dim=1)
        entropy_norm = entropy / np.log(max(2, int(task_ids_tensor.numel())))

        task_count = max(1, int(task_ids_tensor.numel()))
        gate_threshold = float(self.class_soft_router_gate_threshold)
        active_mask = torch.ones(task_probs.size(0), device=task_probs.device, dtype=torch.bool)
        if self.class_soft_router_conf_gate:
            gate_metric = self.class_soft_router_gate_metric
            threshold = gate_threshold
            if self.class_soft_router_adaptive_gate:
                adaptive_margin = float(self.class_soft_router_adaptive_gate_margin)
                if gate_metric in {"top_prob", "prob", "confidence"}:
                    threshold = max(threshold, (1.0 / float(task_count)) + adaptive_margin)
                elif gate_metric in {"entropy", "entropy_norm", "low_entropy"}:
                    threshold = min(1.0, max(threshold, 1.0 - adaptive_margin))
                else:
                    threshold = max(threshold, adaptive_margin)
            gate_threshold = threshold
            if gate_metric in {"top_prob", "prob", "confidence"}:
                active_mask = task_probs.max(dim=1).values >= threshold
            elif gate_metric in {"entropy", "entropy_norm", "low_entropy"}:
                active_mask = entropy_norm <= threshold
            elif gate_metric in {"score_margin", "raw_margin"}:
                active_mask = score_margin >= threshold
            else:
                active_mask = prob_margin >= threshold

        selector_topk = min(
            max(0, int(self.class_soft_router_selector_topk)),
            task_count,
        )
        selector_penalty = max(0.0, float(self.class_soft_router_selector_penalty))
        selector_mask = None
        if selector_topk > 0 and selector_penalty > 0.0 and selector_topk < task_count:
            selector_indices = torch.topk(task_probs, k=selector_topk, dim=1, largest=True).indices
            selector_mask = torch.zeros_like(task_probs, dtype=torch.bool)
            selector_mask.scatter_(1, selector_indices, True)
            selector_bias = torch.zeros_like(bias)
            selector_bias = selector_bias.masked_fill(~selector_mask, -selector_penalty)
            if self.class_soft_router_selector_mode in {"add", "plus", "additive"}:
                bias = bias + selector_bias
            else:
                bias = selector_bias
            if self.class_soft_router_bias_clip > 0.0:
                clip = float(self.class_soft_router_bias_clip)
                bias = torch.clamp(bias, min=-clip, max=clip)

        if self.class_soft_router_conf_gate:
            bias = torch.where(active_mask.unsqueeze(1), bias, torch.zeros_like(bias))

        ranked_probs, ranked_pos = torch.sort(task_probs, dim=1, descending=True)
        ranked_task_ids = task_ids_tensor[ranked_pos]
        task_ids = [int(task_id) for task_id in task_ids_tensor.tolist()]

        prior = {
            "task_ids": task_ids,
            "task_ids_tensor": task_ids_tensor,
            "bias": bias,
            "task_probs": task_probs,
            "scores": task_scores,
            "raw_scores": task_scores if raw_scores is None else raw_scores,
            "margin": prob_margin,
            "score_margin": score_margin,
            "entropy_norm": entropy_norm,
            "ranked_task_ids": ranked_task_ids,
            "ranked_probs": ranked_probs,
            "source": str(source),
            "floor": floor,
            "alpha": float(self.class_soft_router_alpha),
            "temperature": temperature,
            "bias_clip": float(self.class_soft_router_bias_clip),
            "adaptive_gate": bool(self.class_soft_router_adaptive_gate),
            "adaptive_gate_margin": float(self.class_soft_router_adaptive_gate_margin),
            "gate_threshold": gate_threshold,
            "selector_topk": float(selector_topk),
            "selector_penalty": float(selector_penalty),
            "selector_mask": selector_mask,
            "gate_min": gate.detach().min(dim=1).values,
            "gate_mean": gate.detach().mean(dim=1),
            "active_mask": active_mask,
            "active_rate": active_mask.float().mean(),
            "fallback_rate": (~active_mask).float().mean(),
        }

        if target_task_ids is not None:
            target_task_ids = target_task_ids.to(device=ranked_task_ids.device)
            prior["hit_at_1"] = (ranked_task_ids[:, :1] == target_task_ids.unsqueeze(1)).any(dim=1).float()
            prior["hit_at_2"] = (
                ranked_task_ids[:, : min(2, ranked_task_ids.size(1))] == target_task_ids.unsqueeze(1)
            ).any(dim=1).float()
            prior["hit_at_3"] = (
                ranked_task_ids[:, : min(3, ranked_task_ids.size(1))] == target_task_ids.unsqueeze(1)
            ).any(dim=1).float()

        return prior

    def _compute_class_soft_router_prior(self, image, use_new=True, target_task_ids=None):
        if not self.uses_class_soft_router():
            return None

        router_features = self.forward_router_features(image, use_new=use_new)
        source = self.class_soft_router_score_source
        if source in {
            "feature_replay",
            "replay",
            "generative_replay",
            "replay_router",
            "learned_replay",
            "drift_feature_replay",
            "drift_replay",
            "grfr",
            "dagfr",
        }:
            return self._compute_feature_replay_router_prior(
                router_features,
                target_task_ids=target_task_ids,
                source=source,
            )

        if len(self.router_bank) <= 1:
            return None

        route_base = self._compute_router_distances(router_features)
        if route_base is None:
            return None

        task_ids_tensor, _, _ = self._aggregate_router_task_scores(route_base, router_features)
        if int(task_ids_tensor.numel()) <= 1:
            return None

        entry_scores = self._compute_entry_scores(route_base, router_features)
        task_scores = self._aggregate_class_router_task_scores(
            entry_scores,
            route_base["entry_task_ids"],
            task_ids_tensor,
        )
        return self._build_class_soft_router_prior_from_scores(
            task_scores,
            task_ids_tensor,
            target_task_ids=target_task_ids,
            source="prototype",
        )

    def _compute_functional_router_scores(self, task_logits):
        if not task_logits:
            return None

        scores = []
        metric = self.class_soft_router_functional_metric
        for logits in task_logits:
            if logits.numel() == 0:
                scores.append(torch.zeros(logits.size(0), device=logits.device, dtype=logits.dtype))
                continue
            if metric in {"energy", "logsumexp", "lse"}:
                score = torch.logsumexp(logits, dim=1)
            elif metric in {"max_logit", "logit"}:
                score = logits.max(dim=1).values
            else:
                probs = torch.softmax(logits, dim=1)
                if metric in {"max_prob", "prob", "confidence"}:
                    score = probs.max(dim=1).values
                elif metric in {"neg_entropy", "negative_entropy"}:
                    entropy = -(probs * torch.log(torch.clamp(probs, min=self.router_eps))).sum(dim=1)
                    score = -entropy / np.log(max(2, logits.size(1)))
                else:
                    k = min(2, logits.size(1))
                    top_probs = torch.topk(probs, k=k, dim=1, largest=True).values
                    if k > 1:
                        score = top_probs[:, 0] - top_probs[:, 1]
                    else:
                        score = top_probs[:, 0]
            scores.append(score)

        return torch.stack(scores, dim=1)

    def _compute_class_soft_router_prior_from_logits(
        self,
        raw_task_logits,
        prototype_prior=None,
        target_task_ids=None,
    ):
        if not self.uses_class_soft_router() or len(raw_task_logits) <= 1:
            return None

        source = self.class_soft_router_score_source
        if source in {"prototype", "proto", "class", "class_proto", "shared"}:
            return prototype_prior
        if source in {
            "feature_replay",
            "replay",
            "generative_replay",
            "replay_router",
            "learned_replay",
            "drift_feature_replay",
            "drift_replay",
            "grfr",
            "dagfr",
        }:
            return prototype_prior

        device = raw_task_logits[0].device
        task_ids_tensor = torch.arange(len(raw_task_logits), device=device, dtype=torch.long)
        if source in {"uniform", "pdr_uniform", "posterior_uniform"}:
            task_scores = torch.zeros(
                raw_task_logits[0].size(0),
                len(raw_task_logits),
                device=device,
                dtype=raw_task_logits[0].dtype,
            )
            return self._build_class_soft_router_prior_from_scores(
                task_scores,
                task_ids_tensor,
                target_task_ids=target_task_ids,
                source=source,
                raw_scores=task_scores,
            )

        functional_scores = self._compute_functional_router_scores(raw_task_logits)
        if functional_scores is None:
            return prototype_prior

        if source in {"functional", "logit", "adapter", "confidence"}:
            task_scores = functional_scores
            raw_scores = functional_scores
        elif source in {"hybrid", "prototype_functional", "proto_functional"}:
            if prototype_prior is not None and "scores" in prototype_prior:
                proto_scores = prototype_prior["scores"].to(device=device, dtype=functional_scores.dtype)
                proto_task_ids = [int(task_id) for task_id in prototype_prior.get("task_ids", [])]
                if proto_scores.size(1) != len(raw_task_logits) or proto_task_ids != list(range(len(raw_task_logits))):
                    aligned = torch.zeros_like(functional_scores)
                    for pos, task_id in enumerate(proto_task_ids):
                        if 0 <= int(task_id) < aligned.size(1):
                            aligned[:, int(task_id)] = proto_scores[:, pos]
                    proto_scores = aligned
            else:
                proto_scores = torch.zeros_like(functional_scores)

            task_scores = (
                float(self.class_soft_router_prototype_weight) * self._standardize_scores(proto_scores)
                + float(self.class_soft_router_functional_weight) * self._standardize_scores(functional_scores)
            )
            raw_scores = task_scores
        elif source in {"dalr", "likelihood_ratio", "likelihood-ratio", "lr_router"}:
            if prototype_prior is not None and "scores" in prototype_prior:
                proto_scores = prototype_prior["scores"].to(device=device, dtype=functional_scores.dtype)
                proto_task_ids = [int(task_id) for task_id in prototype_prior.get("task_ids", [])]
                if proto_scores.size(1) != len(raw_task_logits) or proto_task_ids != list(range(len(raw_task_logits))):
                    aligned = torch.zeros_like(functional_scores)
                    for pos, task_id in enumerate(proto_task_ids):
                        if 0 <= int(task_id) < aligned.size(1):
                            aligned[:, int(task_id)] = proto_scores[:, pos]
                    proto_scores = aligned
            else:
                proto_scores = torch.zeros_like(functional_scores)

            feature_lr = self._likelihood_ratio_scores(proto_scores)
            functional_lr = self._likelihood_ratio_scores(functional_scores)
            task_scores = (
                float(self.class_soft_router_lr_feature_weight) * self._standardize_scores(feature_lr)
                + float(self.class_soft_router_lr_functional_weight) * self._standardize_scores(functional_lr)
            )
            raw_scores = task_scores
        else:
            return prototype_prior

        return self._build_class_soft_router_prior_from_scores(
            task_scores,
            task_ids_tensor,
            target_task_ids=target_task_ids,
            source=source,
            raw_scores=raw_scores,
        )

    def _apply_pdr_outputs(self, task_logits, base_outputs, class_soft_prior):
        if not self.uses_pdr_router() or not task_logits:
            return base_outputs, None

        task_count = len(task_logits)
        if task_count <= 1:
            return base_outputs, {
                "enabled": 1.0,
                "mode": str(self.pdr_mode),
                "active_mask": torch.ones(base_outputs.size(0), device=base_outputs.device, dtype=torch.bool),
                "task_probs": torch.ones(base_outputs.size(0), 1, device=base_outputs.device, dtype=base_outputs.dtype),
                "prior_floor": float(self.pdr_prior_floor),
                "within_temperature": float(self.pdr_within_task_temperature),
                "lse_lambda": float(self.pdr_lse_lambda),
            }

        device = base_outputs.device
        dtype = base_outputs.dtype
        if class_soft_prior is not None and "task_probs" in class_soft_prior:
            task_probs = class_soft_prior["task_probs"].to(device=device, dtype=dtype)
            task_ids = [int(task_id) for task_id in class_soft_prior.get("task_ids", range(task_count))]
            active_mask = class_soft_prior.get("active_mask", None)
            if active_mask is None:
                active_mask = torch.ones(base_outputs.size(0), device=device, dtype=torch.bool)
            else:
                active_mask = active_mask.to(device=device, dtype=torch.bool)
        else:
            task_ids = list(range(task_count))
            task_probs = torch.full(
                (base_outputs.size(0), task_count),
                1.0 / float(task_count),
                device=device,
                dtype=dtype,
            )
            active_mask = torch.ones(base_outputs.size(0), device=device, dtype=torch.bool)

        if task_probs.size(1) != task_count or task_ids != list(range(task_count)):
            aligned = torch.full(
                (base_outputs.size(0), task_count),
                1.0 / float(task_count),
                device=device,
                dtype=dtype,
            )
            for pos, task_id in enumerate(task_ids):
                if 0 <= int(task_id) < task_count and pos < task_probs.size(1):
                    aligned[:, int(task_id)] = task_probs[:, pos]
            task_probs = aligned
            task_ids = list(range(task_count))

        prior_floor = max(0.0, min(1.0, float(self.pdr_prior_floor)))
        if prior_floor > 0.0:
            uniform = torch.full_like(task_probs, 1.0 / float(task_count))
            task_probs = (1.0 - prior_floor) * task_probs + prior_floor * uniform
            task_probs = task_probs / torch.clamp(task_probs.sum(dim=1, keepdim=True), min=self.router_eps)

        log_task_probs = torch.log(torch.clamp(task_probs, min=self.router_eps))
        within_temperature = max(float(self.pdr_within_task_temperature), self.router_eps)
        lse_lambda = max(0.0, min(1.0, float(self.pdr_lse_lambda)))

        pdr_slices = []
        for task_id, logits in enumerate(task_logits):
            scaled_logits = logits / within_temperature
            task_lse = torch.logsumexp(scaled_logits, dim=1, keepdim=True)
            task_scores = scaled_logits - lse_lambda * task_lse
            pdr_slices.append(task_scores + log_task_probs[:, task_id].view(-1, 1))
        pdr_outputs = torch.cat(pdr_slices, dim=1)

        mode = str(self.pdr_mode)
        safe_fallback = bool(self.pdr_safe_fallback) or "safe" in mode or "fallback" in mode
        if safe_fallback:
            pdr_outputs = torch.where(active_mask.view(-1, 1), pdr_outputs, base_outputs)

        entropy = -(task_probs * torch.log(torch.clamp(task_probs, min=self.router_eps))).sum(dim=1)
        entropy_norm = entropy / np.log(max(2, task_count))
        return pdr_outputs, {
            "enabled": 1.0,
            "mode": mode,
            "active_mask": active_mask,
            "task_probs": task_probs,
            "prior_floor": prior_floor,
            "within_temperature": within_temperature,
            "lse_lambda": lse_lambda,
            "safe_fallback": float(1.0 if safe_fallback else 0.0),
            "top_prob": task_probs.max(dim=1).values,
            "entropy_norm": entropy_norm,
        }

    def _class_soft_task_mask_to_class_mask(self, task_mask, task_ids, total_classes):
        class_mask = torch.zeros(
            (task_mask.size(0), total_classes),
            device=task_mask.device,
            dtype=torch.bool,
        )
        for pos, task_id in enumerate(task_ids):
            start_cls, end_cls = self._task_class_range(int(task_id))
            start_cls = max(0, min(int(start_cls), int(total_classes)))
            end_cls = max(start_cls, min(int(end_cls), int(total_classes)))
            if end_cls <= start_cls:
                continue
            class_mask[:, start_cls:end_cls] = task_mask[:, pos].view(-1, 1)
        return class_mask

    def _build_class_soft_calibrated_outputs(self, outputs, task_ids, task_probs):
        calibration = str(self.class_soft_router_rerank_calibration).lower()
        prior_weight = float(self.class_soft_router_rerank_prior_weight)
        calibrated = outputs.clone()
        if task_probs is not None and prior_weight != 0.0:
            top_prob = torch.clamp(task_probs.max(dim=1, keepdim=True).values, min=self.router_eps)
            log_relative_prior = torch.log(torch.clamp(task_probs / top_prob, min=self.router_eps))
        else:
            log_relative_prior = None

        for pos, task_id in enumerate(task_ids):
            start_cls, end_cls = self._task_class_range(int(task_id))
            start_cls = max(0, min(int(start_cls), int(outputs.size(1))))
            end_cls = max(start_cls, min(int(end_cls), int(outputs.size(1))))
            if end_cls <= start_cls:
                continue

            task_logits = outputs[:, start_cls:end_cls]
            if calibration in {"center", "mean", "mean_center"}:
                task_calibrated = task_logits - task_logits.mean(dim=1, keepdim=True)
            elif calibration in {"zscore", "std", "standard", "standardize"}:
                mean = task_logits.mean(dim=1, keepdim=True)
                std = task_logits.std(dim=1, keepdim=True, unbiased=False)
                task_calibrated = (task_logits - mean) / torch.clamp(std, min=self.router_eps)
            elif calibration in {"max_center", "top_center"}:
                task_calibrated = task_logits - task_logits.max(dim=1, keepdim=True).values
            else:
                task_calibrated = task_logits

            if log_relative_prior is not None and pos < log_relative_prior.size(1):
                task_calibrated = task_calibrated + prior_weight * log_relative_prior[:, pos].view(-1, 1)
            calibrated[:, start_cls:end_cls] = task_calibrated
        return calibrated

    def _apply_class_soft_router_rerank(self, outputs, class_soft_prior):
        mode = self.class_soft_router_rerank_mode
        if (
            class_soft_prior is None
            or mode in {"", "none", "off", "false"}
            or int(self.class_soft_router_rerank_topk) <= 0
        ):
            return outputs, None

        task_probs = class_soft_prior.get("task_probs", None)
        task_ids = class_soft_prior.get("task_ids", None)
        if task_probs is None or task_ids is None or int(task_probs.size(1)) <= 1:
            return outputs, None

        task_count = int(task_probs.size(1))
        topk = min(max(1, int(self.class_soft_router_rerank_topk)), task_count)
        if topk >= task_count:
            return outputs, {
                "mode": mode,
                "topk": float(topk),
                "penalty": float(self.class_soft_router_rerank_penalty),
                "bonus": float(self.class_soft_router_rerank_bonus),
                "margin": float(self.class_soft_router_rerank_margin),
                "active_mask": torch.zeros(outputs.size(0), device=outputs.device, dtype=torch.bool),
                "accept_mask": torch.zeros(outputs.size(0), device=outputs.device, dtype=torch.bool),
                "selected_mask": torch.ones_like(task_probs, dtype=torch.bool),
            }

        selected_pos = torch.topk(task_probs, k=topk, dim=1, largest=True).indices
        selected_mask = torch.zeros_like(task_probs, dtype=torch.bool)
        selected_mask.scatter_(1, selected_pos, True)
        class_mask = self._class_soft_task_mask_to_class_mask(
            selected_mask,
            task_ids,
            outputs.size(1),
        )

        if self.class_soft_router_rerank_use_gate:
            active_mask = class_soft_prior.get("active_mask", None)
            if active_mask is None:
                active_mask = torch.ones(outputs.size(0), device=outputs.device, dtype=torch.bool)
            else:
                active_mask = active_mask.to(device=outputs.device, dtype=torch.bool)
        else:
            active_mask = torch.ones(outputs.size(0), device=outputs.device, dtype=torch.bool)

        penalty = max(0.0, float(self.class_soft_router_rerank_penalty))
        bonus = max(0.0, float(self.class_soft_router_rerank_bonus))
        margin = float(self.class_soft_router_rerank_margin)
        fusion_weight = max(0.0, float(self.class_soft_router_rerank_fusion_weight))
        calibrated_outputs = None

        reranked = outputs.clone()
        penalty_outputs = outputs
        if penalty > 0.0:
            penalty_outputs = torch.where(class_mask, outputs, outputs - penalty)

        if mode in {"penalty", "downweight", "topk_penalty", "soft_downweight"}:
            if penalty <= 0.0:
                return outputs, None
            reranked = torch.where(active_mask.view(-1, 1), penalty_outputs, outputs)
            accept_mask = active_mask
            candidate_pred = reranked.argmax(dim=1)
        elif mode in {
            "calibrated_fusion",
            "calib_fusion",
            "zscore_fusion",
            "gated_fusion",
            "topk_fusion",
        }:
            if fusion_weight <= 0.0 and penalty <= 0.0:
                return outputs, None
            calibrated_outputs = self._build_class_soft_calibrated_outputs(outputs, task_ids, task_probs)
            fusion_delta = torch.zeros_like(outputs)
            if fusion_weight > 0.0:
                fusion_delta = torch.where(class_mask, fusion_weight * calibrated_outputs, fusion_delta)
            if penalty > 0.0:
                fusion_delta = torch.where(class_mask, fusion_delta, fusion_delta - penalty)
            fused = outputs + fusion_delta
            reranked = torch.where(active_mask.view(-1, 1), fused, outputs)
            accept_mask = active_mask & (reranked.argmax(dim=1) != outputs.argmax(dim=1))
            candidate_pred = reranked.argmax(dim=1)
        elif mode in {
            "calibrated_select",
            "calib_select",
            "zscore_select",
            "gated_calib_select",
            "calibrated_rerank",
            "calib_rerank",
            "calibrated_rescue_only",
            "calib_rescue_only",
            "zscore_rescue_only",
        }:
            calibrated_outputs = self._build_class_soft_calibrated_outputs(outputs, task_ids, task_probs)
            selected_only = calibrated_outputs.masked_fill(~class_mask, -1e9)
            candidate_calib, candidate_pred = selected_only.max(dim=1)
            base_score, base_pred = outputs.max(dim=1)
            base_calib = calibrated_outputs.gather(1, base_pred.view(-1, 1)).squeeze(1)
            candidate_raw = outputs.gather(1, candidate_pred.view(-1, 1)).squeeze(1)

            base_task_ids = self._targets_to_task_ids(base_pred).to(device=outputs.device)
            candidate_task_ids = self._targets_to_task_ids(candidate_pred).to(device=outputs.device)

            valid_base_task = (base_task_ids >= 0) & (base_task_ids < task_count)
            safe_base_task = base_task_ids.clamp(min=0, max=task_count - 1)
            base_selected = selected_mask.gather(1, safe_base_task.view(-1, 1)).squeeze(1) & valid_base_task
            valid_candidate_task = (candidate_task_ids >= 0) & (candidate_task_ids < task_count)
            safe_candidate_task = candidate_task_ids.clamp(min=0, max=task_count - 1)
            candidate_selected = (
                selected_mask.gather(1, safe_candidate_task.view(-1, 1)).squeeze(1)
                & valid_candidate_task
            )

            calib_better = candidate_calib >= (base_calib + margin)
            rescued_outside_topk = (~base_selected) & ((candidate_calib + abs(margin)) >= base_calib)
            raw_close = (candidate_raw + bonus) >= base_score
            if mode in {"calibrated_rescue_only", "calib_rescue_only", "zscore_rescue_only"}:
                # Rescue-only reranking protects the allscan winner whenever its
                # task is already considered reliable by the router. This tests
                # whether the router can safely fix wrong-task interference
                # without re-deciding already plausible predictions.
                accept_mask = (
                    active_mask
                    & (~base_selected)
                    & candidate_selected
                    & (candidate_pred != base_pred)
                    & raw_close
                    & calib_better
                )
            else:
                accept_mask = (
                    active_mask
                    & candidate_selected
                    & (candidate_pred != base_pred)
                    & raw_close
                    & (calib_better | rescued_outside_topk)
                )
            if accept_mask.any().item():
                rows = torch.arange(outputs.size(0), device=outputs.device)
                reranked[rows[accept_mask], candidate_pred[accept_mask]] = (
                    base_score[accept_mask] + self.router_eps
                )
        else:
            selected_only = outputs.masked_fill(~class_mask, -1e9)
            candidate_score, candidate_pred = selected_only.max(dim=1)
            base_score, base_pred = outputs.max(dim=1)
            base_task_ids = self._targets_to_task_ids(base_pred).to(device=outputs.device)
            candidate_task_ids = self._targets_to_task_ids(candidate_pred).to(device=outputs.device)

            valid_base_task = (base_task_ids >= 0) & (base_task_ids < task_count)
            safe_base_task = base_task_ids.clamp(min=0, max=task_count - 1)
            base_selected = selected_mask.gather(1, safe_base_task.view(-1, 1)).squeeze(1) & valid_base_task
            valid_candidate_task = (candidate_task_ids >= 0) & (candidate_task_ids < task_count)
            safe_candidate_task = candidate_task_ids.clamp(min=0, max=task_count - 1)
            candidate_selected = (
                selected_mask.gather(1, safe_candidate_task.view(-1, 1)).squeeze(1)
                & valid_candidate_task
            )
            close_enough = (candidate_score + bonus) >= (base_score + margin)
            accept_mask = (
                active_mask
                & candidate_selected
                & (~base_selected)
                & (candidate_pred != base_pred)
                & close_enough
            )
            if accept_mask.any().item():
                rows = torch.arange(outputs.size(0), device=outputs.device)
                boosted_value = torch.maximum(candidate_score + bonus, base_score + self.router_eps)
                reranked[rows[accept_mask], candidate_pred[accept_mask]] = boosted_value[accept_mask]

        return reranked, {
            "mode": mode,
            "topk": float(topk),
            "penalty": float(penalty),
            "bonus": float(bonus),
            "margin": float(margin),
            "active_mask": active_mask,
            "accept_mask": accept_mask,
            "selected_mask": selected_mask,
            "candidate_pred": candidate_pred,
            "calibration": str(self.class_soft_router_rerank_calibration),
            "prior_weight": float(self.class_soft_router_rerank_prior_weight),
            "fusion_weight": float(fusion_weight),
        }

    def _compute_class_soft_router_potential(self, base_outputs, class_soft_prior, target_labels):
        if (
            not self.class_soft_router_potential_enabled
            or class_soft_prior is None
            or target_labels is None
        ):
            return {}

        task_probs = class_soft_prior.get("task_probs", None)
        task_ids = class_soft_prior.get("task_ids", None)
        if task_probs is None or task_ids is None or int(task_probs.size(1)) <= 1:
            return {}

        task_count = int(task_probs.size(1))
        topk = min(max(1, int(self.class_soft_router_potential_topk)), task_count)
        selected_pos = torch.topk(task_probs, k=topk, dim=1, largest=True).indices
        selected_mask = torch.zeros_like(task_probs, dtype=torch.bool)
        selected_mask.scatter_(1, selected_pos, True)
        class_mask = self._class_soft_task_mask_to_class_mask(
            selected_mask,
            task_ids,
            base_outputs.size(1),
        )

        active_mask = class_soft_prior.get("active_mask", None)
        if active_mask is None:
            active_mask = torch.ones(base_outputs.size(0), device=base_outputs.device, dtype=torch.bool)
        else:
            active_mask = active_mask.to(device=base_outputs.device, dtype=torch.bool)

        target_labels = target_labels.to(device=base_outputs.device)
        target_task_ids = self._targets_to_task_ids(target_labels).clamp(min=0, max=task_count - 1)
        true_task_selected = selected_mask.gather(1, target_task_ids.view(-1, 1)).squeeze(1)

        base_score, base_pred = base_outputs.max(dim=1)
        base_correct = base_pred == target_labels

        selected_raw = base_outputs.masked_fill(~class_mask, -1e9)
        raw_candidate_score, raw_candidate_pred = selected_raw.max(dim=1)
        raw_candidate_correct = raw_candidate_pred == target_labels

        calibrated_outputs = self._build_class_soft_calibrated_outputs(base_outputs, task_ids, task_probs)
        selected_calibrated = calibrated_outputs.masked_fill(~class_mask, -1e9)
        calibrated_candidate_score, calibrated_candidate_pred = selected_calibrated.max(dim=1)
        calibrated_candidate_raw_score = base_outputs.gather(
            1,
            calibrated_candidate_pred.view(-1, 1),
        ).squeeze(1)
        base_calibrated_score = calibrated_outputs.gather(1, base_pred.view(-1, 1)).squeeze(1)
        calibrated_candidate_correct = calibrated_candidate_pred == target_labels

        active = active_mask
        base_wrong = ~base_correct
        raw_changed = active & (raw_candidate_pred != base_pred)
        calibrated_changed = active & (calibrated_candidate_pred != base_pred)

        metrics = {
            "class_soft_potential_enabled": 1.0,
            "class_soft_potential_topk": float(topk),
            "class_soft_potential_base_acc": float(base_correct.float().mean().item()),
            "class_soft_potential_task_hit": float(true_task_selected.float().mean().item()),
            "class_soft_potential_active_task_hit": float(
                true_task_selected[active].float().mean().item() if active.any().item() else 0.0
            ),
            "class_soft_potential_oracle_rescue": float(
                (base_wrong & true_task_selected & active).float().mean().item()
            ),
            "class_soft_potential_raw_candidate_acc": float(raw_candidate_correct.float().mean().item()),
            "class_soft_potential_raw_good": float(
                (raw_changed & base_wrong & raw_candidate_correct).float().mean().item()
            ),
            "class_soft_potential_raw_bad": float(
                (raw_changed & base_correct & (~raw_candidate_correct)).float().mean().item()
            ),
            "class_soft_potential_calib_candidate_acc": float(calibrated_candidate_correct.float().mean().item()),
            "class_soft_potential_calib_good": float(
                (calibrated_changed & base_wrong & calibrated_candidate_correct).float().mean().item()
            ),
            "class_soft_potential_calib_bad": float(
                (calibrated_changed & base_correct & (~calibrated_candidate_correct)).float().mean().item()
            ),
        }
        metrics["class_soft_potential_raw_net"] = (
            metrics["class_soft_potential_raw_good"] - metrics["class_soft_potential_raw_bad"]
        )
        metrics["class_soft_potential_calib_net"] = (
            metrics["class_soft_potential_calib_good"] - metrics["class_soft_potential_calib_bad"]
        )

        raw_gap = calibrated_candidate_raw_score - base_score
        calibrated_gap = calibrated_candidate_score - base_calibrated_score
        raw_tolerance = max(0.0, float(self.class_soft_router_potential_raw_tolerance))
        metrics["class_soft_potential_raw_tolerance"] = float(raw_tolerance)

        threshold_specs = [
            ("m050", -0.50),
            ("p000", 0.00),
            ("p025", 0.25),
            ("p050", 0.50),
            ("p075", 0.75),
            ("p100", 1.00),
        ]
        for label, threshold in threshold_specs:
            accept = (
                calibrated_changed
                & (raw_gap >= -raw_tolerance)
                & (calibrated_gap >= float(threshold))
            )
            good = accept & base_wrong & calibrated_candidate_correct
            bad = accept & base_correct & (~calibrated_candidate_correct)
            metrics[f"class_soft_potential_{label}_accept"] = float(accept.float().mean().item())
            metrics[f"class_soft_potential_{label}_good"] = float(good.float().mean().item())
            metrics[f"class_soft_potential_{label}_bad"] = float(bad.float().mean().item())
            metrics[f"class_soft_potential_{label}_net"] = float(
                (good.float().mean() - bad.float().mean()).item()
            )

        return metrics

    def _compute_logit_energy_adapter_prior(self, task_logits):
        if not self.uses_logit_energy_adapter_prior() or len(task_logits) <= 1:
            return None

        energies = []
        for logits in task_logits:
            energies.append(self._energy_from_task_logits(logits))

        raw_scores = torch.stack(energies, dim=1)
        scores = raw_scores
        stat_count = 0
        missing_count = 0
        if self.uses_normalized_energy_adapter_prior():
            normalized_scores = []
            for task_id, energy in enumerate(energies):
                stat = self.adapter_prior_energy_bank.get(int(task_id))
                if stat is None:
                    normalized_scores.append(energy)
                    missing_count += 1
                    continue
                mean = torch.as_tensor(stat["mean"], device=energy.device, dtype=energy.dtype)
                std = torch.as_tensor(stat["std"], device=energy.device, dtype=energy.dtype)
                norm_energy = (energy - mean) / torch.clamp(std, min=self.adapter_prior_energy_stat_eps)
                if self.adapter_prior_energy_clip > 0:
                    norm_energy = torch.clamp(
                        norm_energy,
                        min=-self.adapter_prior_energy_clip,
                        max=self.adapter_prior_energy_clip,
                    )
                normalized_scores.append(norm_energy)
                stat_count += 1
            scores = torch.stack(normalized_scores, dim=1)

        task_ids = list(range(len(task_logits)))
        adapter_prior = self._scores_to_adapter_prior(scores, task_ids)
        adapter_prior["raw_scores"] = raw_scores
        adapter_prior["energy_stat_count"] = stat_count
        adapter_prior["energy_missing_count"] = missing_count
        return adapter_prior

    def _logit_confidence(self, logits, metric=None):
        metric = self.shared_specific_conf_metric if metric is None else str(metric).lower()
        if metric in {"max_logit", "logit", "raw"}:
            return logits.max(dim=1).values

        probs = torch.softmax(logits, dim=1)
        if metric in {"margin", "prob_margin"}:
            topk = min(2, probs.size(1))
            top_probs = torch.topk(probs, k=topk, dim=1, largest=True).values
            if topk == 1:
                return top_probs[:, 0]
            return top_probs[:, 0] - top_probs[:, 1]
        if metric in {"entropy", "neg_entropy"}:
            entropy = -(probs * torch.log(torch.clamp(probs, min=self.router_eps))).sum(dim=1)
            return 1.0 - entropy / np.log(max(2, probs.size(1)))
        return probs.max(dim=1).values

    def _uses_shared_specific_residual(self):
        return self.shared_specific_fusion_mode in {
            "residual",
            "shared_residual",
            "add_residual",
            "specific_plus_residual",
            "residual_center",
            "residual_zscore",
            "calibrated_residual",
        }

    def _shared_specific_residual_logits(self, shared_logits):
        mode = self.shared_specific_fusion_mode
        norm = self.shared_specific_residual_norm
        if mode in {"residual_center", "calibrated_residual"}:
            norm = "slice_center"
        elif mode == "residual_zscore":
            norm = "slice_zscore"

        chunks = []
        for task_id in range(self._cur_task + 1):
            start_cls, end_cls = self._task_class_range(task_id)
            task_shared = shared_logits[:, start_cls:end_cls]
            if task_shared.numel() == 0:
                continue

            if norm in {"slice_zscore", "zscore", "std", "standardize"}:
                center = task_shared.mean(dim=1, keepdim=True)
                scale = task_shared.std(dim=1, keepdim=True, unbiased=False)
                task_shared = (task_shared - center) / torch.clamp(scale, min=self.router_eps)
            elif norm in {"slice_center", "center", "mean_center"}:
                task_shared = task_shared - task_shared.mean(dim=1, keepdim=True)
            elif norm in {"slice_max_center", "max_center"}:
                task_shared = task_shared - task_shared.max(dim=1, keepdim=True).values

            chunks.append(task_shared)

        if not chunks:
            return torch.zeros_like(shared_logits)

        residual = torch.cat(chunks, dim=1)
        temperature = max(float(self.shared_specific_residual_temperature), self.router_eps)
        if temperature != 1.0:
            residual = residual / temperature
        clip = float(self.shared_specific_residual_clip)
        if clip > 0.0:
            residual = torch.clamp(residual, min=-clip, max=clip)
        return residual

    def _apply_shared_specific_fusion(self, specific_logits, shared_logits, adapter_prior=None, target_labels=None):
        if not self.uses_shared_specific_fusion() or shared_logits is None:
            return specific_logits, None

        shared_logits = shared_logits[:, : specific_logits.size(1)]
        mode = self.shared_specific_fusion_mode
        residual_mode = self._uses_shared_specific_residual()
        gamma_max = max(0.0, min(1.0, float(self.shared_specific_gamma_max)))
        gamma_min = max(0.0, min(gamma_max, float(self.shared_specific_gamma_min)))

        shared_conf = self._logit_confidence(shared_logits)
        specific_conf = self._logit_confidence(specific_logits)
        prior_conf = None
        if adapter_prior is not None and "task_probs" in adapter_prior:
            prior_conf = adapter_prior["task_probs"].detach().max(dim=1).values

        if mode in {
            "fixed",
            "fixed_residual",
            "fixed_interp",
            "interpolate",
            "residual",
            "shared_residual",
            "add_residual",
            "specific_plus_residual",
            "residual_center",
            "residual_zscore",
            "calibrated_residual",
        }:
            gamma = torch.full(
                (specific_logits.size(0),),
                max(0.0, min(1.0, float(self.shared_specific_beta))),
                device=specific_logits.device,
                dtype=specific_logits.dtype,
            )
        else:
            temperature = max(float(self.shared_specific_temperature), self.router_eps)
            delta = (specific_conf - shared_conf - float(self.shared_specific_threshold)) / temperature
            gate = torch.sigmoid(delta)
            if self.shared_specific_gate_source in {"prior", "adapter_prior"} and prior_conf is not None:
                gate = prior_conf.to(device=gate.device, dtype=gate.dtype)
            elif self.shared_specific_gate_source in {"hybrid", "prior_conf", "conf_prior"} and prior_conf is not None:
                gate = gate * prior_conf.to(device=gate.device, dtype=gate.dtype)
            gamma = gamma_min + (gamma_max - gamma_min) * gate

        gamma = torch.clamp(gamma, min=0.0, max=1.0)
        if residual_mode:
            shared_residual = self._shared_specific_residual_logits(shared_logits)
            fused_logits = specific_logits + gamma.unsqueeze(1) * shared_residual
        else:
            fused_logits = shared_logits + gamma.unsqueeze(1) * (specific_logits - shared_logits)

        specific_pred = specific_logits.argmax(dim=1)
        shared_pred = shared_logits.argmax(dim=1)
        fused_pred = fused_logits.argmax(dim=1)
        meta = {
            "mode": "shared_specific_fusion",
            "topk": self._cur_task + 1,
            "num_seen_tasks": self._cur_task + 1,
            "avg_specific_forwards": float(self._cur_task + 1),
            "relative_specific_cost": 1.0,
            "shared_specific_beta": float(self.shared_specific_beta),
            "shared_specific_gamma_min_cfg": float(self.shared_specific_gamma_min),
            "shared_specific_gamma_max_cfg": float(self.shared_specific_gamma_max),
            "shared_specific_gamma_mean": float(gamma.detach().mean().item()),
            "shared_specific_gamma_min": float(gamma.detach().min().item()),
            "shared_specific_gamma_max": float(gamma.detach().max().item()),
            "shared_specific_shared_conf": float(shared_conf.detach().mean().item()),
            "shared_specific_specific_conf": float(specific_conf.detach().mean().item()),
            "shared_specific_prior_conf": float(prior_conf.detach().mean().item()) if prior_conf is not None else 0.0,
            "shared_specific_change_from_specific": float((fused_pred != specific_pred).float().mean().item()),
            "shared_specific_change_from_shared": float((fused_pred != shared_pred).float().mean().item()),
            "shared_specific_residual": 1.0 if residual_mode else 0.0,
            "mean_g0": float(prior_conf.detach().mean().item()) if prior_conf is not None else 0.0,
            "spec_mass": 1.0 if residual_mode else float(gamma.detach().mean().item()),
        }
        if target_labels is not None:
            target_labels = target_labels.to(fused_logits.device)
            meta["shared_specific_shared_acc"] = float((shared_pred == target_labels).float().mean().item())
            meta["shared_specific_specific_acc"] = float((specific_pred == target_labels).float().mean().item())
            meta["shared_specific_fused_acc"] = float((fused_pred == target_labels).float().mean().item())

        return fused_logits, meta

    def _interface_all_tasks(
        self,
        image,
        use_new=True,
        return_router_info=False,
        target_labels=None,
        target_task_ids=None,
    ):
        shared_logits = None
        if (self.uses_universal_fusion() or self.uses_shared_specific_fusion()) and self.shared_fc is not None:
            shared_logits = self.classify_shared(
                self.forward_shared_features(image, use_new=use_new)
            )

        use_energy_prior = self.uses_logit_energy_adapter_prior()
        adapter_prior = None if use_energy_prior else self._compute_adapter_prior(image, use_new=use_new)
        prior_pos = {}
        if adapter_prior is not None:
            prior_pos = {int(task_id): idx for idx, task_id in enumerate(adapter_prior["task_ids"])}
        class_soft_source = self.class_soft_router_score_source
        needs_class_soft_prototype = class_soft_source in {
            "prototype",
            "proto",
            "class",
            "class_proto",
            "shared",
            "hybrid",
            "prototype_functional",
            "proto_functional",
            "dalr",
            "likelihood_ratio",
            "likelihood-ratio",
            "lr_router",
            "feature_replay",
            "replay",
            "generative_replay",
            "replay_router",
            "learned_replay",
            "drift_feature_replay",
            "drift_replay",
            "grfr",
            "dagfr",
        }
        prototype_class_soft_prior = None
        if needs_class_soft_prototype:
            prototype_class_soft_prior = self._compute_class_soft_router_prior(
                image,
                use_new=use_new,
                target_task_ids=target_task_ids,
            )

        logits = []
        raw_task_logits = []
        feature_cache = {}
        specific_forward_count = 0
        use_tier_unique = (
            self.uses_tier_reuse()
            and bool(self.tier_reuse_unique_inference)
            and not self.uses_bounded_residual()
        )
        for task_id in range(self._cur_task + 1):
            if use_tier_unique:
                path_task_id = self.feature_path_task_id(task_id)
                adapter_id = self.active_adapter_id(task_id)
                cache_key = (int(path_task_id), int(adapter_id))
                if cache_key not in feature_cache:
                    feature_cache[cache_key] = self.encode_task_features_with_path(
                        image,
                        path_task_id=path_task_id,
                        adapter_id=adapter_id,
                        use_new=use_new,
                    )
                    specific_forward_count += 1
                image_features = feature_cache[cache_key]
            else:
                image_features = self.encode_task_features(image, task_id, use_new=use_new)
                specific_forward_count += 1
            task_logits = self.fc.forward_all(
                image_features,
                task_id,
                inc=self.increment,
                feature_dim=self.feature_dim,
            )
            if self.uses_universal_fusion() and shared_logits is not None:
                start_cls, end_cls = self._task_class_range(task_id)
                task_logits = task_logits + self.universal_fusion_beta * shared_logits[:, start_cls:end_cls]
            raw_task_logits.append(task_logits)
            task_logits = self._apply_logit_calibration(task_logits, task_id)
            if task_id in prior_pos:
                task_logits = task_logits + adapter_prior["bias"][:, prior_pos[task_id]].unsqueeze(1)
            logits.append(task_logits)

        if use_energy_prior:
            adapter_prior = self._compute_logit_energy_adapter_prior(raw_task_logits)
            if adapter_prior is not None:
                logits = [
                    self._apply_logit_calibration(task_logits, idx)
                    + adapter_prior["bias"][:, idx].unsqueeze(1)
                    for idx, task_logits in enumerate(raw_task_logits)
                ]

        base_outputs = torch.cat(logits, dim=1)
        class_soft_prior = self._compute_class_soft_router_prior_from_logits(
            raw_task_logits,
            prototype_prior=prototype_class_soft_prior,
            target_task_ids=target_task_ids,
        )
        pdr_meta = None
        class_soft_pos = {}
        if self.uses_pdr_router():
            outputs, pdr_meta = self._apply_pdr_outputs(logits, base_outputs, class_soft_prior)
        else:
            if class_soft_prior is not None:
                class_soft_pos = {int(task_id): idx for idx, task_id in enumerate(class_soft_prior["task_ids"])}
                logits = [
                    task_logits + class_soft_prior["bias"][:, class_soft_pos[task_id]].unsqueeze(1)
                    if task_id in class_soft_pos
                    else task_logits
                    for task_id, task_logits in enumerate(logits)
                ]
            outputs = torch.cat(logits, dim=1)
        if class_soft_prior is not None and not self.uses_pdr_router():
            class_soft_pos = {int(task_id): idx for idx, task_id in enumerate(class_soft_prior["task_ids"])}
        class_soft_rerank_meta = None
        if class_soft_prior is not None and not self.uses_pdr_router():
            outputs, class_soft_rerank_meta = self._apply_class_soft_router_rerank(outputs, class_soft_prior)
        fusion_meta = None
        outputs, fusion_meta = self._apply_shared_specific_fusion(
            outputs,
            shared_logits,
            adapter_prior=adapter_prior,
            target_labels=target_labels,
        )

        if not return_router_info:
            return outputs

        if fusion_meta is not None:
            if adapter_prior is not None:
                fusion_meta.update(
                    {
                        "adapter_prior_bank_size": len(adapter_prior["task_ids"]),
                        "adapter_prior_alpha_cfg": self.adapter_prior_alpha,
                        "adapter_prior_temperature": self.adapter_prior_temperature,
                        "adapter_prior_top_prob": float(
                            adapter_prior["task_probs"].detach().max(dim=1).values.mean().item()
                        ),
                        "adapter_prior_prob_margin": float(adapter_prior["margin"].detach().mean().item()),
                        "adapter_prior_score_margin": float(adapter_prior["score_margin"].detach().mean().item()),
                    }
                )
            return outputs, fusion_meta

        if adapter_prior is None:
            if class_soft_prior is not None or pdr_meta is not None:
                active_for_meta = None
                if class_soft_prior is not None:
                    active_for_meta = class_soft_prior.get("active_mask", None)
                elif pdr_meta is not None:
                    active_for_meta = pdr_meta.get("active_mask", None)
                if class_soft_prior is None:
                    task_count = max(1, self._cur_task + 1)
                    zero = torch.tensor(0.0, device=outputs.device)
                    one = torch.tensor(1.0, device=outputs.device)
                    class_soft_prior = {
                        "task_ids": list(range(task_count)),
                        "fallback_rate": torch.tensor(0.0, device=outputs.device),
                        "margin": zero.expand(outputs.size(0)),
                        "entropy_norm": zero.expand(outputs.size(0)),
                        "alpha": 0.0,
                        "temperature": float(self.class_soft_router_temperature),
                        "floor": float(self.class_soft_router_floor),
                        "bias_clip": float(self.class_soft_router_bias_clip),
                        "adaptive_gate": False,
                        "adaptive_gate_margin": 0.0,
                        "gate_threshold": 0.0,
                        "selector_topk": 0.0,
                        "selector_penalty": 0.0,
                        "task_probs": pdr_meta["task_probs"] if pdr_meta is not None else one.view(1, 1),
                        "score_margin": zero.expand(outputs.size(0)),
                        "scores": torch.zeros(outputs.size(0), task_count, device=outputs.device),
                        "bias": torch.zeros(outputs.size(0), task_count, device=outputs.device),
                        "gate_min": one.expand(outputs.size(0)),
                        "gate_mean": one.expand(outputs.size(0)),
                        "active_rate": active_for_meta.float().mean() if active_for_meta is not None else one,
                        "active_mask": active_for_meta
                        if active_for_meta is not None
                        else torch.ones(outputs.size(0), device=outputs.device, dtype=torch.bool),
                    }
                router_meta = {
                    "mode": "class_soft_router",
                    "topk": self._cur_task + 1,
                    "num_seen_tasks": self._cur_task + 1,
                    "fallback_rate": float(class_soft_prior["fallback_rate"].detach().item()),
                    "avg_specific_forwards": float(specific_forward_count),
                    "relative_specific_cost": float(specific_forward_count / max(1, self._cur_task + 1)),
                    "mean_margin": float(class_soft_prior["margin"].detach().mean().item()),
                    "mean_entropy": float(class_soft_prior["entropy_norm"].detach().mean().item()),
                    "class_soft_router_tasks": float(len(class_soft_prior["task_ids"])),
                    "class_soft_router_alpha": float(class_soft_prior["alpha"]),
                    "class_soft_router_temperature": float(class_soft_prior["temperature"]),
                    "class_soft_router_floor": float(class_soft_prior["floor"]),
                    "class_soft_router_bias_clip": float(class_soft_prior["bias_clip"]),
                    "class_soft_router_adaptive_gate": float(1.0 if class_soft_prior["adaptive_gate"] else 0.0),
                    "class_soft_router_adaptive_margin": float(class_soft_prior["adaptive_gate_margin"]),
                    "class_soft_router_gate_threshold": float(class_soft_prior["gate_threshold"]),
                    "class_soft_router_selector_topk": float(class_soft_prior["selector_topk"]),
                    "class_soft_router_selector_penalty": float(class_soft_prior["selector_penalty"]),
                    "class_soft_router_top_prob": float(
                        class_soft_prior["task_probs"].detach().max(dim=1).values.mean().item()
                    ),
                    "class_soft_router_prob_margin": float(class_soft_prior["margin"].detach().mean().item()),
                    "class_soft_router_score_margin": float(class_soft_prior["score_margin"].detach().mean().item()),
                    "class_soft_router_score_std": float(
                        class_soft_prior["scores"].detach().std(dim=1, unbiased=False).mean().item()
                    ),
                    "class_soft_router_bias_abs": float(class_soft_prior["bias"].detach().abs().mean().item()),
                    "class_soft_router_bias_min": float(class_soft_prior["bias"].detach().min().item()),
                    "class_soft_router_bias_max": float(class_soft_prior["bias"].detach().max().item()),
                    "class_soft_router_gate_min": float(class_soft_prior["gate_min"].detach().mean().item()),
                    "class_soft_router_gate_mean": float(class_soft_prior["gate_mean"].detach().mean().item()),
                    "class_soft_router_active_rate": float(class_soft_prior["active_rate"].detach().item()),
                    "class_soft_router_pred_change_rate": float(
                        (outputs.argmax(dim=1) != base_outputs.argmax(dim=1)).float().mean().item()
                    ),
                }
                router_meta.update(
                    self._compute_class_soft_router_potential(
                        base_outputs,
                        class_soft_prior,
                        target_labels,
                    )
                )
                if pdr_meta is not None:
                    router_meta.update(
                        {
                            "pdr_enabled": float(pdr_meta.get("enabled", 0.0)),
                            "pdr_prior_floor": float(pdr_meta.get("prior_floor", 0.0)),
                            "pdr_within_task_temperature": float(
                                pdr_meta.get("within_temperature", 0.0)
                            ),
                            "pdr_safe_fallback": float(pdr_meta.get("safe_fallback", 0.0)),
                            "pdr_top_prob": float(
                                pdr_meta.get("top_prob", torch.zeros(1, device=outputs.device))
                                .detach()
                                .mean()
                                .item()
                            ),
                            "pdr_entropy": float(
                                pdr_meta.get("entropy_norm", torch.zeros(1, device=outputs.device))
                                .detach()
                                .mean()
                                .item()
                            ),
                        }
                    )
                if class_soft_rerank_meta is not None:
                    accept_mask = class_soft_rerank_meta.get("accept_mask", None)
                    active_mask = class_soft_rerank_meta.get("active_mask", None)
                    router_meta.update(
                        {
                            "class_soft_router_rerank_topk": float(class_soft_rerank_meta.get("topk", 0.0)),
                            "class_soft_router_rerank_penalty": float(
                                class_soft_rerank_meta.get("penalty", 0.0)
                            ),
                            "class_soft_router_rerank_bonus": float(class_soft_rerank_meta.get("bonus", 0.0)),
                            "class_soft_router_rerank_margin": float(
                                class_soft_rerank_meta.get("margin", 0.0)
                            ),
                            "class_soft_router_rerank_prior_weight": float(
                                class_soft_rerank_meta.get("prior_weight", 0.0)
                            ),
                            "class_soft_router_rerank_fusion_weight": float(
                                class_soft_rerank_meta.get("fusion_weight", 0.0)
                            ),
                            "class_soft_router_rerank_active_rate": float(
                                active_mask.float().mean().item() if active_mask is not None else 0.0
                            ),
                            "class_soft_router_rerank_accept_rate": float(
                                accept_mask.float().mean().item() if accept_mask is not None else 0.0
                            ),
                        }
                    )
                if target_task_ids is not None:
                    hit1 = class_soft_prior.get("hit_at_1", None)
                    hit2 = class_soft_prior.get("hit_at_2", None)
                    hit3 = class_soft_prior.get("hit_at_3", None)
                    if hit1 is not None and hit2 is not None and hit3 is not None:
                        router_meta["hit_at_1"] = float(hit1.mean().item())
                        router_meta["hit_at_2"] = float(hit2.mean().item())
                        router_meta["hit_at_3"] = float(hit3.mean().item())
                        router_meta["hit_rate"] = float(hit3.mean().item())
                        router_meta["missed_true_task_rate"] = float((1.0 - hit3).mean().item())
                        active_mask = class_soft_prior.get("active_mask", None)
                        if active_mask is not None and active_mask.any().item():
                            router_meta["class_soft_router_active_hit_at_3"] = float(
                                hit3[active_mask].mean().item()
                            )
                        selector_mask = class_soft_prior.get("selector_mask", None)
                        if selector_mask is None and class_soft_rerank_meta is not None:
                            selector_mask = class_soft_rerank_meta.get("selected_mask", None)
                        if selector_mask is not None:
                            selector_hit = selector_mask.gather(
                                1,
                                target_task_ids.to(selector_mask.device).view(-1, 1),
                            ).squeeze(1)
                            router_meta["class_soft_router_selector_hit"] = float(
                                selector_hit.float().mean().item()
                            )
                            if active_mask is not None and active_mask.any().item():
                                router_meta["class_soft_router_active_selector_hit"] = float(
                                    selector_hit[active_mask].float().mean().item()
                                )
                if target_labels is not None:
                    target_labels = target_labels.to(outputs.device)
                    final_pred = outputs.argmax(dim=1)
                    base_pred = base_outputs.argmax(dim=1)
                    router_meta["class_soft_router_base_acc"] = float(
                        (base_pred == target_labels).float().mean().item()
                    )
                    router_meta["class_soft_router_acc"] = float((final_pred == target_labels).float().mean().item())
                    if class_soft_rerank_meta is not None:
                        changed = final_pred != base_pred
                        base_correct = base_pred == target_labels
                        final_correct = final_pred == target_labels
                        router_meta["class_soft_router_rerank_changed_to_correct"] = float(
                            (changed & final_correct & (~base_correct)).float().mean().item()
                        )
                        router_meta["class_soft_router_rerank_changed_to_wrong"] = float(
                            (changed & base_correct & (~final_correct)).float().mean().item()
                        )
                    active_mask = class_soft_prior.get("active_mask", None)
                    if active_mask is not None and active_mask.any().item():
                        router_meta["class_soft_router_active_acc"] = float(
                            (final_pred[active_mask] == target_labels[active_mask]).float().mean().item()
                        )
                return outputs, router_meta
            if self.uses_logit_calibration():
                return outputs, {
                    "mode": "all_logit_calib",
                    "topk": self._cur_task + 1,
                    "num_seen_tasks": self._cur_task + 1,
                    "logit_calib_tasks": len(self.logit_calib_stats),
                    "logit_calib_drift_beta": float(self.logit_calib_drift_beta),
                    "logit_calib_enabled": 1.0,
                }
            if self.uses_tier_reuse():
                return outputs, {
                    "mode": "tier_reuse_all",
                    "topk": self._cur_task + 1,
                    "num_seen_tasks": self._cur_task + 1,
                    "avg_specific_forwards": float(specific_forward_count),
                    "relative_specific_cost": float(specific_forward_count / max(1, self._cur_task + 1)),
                    "tier_unique_paths": float(len(feature_cache) if use_tier_unique else self._cur_task + 1),
                }
            return outputs, {"mode": "all", "topk": self._cur_task + 1, "num_seen_tasks": self._cur_task + 1}

        return outputs, {
            "mode": "all_adapter_prior",
            "topk": self._cur_task + 1,
            "num_seen_tasks": self._cur_task + 1,
            "adapter_prior_bank_size": len(adapter_prior["task_ids"]),
            "adapter_prior_alpha_cfg": self.adapter_prior_alpha,
            "adapter_prior_temperature": self.adapter_prior_temperature,
            "adapter_prior_entropy_gate_cfg": float(self.adapter_prior_entropy_gate),
            "adapter_prior_center_log_prior_cfg": float(self.adapter_prior_center_log_prior),
            "adapter_prior_mode_topk": float(adapter_prior["prior_topk"]),
            "adapter_prior_penalty_fraction": float(adapter_prior["penalty_fraction"].detach().mean().item()),
            "adapter_prior_alpha_mean": float(adapter_prior["alpha"].detach().mean().item()),
            "adapter_prior_alpha_max": float(adapter_prior["alpha"].detach().max().item()),
            "adapter_prior_top_prob": float(adapter_prior["task_probs"].detach().max(dim=1).values.mean().item()),
            "adapter_prior_uniform_gap": float(
                adapter_prior["task_probs"].detach().max(dim=1).values.mean().item()
                - (1.0 / max(1, len(adapter_prior["task_ids"])))
            ),
            "adapter_prior_bias_abs": float(adapter_prior["bias"].detach().abs().mean().item()),
            "adapter_prior_bias_min": float(adapter_prior["bias"].detach().min().item()),
            "adapter_prior_bias_max": float(adapter_prior["bias"].detach().max().item()),
            "adapter_prior_soft_gate_floor": float(adapter_prior.get("soft_gate_floor", 0.0)),
            "adapter_prior_soft_gate_alpha": float(adapter_prior.get("soft_gate_alpha", 0.0)),
            "adapter_prior_soft_gate_min": float(
                adapter_prior.get("soft_gate_min", torch.ones_like(adapter_prior["margin"]))
                .detach()
                .mean()
                .item()
            ),
            "adapter_prior_soft_gate_mean": float(
                adapter_prior.get("soft_gate_mean", torch.ones_like(adapter_prior["margin"]))
                .detach()
                .mean()
                .item()
            ),
            "adapter_prior_prob_margin": float(adapter_prior["margin"].detach().mean().item()),
            "adapter_prior_score_margin": float(adapter_prior["score_margin"].detach().mean().item()),
            "adapter_prior_score_std": float(adapter_prior["scores"].detach().std(dim=1, unbiased=False).mean().item()),
            "adapter_prior_score_mean": float(adapter_prior["scores"].detach().mean().item()),
            "adapter_prior_raw_score_std": float(
                adapter_prior.get("raw_scores", adapter_prior["scores"]).detach().std(dim=1, unbiased=False).mean().item()
            ),
            "adapter_prior_raw_score_mean": float(
                adapter_prior.get("raw_scores", adapter_prior["scores"]).detach().mean().item()
            ),
            "adapter_prior_energy_stat_count": float(adapter_prior.get("energy_stat_count", 0)),
            "adapter_prior_energy_missing_count": float(adapter_prior.get("energy_missing_count", 0)),
            "avg_specific_forwards": float(specific_forward_count),
            "relative_specific_cost": float(specific_forward_count / max(1, self._cur_task + 1)),
            "mean_margin": float(adapter_prior["margin"].detach().mean().item()),
            "mean_entropy": float(adapter_prior["entropy_norm"].detach().mean().item()),
            "spec_mass": float(adapter_prior["alpha"].detach().mean().item()),
            "mean_g0": float(adapter_prior["task_probs"].detach().max(dim=1).values.mean().item()),
        }

    def interface_adapter_prior_router(self, image, use_new=True, target_task_ids=None, target_labels=None):
        shared_logits = None
        if self.uses_universal_fusion() and self.shared_fc is not None:
            shared_logits = self.classify_shared(
                self.forward_shared_features(image, use_new=use_new)
            )

        use_energy_prior = self.uses_logit_energy_adapter_prior()
        adapter_prior = None if use_energy_prior else self._compute_adapter_prior(image, use_new=use_new)
        prior_pos = {}
        if adapter_prior is not None:
            prior_pos = {int(task_id): idx for idx, task_id in enumerate(adapter_prior["task_ids"])}

        calibrated_logits = []
        raw_task_logits = []
        raw_calibrated_logits = []
        for task_id in range(self._cur_task + 1):
            image_features = self.encode_task_features(image, task_id, use_new=use_new)
            task_logits = self.fc.forward_all(
                image_features,
                task_id,
                inc=self.increment,
                feature_dim=self.feature_dim,
            )
            if shared_logits is not None:
                start_cls, end_cls = self._task_class_range(task_id)
                task_logits = task_logits + self.universal_fusion_beta * shared_logits[:, start_cls:end_cls]
            raw_task_logits.append(task_logits)
            raw_calibrated = self._apply_logit_calibration(task_logits, task_id)
            raw_calibrated_logits.append(raw_calibrated)
            if task_id in prior_pos:
                raw_calibrated = raw_calibrated + adapter_prior["bias"][:, prior_pos[task_id]].unsqueeze(1)
            calibrated_logits.append(raw_calibrated)

        if use_energy_prior:
            adapter_prior = self._compute_logit_energy_adapter_prior(raw_task_logits)
            if adapter_prior is not None:
                calibrated_logits = [
                    self._apply_logit_calibration(task_logits, idx)
                    + adapter_prior["bias"][:, idx].unsqueeze(1)
                    for idx, task_logits in enumerate(raw_task_logits)
                ]
                raw_calibrated_logits = [
                    self._apply_logit_calibration(task_logits, idx)
                    for idx, task_logits in enumerate(raw_task_logits)
                ]

        all_prior_logits = torch.cat(calibrated_logits, dim=1)
        if adapter_prior is None or len(adapter_prior["task_ids"]) <= 1:
            return all_prior_logits, {
                "mode": "all",
                "topk": self._cur_task + 1,
                "num_seen_tasks": self._cur_task + 1,
            }

        task_ids = [int(task_id) for task_id in adapter_prior["task_ids"]]
        task_id_tensor = torch.as_tensor(task_ids, device=image.device, dtype=torch.long)
        num_tasks = len(task_ids)
        mode = self.adapter_prior_router_mode
        requested_topk = max(1, int(self.adapter_prior_router_topk))
        if "top3" in mode:
            requested_topk = max(requested_topk, 3)
        elif "top2" in mode or "fusion" in mode:
            requested_topk = max(requested_topk, 2)
        topk = min(requested_topk, num_tasks)

        score_tensor = adapter_prior["scores"]
        topk_pos = torch.topk(score_tensor, k=topk, dim=1, largest=True).indices
        selected_mask = torch.zeros_like(score_tensor, dtype=torch.bool)
        selected_mask.scatter_(1, topk_pos, True)
        selected_task_ids = task_id_tensor[topk_pos]

        if self.adapter_prior_router_margin_type in {"score", "raw_score", "energy"}:
            margin_values = adapter_prior["score_margin"]
        else:
            margin_values = adapter_prior["margin"]
        fallback_enabled = "fallback" in mode
        if fallback_enabled and self.adapter_prior_router_margin > 0.0:
            fallback_mask = margin_values < float(self.adapter_prior_router_margin)
        else:
            fallback_mask = torch.zeros(image.size(0), device=image.device, dtype=torch.bool)

        if mode in {"all", "all_prior", "prior_only"}:
            routed_logits = all_prior_logits
            selected_mask = torch.ones_like(score_tensor, dtype=torch.bool)
            fallback_mask = torch.ones(image.size(0), device=image.device, dtype=torch.bool)
            topk = num_tasks
        else:
            routed_logits = torch.full_like(all_prior_logits, -1e9)
            weighted_mode = any(token in mode for token in ("weighted", "soft", "fusion"))
            log_weights = None
            if weighted_mode and self.adapter_prior_router_use_log_weights:
                temperature = max(float(self.adapter_prior_router_temperature), self.router_eps)
                masked_scores = score_tensor.masked_fill(~selected_mask, -1e9)
                weights = torch.softmax(masked_scores / temperature, dim=1)
                log_weights = torch.log(torch.clamp(weights, min=self.router_eps))

            for pos, task_id in enumerate(task_ids):
                active = selected_mask[:, pos] & ~fallback_mask
                if not active.any().item():
                    continue
                start_cls, end_cls = self._task_class_range(task_id)
                task_logits = calibrated_logits[task_id]
                if log_weights is not None:
                    task_logits = task_logits + log_weights[:, pos].view(-1, 1)
                routed_logits[active, start_cls:end_cls] = task_logits[active]

            if fallback_mask.any().item():
                if self.adapter_prior_router_fallback in {"raw", "all_raw", "calibrated"}:
                    fallback_logits = torch.cat(raw_calibrated_logits, dim=1)
                else:
                    fallback_logits = all_prior_logits
                routed_logits[fallback_mask] = fallback_logits[fallback_mask]

        task_probs = adapter_prior["task_probs"]
        entropy = -(task_probs * torch.log(torch.clamp(task_probs, min=self.router_eps))).sum(dim=1)
        selected_forwards = (
            (~fallback_mask).float() * float(topk) + fallback_mask.float() * float(num_tasks)
        ).mean()
        router_meta = {
            "mode": "adapter_prior_router",
            "topk": float(topk),
            "num_seen_tasks": float(self._cur_task + 1),
            "adapter_prior_bank_size": float(num_tasks),
            "adapter_prior_router_topk": float(topk),
            "adapter_prior_router_margin": float(self.adapter_prior_router_margin),
            "adapter_prior_router_margin_type_score": float(
                self.adapter_prior_router_margin_type in {"score", "raw_score", "energy"}
            ),
            "adapter_prior_router_fallback_rate": float(fallback_mask.float().mean().item()),
            "adapter_prior_router_selected_forwards": float(selected_forwards.item()),
            "adapter_prior_router_top_prob": float(task_probs.detach().max(dim=1).values.mean().item()),
            "adapter_prior_router_score_std": float(score_tensor.detach().std(dim=1, unbiased=False).mean().item()),
            "adapter_prior_router_raw_score_std": float(
                adapter_prior.get("raw_scores", score_tensor).detach().std(dim=1, unbiased=False).mean().item()
            ),
            "adapter_prior_router_all_prior_acc": 0.0,
            "adapter_prior_router_acc": 0.0,
            "adapter_prior_router_pred_change_rate": 0.0,
            "adapter_prior_router_task_change_rate": 0.0,
            "adapter_prior_router_all_winner_selected": 0.0,
            "adapter_prior_router_nonfallback_pred_change": 0.0,
            "fallback_rate": float(fallback_mask.float().mean().item()),
            "avg_specific_forwards": float(selected_forwards.item()),
            "relative_specific_cost": float(selected_forwards.item() / max(1, num_tasks)),
            "mean_margin": float(margin_values.detach().mean().item()),
            "mean_entropy": float(entropy.detach().mean().item()),
            "student_blend": 0.0,
            "rematch_enabled": 0.0,
        }
        all_prior_preds = all_prior_logits.argmax(dim=1)
        routed_preds = routed_logits.argmax(dim=1)
        all_prior_task_preds = self._targets_to_task_ids(all_prior_preds)
        routed_task_preds = self._targets_to_task_ids(routed_preds)
        all_winner_selected = (selected_task_ids == all_prior_task_preds.unsqueeze(1)).any(dim=1)
        pred_changed = routed_preds != all_prior_preds
        task_changed = routed_task_preds != all_prior_task_preds
        router_meta["adapter_prior_router_pred_change_rate"] = float(pred_changed.float().mean().item())
        router_meta["adapter_prior_router_task_change_rate"] = float(task_changed.float().mean().item())
        router_meta["adapter_prior_router_all_winner_selected"] = float(
            (all_winner_selected | fallback_mask).float().mean().item()
        )
        nonfallback_mask = ~fallback_mask
        if nonfallback_mask.any().item():
            router_meta["adapter_prior_router_nonfallback_pred_change"] = float(
                pred_changed[nonfallback_mask].float().mean().item()
            )
        if target_task_ids is not None:
            target_task_ids = target_task_ids.to(image.device)
            selected_hit = (selected_task_ids == target_task_ids.unsqueeze(1)).any(dim=1)
            final_hit = selected_hit | fallback_mask
            router_meta["hit_rate"] = float(selected_hit.float().mean().item())
            router_meta["adapter_prior_router_final_hit"] = float(final_hit.float().mean().item())
        if target_labels is not None:
            target_labels = target_labels.to(image.device)
            router_meta["adapter_prior_router_all_prior_acc"] = float(
                (all_prior_preds == target_labels).float().mean().item()
            )
            router_meta["adapter_prior_router_acc"] = float(
                (routed_preds == target_labels).float().mean().item()
            )

        return routed_logits, router_meta

    def _task_score_from_logits(self, task_logits, score_mode, energy_kind=None):
        if score_mode in {"confidence", "max_prob", "prob"}:
            return torch.softmax(task_logits, dim=1).max(dim=1).values
        if score_mode in {"margin", "prob_margin"}:
            probs = torch.softmax(task_logits, dim=1)
            top_values = torch.topk(probs, k=min(2, probs.size(1)), dim=1, largest=True).values
            return top_values[:, 0] - top_values[:, 1] if probs.size(1) > 1 else top_values[:, 0]
        if score_mode in {"max_logit", "logit", "max"}:
            return task_logits.max(dim=1).values
        if score_mode in {"neg_entropy", "entropy"}:
            probs = torch.softmax(task_logits, dim=1)
            return (probs * torch.log(torch.clamp(probs, min=self.router_eps))).sum(dim=1)
        return self._energy_from_logits(task_logits, energy_kind or self.shadow_group_energy)

    def _shadow_dynamic_group_count(self, num_tasks):
        if self.shadow_group_num_groups > 0:
            return max(1, min(int(self.shadow_group_num_groups), num_tasks))
        max_group_size = max(1, int(self.shadow_group_max_group_size))
        return max(1, min(num_tasks, int(np.ceil(float(num_tasks) / float(max_group_size)))))

    def _adapter_delta_fingerprint(self, task_id, adapter_id=None):
        parts = []
        adapter_id = int(task_id if adapter_id is None else adapter_id)
        for layer_idx, block_idx in enumerate(getattr(self.image_encoder, "specific_pos", [])):
            attn = self.image_encoder.blocks[block_idx].attn
            block_weight = self.image_encoder.block_weights[int(task_id)][layer_idx].detach()
            for proj_idx, modules in enumerate([attn.lora_q, attn.lora_k, attn.lora_v]):
                if modules is None:
                    continue
                module = modules[adapter_id]
                delta = module.lora_B.weight.detach() @ module.lora_A.weight.detach()
                delta = delta * block_weight[proj_idx]
                parts.append(delta.flatten().float().cpu())
        if not parts:
            return torch.zeros(1)
        return torch.cat(parts, dim=0)

    @torch.no_grad()
    def rebuild_shadow_groups(self):
        if not self.uses_shadow_grouping():
            self.shadow_group_task_to_group = list(range(self._cur_task + 1))
            self.shadow_group_groups = [[task_id] for task_id in range(self._cur_task + 1)]
            self.shadow_group_similarity = None
            return

        num_tasks = self._cur_task + 1
        num_groups = self._shadow_dynamic_group_count(num_tasks)
        if num_groups >= num_tasks:
            self.shadow_group_task_to_group = list(range(num_tasks))
            self.shadow_group_groups = [[task_id] for task_id in range(num_tasks)]
            self.shadow_group_similarity = torch.eye(num_tasks)
            return

        fingerprints = torch.stack([self._adapter_delta_fingerprint(task_id) for task_id in range(num_tasks)], dim=0)
        fingerprints = F.normalize(fingerprints, p=2, dim=1)
        similarity = fingerprints @ fingerprints.T

        norms = fingerprints.norm(p=2, dim=1)
        dominant = [int(norms.argmax().item())]
        while len(dominant) < num_groups:
            selected = torch.tensor(dominant, dtype=torch.long)
            max_sim = similarity[:, selected].max(dim=1).values
            max_sim[selected] = 1e9
            dominant.append(int(max_sim.argmin().item()))

        task_to_group = [0 for _ in range(num_tasks)]
        groups = [[] for _ in range(num_groups)]
        for group_idx, task_id in enumerate(dominant):
            task_to_group[task_id] = group_idx
            groups[group_idx].append(task_id)

        dominant_tensor = torch.tensor(dominant, dtype=torch.long)
        for task_id in range(num_tasks):
            if task_id in dominant:
                continue
            group_idx = int(similarity[task_id, dominant_tensor].argmax().item())
            task_to_group[task_id] = group_idx
            groups[group_idx].append(task_id)

        self.shadow_group_task_to_group = task_to_group
        self.shadow_group_groups = [sorted(group) for group in groups if group]
        compact = {}
        for new_idx, group in enumerate(self.shadow_group_groups):
            for task_id in group:
                compact[int(task_id)] = int(new_idx)
        self.shadow_group_task_to_group = [compact[task_id] for task_id in range(num_tasks)]
        self.shadow_group_similarity = similarity

        sim_values = []
        for group in self.shadow_group_groups:
            if len(group) <= 1:
                continue
            idx = torch.tensor(group, dtype=torch.long)
            local = similarity.index_select(0, idx).index_select(1, idx)
            mask = ~torch.eye(len(group), dtype=torch.bool)
            if mask.any():
                sim_values.append(local[mask].mean())
        mean_intra = float(torch.stack(sim_values).mean().item()) if sim_values else 1.0
        logging.info(
            "[cllora_hybrid][shadow_group] tasks=%d groups=%d map=%s groups=%s intra_sim=%.4f metric=%s",
            num_tasks,
            len(self.shadow_group_groups),
            self.shadow_group_task_to_group,
            self.shadow_group_groups,
            mean_intra,
            self.shadow_group_metric,
        )

    def interface_shadow_group(self, image, use_new=True, target_task_ids=None, target_labels=None):
        num_tasks = self._cur_task + 1
        if num_tasks <= 1:
            outputs = self._interface_all_tasks(image, use_new=use_new)
            return outputs, {"mode": "all", "topk": num_tasks, "num_seen_tasks": num_tasks}

        if len(self.shadow_group_task_to_group) < num_tasks:
            self.rebuild_shadow_groups()

        task_logits = []
        task_scores = []
        for task_id in range(num_tasks):
            image_features = self.encode_task_features(image, task_id, use_new=use_new)
            logits = self.fc.forward_all(
                image_features,
                task_id,
                inc=self.increment,
                feature_dim=self.feature_dim,
            )
            task_logits.append(logits)
            task_scores.append(self._task_score_from_logits(logits, self.shadow_group_score, self.shadow_group_energy))

        score_tensor = torch.stack(task_scores, dim=1)
        num_groups = max(1, max(self.shadow_group_task_to_group[:num_tasks]) + 1)
        group_scores = torch.full(
            (image.size(0), num_groups),
            -1e9,
            device=image.device,
            dtype=score_tensor.dtype,
        )
        group_masks = []
        for group_idx in range(num_groups):
            task_ids = [
                task_id
                for task_id in range(num_tasks)
                if self.shadow_group_task_to_group[task_id] == group_idx
            ]
            group_masks.append(task_ids)
            if task_ids:
                group_scores[:, group_idx] = score_tensor[:, task_ids].max(dim=1).values

        topk = max(1, min(int(self.shadow_group_topk), num_groups))
        top_group_pos = torch.topk(group_scores, k=topk, dim=1, largest=True).indices
        selected_group_mask = torch.zeros_like(group_scores, dtype=torch.bool)
        selected_group_mask.scatter_(1, top_group_pos, True)
        group_probs = torch.softmax(group_scores / max(self.shadow_group_temperature, self.router_eps), dim=1)

        adjusted_logits = []
        for task_id, logits in enumerate(task_logits):
            group_idx = self.shadow_group_task_to_group[task_id]
            selected = selected_group_mask[:, group_idx]
            if self.shadow_group_mode in {"mask", "hard", "topk"}:
                adjusted = logits.masked_fill(~selected.view(-1, 1), -1e9)
            elif self.shadow_group_mode in {"log_prior", "prior", "soft"}:
                bias = self.shadow_group_alpha * torch.log(
                    torch.clamp(group_probs[:, group_idx], min=self.router_eps)
                )
                adjusted = logits + bias.view(-1, 1)
            else:
                penalty = -self.shadow_group_alpha * (~selected).to(dtype=logits.dtype)
                adjusted = logits + penalty.view(-1, 1)
            adjusted_logits.append(adjusted)

        outputs = torch.cat(adjusted_logits, dim=1)
        top_probs = torch.topk(group_probs, k=min(2, num_groups), dim=1, largest=True).values
        margin = top_probs[:, 0] - top_probs[:, 1] if num_groups > 1 else torch.ones_like(top_probs[:, 0])
        entropy = -(group_probs * torch.log(torch.clamp(group_probs, min=self.router_eps))).sum(dim=1)
        router_meta = {
            "mode": "shadow_group",
            "topk": int(topk),
            "num_seen_tasks": int(num_tasks),
            "shadow_groups": float(num_groups),
            "shadow_alpha": float(self.shadow_group_alpha),
            "shadow_group_score_std": float(group_scores.detach().std(dim=1, unbiased=False).mean().item()),
            "mean_margin": float(margin.detach().mean().item()),
            "mean_entropy": float(entropy.detach().mean().item()),
            "avg_specific_forwards": float(num_tasks),
            "relative_specific_cost": 1.0,
        }
        if target_task_ids is not None:
            target_task_ids = target_task_ids.to(image.device)
            target_groups = torch.tensor(
                [self.shadow_group_task_to_group[int(task_id)] for task_id in target_task_ids.detach().cpu().tolist()],
                device=image.device,
                dtype=torch.long,
            )
            router_meta["hit_rate"] = float(
                selected_group_mask.gather(1, target_groups.view(-1, 1)).float().mean().item()
            )
        if target_labels is not None:
            target_labels = target_labels.to(image.device)
            router_meta["shadow_group_acc"] = float((outputs.argmax(dim=1) == target_labels).float().mean().item())

        return outputs, router_meta

    def _compute_shared_router_scores(self, image, use_new=True):
        task_ids = sorted(task_id for task_id in self.shared_router_bank.keys() if task_id <= self._cur_task)
        if len(task_ids) <= 1:
            return None

        shared_features = self.forward_shared_features(image, use_new=use_new)
        means = torch.stack([self.shared_router_bank[task_id]["mean"] for task_id in task_ids], dim=0).to(
            device=shared_features.device,
            dtype=shared_features.dtype,
        )

        if self.shared_router_metric == "mahalanobis":
            vars_ = torch.stack([self.shared_router_bank[task_id]["var"] for task_id in task_ids], dim=0).to(
                device=shared_features.device,
                dtype=shared_features.dtype,
            )
            diff = shared_features.unsqueeze(1) - means.unsqueeze(0)
            scores = -(diff.pow(2) / torch.clamp(vars_.unsqueeze(0), min=self.router_eps)).sum(dim=-1)
        else:
            scores = F.normalize(shared_features, p=2, dim=1) @ F.normalize(means, p=2, dim=1).T

        temperature = max(float(self.shared_router_temperature), self.router_eps)
        task_probs = torch.softmax(scores / temperature, dim=1)
        top_probs = torch.topk(task_probs, k=min(2, len(task_ids)), dim=1, largest=True).values
        top_scores = torch.topk(scores, k=min(2, len(task_ids)), dim=1, largest=True).values
        if len(task_ids) > 1:
            prob_margin = top_probs[:, 0] - top_probs[:, 1]
            score_margin = top_scores[:, 0] - top_scores[:, 1]
        else:
            prob_margin = torch.ones(scores.size(0), device=scores.device, dtype=task_probs.dtype)
            score_margin = torch.ones(scores.size(0), device=scores.device, dtype=scores.dtype)

        return {
            "task_ids": task_ids,
            "scores": scores,
            "task_probs": task_probs,
            "margin": prob_margin,
            "score_margin": score_margin,
        }

    def interface_shared_router(self, image, use_new=True, target_task_ids=None, target_labels=None):
        route = self._compute_shared_router_scores(image, use_new=use_new)
        if route is None:
            outputs = self._interface_all_tasks(image, use_new=use_new)
            return outputs, {
                "mode": "all",
                "topk": self._cur_task + 1,
                "num_seen_tasks": self._cur_task + 1,
            }

        task_ids = [int(task_id) for task_id in route["task_ids"]]
        task_id_tensor = torch.as_tensor(task_ids, device=image.device, dtype=torch.long)
        num_tasks = len(task_ids)
        mode = self.shared_router_mode
        requested_topk = max(1, int(self.shared_router_topk))
        if "top3" in mode:
            requested_topk = max(requested_topk, 3)
        elif "top2" in mode or "fusion" in mode:
            requested_topk = max(requested_topk, 2)
        elif "top1" in mode:
            requested_topk = 1
        topk = min(requested_topk, num_tasks)

        scores = route["scores"]
        task_probs = route["task_probs"]
        topk_pos = torch.topk(scores, k=topk, dim=1, largest=True).indices
        selected_mask = torch.zeros_like(scores, dtype=torch.bool)
        selected_mask.scatter_(1, topk_pos, True)
        selected_task_ids = task_id_tensor[topk_pos]

        if self.shared_router_margin_type in {"score", "raw_score", "cosine"}:
            margin_values = route["score_margin"]
        else:
            margin_values = route["margin"]
        fallback_enabled = "fallback" in mode
        if fallback_enabled and self.shared_router_margin > 0.0:
            fallback_mask = margin_values < float(self.shared_router_margin)
        else:
            fallback_mask = torch.zeros(image.size(0), device=image.device, dtype=torch.bool)

        calibrated_logits = []
        for task_id in range(self._cur_task + 1):
            image_features = self.encode_task_features(image, task_id, use_new=use_new)
            task_logits = self.fc.forward_all(
                image_features,
                task_id,
                inc=self.increment,
                feature_dim=self.feature_dim,
            )
            calibrated_logits.append(self._apply_logit_calibration(task_logits, task_id))

        all_logits = torch.cat(calibrated_logits, dim=1)
        routed_logits = torch.full_like(all_logits, -1e9)
        weighted_mode = any(token in mode for token in ("weighted", "soft", "fusion"))
        log_weights = None
        if weighted_mode and self.shared_router_use_log_weights:
            masked_scores = scores.masked_fill(~selected_mask, -1e9)
            weights = torch.softmax(masked_scores / max(float(self.shared_router_temperature), self.router_eps), dim=1)
            log_weights = torch.log(torch.clamp(weights, min=self.router_eps))

        for pos, task_id in enumerate(task_ids):
            active = selected_mask[:, pos] & ~fallback_mask
            if not active.any().item():
                continue
            start_cls, end_cls = self._task_class_range(task_id)
            task_logits = calibrated_logits[task_id]
            if log_weights is not None:
                task_logits = task_logits + log_weights[:, pos].view(-1, 1)
            routed_logits[active, start_cls:end_cls] = task_logits[active]

        if fallback_mask.any().item():
            routed_logits[fallback_mask] = all_logits[fallback_mask]

        entropy = -(task_probs * torch.log(torch.clamp(task_probs, min=self.router_eps))).sum(dim=1)
        selected_forwards = (
            (~fallback_mask).float() * float(topk) + fallback_mask.float() * float(num_tasks)
        ).mean()
        all_preds = all_logits.argmax(dim=1)
        routed_preds = routed_logits.argmax(dim=1)
        all_task_preds = self._targets_to_task_ids(all_preds)
        routed_task_preds = self._targets_to_task_ids(routed_preds)
        all_winner_selected = (selected_task_ids == all_task_preds.unsqueeze(1)).any(dim=1)

        router_meta = {
            "mode": "shared_router",
            "topk": float(topk),
            "num_seen_tasks": float(self._cur_task + 1),
            "fallback_rate": float(fallback_mask.float().mean().item()),
            "avg_specific_forwards": float(selected_forwards.item()),
            "relative_specific_cost": float(selected_forwards.item() / max(1, num_tasks)),
            "mean_margin": float(margin_values.detach().mean().item()),
            "mean_entropy": float(entropy.detach().mean().item()),
            "shared_router_bank_size": float(num_tasks),
            "shared_router_topk": float(topk),
            "shared_router_margin": float(self.shared_router_margin),
            "shared_router_margin_type_score": float(
                self.shared_router_margin_type in {"score", "raw_score", "cosine"}
            ),
            "shared_router_top_prob": float(task_probs.detach().max(dim=1).values.mean().item()),
            "shared_router_score_std": float(scores.detach().std(dim=1, unbiased=False).mean().item()),
            "shared_router_score_mean": float(scores.detach().mean().item()),
            "shared_router_drift_beta": float(self.shared_router_drift_beta if self.shared_router_drift_enabled else 0.0),
            "shared_router_all_acc": 0.0,
            "shared_router_acc": 0.0,
            "shared_router_final_hit": 0.0,
            "shared_router_pred_change_rate": float((routed_preds != all_preds).float().mean().item()),
            "shared_router_task_change_rate": float((routed_task_preds != all_task_preds).float().mean().item()),
            "shared_router_all_winner_selected": float((all_winner_selected | fallback_mask).float().mean().item()),
            "shared_router_nonfallback_pred_change": 0.0,
        }
        nonfallback_mask = ~fallback_mask
        if nonfallback_mask.any().item():
            router_meta["shared_router_nonfallback_pred_change"] = float(
                (routed_preds[nonfallback_mask] != all_preds[nonfallback_mask]).float().mean().item()
            )
        if target_task_ids is not None:
            target_task_ids = target_task_ids.to(image.device)
            selected_hit = (selected_task_ids == target_task_ids.unsqueeze(1)).any(dim=1)
            final_hit = selected_hit | fallback_mask
            router_meta["hit_rate"] = float(selected_hit.float().mean().item())
            router_meta["shared_router_final_hit"] = float(final_hit.float().mean().item())
        if target_labels is not None:
            target_labels = target_labels.to(image.device)
            router_meta["shared_router_all_acc"] = float((all_preds == target_labels).float().mean().item())
            router_meta["shared_router_acc"] = float((routed_preds == target_labels).float().mean().item())

        return routed_logits, router_meta

    @torch.no_grad()
    def interface_tuna_ref(self, image, use_new=True, target_task_ids=None, target_labels=None):
        required = [
            self.tuna_ref_proto_matrix,
            self.tuna_ref_valid_matrix,
            self.tuna_universal_proto_matrix,
            self.tuna_universal_valid_matrix,
            self.tuna_specific_proto_matrix,
            self.tuna_specific_valid_matrix,
        ]
        if any(item is None for item in required):
            outputs = self._interface_all_tasks(image, use_new=use_new)
            return outputs, {"mode": "all", "topk": self._cur_task + 1, "num_seen_tasks": self._cur_task + 1}

        device = image.device
        dtype = torch.float32
        total_classes = int(self.tuna_ref_proto_matrix.size(0))
        num_tasks = int(self._cur_task) + 1
        topk = min(max(1, int(self.tuna_ref_topk)), max(1, num_tasks))

        ref_proto = self.tuna_ref_proto_matrix.to(device=device, dtype=dtype)
        ref_valid = self.tuna_ref_valid_matrix.to(device=device)
        universal_proto = self.tuna_universal_proto_matrix.to(device=device, dtype=dtype)
        universal_valid = self.tuna_universal_valid_matrix.to(device=device)
        specific_proto = self.tuna_specific_proto_matrix.to(device=device, dtype=dtype)
        specific_valid = self.tuna_specific_valid_matrix.to(device=device)

        ref_features = F.normalize(self.forward_tuna_ref_features(image, use_new=use_new).float(), dim=1)
        universal_features = F.normalize(self.forward_shared_features(image, use_new=use_new).float(), dim=1)
        ref_scores = torch.matmul(ref_features, F.normalize(ref_proto, dim=1).t())
        ref_scores[:, ~ref_valid] = -1.0e9

        task_scores = []
        for task_id in range(num_tasks):
            start_cls, end_cls = self._task_class_range(task_id)
            task_valid = ref_valid[start_cls:end_cls]
            if not bool(task_valid.any().item()):
                task_scores.append(
                    torch.full((image.size(0),), -1.0e9, device=device, dtype=dtype)
                )
                continue
            task_scores.append(ref_scores[:, start_cls:end_cls][:, task_valid].max(dim=1).values)
        task_scores = torch.stack(task_scores, dim=1)
        top_values, top_indices = torch.topk(task_scores, k=topk, dim=1, largest=True, sorted=False)
        selected_mask = torch.zeros(image.size(0), num_tasks, device=device, dtype=torch.bool)
        selected_mask.scatter_(1, top_indices, True)
        router_tau = max(float(self.tuna_ref_router_temperature), 1.0e-6)
        selected_weights = torch.zeros(image.size(0), num_tasks, device=device, dtype=dtype)
        selected_weights.scatter_(1, top_indices, torch.softmax(top_values / router_tau, dim=1))

        universal_scores = torch.matmul(universal_features, F.normalize(universal_proto, dim=1).t())
        universal_scores[:, ~universal_valid] = -1.0e9
        universal_scores = universal_scores / max(float(self.tuna_ref_universal_temperature), 1.0e-6)

        specific_contrib = torch.zeros_like(universal_scores)
        selected_specific_scores = torch.full_like(universal_scores, -1.0e9)
        specific_forward_count = 0
        spec_tau = max(float(self.tuna_ref_specific_temperature), 1.0e-6)
        for task_id in range(num_tasks):
            sample_mask = selected_mask[:, task_id]
            if not bool(sample_mask.any().item()):
                continue
            start_cls, end_cls = self._task_class_range(task_id)
            task_valid = specific_valid[start_cls:end_cls]
            if not bool(task_valid.any().item()):
                continue
            features = F.normalize(self.encode_task_features(image, task_id, use_new=use_new).float(), dim=1)
            local_proto = F.normalize(specific_proto[start_cls:end_cls].float(), dim=1)
            local_scores = torch.matmul(features, local_proto.t()) / spec_tau
            local_scores[:, ~task_valid] = -1.0e9
            if bool(self.tuna_ref_zscore_specific):
                finite = local_scores > -1.0e8
                safe_scores = torch.where(finite, local_scores, torch.zeros_like(local_scores))
                denom = torch.clamp(finite.float().sum(dim=1, keepdim=True), min=1.0)
                mean = safe_scores.sum(dim=1, keepdim=True) / denom
                var = torch.where(finite, (local_scores - mean).pow(2), torch.zeros_like(local_scores)).sum(
                    dim=1,
                    keepdim=True,
                ) / denom
                local_scores = torch.where(finite, (local_scores - mean) / torch.sqrt(var + 1.0e-6), local_scores)
            weighted_scores = local_scores * selected_weights[:, task_id].view(-1, 1)
            specific_contrib[:, start_cls:end_cls] = specific_contrib[:, start_cls:end_cls] + weighted_scores
            selected_specific_scores[sample_mask, start_cls:end_cls] = local_scores[sample_mask]
            specific_forward_count += 1

        if total_classes > 1:
            top_specific = torch.topk(selected_specific_scores, k=2, dim=1, largest=True).values
            specific_margin = top_specific[:, 0] - top_specific[:, 1]
            specific_conf = top_specific[:, 0]
        else:
            specific_margin = torch.zeros(image.size(0), device=device, dtype=dtype)
            specific_conf = torch.zeros(image.size(0), device=device, dtype=dtype)

        beta = torch.full((image.size(0),), max(0.0, float(self.tuna_ref_beta)), device=device, dtype=dtype)
        if self.tuna_ref_mode in {"v1_gate", "gate", "gated", "entropy_gate", "confidence_gate"}:
            gate_tau = max(float(self.tuna_ref_gate_temperature), 1.0e-6)
            gate = torch.sigmoid((specific_margin - float(self.tuna_ref_gate_margin)) / gate_tau)
            beta = beta * gate
        outputs = universal_scores + beta.view(-1, 1) * specific_contrib

        pred = outputs.argmax(dim=1)
        universal_pred = universal_scores.argmax(dim=1)
        specific_pred = selected_specific_scores.argmax(dim=1)
        pred_task = self._targets_to_task_ids(pred)
        meta = {
            "mode": "tuna_ref",
            "topk": float(topk),
            "num_seen_tasks": float(num_tasks),
            "avg_specific_forwards": float(specific_forward_count),
            "relative_specific_cost": float(specific_forward_count / max(1, num_tasks)),
            "tuna_ref_beta": float(beta.detach().mean().item()),
            "tuna_ref_beta_cfg": float(self.tuna_ref_beta),
            "tuna_ref_mode_id": 1.0 if self.tuna_ref_mode in {"v1_gate", "gate", "gated", "entropy_gate", "confidence_gate"} else 0.0,
            "tuna_ref_router_top_score": float(top_values[:, 0].detach().mean().item()),
            "tuna_ref_router_score_margin": float(
                (top_values[:, 0] - top_values[:, 1]).detach().mean().item() if topk > 1 else top_values[:, 0].detach().mean().item()
            ),
            "tuna_ref_specific_margin": float(specific_margin.detach().mean().item()),
            "tuna_ref_specific_conf": float(specific_conf.detach().mean().item()),
            "tuna_ref_pred_change_from_universal": float((pred != universal_pred).float().mean().item()),
            "tuna_ref_bank_classes": float(total_classes),
        }
        if target_task_ids is not None:
            target_task_ids = target_task_ids.to(device=device)
            hit = selected_mask.gather(1, target_task_ids.view(-1, 1)).squeeze(1)
            meta["hit_rate"] = float(hit.float().mean().item())
        if target_labels is not None:
            target_labels = target_labels.to(device=device)
            meta["tuna_ref_acc"] = float((pred == target_labels).float().mean().item())
            meta["tuna_ref_universal_acc"] = float((universal_pred == target_labels).float().mean().item())
            meta["tuna_ref_specific_acc"] = float((specific_pred == target_labels).float().mean().item())
        return outputs, meta

    @torch.no_grad()
    def interface_ease_lite(self, image, use_new=True, target_task_ids=None, target_labels=None):
        if self.ease_lite_proto_matrix is None or self.ease_lite_valid_matrix is None:
            outputs = self._interface_all_tasks(image, use_new=use_new)
            return outputs, {"mode": "all", "topk": self._cur_task + 1, "num_seen_tasks": self._cur_task + 1}

        device = image.device
        dtype = torch.float32
        prototypes = self.ease_lite_proto_matrix.to(device=device, dtype=dtype)
        valid = self.ease_lite_valid_matrix.to(device=device)
        total_classes = int(prototypes.size(0))
        num_subspaces = min(int(prototypes.size(1)), int(self._cur_task) + 1)
        if total_classes <= 0 or num_subspaces <= 0:
            outputs = self._interface_all_tasks(image, use_new=use_new)
            return outputs, {"mode": "all", "topk": self._cur_task + 1, "num_seen_tasks": self._cur_task + 1}

        class_ids = torch.arange(total_classes, device=device, dtype=torch.long)
        class_task_ids = self._targets_to_task_ids(class_ids)
        logits_sum = torch.zeros(image.size(0), total_classes, device=device, dtype=dtype)
        weight_sum = torch.zeros(total_classes, device=device, dtype=dtype)
        alpha = max(0.0, float(self.ease_lite_alpha))
        specific_forward_count = 0

        for subspace_id in range(num_subspaces):
            valid_subspace = valid[:, subspace_id]
            if not bool(valid_subspace.any().item()):
                continue
            features = self.encode_task_features(image, subspace_id, use_new=use_new)
            features = F.normalize(features.float(), dim=1)
            subspace_proto = F.normalize(prototypes[:, subspace_id, :].float(), dim=1)
            subspace_scores = torch.matmul(features, subspace_proto.t())
            weights = torch.full((total_classes,), alpha, device=device, dtype=dtype)
            weights[class_task_ids == int(subspace_id)] = 1.0
            weights = weights * valid_subspace.float()
            logits_sum = logits_sum + subspace_scores * weights.view(1, -1)
            weight_sum = weight_sum + weights
            specific_forward_count += 1

        missing = weight_sum <= 0
        outputs = logits_sum / torch.clamp(weight_sum.view(1, -1), min=1.0e-6)
        if bool(missing.any().item()):
            outputs[:, missing] = -1.0e9
        temperature = max(float(self.ease_lite_temperature), 1.0e-6)
        outputs = outputs / temperature

        pred = outputs.argmax(dim=1)
        pred_task = self._targets_to_task_ids(pred)
        meta = {
            "mode": "ease_lite",
            "topk": num_subspaces,
            "num_seen_tasks": self._cur_task + 1,
            "avg_specific_forwards": float(specific_forward_count),
            "relative_specific_cost": float(specific_forward_count / max(1, self._cur_task + 1)),
            "ease_lite_alpha": float(self.ease_lite_alpha),
            "ease_lite_temperature": float(self.ease_lite_temperature),
            "ease_lite_complement": float(1.0 if self.ease_lite_complement else 0.0),
            "ease_lite_complemented": float(self.ease_lite_last_complemented),
            "ease_lite_bank_classes": float(total_classes),
            "ease_lite_bank_subspaces": float(num_subspaces),
            "ease_lite_valid_rate": float(valid[:, :num_subspaces].float().mean().item()),
            "ease_lite_missing_classes": float(missing.float().sum().item()),
        }
        if target_task_ids is not None:
            target_task_ids = target_task_ids.to(device=device)
            meta["hit_rate"] = float((pred_task == target_task_ids).float().mean().item())
        if target_labels is not None:
            target_labels = target_labels.to(device=device)
            meta["ease_lite_acc"] = float((pred == target_labels).float().mean().item())
        return outputs, meta

    @torch.no_grad()
    def interface_residual_anchor(self, image, use_new=True, target_task_ids=None, target_labels=None):
        required = [
            self.residual_anchor_core_proto_matrix,
            self.residual_anchor_core_valid_matrix,
            self.residual_anchor_residual_proto_matrix,
            self.residual_anchor_residual_valid_matrix,
        ]
        if any(item is None for item in required):
            outputs = self._interface_all_tasks(image, use_new=use_new)
            return outputs, {"mode": "all", "topk": self._cur_task + 1, "num_seen_tasks": self._cur_task + 1}

        device = image.device
        dtype = torch.float32
        core_proto = self.residual_anchor_core_proto_matrix.to(device=device, dtype=dtype)
        core_valid = self.residual_anchor_core_valid_matrix.to(device=device)
        residual_proto = self.residual_anchor_residual_proto_matrix.to(device=device, dtype=dtype)
        residual_valid = self.residual_anchor_residual_valid_matrix.to(device=device)
        total_classes = int(core_proto.size(0))
        num_tasks = int(self._cur_task) + 1
        if total_classes <= 0 or num_tasks <= 0:
            outputs = self._interface_all_tasks(image, use_new=use_new)
            return outputs, {"mode": "all", "topk": self._cur_task + 1, "num_seen_tasks": self._cur_task + 1}

        core_raw = self.forward_core_features(image, use_new=use_new).float()
        core_features = F.normalize(core_raw, dim=1)
        core_scores = torch.matmul(core_features, F.normalize(core_proto, dim=1).t())
        core_scores[:, ~core_valid] = -1.0e9
        core_scores = core_scores / max(float(self.residual_anchor_core_temperature), 1.0e-6)

        residual_scores = torch.full(
            (image.size(0), total_classes),
            -1.0e9,
            device=device,
            dtype=dtype,
        )
        specific_forward_count = 0
        residual_tau = max(float(self.residual_anchor_residual_temperature), 1.0e-6)
        for task_id in range(num_tasks):
            start_cls, end_cls = self._task_class_range(task_id)
            task_valid = residual_valid[start_cls:end_cls]
            if not bool(task_valid.any().item()):
                continue
            specific_features = self.encode_task_features(image, task_id, use_new=use_new).float()
            residual_features = F.normalize(specific_features - core_raw, dim=1)
            local_proto = F.normalize(residual_proto[start_cls:end_cls].float(), dim=1)
            local_scores = torch.matmul(residual_features, local_proto.t()) / residual_tau
            local_scores[:, ~task_valid] = -1.0e9
            if bool(self.residual_anchor_zscore_residual):
                finite = local_scores > -1.0e8
                safe_scores = torch.where(finite, local_scores, torch.zeros_like(local_scores))
                denom = torch.clamp(finite.float().sum(dim=1, keepdim=True), min=1.0)
                mean = safe_scores.sum(dim=1, keepdim=True) / denom
                var = torch.where(finite, (local_scores - mean).pow(2), torch.zeros_like(local_scores)).sum(
                    dim=1,
                    keepdim=True,
                ) / denom
                local_scores = torch.where(finite, (local_scores - mean) / torch.sqrt(var + 1.0e-6), local_scores)
            residual_scores[:, start_cls:end_cls] = local_scores
            specific_forward_count += 1

        valid = core_valid & residual_valid
        outputs = (
            max(0.0, float(self.residual_anchor_core_weight)) * core_scores
            + max(0.0, float(self.residual_anchor_residual_weight)) * residual_scores
        )
        outputs[:, ~valid] = -1.0e9

        pred = outputs.argmax(dim=1)
        core_pred = core_scores.argmax(dim=1)
        residual_pred = residual_scores.argmax(dim=1)
        pred_task = self._targets_to_task_ids(pred)
        core_pred_task = self._targets_to_task_ids(core_pred)
        residual_pred_task = self._targets_to_task_ids(residual_pred)

        finite_outputs = outputs > -1.0e8
        top_values = torch.topk(outputs.masked_fill(~finite_outputs, -1.0e9), k=min(2, total_classes), dim=1).values
        if top_values.size(1) > 1:
            margin = top_values[:, 0] - top_values[:, 1]
        else:
            margin = torch.ones(image.size(0), device=device, dtype=dtype)

        meta = {
            "mode": "residual_anchor",
            "topk": float(num_tasks),
            "num_seen_tasks": float(num_tasks),
            "avg_specific_forwards": float(specific_forward_count),
            "relative_specific_cost": float(specific_forward_count / max(1, num_tasks)),
            "residual_anchor_core_weight": float(self.residual_anchor_core_weight),
            "residual_anchor_residual_weight": float(self.residual_anchor_residual_weight),
            "residual_anchor_core_temperature": float(self.residual_anchor_core_temperature),
            "residual_anchor_residual_temperature": float(self.residual_anchor_residual_temperature),
            "residual_anchor_zscore": 1.0 if self.residual_anchor_zscore_residual else 0.0,
            "residual_anchor_bank_classes": float(total_classes),
            "residual_anchor_valid_rate": float(valid.float().mean().item()),
            "residual_anchor_margin": float(margin.detach().mean().item()),
        }
        if target_task_ids is not None:
            target_task_ids = target_task_ids.to(device=device)
            meta["hit_rate"] = float((pred_task == target_task_ids).float().mean().item())
            meta["residual_anchor_core_hit"] = float((core_pred_task == target_task_ids).float().mean().item())
            meta["residual_anchor_residual_hit"] = float((residual_pred_task == target_task_ids).float().mean().item())
        if target_labels is not None:
            target_labels = target_labels.to(device=device)
            meta["residual_anchor_acc"] = float((pred == target_labels).float().mean().item())
            meta["residual_anchor_core_acc"] = float((core_pred == target_labels).float().mean().item())
            meta["residual_anchor_residual_acc"] = float((residual_pred == target_labels).float().mean().item())
        return outputs, meta

    def _pas_select_tokens(self, tokens):
        pool = self.pas_router_token_pool
        if pool in {"cls", "class", "class_token"}:
            return tokens[:, :1, :]
        if pool in {"patch", "patches"} and tokens.size(1) > 1:
            return tokens[:, 1:, :]
        return tokens

    def _pas_branch_enabled(self, branch_name):
        branches = self.pas_router_branches
        if branches in {"all", "qkv"}:
            return True
        return branch_name in branches

    def _pas_lora_activation_score(self, tokens, lora_module):
        x = self._pas_select_tokens(tokens).float()
        A = lora_module.lora_A.weight.detach().to(device=x.device, dtype=x.dtype)
        if bool(self.pas_router_normalize_a):
            A = F.normalize(A, p=2, dim=1)
        activations = F.linear(x, A)

        if bool(self.pas_router_use_b_weight):
            b_weight = lora_module.lora_B.weight.detach().float().norm(p=2, dim=0).to(
                device=x.device,
                dtype=x.dtype,
            )
            if self.pas_router_b_weight_norm in {"mean", "avg"}:
                b_weight = b_weight / torch.clamp(b_weight.mean(), min=self.router_eps)
            elif self.pas_router_b_weight_norm in {"max", "peak"}:
                b_weight = b_weight / torch.clamp(b_weight.max(), min=self.router_eps)
            activations = activations * b_weight.view(1, 1, -1)

        if self.pas_router_score_norm in {"l1", "abs", "mean_abs"}:
            return activations.abs().mean(dim=(1, 2))
        return torch.sqrt(torch.clamp(activations.pow(2).mean(dim=(1, 2)), min=0.0))

    @torch.no_grad()
    def _compute_pas_router_scores(self, image, use_new=True):
        num_tasks = int(self._cur_task) + 1
        if num_tasks <= 0:
            return None

        encoder = self.image_encoder
        if not hasattr(encoder, "prepare_tokens"):
            return None

        tokens = encoder.prepare_tokens(image)
        scores = torch.zeros(image.size(0), num_tasks, device=image.device, dtype=torch.float32)
        count = 0
        zero_blk_weight = torch.zeros(3, device=image.device, dtype=tokens.dtype)

        for layer_id, block in enumerate(encoder.blocks):
            if layer_id not in getattr(encoder, "adapt_pos", []):
                tokens = block(tokens)
                continue

            if layer_id in getattr(encoder, "shared_pos", []):
                tokens = block(tokens, use_new=use_new)
                continue

            if layer_id in getattr(encoder, "specific_pos", []):
                norm_tokens = block.norm1(tokens)
                branch_modules = []
                if self._pas_branch_enabled("q") and block.attn.lora_q is not None:
                    branch_modules.append(block.attn.lora_q)
                if self._pas_branch_enabled("k") and block.attn.lora_k is not None:
                    branch_modules.append(block.attn.lora_k)
                if self._pas_branch_enabled("v") and block.attn.lora_v is not None:
                    branch_modules.append(block.attn.lora_v)

                for modules in branch_modules:
                    for task_id in range(num_tasks):
                        scores[:, task_id] += self._pas_lora_activation_score(norm_tokens, modules[task_id])
                    count += 1

                # Advance a task-agnostic suffix state.  This keeps the router
                # score anchored to the latest shared/core path while avoiding
                # circular dependence on a chosen specific adapter.
                tokens = block(tokens, task_id=0, blk_weight=zero_blk_weight, use_new=use_new)
                continue

            tokens = block(tokens, use_new=use_new)

        if count > 0:
            scores = scores / float(count)
        return scores

    @torch.no_grad()
    def interface_pas_router(self, image, use_new=True, target_task_ids=None, target_labels=None):
        scores = self._compute_pas_router_scores(image, use_new=use_new)
        if scores is None:
            outputs = self._interface_all_tasks(image, use_new=use_new)
            return outputs, {"mode": "all", "topk": self._cur_task + 1, "num_seen_tasks": self._cur_task + 1}

        device = image.device
        dtype = torch.float32
        num_tasks = int(scores.size(1))
        topk = min(max(1, int(self.pas_router_topk)), max(1, num_tasks))
        temperature = max(float(self.pas_router_temperature), self.router_eps)

        ranked_task_ids = torch.argsort(scores, dim=1, descending=True)
        top_values, top_indices = torch.topk(scores, k=topk, dim=1, largest=True, sorted=False)
        selected_mask = torch.zeros(image.size(0), num_tasks, device=device, dtype=torch.bool)
        selected_mask.scatter_(1, top_indices, True)
        selected_weights = torch.zeros(image.size(0), num_tasks, device=device, dtype=dtype)
        selected_weights.scatter_(1, top_indices, torch.softmax(top_values / temperature, dim=1))

        if num_tasks > 1:
            sorted_top2 = torch.topk(scores, k=2, dim=1, largest=True).values
            margin = sorted_top2[:, 0] - sorted_top2[:, 1]
        else:
            margin = torch.ones(image.size(0), device=device, dtype=dtype)
        fallback_enabled = float(self.pas_router_fallback_margin) > 0.0 and topk < num_tasks
        fallback_mask = margin < float(self.pas_router_fallback_margin) if fallback_enabled else torch.zeros(
            image.size(0),
            device=device,
            dtype=torch.bool,
        )

        total_classes = self._task_class_range(num_tasks - 1)[1]
        outputs = torch.full((image.size(0), total_classes), -1.0e9, device=device, dtype=dtype)
        weighted_mode = bool(self.pas_router_logit_weight) and any(
            token in self.pas_router_mode for token in {"soft", "weight", "prior", "log"}
        )
        task_logits_cache = {}
        actual_forward_count = 0
        for task_id in range(num_tasks):
            active = selected_mask[:, task_id] | fallback_mask
            if not bool(active.any().item()):
                continue
            features = self.encode_task_features(image, task_id, use_new=use_new)
            local_logits = self.fc.forward_all(
                features,
                task_id,
                inc=self.increment,
                feature_dim=self.feature_dim,
            )
            local_logits = self._apply_logit_calibration(local_logits, task_id).float()
            task_logits_cache[task_id] = local_logits
            actual_forward_count += 1

            if weighted_mode:
                log_weight = torch.log(torch.clamp(selected_weights[:, task_id], min=self.router_eps))
                local_logits = local_logits + log_weight.view(-1, 1)

            start_cls, end_cls = self._task_class_range(task_id)
            selected_active = selected_mask[:, task_id] & ~fallback_mask
            if bool(selected_active.any().item()):
                outputs[selected_active, start_cls:end_cls] = local_logits[selected_active]
            if bool(fallback_mask.any().item()):
                outputs[fallback_mask, start_cls:end_cls] = task_logits_cache[task_id][fallback_mask]

        finite = outputs > -1.0e8
        if not bool(finite.any().item()):
            outputs = self._interface_all_tasks(image, use_new=use_new)

        task_probs = torch.softmax(scores / temperature, dim=1)
        entropy = -(task_probs * torch.log(torch.clamp(task_probs, min=self.router_eps))).sum(dim=1)
        pred = outputs.argmax(dim=1)
        pred_task = self._targets_to_task_ids(pred)
        avg_specific_forwards = (
            (~fallback_mask).float() * float(topk) + fallback_mask.float() * float(num_tasks)
        ).mean()

        meta = {
            "mode": "pas_router",
            "topk": float(topk),
            "num_seen_tasks": float(num_tasks),
            "avg_specific_forwards": float(avg_specific_forwards.item()),
            "relative_specific_cost": float(avg_specific_forwards.item() / max(1, num_tasks)),
            "fallback_rate": float(fallback_mask.float().mean().item()),
            "mean_margin": float(margin.detach().mean().item()),
            "mean_entropy": float(entropy.detach().mean().item()),
            "pas_router_top_score": float(top_values[:, 0].detach().mean().item()),
            "pas_router_score_std": float(scores.detach().std(dim=1, unbiased=False).mean().item()),
            "pas_router_score_mean": float(scores.detach().mean().item()),
            "pas_router_temperature": float(self.pas_router_temperature),
            "pas_router_actual_forwards": float(actual_forward_count),
            "pas_router_use_b_weight": float(1.0 if self.pas_router_use_b_weight else 0.0),
            "pas_router_weighted_logits": float(1.0 if weighted_mode else 0.0),
        }
        if target_task_ids is not None:
            target_task_ids = target_task_ids.to(device=device, dtype=torch.long)
            hit1 = (ranked_task_ids[:, :1] == target_task_ids.view(-1, 1)).any(dim=1)
            hit2 = (ranked_task_ids[:, : min(2, num_tasks)] == target_task_ids.view(-1, 1)).any(dim=1)
            hit3 = (ranked_task_ids[:, : min(3, num_tasks)] == target_task_ids.view(-1, 1)).any(dim=1)
            selected_hit = selected_mask.gather(1, target_task_ids.view(-1, 1)).squeeze(1)
            final_hit = selected_hit | fallback_mask
            meta["hit_at_1"] = float(hit1.float().mean().item())
            meta["hit_at_2"] = float(hit2.float().mean().item())
            meta["hit_at_3"] = float(hit3.float().mean().item())
            meta["hit_rate"] = float(final_hit.float().mean().item())
            meta["missed_true_task_rate"] = float((~final_hit).float().mean().item())
            meta["pas_router_pred_task_hit"] = float((pred_task == target_task_ids).float().mean().item())
        if target_labels is not None:
            target_labels = target_labels.to(device=device)
            meta["pas_router_acc"] = float((pred == target_labels).float().mean().item())
        return outputs, meta

    def interface(self, image, use_new=True, target_task_ids=None, target_labels=None, return_router_info=False):
        if self.uses_care_lite() and self.care_lite_inference:
            outputs, router_info = self.interface_care_lite(
                image,
                use_new=use_new,
                target_task_ids=target_task_ids,
                target_labels=target_labels,
            )
            if return_router_info:
                return outputs, router_info
            return outputs

        if self.uses_shadow_grouping():
            outputs, router_info = self.interface_shadow_group(
                image,
                use_new=use_new,
                target_task_ids=target_task_ids,
                target_labels=target_labels,
            )
            if return_router_info:
                return outputs, router_info
            return outputs

        if self.uses_tuna_ref():
            outputs, router_info = self.interface_tuna_ref(
                image,
                use_new=use_new,
                target_task_ids=target_task_ids,
                target_labels=target_labels,
            )
            if return_router_info:
                return outputs, router_info
            return outputs

        if self.uses_ease_lite():
            outputs, router_info = self.interface_ease_lite(
                image,
                use_new=use_new,
                target_task_ids=target_task_ids,
                target_labels=target_labels,
            )
            if return_router_info:
                return outputs, router_info
            return outputs

        if self.uses_residual_anchor():
            outputs, router_info = self.interface_residual_anchor(
                image,
                use_new=use_new,
                target_task_ids=target_task_ids,
                target_labels=target_labels,
            )
            if return_router_info:
                return outputs, router_info
            return outputs

        if self.uses_pas_router():
            outputs, router_info = self.interface_pas_router(
                image,
                use_new=use_new,
                target_task_ids=target_task_ids,
                target_labels=target_labels,
            )
            if return_router_info:
                return outputs, router_info
            return outputs

        if self.uses_self_eval_router():
            outputs, router_info = self.interface_self_eval_router(
                image,
                use_new=use_new,
                target_task_ids=target_task_ids,
                target_labels=target_labels,
            )
            if return_router_info:
                return outputs, router_info
            return outputs

        if self.uses_oracle_soft_fusion():
            outputs, router_info = self.interface_oracle_soft_fusion(
                image,
                use_new=use_new,
                target_task_ids=target_task_ids,
                target_labels=target_labels,
            )
            if return_router_info:
                return outputs, router_info
            return outputs

        if self.uses_sema_proto_router_inference():
            outputs, router_info = self.interface_sema_proto_router(
                image,
                use_new=use_new,
                target_task_ids=target_task_ids,
                target_labels=target_labels,
            )
            if return_router_info:
                return outputs, router_info
            return outputs

        if self.uses_sema_rd_inference():
            outputs, router_info = self.interface_sema_rd(
                image,
                use_new=use_new,
                target_task_ids=target_task_ids,
                target_labels=target_labels,
            )
            if return_router_info:
                return outputs, router_info
            return outputs

        if self.uses_proto_expert_router():
            outputs, router_info = self.interface_proto_expert(
                image,
                use_new=use_new,
                target_task_ids=target_task_ids,
                target_labels=target_labels,
            )
            if return_router_info:
                return outputs, router_info
            return outputs

        if self.uses_shared_router():
            outputs, router_info = self.interface_shared_router(
                image,
                use_new=use_new,
                target_task_ids=target_task_ids,
                target_labels=target_labels,
            )
            if return_router_info:
                return outputs, router_info
            return outputs

        if self.uses_adapter_prior_router():
            outputs, router_info = self.interface_adapter_prior_router(
                image,
                use_new=use_new,
                target_task_ids=target_task_ids,
                target_labels=target_labels,
            )
            if return_router_info:
                return outputs, router_info
            return outputs

        if self.is_router_enabled():
            outputs, router_info = self.interface_routed(
                image,
                use_new=use_new,
                target_task_ids=target_task_ids,
                target_labels=target_labels,
            )
            if return_router_info:
                return outputs, router_info
            return outputs

        outputs = self._interface_all_tasks(
            image,
            use_new=use_new,
            return_router_info=return_router_info,
            target_labels=target_labels,
            target_task_ids=target_task_ids,
        )
        if return_router_info:
            return outputs
        return outputs

    def update_fc(self, nb_classes):
        self._cur_task += 1
        if self.sema_enabled:
            while len(self.sema_task_to_adapter) <= self._cur_task:
                self.sema_task_to_adapter.append(len(self.sema_task_to_adapter))
        if self.uses_tier_reuse():
            self._ensure_tier_reuse_mapping(self._cur_task)

        cur_classes = self.init_cls if self._cur_task == 0 else self.increment
        self.proxy_fc = self.generate_fc(self.feature_dim, cur_classes).to(self._device)

        new_fc = self.generate_fc(self.feature_dim * (self._cur_task + 1), nb_classes).to(self._device)
        new_fc.reset_parameters_to_zero()

        if self.fc is not None:
            old_classes = self.fc.out_features
            new_fc.sigma.data.copy_(self.fc.sigma.data)
            new_fc.weight.data[:old_classes, :-self.feature_dim].copy_(self.fc.weight.data)

        self.fc = new_fc

        if self.is_router_enabled() or self.uses_universal_fusion() or self.uses_shared_specific_fusion():
            new_shared_fc = self.generate_fc(self.feature_dim, nb_classes).to(self._device)
            new_shared_fc.reset_parameters_to_zero()
            if self.shared_fc is not None:
                old_classes = self.shared_fc.out_features
                new_shared_fc.sigma.data.copy_(self.shared_fc.sigma.data)
                new_shared_fc.weight.data[:old_classes].copy_(self.shared_fc.weight.data[:old_classes])
            self.shared_fc = new_shared_fc

        if self.reinit_shared_new_each_task:
            self.reinit_shared_new_lora()

    def replace_fc(self, train_loader):
        self.image_encoder.eval()
        shared_sums = {} if self.shared_fc is not None else None
        shared_counts = {} if self.shared_fc is not None else None
        slice_means = {}

        with torch.no_grad():
            for task_id in range(self._cur_task + 1):
                feature_list, target_list = [], []
                for _, inputs, targets in train_loader:
                    inputs, targets = inputs.to(self._device), targets.to(self._device)
                    feature = self.encode_task_features(inputs, task_id, use_new=True)
                    feature_list.append(feature.cpu())
                    targets_cpu = targets.cpu()
                    target_list.append(targets_cpu)

                    if shared_sums is not None and task_id == self._cur_task:
                        shared_features = self.forward_shared_features(inputs, use_new=True).cpu()
                        for cls in torch.unique(targets_cpu).tolist():
                            cls = int(cls)
                            data_idx = (targets_cpu == cls).nonzero().squeeze(-1)
                            cls_sum = shared_features[data_idx].sum(dim=0)
                            if cls not in shared_sums:
                                shared_sums[cls] = cls_sum
                                shared_counts[cls] = int(data_idx.numel())
                            else:
                                shared_sums[cls] += cls_sum
                                shared_counts[cls] += int(data_idx.numel())

                feature_list = torch.cat(feature_list, dim=0)
                target_list = torch.cat(target_list, dim=0)
                slice_means[task_id] = feature_list.mean(0)

                class_list = np.unique(target_list)
                for cls in class_list:
                    data_idx = (target_list == cls).nonzero().squeeze(-1)
                    feature = feature_list[data_idx]
                    proto = feature.mean(0)
                    start = task_id * self.feature_dim
                    end = (task_id + 1) * self.feature_dim
                    self.fc.weight.data[cls, start:end] = proto

            if self.cross_slice_calibration_enabled and self._cur_task > 0:
                self._calibrate_old_classes_into_current_slice(slice_means)

            if shared_sums is not None:
                for cls, feature_sum in shared_sums.items():
                    proto = feature_sum / max(1, shared_counts[cls])
                    self.shared_fc.weight.data[cls].copy_(proto.to(self._device))
                if self.fc is not None and self.shared_fc.sigma is not None and self.fc.sigma is not None:
                    self.shared_fc.sigma.data.copy_(self.fc.sigma.data)

    def _proto_expert_task_ids(self):
        max_task = int(self._cur_task)
        task_ids = sorted(
            set(int(task_id) for task_id in self.proto_expert_core_bank.keys())
            & set(int(task_id) for task_id in self.proto_expert_full_bank.keys())
        )
        return [task_id for task_id in task_ids if 0 <= task_id <= max_task]

    def _proto_expert_drop_all_seen(self):
        block_weights = getattr(self.image_encoder, "block_weights", None)
        backups = []
        if block_weights is None:
            return backups
        with torch.no_grad():
            for task_id in range(int(self._cur_task) + 1):
                if task_id < 0 or task_id >= len(block_weights):
                    continue
                param = block_weights[task_id]
                backups.append((task_id, param.detach().clone()))
                param.fill_(float(self.proto_expert_raw_drop_value))
        return backups

    def _proto_expert_restore_dropped(self, backups):
        block_weights = getattr(self.image_encoder, "block_weights", None)
        if block_weights is None:
            return
        with torch.no_grad():
            for task_id, value in backups:
                block_weights[int(task_id)].copy_(value)

    def _proto_expert_cosine_scores(self, features, prototypes):
        if self.proto_expert_metric not in {"cosine", "cos"}:
            raise ValueError(f"Unsupported proto_expert_metric: {self.proto_expert_metric}")
        features = F.normalize(features, dim=1)
        prototypes = F.normalize(prototypes.to(device=features.device, dtype=features.dtype), dim=1)
        return F.linear(features, prototypes) * float(self.proto_expert_logit_scale)

    def _proto_expert_logit_confidence(self, logits):
        confidence = str(self.proto_expert_default_guard_confidence).lower()
        valid = torch.isfinite(logits) & (logits > -1.0e8)
        masked = logits.masked_fill(~valid, -1.0e9)
        top_values = torch.topk(masked, k=min(2, int(masked.size(1))), dim=1, largest=True).values
        if top_values.size(1) > 1:
            margin = top_values[:, 0] - top_values[:, 1]
        else:
            margin = torch.ones(logits.size(0), device=logits.device, dtype=logits.dtype)
        if confidence in {"margin", "raw_margin", "raw"}:
            return margin

        valid_f = valid.to(dtype=logits.dtype)
        count = valid_f.sum(dim=1).clamp_min(1.0)
        safe_logits = logits.masked_fill(~valid, 0.0)
        mean = safe_logits.sum(dim=1) / count
        centered = (logits - mean.view(-1, 1)).masked_fill(~valid, 0.0)
        var = centered.pow(2).sum(dim=1) / count
        return margin / var.clamp_min(1.0e-12).sqrt().clamp_min(1.0e-6)

    def _proto_expert_task_prior_logits(self, task_scores):
        norm = str(self.proto_expert_task_prior_norm).lower()
        if norm in {"zscore", "z", "standard", "standardize"} and task_scores.size(1) > 1:
            mean = task_scores.mean(dim=1, keepdim=True)
            std = task_scores.std(dim=1, unbiased=False, keepdim=True).clamp_min(1.0e-6)
            return (task_scores - mean) / std
        if norm in {"center", "centered", "mean"} and task_scores.size(1) > 1:
            return task_scores - task_scores.mean(dim=1, keepdim=True)
        return task_scores

    def _proto_expert_tc_update_local_calibration(self, task_id):
        if not bool(self.proto_expert_tc_local_calib_enabled):
            return
        if self.fc is None:
            return

        entry = self.proto_expert_full_bank.get(int(task_id))
        if not entry:
            return

        start_cls, end_cls = self._task_class_range(int(task_id))
        start_feat = int(task_id) * int(self.feature_dim)
        end_feat = start_feat + int(self.feature_dim)
        if end_feat > int(self.fc.weight.size(1)):
            return

        class_ids = entry["class_ids"].detach().long().cpu()
        prototypes = entry["prototypes"].detach().float().cpu()
        keep = (class_ids >= int(start_cls)) & (class_ids < int(end_cls))
        if not bool(keep.any().item()):
            return

        class_ids = class_ids[keep]
        prototypes = prototypes[keep]
        local_targets = class_ids - int(start_cls)
        valid_targets = (local_targets >= 0) & (local_targets < int(end_cls - start_cls))
        if not bool(valid_targets.any().item()):
            return

        local_targets = local_targets[valid_targets]
        prototypes = prototypes[valid_targets]
        weight = self.fc.weight.detach().float().cpu()[int(start_cls):int(end_cls), start_feat:end_feat]
        if weight.numel() == 0 or prototypes.numel() == 0:
            return

        logits = F.linear(F.normalize(prototypes, dim=1), F.normalize(weight, dim=1))
        sigma = getattr(self.fc, "sigma", None)
        if sigma is not None:
            logits = logits * float(sigma.detach().float().cpu().view(-1)[0].item())

        rows = torch.arange(local_targets.numel(), dtype=torch.long)
        diag = logits[rows, local_targets]
        if logits.size(1) > 1:
            offdiag = logits.clone()
            offdiag[rows, local_targets] = -1.0e9
            margin = diag - offdiag.max(dim=1).values
        else:
            margin = torch.ones_like(diag)

        log_probs = F.log_softmax(logits, dim=1)
        probs = log_probs.exp()
        entropy = -(probs * log_probs).sum(dim=1)
        max_logprob = log_probs.max(dim=1).values
        eps = max(1.0e-12, float(self.proto_expert_tc_local_calib_eps))

        stats = {
            "samples": int(logits.size(0)),
            "classes": int(logits.size(1)),
            "margin_mean": float(margin.mean().item()),
            "margin_std": float(margin.std(unbiased=False).item()) if margin.numel() > 1 else 0.0,
            "std": float(max(eps, logits.std(unbiased=False).item())),
            "max_logprob_mean": float(max_logprob.mean().item()),
            "entropy_mean": float(entropy.mean().item()),
            "diag_mean": float(diag.mean().item()),
        }
        self.proto_expert_tc_local_calib_stats[int(task_id)] = stats

        ref = self._proto_expert_tc_local_calibration_reference()
        logging.info(
            (
                "[cllora_hybrid][proto_expert_tc_calib_bank] task=%d samples=%d classes=%d "
                "margin=%.4f std=%.4f maxlp=%.4f entropy=%.4f diag=%.4f "
                "ref_margin=%.4f ref_std=%.4f ref_maxlp=%.4f bank=%d"
            ),
            int(task_id),
            int(stats["samples"]),
            int(stats["classes"]),
            float(stats["margin_mean"]),
            float(stats["std"]),
            float(stats["max_logprob_mean"]),
            float(stats["entropy_mean"]),
            float(stats["diag_mean"]),
            float(ref["margin_mean"]),
            float(ref["std"]),
            float(ref["max_logprob_mean"]),
            len(self.proto_expert_tc_local_calib_stats),
        )

    def _proto_expert_tc_local_calibration_reference(self):
        keys = ("margin_mean", "std", "max_logprob_mean", "entropy_mean")
        values = {key: [] for key in keys}
        for task_id in self._proto_expert_task_ids():
            stats = self.proto_expert_tc_local_calib_stats.get(int(task_id))
            if not stats:
                continue
            for key in keys:
                value = float(stats.get(key, 0.0))
                if np.isfinite(value):
                    values[key].append(value)

        eps = max(1.0e-12, float(self.proto_expert_tc_local_calib_eps))
        return {
            "margin_mean": float(max(eps, np.mean(values["margin_mean"]))) if values["margin_mean"] else 1.0,
            "std": float(max(eps, np.mean(values["std"]))) if values["std"] else 1.0,
            "max_logprob_mean": float(np.mean(values["max_logprob_mean"])) if values["max_logprob_mean"] else 0.0,
            "entropy_mean": float(np.mean(values["entropy_mean"])) if values["entropy_mean"] else 0.0,
            "count": float(len(values["margin_mean"])),
        }

    def _proto_expert_tc_local_calibration_params(self, task_id, ref):
        if not bool(self.proto_expert_tc_local_calib_enabled):
            return 1.0, 0.0

        stats = self.proto_expert_tc_local_calib_stats.get(int(task_id))
        if not stats:
            return 1.0, 0.0

        eps = max(1.0e-12, float(self.proto_expert_tc_local_calib_eps))
        scale_key = "std" if self.proto_expert_tc_local_calib_scale_stat in {"std", "sigma"} else "margin_mean"
        task_value = max(eps, float(stats.get(scale_key, 1.0)))
        ref_value = max(eps, float(ref.get(scale_key, 1.0)))
        raw_temp = task_value / ref_value
        blend = max(0.0, min(1.0, float(self.proto_expert_tc_local_calib_blend)))
        temp_mult = 1.0 + blend * (raw_temp - 1.0)
        temp_mult = max(
            float(self.proto_expert_tc_local_calib_min_temp),
            min(float(self.proto_expert_tc_local_calib_max_temp), temp_mult),
        )

        bias_blend = max(0.0, min(1.0, float(self.proto_expert_tc_local_calib_bias_blend)))
        bias = -bias_blend * (
            float(stats.get("max_logprob_mean", 0.0)) - float(ref.get("max_logprob_mean", 0.0))
        )
        bias_clip = max(0.0, float(self.proto_expert_tc_local_calib_bias_clip))
        if bias_clip > 0.0:
            bias = max(-bias_clip, min(bias_clip, bias))
        return float(temp_mult), float(bias)

    def _proto_expert_bank_matrix(self, bank, device, dtype):
        total_classes = int(self.fc.out_features) if self.fc is not None else int(self._cur_task + 1) * int(self.increment)
        prototypes = torch.zeros(total_classes, int(self.feature_dim), device=device, dtype=dtype)
        valid = torch.zeros(total_classes, device=device, dtype=torch.bool)
        for task_id in self._proto_expert_task_ids():
            entry = bank.get(int(task_id), None)
            if not entry:
                continue
            class_ids = entry["class_ids"].to(device=device, dtype=torch.long)
            values = entry["prototypes"].to(device=device, dtype=dtype)
            keep = (class_ids >= 0) & (class_ids < total_classes)
            if not bool(keep.any().item()):
                continue
            prototypes[class_ids[keep]] = values[keep]
            valid[class_ids[keep]] = True
        return prototypes, valid

    def _ease_lite_class_task_id(self, class_id):
        class_id = int(class_id)
        if self.init_cls == self.increment:
            return int(class_id // self.increment)
        if class_id < self.init_cls:
            return 0
        return int((class_id - self.init_cls) // self.increment) + 1

    def _clone_ease_lite_bank(self, bank):
        return {(int(cls), int(subspace)): value.detach().cpu().clone() for (cls, subspace), value in bank.items()}

    def _clone_tuna_bank(self, bank):
        return {int(cls): value.detach().cpu().clone() for cls, value in bank.items()}

    def _residual_anchor_rebuild_matrices(self):
        total_classes = int(self.fc.out_features) if self.fc is not None else int(self._task_class_range(self._cur_task)[1])
        dim = int(self.feature_dim)

        def build(bank):
            prototypes = torch.zeros(total_classes, dim, dtype=torch.float32)
            valid = torch.zeros(total_classes, dtype=torch.bool)
            for class_id, proto in bank.items():
                class_id = int(class_id)
                if class_id < 0 or class_id >= total_classes:
                    continue
                prototypes[class_id] = proto.detach().cpu().float()
                valid[class_id] = True
            return F.normalize(prototypes, dim=1), valid

        self.residual_anchor_core_proto_matrix, self.residual_anchor_core_valid_matrix = build(
            self.residual_anchor_core_bank
        )
        self.residual_anchor_residual_proto_matrix, self.residual_anchor_residual_valid_matrix = build(
            self.residual_anchor_residual_bank
        )

    def backup_residual_anchor_state(self):
        return {
            "core": self._clone_tuna_bank(self.residual_anchor_core_bank),
            "residual": self._clone_tuna_bank(self.residual_anchor_residual_bank),
            "core_proto": None
            if self.residual_anchor_core_proto_matrix is None
            else self.residual_anchor_core_proto_matrix.detach().cpu().clone(),
            "core_valid": None
            if self.residual_anchor_core_valid_matrix is None
            else self.residual_anchor_core_valid_matrix.detach().cpu().clone(),
            "residual_proto": None
            if self.residual_anchor_residual_proto_matrix is None
            else self.residual_anchor_residual_proto_matrix.detach().cpu().clone(),
            "residual_valid": None
            if self.residual_anchor_residual_valid_matrix is None
            else self.residual_anchor_residual_valid_matrix.detach().cpu().clone(),
        }

    def restore_residual_anchor_state(self, state):
        if state is None:
            return
        self.residual_anchor_core_bank = self._clone_tuna_bank(state.get("core", {}))
        self.residual_anchor_residual_bank = self._clone_tuna_bank(state.get("residual", {}))
        self.residual_anchor_core_proto_matrix = (
            None if state.get("core_proto", None) is None else state["core_proto"].detach().cpu().clone()
        )
        self.residual_anchor_core_valid_matrix = (
            None if state.get("core_valid", None) is None else state["core_valid"].detach().cpu().clone()
        )
        self.residual_anchor_residual_proto_matrix = (
            None
            if state.get("residual_proto", None) is None
            else state["residual_proto"].detach().cpu().clone()
        )
        self.residual_anchor_residual_valid_matrix = (
            None
            if state.get("residual_valid", None) is None
            else state["residual_valid"].detach().cpu().clone()
        )

    @torch.no_grad()
    def refresh_residual_anchor_bank(self, train_loader, task_id, use_new=True):
        if not bool(self.residual_anchor_enabled):
            return
        if self.fc is None:
            return

        self.image_encoder.eval()
        task_id = int(task_id)
        start_cls, end_cls = self._task_class_range(task_id)
        class_ids = torch.arange(start_cls, end_cls, dtype=torch.long)
        class_count = int(end_cls - start_cls)
        dim = int(self.feature_dim)
        core_sum = torch.zeros(class_count, dim, dtype=torch.float32)
        residual_sum = torch.zeros(class_count, dim, dtype=torch.float32)
        counts = torch.zeros(class_count, dtype=torch.float32)

        for _, inputs, targets in train_loader:
            inputs = inputs.to(self._device)
            targets = targets.to(self._device)
            local_targets = (targets - int(start_cls)).detach().cpu().long()
            valid = (local_targets >= 0) & (local_targets < class_count)
            if not bool(valid.any().item()):
                continue

            core_features = self.forward_core_features(inputs, use_new=use_new).detach().float().cpu()
            specific_features = self.encode_task_features(inputs, task_id, use_new=use_new).detach().float().cpu()
            residual_features = specific_features - core_features
            local_valid = local_targets[valid]
            core_sum.index_add_(0, local_valid, core_features[valid])
            residual_sum.index_add_(0, local_valid, residual_features[valid])
            counts.index_add_(0, local_valid, torch.ones_like(local_valid, dtype=torch.float32))

        observed = counts > 0
        counts_safe = torch.clamp(counts, min=1.0).view(-1, 1)
        core_proto = F.normalize(core_sum / counts_safe, dim=1)
        residual_proto = F.normalize(residual_sum / counts_safe, dim=1)
        for local_idx, class_id in enumerate(class_ids.tolist()):
            if not bool(observed[local_idx].item()):
                continue
            class_id = int(class_id)
            self.residual_anchor_core_bank[class_id] = core_proto[local_idx].detach().cpu()
            self.residual_anchor_residual_bank[class_id] = residual_proto[local_idx].detach().cpu()

        self._residual_anchor_rebuild_matrices()
        logging.info(
            (
                "[cllora_hybrid][residual_anchor_bank] task=%d classes=%d-%d samples=%d "
                "core=%d residual=%d core_w=%.3f res_w=%.3f zscore=%.0f"
            ),
            task_id,
            int(start_cls),
            int(end_cls) - 1,
            int(counts.sum().item()),
            len(self.residual_anchor_core_bank),
            len(self.residual_anchor_residual_bank),
            float(self.residual_anchor_core_weight),
            float(self.residual_anchor_residual_weight),
            1.0 if self.residual_anchor_zscore_residual else 0.0,
        )

    def _tuna_ref_rebuild_matrices(self):
        total_classes = int(self.fc.out_features) if self.fc is not None else int(self._task_class_range(self._cur_task)[1])
        dim = int(self.feature_dim)

        def build(bank):
            prototypes = torch.zeros(total_classes, dim, dtype=torch.float32)
            valid = torch.zeros(total_classes, dtype=torch.bool)
            for class_id, proto in bank.items():
                class_id = int(class_id)
                if class_id < 0 or class_id >= total_classes:
                    continue
                prototypes[class_id] = proto.detach().cpu().float()
                valid[class_id] = True
            return F.normalize(prototypes, dim=1), valid

        self.tuna_ref_proto_matrix, self.tuna_ref_valid_matrix = build(self.tuna_ref_bank)
        self.tuna_universal_proto_matrix, self.tuna_universal_valid_matrix = build(self.tuna_universal_bank)
        self.tuna_specific_proto_matrix, self.tuna_specific_valid_matrix = build(self.tuna_specific_bank)

    def backup_tuna_ref_state(self):
        return {
            "ref": self._clone_tuna_bank(self.tuna_ref_bank),
            "universal": self._clone_tuna_bank(self.tuna_universal_bank),
            "specific": self._clone_tuna_bank(self.tuna_specific_bank),
            "ref_proto": None if self.tuna_ref_proto_matrix is None else self.tuna_ref_proto_matrix.detach().cpu().clone(),
            "ref_valid": None if self.tuna_ref_valid_matrix is None else self.tuna_ref_valid_matrix.detach().cpu().clone(),
            "universal_proto": None
            if self.tuna_universal_proto_matrix is None
            else self.tuna_universal_proto_matrix.detach().cpu().clone(),
            "universal_valid": None
            if self.tuna_universal_valid_matrix is None
            else self.tuna_universal_valid_matrix.detach().cpu().clone(),
            "specific_proto": None
            if self.tuna_specific_proto_matrix is None
            else self.tuna_specific_proto_matrix.detach().cpu().clone(),
            "specific_valid": None
            if self.tuna_specific_valid_matrix is None
            else self.tuna_specific_valid_matrix.detach().cpu().clone(),
        }

    def restore_tuna_ref_state(self, state):
        if state is None:
            return
        self.tuna_ref_bank = self._clone_tuna_bank(state.get("ref", {}))
        self.tuna_universal_bank = self._clone_tuna_bank(state.get("universal", {}))
        self.tuna_specific_bank = self._clone_tuna_bank(state.get("specific", {}))
        self.tuna_ref_proto_matrix = (
            None if state.get("ref_proto", None) is None else state["ref_proto"].detach().cpu().clone()
        )
        self.tuna_ref_valid_matrix = (
            None if state.get("ref_valid", None) is None else state["ref_valid"].detach().cpu().clone()
        )
        self.tuna_universal_proto_matrix = (
            None
            if state.get("universal_proto", None) is None
            else state["universal_proto"].detach().cpu().clone()
        )
        self.tuna_universal_valid_matrix = (
            None
            if state.get("universal_valid", None) is None
            else state["universal_valid"].detach().cpu().clone()
        )
        self.tuna_specific_proto_matrix = (
            None
            if state.get("specific_proto", None) is None
            else state["specific_proto"].detach().cpu().clone()
        )
        self.tuna_specific_valid_matrix = (
            None
            if state.get("specific_valid", None) is None
            else state["specific_valid"].detach().cpu().clone()
        )

    @torch.no_grad()
    def refresh_tuna_ref_bank(self, train_loader, task_id, use_new=True):
        if not bool(self.tuna_ref_enabled):
            return
        if self.fc is None:
            return

        self.image_encoder.eval()
        if self.router_encoder is not None:
            self.router_encoder.eval()
        task_id = int(task_id)
        start_cls, end_cls = self._task_class_range(task_id)
        class_ids = torch.arange(start_cls, end_cls, dtype=torch.long)
        class_count = int(end_cls - start_cls)
        dim = int(self.feature_dim)
        ref_sum = torch.zeros(class_count, dim, dtype=torch.float32)
        universal_sum = torch.zeros(class_count, dim, dtype=torch.float32)
        specific_sum = torch.zeros(class_count, dim, dtype=torch.float32)
        counts = torch.zeros(class_count, dtype=torch.float32)

        for _, inputs, targets in train_loader:
            inputs = inputs.to(self._device)
            targets = targets.to(self._device)
            local_targets = (targets - int(start_cls)).detach().cpu().long()
            valid = (local_targets >= 0) & (local_targets < class_count)
            if not bool(valid.any().item()):
                continue
            local_valid = local_targets[valid]
            ref_features = self.forward_tuna_ref_features(inputs, use_new=use_new).detach().float().cpu()
            universal_features = self.forward_shared_features(inputs, use_new=use_new).detach().float().cpu()
            specific_features = self.encode_task_features(inputs, task_id, use_new=use_new).detach().float().cpu()
            ref_sum.index_add_(0, local_valid, ref_features[valid])
            universal_sum.index_add_(0, local_valid, universal_features[valid])
            specific_sum.index_add_(0, local_valid, specific_features[valid])
            counts.index_add_(0, local_valid, torch.ones_like(local_valid, dtype=torch.float32))

        observed = counts > 0
        counts_safe = torch.clamp(counts, min=1.0).view(-1, 1)
        ref_proto = F.normalize(ref_sum / counts_safe, dim=1)
        universal_proto = F.normalize(universal_sum / counts_safe, dim=1)
        specific_proto = F.normalize(specific_sum / counts_safe, dim=1)
        for local_idx, class_id in enumerate(class_ids.tolist()):
            if not bool(observed[local_idx].item()):
                continue
            class_id = int(class_id)
            self.tuna_ref_bank[class_id] = ref_proto[local_idx].detach().cpu()
            self.tuna_universal_bank[class_id] = universal_proto[local_idx].detach().cpu()
            self.tuna_specific_bank[class_id] = specific_proto[local_idx].detach().cpu()

        self._tuna_ref_rebuild_matrices()
        logging.info(
            "[cllora_hybrid][tuna_ref_bank] task=%d classes=%d-%d samples=%d ref=%d universal=%d specific=%d mode=%s topk=%d beta=%.3f",
            task_id,
            int(start_cls),
            int(end_cls) - 1,
            int(counts.sum().item()),
            len(self.tuna_ref_bank),
            len(self.tuna_universal_bank),
            len(self.tuna_specific_bank),
            self.tuna_ref_mode,
            int(self.tuna_ref_topk),
            float(self.tuna_ref_beta),
        )

    def backup_ease_lite_state(self):
        return {
            "observed": self._clone_ease_lite_bank(self.ease_lite_observed_bank),
            "completed": self._clone_ease_lite_bank(self.ease_lite_completed_bank),
            "proto": None if self.ease_lite_proto_matrix is None else self.ease_lite_proto_matrix.detach().cpu().clone(),
            "valid": None if self.ease_lite_valid_matrix is None else self.ease_lite_valid_matrix.detach().cpu().clone(),
            "seen": int(self.ease_lite_seen_task_count),
            "complemented": int(self.ease_lite_last_complemented),
        }

    def restore_ease_lite_state(self, state):
        if state is None:
            return
        self.ease_lite_observed_bank = self._clone_ease_lite_bank(state.get("observed", {}))
        self.ease_lite_completed_bank = self._clone_ease_lite_bank(state.get("completed", {}))
        proto = state.get("proto", None)
        valid = state.get("valid", None)
        self.ease_lite_proto_matrix = None if proto is None else proto.detach().cpu().clone()
        self.ease_lite_valid_matrix = None if valid is None else valid.detach().cpu().clone()
        self.ease_lite_seen_task_count = int(state.get("seen", 0))
        self.ease_lite_last_complemented = int(state.get("complemented", 0))

    def _ease_lite_rebuild_matrix(self, task_id):
        total_classes = int(self.fc.out_features) if self.fc is not None else int(self._task_class_range(task_id)[1])
        num_subspaces = int(task_id) + 1
        dim = int(self.feature_dim)
        prototypes = torch.zeros(total_classes, num_subspaces, dim, dtype=torch.float32)
        valid = torch.zeros(total_classes, num_subspaces, dtype=torch.bool)
        for (class_id, subspace_id), proto in self.ease_lite_completed_bank.items():
            class_id = int(class_id)
            subspace_id = int(subspace_id)
            if class_id < 0 or class_id >= total_classes or subspace_id < 0 or subspace_id >= num_subspaces:
                continue
            prototypes[class_id, subspace_id] = proto.detach().cpu().float()
            valid[class_id, subspace_id] = True
        self.ease_lite_proto_matrix = F.normalize(prototypes, dim=2)
        self.ease_lite_valid_matrix = valid
        self.ease_lite_seen_task_count = num_subspaces

    def _ease_lite_complement_task(self, task_id):
        if not bool(self.ease_lite_complement) or int(task_id) <= 0:
            self.ease_lite_last_complemented = 0
            return 0

        task_id = int(task_id)
        cur_start, cur_end = self._task_class_range(task_id)
        current_classes = list(range(int(cur_start), int(cur_end)))
        tau = max(float(self.ease_lite_complement_temperature), 1.0e-6)
        complemented = 0
        for old_task in range(task_id):
            old_start, old_end = self._task_class_range(old_task)
            for class_id in range(int(old_start), int(old_end)):
                target_key = (int(class_id), task_id)
                if target_key in self.ease_lite_completed_bank:
                    continue
                source_subspace = self._ease_lite_class_task_id(class_id)
                source_proto = self.ease_lite_completed_bank.get((int(class_id), int(source_subspace)), None)
                if source_proto is None:
                    continue

                source_current = []
                target_current = []
                for cur_class in current_classes:
                    src_key = (int(cur_class), int(source_subspace))
                    tgt_key = (int(cur_class), task_id)
                    if src_key not in self.ease_lite_completed_bank or tgt_key not in self.ease_lite_completed_bank:
                        continue
                    source_current.append(self.ease_lite_completed_bank[src_key])
                    target_current.append(self.ease_lite_completed_bank[tgt_key])
                if len(source_current) == 0:
                    continue

                src_matrix = F.normalize(torch.stack(source_current, dim=0).float(), dim=1)
                tgt_matrix = F.normalize(torch.stack(target_current, dim=0).float(), dim=1)
                source_proto = F.normalize(source_proto.view(1, -1).float(), dim=1)
                sims = torch.matmul(src_matrix, source_proto.t()).squeeze(1)
                topk = int(self.ease_lite_complement_topk)
                if topk > 0 and topk < sims.numel():
                    values, indices = torch.topk(sims, k=topk, largest=True, sorted=False)
                    weights = torch.softmax(values / tau, dim=0)
                    complement = torch.sum(tgt_matrix[indices] * weights.view(-1, 1), dim=0)
                else:
                    weights = torch.softmax(sims / tau, dim=0)
                    complement = torch.sum(tgt_matrix * weights.view(-1, 1), dim=0)
                self.ease_lite_completed_bank[target_key] = F.normalize(complement.view(1, -1), dim=1).squeeze(0).cpu()
                complemented += 1

        self.ease_lite_last_complemented = int(complemented)
        return complemented

    @torch.no_grad()
    def refresh_ease_lite_bank(self, train_loader, task_id, use_new=True):
        if not bool(self.ease_lite_enabled):
            return
        if self.fc is None:
            return

        self.image_encoder.eval()
        task_id = int(task_id)
        start_cls, end_cls = self._task_class_range(task_id)
        class_ids = torch.arange(start_cls, end_cls, dtype=torch.long)
        class_count = int(end_cls - start_cls)
        dim = int(self.feature_dim)
        subspace_sums = {
            int(subspace_id): torch.zeros(class_count, dim, dtype=torch.float32)
            for subspace_id in range(task_id + 1)
        }
        counts = torch.zeros(class_count, dtype=torch.float32)

        for _, inputs, targets in train_loader:
            inputs = inputs.to(self._device)
            targets = targets.to(self._device)
            local_targets = (targets - int(start_cls)).detach().cpu().long()
            valid = (local_targets >= 0) & (local_targets < class_count)
            if not bool(valid.any().item()):
                continue
            local_valid = local_targets[valid]
            for subspace_id in range(task_id + 1):
                features = self.encode_task_features(inputs, subspace_id, use_new=use_new)
                subspace_sums[int(subspace_id)].index_add_(
                    0,
                    local_valid,
                    features.detach().float().cpu()[valid],
                )
            counts.index_add_(0, local_valid, torch.ones_like(local_valid, dtype=torch.float32))

        observed_mask = counts > 0
        counts_safe = torch.clamp(counts, min=1.0).view(-1, 1)
        for subspace_id in range(task_id + 1):
            prototypes = F.normalize(subspace_sums[int(subspace_id)] / counts_safe, dim=1)
            for local_idx, class_id in enumerate(class_ids.tolist()):
                if not bool(observed_mask[local_idx].item()):
                    continue
                key = (int(class_id), int(subspace_id))
                proto = prototypes[local_idx].detach().cpu()
                self.ease_lite_observed_bank[key] = proto
                self.ease_lite_completed_bank[key] = proto

        complemented = self._ease_lite_complement_task(task_id)
        self._ease_lite_rebuild_matrix(task_id)
        valid_rate = 0.0
        if self.ease_lite_valid_matrix is not None and self.ease_lite_valid_matrix.numel() > 0:
            valid_rate = float(self.ease_lite_valid_matrix.float().mean().item())
        logging.info(
            "[cllora_hybrid][ease_lite_bank] task=%d classes=%d-%d subspaces=%d samples=%d "
            "observed=%d completed=%d complemented=%d valid=%.4f alpha=%.3f comp_tau=%.3f",
            task_id,
            int(start_cls),
            int(end_cls) - 1,
            task_id + 1,
            int(counts.sum().item()),
            len(self.ease_lite_observed_bank),
            len(self.ease_lite_completed_bank),
            int(complemented),
            valid_rate,
            float(self.ease_lite_alpha),
            float(self.ease_lite_complement_temperature),
        )

    def _proto_expert_task_scores(self, class_scores, valid_mask, task_ids):
        scores = []
        for task_id in task_ids:
            start_cls, end_cls = self._task_class_range(int(task_id))
            task_scores = class_scores[:, start_cls:end_cls]
            task_valid = valid_mask[start_cls:end_cls]
            if task_scores.numel() == 0 or not bool(task_valid.any().item()):
                scores.append(torch.full((class_scores.size(0),), -1.0e9, device=class_scores.device, dtype=class_scores.dtype))
                continue
            task_scores = task_scores[:, task_valid]
            if self.proto_expert_task_score in {"mean", "avg"}:
                scores.append(task_scores.mean(dim=1))
            elif self.proto_expert_task_score in {"logsumexp", "lse"}:
                scores.append(torch.logsumexp(task_scores, dim=1))
            else:
                scores.append(task_scores.max(dim=1).values)
        return torch.stack(scores, dim=1)

    def _proto_expert_centroid_matrix(self, bank, task_ids, device, dtype):
        centroids = []
        for task_id in task_ids:
            entry = bank.get(int(task_id), None)
            if not entry:
                return None
            prototypes = entry["prototypes"].to(device=device, dtype=dtype)
            if prototypes.numel() == 0:
                return None
            centroid = F.normalize(prototypes.mean(dim=0, keepdim=True), dim=1).squeeze(0)
            centroids.append(centroid)
        if not centroids:
            return None
        return torch.stack(centroids, dim=0)

    def _proto_expert_similarity_matrix(self, task_ids, device, dtype):
        if len(task_ids) <= 1:
            return None

        sim_terms = []
        core_centroids = self._proto_expert_centroid_matrix(
            self.proto_expert_core_bank, task_ids, device, dtype
        )
        if core_centroids is not None:
            sim_terms.append(core_centroids @ core_centroids.t())

        full_centroids = self._proto_expert_centroid_matrix(
            self.proto_expert_full_bank, task_ids, device, dtype
        )
        if full_centroids is not None:
            sim_terms.append(full_centroids @ full_centroids.t())

        if not sim_terms:
            return None

        sim = torch.stack(sim_terms, dim=0).mean(dim=0)
        sim = torch.clamp((sim + 1.0) * 0.5, min=0.0)
        sim.fill_diagonal_(1.0)

        topk = int(self.proto_expert_similarity_topk)
        if topk > 0 and topk < int(sim.size(1)):
            keep = torch.zeros_like(sim, dtype=torch.bool)
            keep_idx = torch.topk(sim, k=max(1, topk), dim=1, largest=True).indices
            keep.scatter_(1, keep_idx, True)
            keep.fill_diagonal_(True)
            sim = sim.masked_fill(~keep, 0.0)

        return sim / sim.sum(dim=1, keepdim=True).clamp_min(1e-6)

    def _proto_expert_log_similarity_graph(self, task_ids, similarity):
        if similarity is None or len(task_ids) <= 1:
            return

        sim_cpu = similarity.detach().float().cpu()
        offdiag = sim_cpu.clone()
        offdiag.fill_diagonal_(0.0)
        nn_values, nn_pos = offdiag.max(dim=1)
        nn_pairs = []
        for row, task_id in enumerate(task_ids):
            nn_task = int(task_ids[int(nn_pos[row].item())])
            nn_pairs.append("%d->%d:%.3f" % (int(task_id), nn_task, float(nn_values[row].item())))

        logging.info(
            "[cllora_hybrid][proto_expert_simgraph] tasks=%s alpha=%.3f topk=%d offdiag_mean=%.4f offdiag_max=%.4f nn=%s",
            ",".join(str(int(t)) for t in task_ids),
            float(self.proto_expert_similarity_alpha),
            int(self.proto_expert_similarity_topk),
            float(offdiag.mean().item()),
            float(offdiag.max().item()),
            " ".join(nn_pairs),
        )

    @torch.no_grad()
    def refresh_proto_expert_bank(self, train_loader, task_id, use_new=True):
        if not bool(self.proto_expert_enabled):
            return
        if self.fc is None:
            return

        self.image_encoder.eval()
        task_id = int(task_id)
        start_cls, end_cls = self._task_class_range(task_id)
        class_ids = torch.arange(start_cls, end_cls, dtype=torch.long)
        class_count = int(end_cls - start_cls)
        dim = int(self.feature_dim)
        core_sum = torch.zeros(class_count, dim)
        full_sum = torch.zeros(class_count, dim)
        counts = torch.zeros(class_count)

        for _, inputs, targets in train_loader:
            inputs = inputs.to(self._device)
            targets = targets.to(self._device)
            local_targets = (targets - int(start_cls)).detach().cpu().long()
            valid = (local_targets >= 0) & (local_targets < class_count)
            if not bool(valid.any().item()):
                continue

            backups = self._proto_expert_drop_all_seen()
            try:
                core_features = self.encode_task_features(inputs, task_id, use_new=use_new)
            finally:
                self._proto_expert_restore_dropped(backups)
            full_features = self.encode_task_features(inputs, task_id, use_new=use_new)

            local_targets = local_targets[valid]
            core_sum.index_add_(0, local_targets, core_features.detach().float().cpu()[valid])
            full_sum.index_add_(0, local_targets, full_features.detach().float().cpu()[valid])
            counts.index_add_(0, local_targets, torch.ones_like(local_targets, dtype=torch.float))

        counts = torch.clamp(counts, min=1.0).view(-1, 1)
        core_proto = F.normalize(core_sum / counts, dim=1)
        full_proto = F.normalize(full_sum / counts, dim=1)
        self.proto_expert_core_bank[task_id] = {
            "class_ids": class_ids.cpu(),
            "prototypes": core_proto.cpu(),
        }
        self.proto_expert_full_bank[task_id] = {
            "class_ids": class_ids.cpu(),
            "prototypes": full_proto.cpu(),
        }
        self._proto_expert_tc_update_local_calibration(task_id)
        logging.info(
            "[cllora_hybrid][proto_expert_bank] task=%d classes=%d-%d samples=%d core_norm=%.4f full_norm=%.4f topk=%d mode=%s",
            task_id,
            start_cls,
            end_cls - 1,
            int(counts.sum().item()),
            float(core_proto.norm(dim=1).mean().item()),
            float(full_proto.norm(dim=1).mean().item()),
            int(self.proto_expert_topk),
            self.proto_expert_mode,
        )
        if bool(self.proto_expert_similarity_enabled):
            task_ids = self._proto_expert_task_ids()
            similarity = self._proto_expert_similarity_matrix(
                task_ids,
                device=torch.device("cpu"),
                dtype=torch.float32,
            )
            self._proto_expert_log_similarity_graph(task_ids, similarity)

    @torch.no_grad()
    def _interface_proto_task_conditioned(
        self,
        image,
        task_ids,
        task_ids_tensor,
        task_scores,
        raw_task_scores,
        topk_pos,
        selected_task_ids,
        route_margin,
        target_task_ids=None,
        target_labels=None,
        use_new=True,
    ):
        total_classes = int(self.fc.out_features)
        outputs = torch.full(
            (image.size(0), total_classes),
            -1.0e9,
            device=image.device,
            dtype=task_scores.dtype,
        )
        prior_logits = self._proto_expert_task_prior_logits(task_scores)
        selected_prior_logits = prior_logits.gather(1, topk_pos)
        task_temp = max(1.0e-6, float(self.proto_expert_task_prior_temperature))
        local_temp = max(1.0e-6, float(self.proto_expert_local_temperature))
        local_calib_ref = self._proto_expert_tc_local_calibration_reference()
        task_log_prior = F.log_softmax(selected_prior_logits / task_temp, dim=1)

        candidate_margins = torch.zeros(
            (image.size(0), selected_task_ids.size(1)),
            device=image.device,
            dtype=task_scores.dtype,
        )
        candidate_best_scores = torch.full_like(candidate_margins, -1.0e9)
        candidate_temp_mult = torch.ones_like(candidate_margins)
        candidate_local_bias = torch.zeros_like(candidate_margins)
        candidate_entropy = torch.zeros_like(candidate_margins)
        candidate_norm_margins = torch.zeros_like(candidate_margins)
        candidate_local_std = torch.ones_like(candidate_margins)

        for pos in range(selected_task_ids.size(1)):
            pos_prior = task_log_prior[:, pos]
            for task_id in task_ids:
                sample_mask = selected_task_ids[:, pos] == int(task_id)
                if not bool(sample_mask.any().item()):
                    continue
                start_cls, end_cls = self._task_class_range(int(task_id))
                image_features = self.encode_task_features(image[sample_mask], int(task_id), use_new=use_new)
                local_logits = self.fc.forward_all(
                    image_features,
                    int(task_id),
                    inc=self.increment,
                    feature_dim=self.feature_dim,
                )
                local_logits = self._apply_logit_calibration(local_logits, int(task_id))
                temp_mult, local_bias = self._proto_expert_tc_local_calibration_params(
                    int(task_id),
                    local_calib_ref,
                )
                effective_local_temp = max(1.0e-6, local_temp * float(temp_mult))
                local_log_probs = F.log_softmax(local_logits / effective_local_temp, dim=1)
                local_probs = local_log_probs.exp()
                local_entropy = -(local_probs * local_log_probs).sum(dim=1)
                scored_local_log_probs = local_log_probs + local_logits.new_tensor(float(local_bias))
                local_top = torch.topk(
                    scored_local_log_probs,
                    k=min(2, int(scored_local_log_probs.size(1))),
                    dim=1,
                ).values
                if local_top.size(1) > 1:
                    local_margin = local_top[:, 0] - local_top[:, 1]
                else:
                    local_margin = torch.ones_like(local_top[:, 0])
                local_std = scored_local_log_probs.detach().std(dim=1, unbiased=False).clamp_min(
                    max(1.0e-12, float(self.proto_expert_tc_online_conf_eps))
                )
                local_norm_margin = local_margin / local_std
                rows = sample_mask.nonzero(as_tuple=False).flatten()
                candidate_margins[rows, pos] = local_margin
                candidate_best_scores[rows, pos] = local_top[:, 0]
                candidate_temp_mult[rows, pos] = float(temp_mult)
                candidate_local_bias[rows, pos] = float(local_bias)
                candidate_entropy[rows, pos] = local_entropy
                candidate_norm_margins[rows, pos] = local_norm_margin
                candidate_local_std[rows, pos] = local_std
                calibrated_logits = (
                    float(self.proto_expert_task_prior_weight) * pos_prior[sample_mask].unsqueeze(1)
                    + float(self.proto_expert_local_weight) * scored_local_log_probs
                )
                outputs[sample_mask, start_cls:end_cls] = calibrated_logits

        online_conf_offset = torch.zeros_like(candidate_margins)
        online_conf_evidence = torch.zeros_like(candidate_margins)
        valid_candidate_mask = candidate_best_scores > -1.0e8
        if bool(self.proto_expert_tc_online_conf_enabled) and bool(valid_candidate_mask.any().item()):
            score_mode = str(self.proto_expert_tc_online_conf_score).lower()
            if score_mode in {"norm_margin", "margin_over_std", "scale_invariant", "scaled_margin"}:
                confidence_signal = candidate_norm_margins
            else:
                confidence_signal = candidate_margins
            online_conf_evidence = (
                float(self.proto_expert_tc_online_conf_margin_weight) * confidence_signal
                - float(self.proto_expert_tc_online_conf_entropy_weight) * candidate_entropy
            )
            evidence_mask = valid_candidate_mask.to(dtype=online_conf_evidence.dtype)
            evidence_count = evidence_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
            evidence_mean = (online_conf_evidence * evidence_mask).sum(dim=1, keepdim=True) / evidence_count
            centered_evidence = (online_conf_evidence - evidence_mean).masked_fill(~valid_candidate_mask, 0.0)
            online_conf_offset = float(self.proto_expert_tc_online_conf_weight) * centered_evidence
            conf_clip = float(self.proto_expert_tc_online_conf_clip)
            if conf_clip > 0.0:
                online_conf_offset = torch.clamp(online_conf_offset, min=-conf_clip, max=conf_clip)

            for pos in range(selected_task_ids.size(1)):
                for task_id in task_ids:
                    sample_mask = selected_task_ids[:, pos] == int(task_id)
                    if not bool(sample_mask.any().item()):
                        continue
                    start_cls, end_cls = self._task_class_range(int(task_id))
                    outputs[sample_mask, start_cls:end_cls] = (
                        outputs[sample_mask, start_cls:end_cls]
                        + online_conf_offset[sample_mask, pos].unsqueeze(1)
                    )

        prior_top_values = torch.topk(
            selected_prior_logits,
            k=min(2, int(selected_prior_logits.size(1))),
            dim=1,
            largest=True,
        ).values
        if prior_top_values.size(1) > 1:
            prior_margin = prior_top_values[:, 0] - prior_top_values[:, 1]
        else:
            prior_margin = torch.ones(image.size(0), device=image.device, dtype=task_scores.dtype)

        ranked_top = torch.topk(task_scores, k=min(3, int(task_scores.size(1))), dim=1, largest=True).indices
        ranked_task_ids = task_ids_tensor[ranked_top]
        final_pred = outputs.argmax(dim=1)
        final_task_ids = self._targets_to_task_ids(final_pred)

        meta = {
            "mode": "proto_expert_router",
            "topk": float(selected_task_ids.size(1)),
            "num_seen_tasks": float(len(task_ids)),
            "fallback_rate": 0.0,
            "avg_specific_forwards": float(selected_task_ids.size(1)),
            "relative_specific_cost": float(selected_task_ids.size(1) / max(1, len(task_ids))),
            "mean_margin": float(route_margin.detach().mean().item()),
            "mean_entropy": 0.0,
            "proto_expert_class_margin": float(candidate_margins.detach().mean().item()),
            "proto_expert_router_score_std": float(task_scores.detach().std(dim=1, unbiased=False).mean().item()),
            "proto_expert_rerank": 0.0,
            "proto_expert_similarity": 0.0,
            "proto_expert_similarity_alpha": float(self.proto_expert_similarity_alpha),
            "proto_expert_similarity_delta": 0.0,
            "proto_expert_similarity_neighbor_mass": 0.0,
            "proto_expert_task_conditioned": 1.0,
            "proto_expert_tc_task_temp": float(self.proto_expert_task_prior_temperature),
            "proto_expert_tc_local_temp": float(self.proto_expert_local_temperature),
            "proto_expert_tc_prior_weight": float(self.proto_expert_task_prior_weight),
            "proto_expert_tc_local_weight": float(self.proto_expert_local_weight),
            "proto_expert_tc_prior_margin": float(prior_margin.detach().mean().item()),
            "proto_expert_tc_best_local": float(candidate_best_scores.detach().max(dim=1).values.mean().item()),
            "proto_expert_tc_local_calib": float(1.0 if self.proto_expert_tc_local_calib_enabled else 0.0),
            "proto_expert_tc_calib_tasks": float(local_calib_ref.get("count", 0.0)),
            "proto_expert_tc_calib_ref_margin": float(local_calib_ref.get("margin_mean", 0.0)),
            "proto_expert_tc_calib_ref_std": float(local_calib_ref.get("std", 0.0)),
            "proto_expert_tc_calib_ref_maxlp": float(local_calib_ref.get("max_logprob_mean", 0.0)),
            "proto_expert_tc_online_conf": float(1.0 if self.proto_expert_tc_online_conf_enabled else 0.0),
            "proto_expert_tc_online_conf_weight": float(self.proto_expert_tc_online_conf_weight),
            "proto_expert_tc_online_conf_clip": float(self.proto_expert_tc_online_conf_clip),
            "proto_expert_tc_online_conf_score_id": float(
                1.0
                if str(self.proto_expert_tc_online_conf_score).lower()
                in {"norm_margin", "margin_over_std", "scale_invariant", "scaled_margin"}
                else 0.0
            ),
        }
        if bool(valid_candidate_mask.any().item()):
            valid_temp = candidate_temp_mult[valid_candidate_mask]
            valid_bias = candidate_local_bias[valid_candidate_mask]
            meta["proto_expert_tc_calib_temp_mean"] = float(valid_temp.detach().mean().item())
            meta["proto_expert_tc_calib_temp_std"] = float(valid_temp.detach().std(unbiased=False).item())
            meta["proto_expert_tc_calib_bias_mean"] = float(valid_bias.detach().mean().item())
            meta["proto_expert_tc_calib_bias_abs"] = float(valid_bias.detach().abs().mean().item())
            meta["proto_expert_tc_calib_bias_min"] = float(valid_bias.detach().min().item())
            meta["proto_expert_tc_calib_bias_max"] = float(valid_bias.detach().max().item())
            valid_offset = online_conf_offset[valid_candidate_mask]
            valid_evidence = online_conf_evidence[valid_candidate_mask]
            valid_margin = candidate_margins[valid_candidate_mask]
            valid_entropy = candidate_entropy[valid_candidate_mask]
            valid_norm_margin = candidate_norm_margins[valid_candidate_mask]
            valid_local_std = candidate_local_std[valid_candidate_mask]
            meta["proto_expert_tc_online_conf_offset_abs"] = float(valid_offset.detach().abs().mean().item())
            meta["proto_expert_tc_online_conf_offset_std"] = float(valid_offset.detach().std(unbiased=False).item())
            meta["proto_expert_tc_online_conf_offset_min"] = float(valid_offset.detach().min().item())
            meta["proto_expert_tc_online_conf_offset_max"] = float(valid_offset.detach().max().item())
            meta["proto_expert_tc_online_conf_evidence_std"] = float(valid_evidence.detach().std(unbiased=False).item())
            meta["proto_expert_tc_online_conf_margin"] = float(valid_margin.detach().mean().item())
            meta["proto_expert_tc_online_conf_norm_margin"] = float(valid_norm_margin.detach().mean().item())
            meta["proto_expert_tc_online_conf_local_std"] = float(valid_local_std.detach().mean().item())
            meta["proto_expert_tc_online_conf_entropy"] = float(valid_entropy.detach().mean().item())
        if target_task_ids is not None:
            target_task_ids = target_task_ids.to(device=image.device, dtype=torch.long)
            selected_hit = (selected_task_ids == target_task_ids.view(-1, 1)).any(dim=1)
            raw_topk_pos = torch.topk(raw_task_scores, k=selected_task_ids.size(1), dim=1, largest=True).indices
            raw_selected_task_ids = task_ids_tensor[raw_topk_pos]
            raw_selected_hit = (raw_selected_task_ids == target_task_ids.view(-1, 1)).any(dim=1)
            meta["hit_rate"] = float(selected_hit.float().mean().item())
            meta["hit_at_1"] = float(
                (ranked_task_ids[:, :1] == target_task_ids.view(-1, 1)).any(dim=1).float().mean().item()
            )
            meta["hit_at_2"] = float(
                (ranked_task_ids[:, : min(2, ranked_task_ids.size(1))] == target_task_ids.view(-1, 1))
                .any(dim=1)
                .float()
                .mean()
                .item()
            )
            meta["hit_at_3"] = float((ranked_task_ids == target_task_ids.view(-1, 1)).any(dim=1).float().mean().item())
            meta["missed_true_task_rate"] = float((~selected_hit).float().mean().item())
            meta["proto_expert_raw_hit"] = float(raw_selected_hit.float().mean().item())
            meta["proto_expert_tc_pred_task_hit"] = float((final_task_ids == target_task_ids).float().mean().item())
            meta["proto_expert_tc_selected_hit"] = float(selected_hit.float().mean().item())
        if target_labels is not None:
            target_labels = target_labels.to(device=image.device, dtype=torch.long)
            meta["proto_expert_acc"] = float((final_pred == target_labels).float().mean().item())

        return outputs, meta

    @torch.no_grad()
    def interface_proto_expert(self, image, use_new=True, target_task_ids=None, target_labels=None):
        task_ids = self._proto_expert_task_ids()
        if not task_ids:
            outputs = self._interface_all_tasks(
                image,
                use_new=use_new,
                return_router_info=False,
                target_labels=target_labels,
                target_task_ids=target_task_ids,
            )
            return outputs, {"mode": "all", "topk": self._cur_task + 1, "num_seen_tasks": self._cur_task + 1}

        core_proto, core_valid = self._proto_expert_bank_matrix(
            self.proto_expert_core_bank,
            device=image.device,
            dtype=torch.float32,
        )
        full_proto, full_valid = self._proto_expert_bank_matrix(
            self.proto_expert_full_bank,
            device=image.device,
            dtype=torch.float32,
        )

        backups = self._proto_expert_drop_all_seen()
        try:
            core_features = self.encode_task_features(image, 0, use_new=use_new)
        finally:
            self._proto_expert_restore_dropped(backups)

        core_scores = self._proto_expert_cosine_scores(core_features.float(), core_proto)
        core_scores[:, ~core_valid] = -1.0e9
        if self.proto_expert_mode in {"core_ncm", "shared_ncm", "core"}:
            return core_scores, {
                "mode": "proto_expert_router",
                "topk": 0.0,
                "num_seen_tasks": float(len(task_ids)),
                "fallback_rate": 0.0,
                "avg_specific_forwards": 0.0,
                "relative_specific_cost": 0.0,
            }

        raw_task_scores = self._proto_expert_task_scores(core_scores, core_valid, task_ids)
        task_scores = raw_task_scores
        task_ids_tensor = torch.tensor(task_ids, device=image.device, dtype=torch.long)
        topk = min(max(1, int(self.proto_expert_topk)), int(task_scores.size(1)))
        raw_topk_pos = torch.topk(raw_task_scores, k=topk, dim=1, largest=True).indices
        raw_selected_task_ids = task_ids_tensor[raw_topk_pos]

        similarity_applied = 0.0
        similarity_delta = 0.0
        similarity_neighbor_mass = 0.0
        if (
            bool(self.proto_expert_similarity_enabled)
            and len(task_ids) > 1
            and float(self.proto_expert_similarity_alpha) > 0.0
        ):
            similarity = self._proto_expert_similarity_matrix(
                task_ids,
                device=image.device,
                dtype=raw_task_scores.dtype,
            )
            if similarity is not None:
                alpha = max(0.0, min(1.0, float(self.proto_expert_similarity_alpha)))
                diffused_scores = raw_task_scores @ similarity
                task_scores = (1.0 - alpha) * raw_task_scores + alpha * diffused_scores
                similarity_applied = 1.0
                similarity_delta = float((task_scores - raw_task_scores).abs().detach().mean().item())
                similarity_neighbor_mass = float(
                    (similarity.sum(dim=1) - torch.diag(similarity)).detach().mean().item()
                )

        topk_pos = torch.topk(task_scores, k=topk, dim=1, largest=True).indices
        selected_task_ids = task_ids_tensor[topk_pos]
        top_score_values = torch.topk(task_scores, k=min(2, int(task_scores.size(1))), dim=1, largest=True).values
        if top_score_values.size(1) > 1:
            route_margin = top_score_values[:, 0] - top_score_values[:, 1]
        else:
            route_margin = torch.ones(image.size(0), device=image.device, dtype=core_scores.dtype)

        mode = str(self.proto_expert_mode).lower()
        if mode in {
            "task_calibrated",
            "task_conditioned",
            "task_conditioned_calibrated",
            "tc_calib",
            "tc_calibrated",
            "local_softmax",
            "router_local",
            "hierarchical",
            "hierarchical_calibrated",
        }:
            return self._interface_proto_task_conditioned(
                image,
                task_ids,
                task_ids_tensor,
                task_scores,
                raw_task_scores,
                topk_pos,
                selected_task_ids,
                route_margin,
                target_task_ids=target_task_ids,
                target_labels=target_labels,
                use_new=use_new,
            )

        total_classes = int(self.fc.out_features) if self.fc is not None else int(core_scores.size(1))
        expert_logits = torch.full(
            (image.size(0), total_classes),
            -1.0e9,
            device=image.device,
            dtype=core_scores.dtype,
        )
        candidate_best_scores = torch.full(
            (image.size(0), topk),
            -1.0e9,
            device=image.device,
            dtype=core_scores.dtype,
        )
        candidate_margins = torch.zeros(
            (image.size(0), topk),
            device=image.device,
            dtype=core_scores.dtype,
        )
        for task_id in task_ids:
            sample_mask = (selected_task_ids == int(task_id)).any(dim=1)
            if not bool(sample_mask.any().item()):
                continue
            start_cls, end_cls = self._task_class_range(int(task_id))
            class_valid = full_valid[start_cls:end_cls]
            if not bool(class_valid.any().item()):
                continue
            full_features = self.encode_task_features(image[sample_mask], int(task_id), use_new=use_new)
            scores = self._proto_expert_cosine_scores(
                full_features.float(),
                full_proto[start_cls:end_cls],
            )
            scores[:, ~class_valid] = -1.0e9
            expert_logits[sample_mask, start_cls:end_cls] = scores
            score_top_values = torch.topk(scores, k=min(2, int(scores.size(1))), dim=1, largest=True).values
            best_score = score_top_values[:, 0]
            if score_top_values.size(1) > 1:
                expert_margin = score_top_values[:, 0] - score_top_values[:, 1]
            else:
                expert_margin = torch.ones_like(best_score)
            global_indices = sample_mask.nonzero(as_tuple=False).flatten()
            task_positions = (selected_task_ids[global_indices] == int(task_id)).nonzero(as_tuple=False)
            if task_positions.numel() > 0:
                local_rows = task_positions[:, 0]
                topk_cols = task_positions[:, 1]
                candidate_best_scores[global_indices[local_rows], topk_cols] = best_score[local_rows]
                candidate_margins[global_indices[local_rows], topk_cols] = expert_margin[local_rows]

        top_score_values = torch.topk(task_scores, k=min(2, int(task_scores.size(1))), dim=1, largest=True).values
        if top_score_values.size(1) > 1:
            route_margin = top_score_values[:, 0] - top_score_values[:, 1]
        else:
            route_margin = torch.ones(image.size(0), device=image.device, dtype=core_scores.dtype)
        class_top_values = torch.topk(expert_logits, k=min(2, int(expert_logits.size(1))), dim=1, largest=True).values
        if class_top_values.size(1) > 1:
            union_class_margin = class_top_values[:, 0] - class_top_values[:, 1]
        else:
            union_class_margin = torch.ones(image.size(0), device=image.device, dtype=core_scores.dtype)

        top1_logits = torch.full_like(expert_logits, -1.0e9)
        top1_task_ids = selected_task_ids[:, 0]
        for task_id in task_ids:
            sample_mask = top1_task_ids == int(task_id)
            if not bool(sample_mask.any().item()):
                continue
            start_cls, end_cls = self._task_class_range(int(task_id))
            top1_logits[sample_mask, start_cls:end_cls] = expert_logits[sample_mask, start_cls:end_cls]

        mode = str(self.proto_expert_mode).lower()
        rerank_enabled = (
            "rerank" in mode
            or mode in {"expert_margin", "margin", "margin_rerank", "topk_margin", "rerank_margin"}
        )
        rerank_task_ids = top1_task_ids
        rerank_pos = torch.zeros(image.size(0), device=image.device, dtype=torch.long)
        class_margin = union_class_margin
        outputs = expert_logits
        if rerank_enabled:
            rerank_scores = candidate_margins.clone()
            rerank_scores = rerank_scores.masked_fill(candidate_best_scores <= -1.0e8, -1.0e9)
            rerank_pos = rerank_scores.argmax(dim=1)
            rerank_task_ids = selected_task_ids[torch.arange(image.size(0), device=image.device), rerank_pos]
            class_margin = candidate_margins[torch.arange(image.size(0), device=image.device), rerank_pos]
            outputs = torch.full_like(expert_logits, -1.0e9)
            for task_id in task_ids:
                sample_mask = rerank_task_ids == int(task_id)
                if not bool(sample_mask.any().item()):
                    continue
                start_cls, end_cls = self._task_class_range(int(task_id))
                outputs[sample_mask, start_cls:end_cls] = expert_logits[sample_mask, start_cls:end_cls]

        fallback_enabled = bool(self.proto_expert_fallback_enabled) or self.proto_expert_mode in {"gated", "safe", "fallback"} or "fallback" in mode
        fallback_mask = torch.zeros(image.size(0), device=image.device, dtype=torch.bool)
        default_all_outputs = None
        if fallback_enabled:
            accept_mask = torch.ones(image.size(0), device=image.device, dtype=torch.bool)
            if float(self.proto_expert_router_margin) > 0.0:
                accept_mask &= route_margin >= float(self.proto_expert_router_margin)
            if float(self.proto_expert_class_margin) > 0.0:
                accept_mask &= class_margin >= float(self.proto_expert_class_margin)
            fallback_mask = ~accept_mask
            if bool(fallback_mask.any().item()):
                if self.proto_expert_fallback_target in {"top1", "router_top1", "proto_top1"}:
                    default_outputs = top1_logits
                elif self.proto_expert_fallback_target in {"core", "core_ncm", "shared_ncm"}:
                    default_outputs = core_scores
                else:
                    default_all_outputs = self._interface_all_tasks(
                        image,
                        use_new=use_new,
                        return_router_info=False,
                        target_labels=target_labels,
                        target_task_ids=target_task_ids,
                    )
                    default_outputs = default_all_outputs
                outputs = expert_logits.clone()
                if rerank_enabled:
                    reranked_outputs = torch.full_like(expert_logits, -1.0e9)
                    for task_id in task_ids:
                        sample_mask = rerank_task_ids == int(task_id)
                        if not bool(sample_mask.any().item()):
                            continue
                        start_cls, end_cls = self._task_class_range(int(task_id))
                        reranked_outputs[sample_mask, start_cls:end_cls] = expert_logits[sample_mask, start_cls:end_cls]
                    outputs = reranked_outputs
                outputs[fallback_mask] = default_outputs[fallback_mask]

        default_guard_enabled = bool(self.proto_expert_default_guard_enabled)
        default_guard_accept_mask = torch.zeros(image.size(0), device=image.device, dtype=torch.bool)
        default_guard_disagree_mask = torch.zeros(image.size(0), device=image.device, dtype=torch.bool)
        default_guard_conf_delta = torch.zeros(image.size(0), device=image.device, dtype=core_scores.dtype)
        default_guard_default_conf = torch.zeros(image.size(0), device=image.device, dtype=core_scores.dtype)
        default_guard_proto_conf = torch.zeros(image.size(0), device=image.device, dtype=core_scores.dtype)
        ungated_outputs = outputs
        if default_guard_enabled:
            if default_all_outputs is None:
                default_all_outputs = self._interface_all_tasks(
                    image,
                    use_new=use_new,
                    return_router_info=False,
                    target_labels=target_labels,
                    target_task_ids=target_task_ids,
                )
            default_guard_proto_conf = self._proto_expert_logit_confidence(ungated_outputs)
            default_guard_default_conf = self._proto_expert_logit_confidence(default_all_outputs)
            default_guard_conf_delta = default_guard_proto_conf - default_guard_default_conf
            default_preds = default_all_outputs.argmax(dim=1)
            proto_preds = ungated_outputs.argmax(dim=1)
            default_guard_disagree_mask = proto_preds != default_preds

            guard_mode = str(self.proto_expert_default_guard_mode).lower()
            if guard_mode in {"agreement", "agree", "same"}:
                default_guard_accept_mask = ~default_guard_disagree_mask
            elif guard_mode in {"advantage", "margin_advantage"}:
                default_guard_accept_mask = default_guard_conf_delta >= float(self.proto_expert_default_guard_margin)
            elif guard_mode in {"agreement_or_advantage", "agree_or_advantage", "safe_advantage"}:
                default_guard_accept_mask = (~default_guard_disagree_mask) | (
                    default_guard_conf_delta >= float(self.proto_expert_default_guard_margin)
                )
            else:
                default_guard_accept_mask = default_guard_disagree_mask & (
                    default_guard_conf_delta >= float(self.proto_expert_default_guard_margin)
                )

            if float(self.proto_expert_default_guard_router_margin) > 0.0:
                default_guard_accept_mask &= route_margin >= float(self.proto_expert_default_guard_router_margin)
            if float(self.proto_expert_default_guard_class_margin) > 0.0:
                default_guard_accept_mask &= class_margin >= float(self.proto_expert_default_guard_class_margin)
            if fallback_enabled:
                default_guard_accept_mask &= ~fallback_mask

            outputs = default_all_outputs.clone()
            outputs[default_guard_accept_mask] = ungated_outputs[default_guard_accept_mask]

        ranked_top = torch.topk(task_scores, k=min(3, int(task_scores.size(1))), dim=1, largest=True).indices
        ranked_task_ids = task_ids_tensor[ranked_top]
        meta = {
            "mode": "proto_expert_router",
            "topk": float(topk),
            "num_seen_tasks": float(len(task_ids)),
            "fallback_rate": float(fallback_mask.float().mean().item()),
            "avg_specific_forwards": float(topk + (len(task_ids) if default_guard_enabled else 0)),
            "relative_specific_cost": float((topk + (len(task_ids) if default_guard_enabled else 0)) / max(1, len(task_ids))),
            "mean_margin": float(route_margin.detach().mean().item()),
            "mean_entropy": 0.0,
            "proto_expert_class_margin": float(class_margin.detach().mean().item()),
            "proto_expert_router_score_std": float(task_scores.detach().std(dim=1, unbiased=False).mean().item()),
            "proto_expert_rerank": float(1.0 if rerank_enabled else 0.0),
            "proto_expert_similarity": float(similarity_applied),
            "proto_expert_similarity_alpha": float(self.proto_expert_similarity_alpha),
            "proto_expert_similarity_delta": float(similarity_delta),
            "proto_expert_similarity_neighbor_mass": float(similarity_neighbor_mass),
            "proto_expert_default_guard": float(1.0 if default_guard_enabled else 0.0),
            "proto_expert_default_guard_margin": float(self.proto_expert_default_guard_margin),
            "proto_expert_default_guard_accept": float(default_guard_accept_mask.float().mean().item()),
            "proto_expert_default_guard_disagree": float(default_guard_disagree_mask.float().mean().item()),
            "proto_expert_default_guard_override": float(
                (default_guard_accept_mask & default_guard_disagree_mask).float().mean().item()
            ),
            "proto_expert_default_guard_delta": float(default_guard_conf_delta.detach().mean().item()),
            "proto_expert_default_guard_proto_conf": float(default_guard_proto_conf.detach().mean().item()),
            "proto_expert_default_guard_default_conf": float(default_guard_default_conf.detach().mean().item()),
        }
        if default_guard_enabled and bool(default_guard_accept_mask.any().item()):
            meta["proto_expert_default_guard_accept_delta"] = float(
                default_guard_conf_delta[default_guard_accept_mask].detach().mean().item()
            )
        if target_task_ids is not None:
            target_task_ids = target_task_ids.to(device=image.device, dtype=torch.long)
            selected_hit = (selected_task_ids == target_task_ids.view(-1, 1)).any(dim=1)
            raw_selected_hit = (raw_selected_task_ids == target_task_ids.view(-1, 1)).any(dim=1)
            meta["hit_rate"] = float(selected_hit.float().mean().item())
            meta["hit_at_1"] = float((ranked_task_ids[:, :1] == target_task_ids.view(-1, 1)).any(dim=1).float().mean().item())
            meta["hit_at_2"] = float((ranked_task_ids[:, : min(2, ranked_task_ids.size(1))] == target_task_ids.view(-1, 1)).any(dim=1).float().mean().item())
            meta["hit_at_3"] = float((ranked_task_ids == target_task_ids.view(-1, 1)).any(dim=1).float().mean().item())
            meta["missed_true_task_rate"] = float((~selected_hit).float().mean().item())
            meta["proto_expert_raw_hit"] = float(raw_selected_hit.float().mean().item())
            meta["proto_expert_similarity_rescue"] = float(
                ((~raw_selected_hit) & selected_hit).float().mean().item()
            )
            meta["proto_expert_similarity_hurt"] = float(
                (raw_selected_hit & (~selected_hit)).float().mean().item()
            )
            if rerank_enabled:
                meta["proto_expert_rerank_hit"] = float((rerank_task_ids == target_task_ids).float().mean().item())
        if target_labels is not None:
            target_labels = target_labels.to(device=image.device, dtype=torch.long)
            meta["proto_expert_acc"] = float((outputs.argmax(dim=1) == target_labels).float().mean().item())
            if default_guard_enabled:
                default_correct = default_all_outputs.argmax(dim=1) == target_labels
                ungated_correct = ungated_outputs.argmax(dim=1) == target_labels
                final_correct = outputs.argmax(dim=1) == target_labels
                meta["proto_expert_default_guard_default_acc"] = float(default_correct.float().mean().item())
                meta["proto_expert_default_guard_ungated_acc"] = float(ungated_correct.float().mean().item())
                meta["proto_expert_default_guard_rescue"] = float(
                    ((~default_correct) & final_correct).float().mean().item()
                )
                meta["proto_expert_default_guard_hurt"] = float(
                    (default_correct & (~final_correct)).float().mean().item()
                )
                meta["proto_expert_default_guard_net"] = (
                    meta["proto_expert_default_guard_rescue"] - meta["proto_expert_default_guard_hurt"]
                )

        return outputs, meta

    def _calibrate_old_classes_into_current_slice(self, slice_means):
        cur_mean = slice_means.get(self._cur_task)
        if cur_mean is None or self.fc is None:
            return

        cur_start = self._cur_task * self.feature_dim
        cur_end = cur_start + self.feature_dim
        total_classes = int(self.fc.out_features)
        blend = max(0.0, min(1.0, float(self.cross_slice_calibration_blend)))
        if blend <= 0.0:
            return

        updated = 0
        cur_mean = cur_mean.to(self._device)
        for old_task_id in range(self._cur_task):
            old_mean = slice_means.get(old_task_id)
            if old_mean is None:
                continue
            old_start = old_task_id * self.feature_dim
            old_end = old_start + self.feature_dim
            old_cls_start, old_cls_end = self._task_class_range(old_task_id)
            old_cls_end = min(old_cls_end, total_classes)
            shift = cur_mean - old_mean.to(self._device)

            for cls in range(old_cls_start, old_cls_end):
                own_proto = self.fc.weight.data[cls, old_start:old_end]
                if own_proto.norm().item() <= self.cross_slice_calibration_eps:
                    continue
                target = self.fc.weight.data[cls, cur_start:cur_end]
                estimate = own_proto + shift
                if blend >= 1.0:
                    target.copy_(estimate)
                else:
                    target.copy_(target * (1.0 - blend) + estimate * blend)
                updated += 1

        logging.info(
            "[cllora_hybrid][cross_slice_calib] task=%d updated_old_class_slices=%d blend=%.3f",
            self._cur_task,
            updated,
            blend,
        )

    @torch.no_grad()
    def refresh_router_bank(self, train_loader, task_id, use_new=True):
        if not (self.is_router_enabled() or self.uses_class_soft_router()):
            return

        self.image_encoder.eval()
        if self.router_encoder is not None:
            self.router_encoder.eval()

        router_feature_list, target_list = [], []
        shared_feature_list = [] if self.shared_fc is not None else None

        for _, inputs, targets in train_loader:
            inputs = inputs.to(self._device)
            router_feature = self.forward_router_features(inputs, use_new=use_new)
            router_feature_list.append(router_feature.cpu())
            if shared_feature_list is not None:
                shared_feature = self.forward_shared_features(inputs, use_new=use_new)
                shared_feature_list.append(shared_feature.cpu())
            target_list.append(targets.cpu())

        if not router_feature_list:
            return

        router_features = torch.cat(router_feature_list, dim=0)
        targets = torch.cat(target_list, dim=0)
        class_list = np.unique(targets.numpy())

        if self.router_granularity == "class":
            for cls in class_list:
                data_idx = (targets == cls).nonzero().squeeze(-1)
                cls_features = router_features[data_idx]
                mean = cls_features.mean(dim=0)
                var = cls_features.var(dim=0, unbiased=False) + self.router_eps
                dists = ((cls_features - mean.unsqueeze(0)) ** 2 / var.unsqueeze(0)).sum(dim=1)
                reject_delta = (
                    float(torch.quantile(dists, self.router_reject_percentile).item())
                    if dists.numel() > 0
                    else 0.0
                )

                self.router_bank[int(cls)] = {
                    "mean": mean.clone(),
                    "var": var.clone(),
                    "reject_delta": reject_delta,
                    "count": int(cls_features.shape[0]),
                    "task_id": int(task_id),
                    "class_id": int(cls),
                }
        else:
            mean = router_features.mean(dim=0)
            var = router_features.var(dim=0, unbiased=False) + self.router_eps
            dists = ((router_features - mean.unsqueeze(0)) ** 2 / var.unsqueeze(0)).sum(dim=1)
            reject_delta = (
                float(torch.quantile(dists, self.router_reject_percentile).item())
                if dists.numel() > 0
                else 0.0
            )

            self.router_bank[int(task_id)] = {
                "mean": mean.clone(),
                "var": var.clone(),
                "reject_delta": reject_delta,
                "count": int(router_features.shape[0]),
                "task_id": int(task_id),
            }

        if self.shared_fc is not None and shared_feature_list is not None:
            shared_features = torch.cat(shared_feature_list, dim=0)
            for cls in np.unique(targets.numpy()):
                data_idx = (targets == cls).nonzero().squeeze(-1)
                proto = shared_features[data_idx].mean(dim=0).to(self._device)
                self.shared_fc.weight.data[cls].copy_(proto)
            if self.fc is not None and self.shared_fc.sigma is not None and self.fc.sigma is not None:
                self.shared_fc.sigma.data.copy_(self.fc.sigma.data)

    @torch.no_grad()
    def refresh_adapter_prior_bank(self, train_loader, task_id, use_new=True):
        if self.uses_normalized_energy_adapter_prior():
            self.refresh_adapter_energy_bank(train_loader, task_id, use_new=use_new)
            return

        if not self.uses_adapter_prior() or self.uses_logit_energy_adapter_prior():
            return

        self.image_encoder.eval()
        if self.router_encoder is not None:
            self.router_encoder.eval()

        feature_list = []
        for _, inputs, _ in train_loader:
            inputs = inputs.to(self._device)
            feature = self.forward_adapter_prior_features(inputs, use_new=use_new)
            feature_list.append(feature.cpu())

        if not feature_list:
            return

        features = torch.cat(feature_list, dim=0)
        mean = features.mean(dim=0)
        var = features.var(dim=0, unbiased=False) + self.router_eps
        self.adapter_prior_bank[int(task_id)] = {
            "mean": mean.clone(),
            "var": var.clone(),
            "count": int(features.shape[0]),
        }
        logging.info(
            (
                "[cllora_hybrid][adapter_prior_bank] task=%d source=%s metric=%s depth=%d "
                "count=%d bank_size=%d mean_norm=%.4f var_mean=%.6f alpha=%.4f temp=%.4f "
                "entropy_gate=%s center_log_prior=%s"
            ),
            int(task_id),
            self.adapter_prior_source,
            self.adapter_prior_metric,
            self.adapter_prior_depth,
            int(features.shape[0]),
            len(self.adapter_prior_bank),
            float(mean.norm(p=2).item()),
            float(var.mean().item()),
            self.adapter_prior_alpha,
            self.adapter_prior_temperature,
            str(self.adapter_prior_entropy_gate),
            str(self.adapter_prior_center_log_prior),
        )

    @torch.no_grad()
    def refresh_shared_router_bank(self, train_loader, task_id, use_new=True):
        if not self.uses_shared_router():
            return

        self.image_encoder.eval()
        feature_list = []
        for _, inputs, _ in train_loader:
            inputs = inputs.to(self._device)
            features = self.forward_shared_features(inputs, use_new=use_new)
            feature_list.append(features.detach().cpu())

        if not feature_list:
            return

        features = torch.cat(feature_list, dim=0)
        mean = features.mean(dim=0)
        var = features.var(dim=0, unbiased=False) + self.router_eps
        self.shared_router_bank[int(task_id)] = {
            "mean": mean.clone(),
            "var": var.clone(),
            "count": int(features.shape[0]),
        }
        logging.info(
            (
                "[cllora_hybrid][shared_router_bank] task=%d metric=%s count=%d bank_size=%d "
                "mean_norm=%.4f var_mean=%.6f drift=%s beta=%.3f mode=%s temp=%.4f margin=%.5f"
            ),
            int(task_id),
            self.shared_router_metric,
            int(features.shape[0]),
            len(self.shared_router_bank),
            float(mean.norm(p=2).item()),
            float(var.mean().item()),
            str(self.shared_router_drift_enabled),
            float(self.shared_router_drift_beta),
            self.shared_router_mode,
            float(self.shared_router_temperature),
            float(self.shared_router_margin),
        )

    @torch.no_grad()
    def refresh_adapter_energy_bank(self, train_loader, task_id, use_new=True):
        if not self.uses_normalized_energy_adapter_prior():
            return

        self.image_encoder.eval()

        energy_list = []
        for _, inputs, _ in train_loader:
            inputs = inputs.to(self._device)
            image_features = self.encode_task_features(inputs, task_id, use_new=use_new)
            task_logits = self.fc.forward_all(
                image_features,
                task_id,
                inc=self.increment,
                feature_dim=self.feature_dim,
            )
            energy = self._energy_from_task_logits(task_logits)
            energy_list.append(energy.detach().cpu())

        if not energy_list:
            return

        energies = torch.cat(energy_list, dim=0)
        mean = energies.mean()
        std = torch.clamp(energies.std(unbiased=False), min=self.adapter_prior_energy_stat_eps)
        self.adapter_prior_energy_bank[int(task_id)] = {
            "mean": float(mean.item()),
            "std": float(std.item()),
            "count": int(energies.numel()),
            "min": float(energies.min().item()),
            "max": float(energies.max().item()),
        }
        logging.info(
            (
                "[cllora_hybrid][adapter_energy_bank] task=%d source=%s energy=%s "
                "count=%d bank_size=%d mean=%.4f std=%.4f min=%.4f max=%.4f "
                "alpha=%.4f temp=%.4f clip=%.2f mode=%s topk=%d "
                "entropy_gate=%s center_log_prior=%s"
            ),
            int(task_id),
            self.adapter_prior_source,
            self.adapter_prior_energy,
            int(energies.numel()),
            len(self.adapter_prior_energy_bank),
            float(mean.item()),
            float(std.item()),
            float(energies.min().item()),
            float(energies.max().item()),
            self.adapter_prior_alpha,
            self.adapter_prior_temperature,
            self.adapter_prior_energy_clip,
            self.adapter_prior_mode,
            self.adapter_prior_topk,
            str(self.adapter_prior_entropy_gate),
            str(self.adapter_prior_center_log_prior),
        )

    def _new_logit_calib_accumulator(self):
        return {
            "sum": 0.0,
            "sq_sum": 0.0,
            "count": 0,
            "max_sum": 0.0,
            "energy_sum": 0.0,
            "samples": 0,
            "classes": 0,
        }

    def _accumulate_logit_calib(self, accumulator, logits):
        logits = logits.detach().float()
        if logits.numel() == 0:
            return
        accumulator["sum"] += float(logits.sum().item())
        accumulator["sq_sum"] += float(logits.pow(2).sum().item())
        accumulator["count"] += int(logits.numel())
        accumulator["max_sum"] += float(logits.max(dim=1).values.sum().item())
        accumulator["energy_sum"] += float(torch.logsumexp(logits, dim=1).sum().item())
        accumulator["samples"] += int(logits.size(0))
        accumulator["classes"] = int(logits.size(1))

    def _finalize_logit_calib(self, accumulator):
        count = max(1, int(accumulator["count"]))
        samples = max(1, int(accumulator["samples"]))
        mean = float(accumulator["sum"] / count)
        second = float(accumulator["sq_sum"] / count)
        var = max(float(self.logit_calib_eps), second - mean * mean)
        return {
            "mean": mean,
            "std": float(var ** 0.5),
            "max_mean": float(accumulator["max_sum"] / samples),
            "energy_mean": float(accumulator["energy_sum"] / samples),
            "count": int(accumulator["count"]),
            "samples": int(accumulator["samples"]),
            "classes": int(accumulator["classes"]),
        }

    @torch.no_grad()
    def refresh_logit_calibration_bank(self, train_loader, task_id=None, use_new=True):
        if not self.uses_logit_calibration() or self.fc is None:
            return

        self.image_encoder.eval()
        if task_id is None:
            task_ids = list(range(self._cur_task + 1))
        else:
            task_ids = [int(task_id)]
        accumulators = {int(task): self._new_logit_calib_accumulator() for task in task_ids}

        for batch_idx, (_, inputs, targets) in enumerate(train_loader):
            if self.logit_calib_max_batches > 0 and batch_idx >= self.logit_calib_max_batches:
                break
            inputs = inputs.to(self._device)
            targets = targets.to(self._device)

            for cal_task in task_ids:
                start_cls, end_cls = self._task_class_range(cal_task)
                task_mask = (targets >= start_cls) & (targets < end_cls)
                if not task_mask.any().item():
                    continue

                task_inputs = inputs[task_mask]
                image_features = self.encode_task_features(task_inputs, cal_task, use_new=use_new)
                task_logits = self.fc.forward_all(
                    image_features,
                    cal_task,
                    inc=self.increment,
                    feature_dim=self.feature_dim,
                )
                self._accumulate_logit_calib(accumulators[int(cal_task)], task_logits)

        updated = 0
        for cal_task, accumulator in accumulators.items():
            if int(accumulator["samples"]) <= 0:
                continue
            stats = self._finalize_logit_calib(accumulator)
            self.logit_calib_stats[int(cal_task)] = stats
            updated += 1
            logging.info(
                (
                    "[cllora_hybrid][logit_calib_bank] mode=%s task=%d samples=%d "
                    "count=%d bank=%d mean=%.4f std=%.4f max_mean=%.4f energy_mean=%.4f "
                    "drift_beta=%.3f max_batches=%d"
                ),
                self.logit_calib_mode,
                int(cal_task),
                int(stats["samples"]),
                int(stats["count"]),
                len(self.logit_calib_stats),
                float(stats["mean"]),
                float(stats["std"]),
                float(stats["max_mean"]),
                float(stats["energy_mean"]),
                float(self.logit_calib_drift_beta),
                int(self.logit_calib_max_batches),
            )

        if updated == 0:
            logging.info(
                "[cllora_hybrid][logit_calib_bank] mode=%s updated=0 task_id=%s",
                self.logit_calib_mode,
                str(task_id),
            )

    @torch.no_grad()
    def collect_logit_calibration_snapshot(self, train_loader, use_new=True):
        if not self.uses_logit_calibration() or self.fc is None or self._cur_task < 0:
            return {}

        self.image_encoder.eval()
        task_ids = list(range(self._cur_task + 1))
        accumulators = {int(task): self._new_logit_calib_accumulator() for task in task_ids}

        for batch_idx, (_, inputs, _) in enumerate(train_loader):
            if self.logit_calib_max_batches > 0 and batch_idx >= self.logit_calib_max_batches:
                break
            inputs = inputs.to(self._device)
            for cal_task in task_ids:
                image_features = self.encode_task_features(inputs, cal_task, use_new=use_new)
                task_logits = self.fc.forward_all(
                    image_features,
                    cal_task,
                    inc=self.increment,
                    feature_dim=self.feature_dim,
                )
                self._accumulate_logit_calib(accumulators[int(cal_task)], task_logits)

        snapshots = {}
        for cal_task, accumulator in accumulators.items():
            if int(accumulator["samples"]) <= 0:
                continue
            snapshots[int(cal_task)] = self._finalize_logit_calib(accumulator)
        return snapshots

    def apply_logit_calibration_drift(self, pre_stats, post_stats, beta=None):
        if not self.uses_logit_calibration() or not pre_stats or not post_stats:
            return

        beta = self.logit_calib_drift_beta if beta is None else float(beta)
        if beta <= 0.0:
            return

        updated = 0
        mean_deltas = []
        max_deltas = []
        energy_deltas = []
        for task_id, stats in list(self.logit_calib_stats.items()):
            task_id = int(task_id)
            pre = pre_stats.get(task_id)
            post = post_stats.get(task_id)
            if pre is None or post is None:
                continue

            mean_delta = float(post["mean"] - pre["mean"])
            max_delta = float(post["max_mean"] - pre["max_mean"])
            energy_delta = float(post["energy_mean"] - pre["energy_mean"])
            pre_std = max(float(pre["std"]), float(self.logit_calib_eps))
            post_std = max(float(post["std"]), float(self.logit_calib_eps))
            std_ratio = post_std / pre_std

            stats["mean"] = float(stats.get("mean", 0.0) + beta * mean_delta)
            stats["max_mean"] = float(stats.get("max_mean", 0.0) + beta * max_delta)
            stats["energy_mean"] = float(stats.get("energy_mean", 0.0) + beta * energy_delta)
            if np.isfinite(std_ratio) and std_ratio > 0.0:
                stats["std"] = float(max(float(self.logit_calib_eps), stats.get("std", 1.0) * (std_ratio ** beta)))

            updated += 1
            mean_deltas.append(abs(mean_delta))
            max_deltas.append(abs(max_delta))
            energy_deltas.append(abs(energy_delta))

        if updated > 0:
            logging.info(
                (
                    "[cllora_hybrid][logit_calib_drift] mode=%s beta=%.3f updated=%d "
                    "mean_delta=%.5f max_delta=%.5f energy_delta=%.5f"
                ),
                self.logit_calib_mode,
                float(beta),
                int(updated),
                float(np.mean(mean_deltas)),
                float(np.mean(max_deltas)),
                float(np.mean(energy_deltas)),
            )

    def _apply_logit_calibration(self, task_logits, task_id):
        if not self.uses_logit_calibration():
            return task_logits

        stats = self.logit_calib_stats.get(int(task_id))
        if stats is None:
            return task_logits

        mean = torch.as_tensor(stats.get("mean", 0.0), device=task_logits.device, dtype=task_logits.dtype)
        std = torch.as_tensor(stats.get("std", 1.0), device=task_logits.device, dtype=task_logits.dtype)
        std = torch.clamp(std, min=float(self.logit_calib_eps))
        mode = self.logit_calib_mode

        if mode in {"zscore", "standardize", "std_norm", "std_normalize", "bias_temp", "temperature_bias"}:
            return (task_logits - mean.view(1, 1)) / std.view(1, 1)
        if mode in {"std", "std_only", "temperature", "temp"}:
            return task_logits / std.view(1, 1)
        if mode in {"max_center", "max_mean_center"}:
            center = torch.as_tensor(
                stats.get("max_mean", stats.get("mean", 0.0)),
                device=task_logits.device,
                dtype=task_logits.dtype,
            )
            return task_logits - center.view(1, 1)
        if mode in {"energy_center", "logsumexp_center", "lse_center"}:
            center = torch.as_tensor(
                stats.get("energy_mean", stats.get("mean", 0.0)),
                device=task_logits.device,
                dtype=task_logits.dtype,
            )
            return task_logits - center.view(1, 1)
        return task_logits - mean.view(1, 1)

    @torch.no_grad()
    def backup_logit_calibration_state(self):
        return copy.deepcopy(self.logit_calib_stats)

    @torch.no_grad()
    def restore_logit_calibration_state(self, state):
        self.logit_calib_stats = copy.deepcopy(state)

    @torch.no_grad()
    def refresh_ctnla_anchor_bank(self, train_loader, task_id, use_new=True):
        if not self.ctnla_enabled:
            return

        self.image_encoder.eval()
        feature_list, target_list = [], []
        for batch_idx, (_, inputs, targets) in enumerate(train_loader):
            if self.ctnla_drift_max_batches > 0 and batch_idx >= self.ctnla_drift_max_batches:
                break
            inputs = inputs.to(self._device)
            features = self.encode_task_features(inputs, task_id, use_new=use_new)
            feature_list.append(features.detach().cpu())
            target_list.append(targets.detach().cpu())

        if not feature_list:
            return

        features = torch.cat(feature_list, dim=0).float()
        targets = torch.cat(target_list, dim=0)
        updated = 0
        for cls in np.unique(targets.numpy()):
            cls = int(cls)
            data_idx = (targets == cls).nonzero().squeeze(-1)
            if data_idx.numel() == 0:
                continue
            cls_features = features[data_idx]
            mean = cls_features.mean(dim=0)
            var = cls_features.var(dim=0, unbiased=False) + float(self.ctnla_drift_eps)
            self.ctnla_anchor_bank[cls] = {
                "mean": mean.clone(),
                "var": var.clone(),
                "task_id": int(task_id),
                "class_id": int(cls),
                "count": int(cls_features.size(0)),
            }
            updated += 1

        logging.info(
            (
                "[cllora_hybrid][ctnla_anchor_bank] task=%d updated=%d bank=%d "
                "granularity=%s weight=%.4f schedule=%s off_last=%d margin=%.4f "
                "router=%s alpha=%.3f temp=%.3f topm=%d mode=%s drift=%s beta=%.3f"
            ),
            int(task_id),
            int(updated),
            len(self.ctnla_anchor_bank),
            self.ctnla_anchor_granularity,
            float(self.ctnla_weight),
            str(self.ctnla_weight_schedule),
            int(self.ctnla_off_last_epochs),
            float(self.ctnla_margin),
            str(self.ctnla_router_aware),
            float(self.ctnla_router_alpha),
            float(self.ctnla_router_temp),
            int(self.ctnla_router_topm),
            str(self.ctnla_router_mode),
            str(self.ctnla_drift_enabled),
            float(self.ctnla_drift_beta),
        )

    def _fallback_ctnla_anchors_from_fc(self, task_id):
        if self.fc is None or task_id <= 0:
            return []

        anchors = []
        feature_dim = int(self.feature_dim)
        for old_task in range(int(task_id)):
            start_cls, end_cls = self._task_class_range(old_task)
            start_feat = old_task * feature_dim
            end_feat = (old_task + 1) * feature_dim
            weight = self.fc.weight[start_cls:end_cls, start_feat:end_feat].detach().float().cpu()
            for offset, anchor in enumerate(weight):
                if anchor.abs().sum().item() <= 1e-12:
                    continue
                anchors.append(
                    {
                        "mean": anchor.clone(),
                        "task_id": int(old_task),
                        "class_id": int(start_cls + offset),
                        "count": 1,
                    }
                )
        return anchors

    def _ctnla_anchor_tensors(self, task_id, device, dtype):
        if task_id <= 0:
            return None

        entries = [
            entry
            for entry in self.ctnla_anchor_bank.values()
            if int(entry.get("task_id", -1)) < int(task_id)
        ]
        if not entries:
            entries = self._fallback_ctnla_anchors_from_fc(task_id)
        if not entries:
            return None

        if self.ctnla_anchor_granularity in {"task", "task_mean", "task_proto"}:
            by_task = {}
            for entry in entries:
                by_task.setdefault(int(entry.get("task_id", 0)), []).append(entry["mean"].float())
            task_items = sorted(by_task.items())
            anchors = [torch.stack(values, dim=0).mean(dim=0) for _, values in task_items]
            task_ids = [int(task_id) for task_id, _ in task_items]
        else:
            anchors = [entry["mean"].float() for entry in entries]
            task_ids = [int(entry.get("task_id", 0)) for entry in entries]

        if not anchors:
            return None
        anchors = torch.stack(anchors, dim=0)
        task_ids = torch.tensor(task_ids, dtype=torch.long)
        if self.ctnla_max_anchors > 0 and anchors.size(0) > self.ctnla_max_anchors:
            max_anchors = int(self.ctnla_max_anchors)
            anchors = anchors[-max_anchors:]
            task_ids = task_ids[-max_anchors:]
        return anchors.to(device=device, dtype=dtype), task_ids.to(device=device)

    def _ctnla_anchor_tensor(self, task_id, device, dtype):
        tensors = self._ctnla_anchor_tensors(task_id, device, dtype)
        if tensors is None:
            return None
        return tensors[0]

    def compute_ctnla_loss(self, features, logits, targets, task_id):
        zero = logits.new_zeros(())
        if not self.uses_ctnla() or int(task_id) <= 0:
            return zero, {"active": 0.0}
        if features is None or features.numel() == 0 or logits.numel() == 0:
            return zero, {"active": 0.0}

        anchor_tensors = self._ctnla_anchor_tensors(int(task_id), features.device, features.dtype)
        if anchor_tensors is None:
            return zero, {"active": 0.0}
        anchors, anchor_tasks = anchor_tensors
        if anchors is None or anchors.numel() == 0:
            return zero, {"active": 0.0}

        norm_features = F.normalize(features, p=2, dim=1)
        norm_anchors = F.normalize(anchors, p=2, dim=1)
        neg_logits = F.linear(norm_features, norm_anchors)
        sigma = getattr(self.proxy_fc, "sigma", None)
        if sigma is not None:
            neg_logits = sigma.to(device=neg_logits.device, dtype=neg_logits.dtype) * neg_logits

        topk = min(max(1, int(self.ctnla_topk)), neg_logits.size(1))
        global_neg = torch.topk(neg_logits, k=topk, dim=1, largest=True).values.mean(dim=1)
        hard_neg = global_neg
        router_neg = None
        router_tasks = 0
        if self.ctnla_router_aware and self.ctnla_router_alpha > 0.0:
            task_scores = []
            for old_task in torch.unique(anchor_tasks, sorted=True):
                task_mask = anchor_tasks == old_task
                if not torch.any(task_mask):
                    continue
                task_scores.append(neg_logits[:, task_mask].max(dim=1).values)

            if len(task_scores) > 0:
                task_scores = torch.stack(task_scores, dim=1)
                router_tasks = int(task_scores.size(1))
                topm = min(max(1, int(self.ctnla_router_topm)), router_tasks)
                top_task_scores = torch.topk(task_scores, k=topm, dim=1, largest=True).values
                mode = str(self.ctnla_router_mode).lower()
                if mode in {"topmean", "top_mean", "mean", "hard_mean"}:
                    router_neg = top_task_scores.mean(dim=1)
                else:
                    temp = max(float(self.ctnla_router_temp), 1e-6)
                    router_logits = top_task_scores.detach() if self.ctnla_router_detach else top_task_scores
                    router_prob = F.softmax(router_logits / temp, dim=1)
                    router_neg = (router_prob * top_task_scores).sum(dim=1)
                alpha = min(max(float(self.ctnla_router_alpha), 0.0), 1.0)
                hard_neg = (1.0 - alpha) * global_neg + alpha * router_neg

        pos_logits = logits.gather(1, targets.view(-1, 1)).squeeze(1)
        margin_term = hard_neg - pos_logits + float(self.ctnla_margin)

        if self.ctnla_loss_mode in {"softplus", "softplus_margin"}:
            loss = F.softplus(margin_term).mean()
        else:
            loss = F.relu(margin_term).mean()

        meta = {
            "active": 1.0,
            "anchors": float(anchors.size(0)),
            "pos": float(pos_logits.detach().mean().item()),
            "neg": float(hard_neg.detach().mean().item()),
            "global_neg": float(global_neg.detach().mean().item()),
            "router_neg": float(router_neg.detach().mean().item()) if router_neg is not None else 0.0,
            "router_tasks": float(router_tasks),
            "violation": float((margin_term.detach() > 0).float().mean().item()),
        }
        return loss, meta

    @torch.no_grad()
    def collect_ctnla_drift_snapshot(self, train_loader, task_id, use_new=True):
        if not self.uses_ctnla_drift():
            return None

        self.image_encoder.eval()
        count = 0
        feature_sum = None
        feature_sq_sum = None

        for batch_idx, (_, inputs, _) in enumerate(train_loader):
            if self.ctnla_drift_max_batches > 0 and batch_idx >= self.ctnla_drift_max_batches:
                break
            inputs = inputs.to(self._device)
            features = self.encode_task_features(inputs, task_id, use_new=use_new).detach().float().cpu()
            if feature_sum is None:
                feature_sum = features.sum(dim=0)
                feature_sq_sum = features.pow(2).sum(dim=0)
            else:
                feature_sum += features.sum(dim=0)
                feature_sq_sum += features.pow(2).sum(dim=0)
            count += int(features.size(0))

        if count <= 0 or feature_sum is None:
            return None

        mean = feature_sum / float(count)
        second = feature_sq_sum / float(count)
        var = torch.clamp(second - mean.pow(2), min=float(self.ctnla_drift_eps))
        return {
            "mean": mean,
            "std": torch.sqrt(var),
            "count": int(count),
        }

    @torch.no_grad()
    def apply_ctnla_drift_transport(self, pre_stats, post_stats, current_task=None, beta=None):
        if not self.uses_ctnla_drift() or pre_stats is None or post_stats is None:
            return
        if not self.ctnla_anchor_bank:
            return

        beta = self.ctnla_drift_beta if beta is None else float(beta)
        beta = float(max(0.0, min(1.0, beta)))
        if beta <= 0.0:
            return

        pre_mean = pre_stats["mean"].float()
        post_mean = post_stats["mean"].float()
        pre_std = torch.clamp(pre_stats["std"].float(), min=float(self.ctnla_drift_eps))
        post_std = torch.clamp(post_stats["std"].float(), min=float(self.ctnla_drift_eps))

        mode = self.ctnla_drift_mode
        if mode in {"shift", "mean", "translation", "translate"}:
            scale = torch.ones_like(pre_std)
            bias = post_mean - pre_mean
        else:
            scale = post_std / pre_std
            if self.ctnla_drift_clip > 1.0:
                scale = torch.clamp(
                    scale,
                    min=1.0 / float(self.ctnla_drift_clip),
                    max=float(self.ctnla_drift_clip),
                )
            bias = post_mean - scale * pre_mean
            if mode in {"scale", "std", "std_only"}:
                bias = torch.zeros_like(bias)

        partial_scale = 1.0 + beta * (scale - 1.0)
        partial_bias = beta * bias
        skip_task = None if current_task is None else int(current_task)
        updated = 0
        for cls, entry in list(self.ctnla_anchor_bank.items()):
            entry_task = int(entry.get("task_id", -1))
            if skip_task is not None and entry_task >= skip_task:
                continue
            entry["mean"] = entry["mean"].float() * partial_scale + partial_bias
            if "var" in entry:
                entry["var"] = entry["var"].float() * partial_scale.pow(2)
            updated += 1

        mean_shift = (post_mean - pre_mean).norm(p=2).item()
        scale_delta = (scale - 1.0).abs()
        logging.info(
            (
                "[cllora_hybrid][ctnla_drift] mode=%s beta=%.3f current_task=%s "
                "updated=%d count_pre=%d count_post=%d shift_norm=%.4f "
                "scale_abs_mean=%.5f scale_abs_max=%.5f clip=%.2f"
            ),
            mode,
            float(beta),
            str(current_task),
            int(updated),
            int(pre_stats.get("count", 0)),
            int(post_stats.get("count", 0)),
            float(mean_shift),
            float(scale_delta.mean().item()),
            float(scale_delta.max().item()),
            float(self.ctnla_drift_clip),
        )

    @torch.no_grad()
    def _shared_feature_mean(self, train_loader, use_new=True):
        self.image_encoder.eval()
        features = []
        for _, inputs, _ in train_loader:
            inputs = inputs.to(self._device)
            feature = self.forward_shared_features(inputs, use_new=use_new)
            features.append(feature.detach().cpu())
        if not features:
            return None
        return torch.cat(features, dim=0).mean(dim=0)

    @torch.no_grad()
    def collect_fc_drift_snapshot(self, train_loader, use_new=True):
        if not self.uses_fc_drift_refresh():
            return None

        self.image_encoder.eval()
        count = 0
        feature_sum = None
        feature_sq_sum = None

        for batch_idx, (_, inputs, _) in enumerate(train_loader):
            if self.fc_drift_refresh_max_batches > 0 and batch_idx >= self.fc_drift_refresh_max_batches:
                break
            inputs = inputs.to(self._device)
            features = self.forward_shared_features(inputs, use_new=use_new).detach().float().cpu()
            if feature_sum is None:
                feature_sum = features.sum(dim=0)
                feature_sq_sum = features.pow(2).sum(dim=0)
            else:
                feature_sum += features.sum(dim=0)
                feature_sq_sum += features.pow(2).sum(dim=0)
            count += int(features.size(0))

        if count <= 0 or feature_sum is None:
            return None

        mean = feature_sum / float(count)
        second = feature_sq_sum / float(count)
        var = torch.clamp(second - mean.pow(2), min=float(self.fc_drift_refresh_eps))
        return {
            "mean": mean,
            "std": torch.sqrt(var),
            "count": int(count),
        }

    @torch.no_grad()
    def apply_fc_drift_refresh(self, pre_stats, post_stats, current_task=None, beta=None):
        if not self.uses_fc_drift_refresh() or pre_stats is None or post_stats is None:
            return
        if self.fc is None:
            return

        beta = self.fc_drift_refresh_beta if beta is None else float(beta)
        beta = float(max(0.0, min(1.0, beta)))
        if beta <= 0.0:
            return

        pre_mean = pre_stats["mean"].float()
        post_mean = post_stats["mean"].float()
        pre_std = torch.clamp(pre_stats["std"].float(), min=float(self.fc_drift_refresh_eps))
        post_std = torch.clamp(post_stats["std"].float(), min=float(self.fc_drift_refresh_eps))

        mode = self.fc_drift_refresh_mode
        if mode in {"shift", "mean", "translation", "translate"}:
            scale = torch.ones_like(pre_std)
            bias = post_mean - pre_mean
        else:
            scale = post_std / pre_std
            if self.fc_drift_refresh_clip > 1.0:
                scale = torch.clamp(
                    scale,
                    min=1.0 / float(self.fc_drift_refresh_clip),
                    max=float(self.fc_drift_refresh_clip),
                )
            bias = post_mean - scale * pre_mean
            if mode in {"scale", "std", "std_only"}:
                bias = torch.zeros_like(bias)

        partial_scale = (1.0 + beta * (scale - 1.0)).to(self._device)
        partial_bias = (beta * bias).to(self._device)

        skip_task = self._cur_task if current_task is None else int(current_task)
        max_old_task = min(skip_task, self._cur_task)
        updated_classes = 0
        updated_slices = 0
        before_norm_sum = 0.0
        after_norm_sum = 0.0
        weight = self.fc.weight.data

        for old_task in range(max_old_task):
            start_cls, end_cls = self._task_class_range(old_task)
            start_cls = max(0, int(start_cls))
            end_cls = min(int(end_cls), int(weight.size(0)))
            start_feat = old_task * self.feature_dim
            end_feat = start_feat + self.feature_dim
            if start_cls >= end_cls or end_feat > weight.size(1):
                continue

            old_weight = weight[start_cls:end_cls, start_feat:end_feat].detach().float()
            transported = old_weight * partial_scale.view(1, -1) + partial_bias.view(1, -1)
            before_norm_sum += float(old_weight.norm(p=2, dim=1).sum().item())
            after_norm_sum += float(transported.norm(p=2, dim=1).sum().item())
            weight[start_cls:end_cls, start_feat:end_feat].copy_(transported.to(dtype=weight.dtype))
            updated_classes += int(end_cls - start_cls)
            updated_slices += 1

        if updated_classes <= 0:
            return

        mean_shift = (post_mean - pre_mean).norm(p=2).item()
        scale_delta = (scale - 1.0).abs()
        logging.info(
            (
                "[cllora_hybrid][fc_drift_refresh] mode=%s beta=%.3f current_task=%s "
                "slices=%d classes=%d count_pre=%d count_post=%d shift_norm=%.4f "
                "scale_abs_mean=%.5f scale_abs_max=%.5f clip=%.2f proto_norm_before=%.4f "
                "proto_norm_after=%.4f"
            ),
            mode,
            beta,
            str(current_task),
            int(updated_slices),
            int(updated_classes),
            int(pre_stats.get("count", 0)),
            int(post_stats.get("count", 0)),
            float(mean_shift),
            float(scale_delta.mean().item()),
            float(scale_delta.max().item()),
            float(self.fc_drift_refresh_clip),
            float(before_norm_sum / max(1, updated_classes)),
            float(after_norm_sum / max(1, updated_classes)),
        )

    @torch.no_grad()
    def collect_sema_drift_snapshot(self, train_loader, use_new=True):
        if not self.uses_sema_drift():
            return None

        self.image_encoder.eval()
        count = 0
        feature_sum = None
        feature_sq_sum = None

        for batch_idx, (_, inputs, _) in enumerate(train_loader):
            if self.sema_drift_max_batches > 0 and batch_idx >= self.sema_drift_max_batches:
                break
            inputs = inputs.to(self._device)
            features = self.forward_shared_features(inputs, use_new=use_new).detach().float().cpu()
            if feature_sum is None:
                feature_sum = features.sum(dim=0)
                feature_sq_sum = features.pow(2).sum(dim=0)
            else:
                feature_sum += features.sum(dim=0)
                feature_sq_sum += features.pow(2).sum(dim=0)
            count += int(features.size(0))

        if count <= 0 or feature_sum is None:
            return None

        mean = feature_sum / float(count)
        second = feature_sq_sum / float(count)
        var = torch.clamp(second - mean.pow(2), min=float(self.sema_drift_eps))
        std = torch.sqrt(var)
        return {
            "mean": mean,
            "std": std,
            "count": int(count),
        }

    @torch.no_grad()
    def apply_sema_drift_transport(self, pre_stats, post_stats, current_task=None, beta=None):
        if not self.uses_sema_drift() or pre_stats is None or post_stats is None:
            return
        if not self.sema_feature_bank and not self.sema_proto_bank:
            return

        beta = self.sema_drift_beta if beta is None else float(beta)
        beta = float(max(0.0, min(1.0, beta)))
        if beta <= 0.0:
            return

        pre_mean = pre_stats["mean"].float()
        post_mean = post_stats["mean"].float()
        pre_std = torch.clamp(pre_stats["std"].float(), min=float(self.sema_drift_eps))
        post_std = torch.clamp(post_stats["std"].float(), min=float(self.sema_drift_eps))

        mode = self.sema_drift_mode
        if mode in {"shift", "mean", "translation", "translate"}:
            scale = torch.ones_like(pre_std)
            bias = post_mean - pre_mean
        else:
            scale = post_std / pre_std
            if self.sema_drift_clip > 1.0:
                scale = torch.clamp(
                    scale,
                    min=1.0 / float(self.sema_drift_clip),
                    max=float(self.sema_drift_clip),
                )
            bias = post_mean - scale * pre_mean
            if mode in {"scale", "std", "std_only"}:
                bias = torch.zeros_like(bias)

        partial_scale = 1.0 + beta * (scale - 1.0)
        partial_bias = beta * bias

        skip_task = None if current_task is None else int(current_task)
        updated_feature = 0
        updated_proto = 0
        for task_id, mean in list(self.sema_feature_bank.items()):
            task_id = int(task_id)
            if skip_task is not None and task_id >= skip_task:
                continue
            self.sema_feature_bank[task_id] = mean.float() * partial_scale + partial_bias
            updated_feature += 1

        for task_id, bank_entry in list(self.sema_proto_bank.items()):
            task_id = int(task_id)
            if skip_task is not None and task_id >= skip_task:
                continue
            prototypes = bank_entry["prototypes"].float()
            bank_entry["prototypes"] = prototypes * partial_scale.view(1, -1) + partial_bias.view(1, -1)
            updated_proto += 1

        mean_shift = (post_mean - pre_mean).norm(p=2).item()
        scale_delta = (scale - 1.0).abs()
        logging.info(
            (
                "[cllora_hybrid][sema_drift] mode=%s beta=%.3f current_task=%s "
                "features=%d proto=%d count_pre=%d count_post=%d shift_norm=%.4f "
                "scale_abs_mean=%.5f scale_abs_max=%.5f clip=%.2f"
            ),
            mode,
            beta,
            str(current_task),
            int(updated_feature),
            int(updated_proto),
            int(pre_stats.get("count", 0)),
            int(post_stats.get("count", 0)),
            float(mean_shift),
            float(scale_delta.mean().item()),
            float(scale_delta.max().item()),
            float(self.sema_drift_clip),
        )

    @torch.no_grad()
    def collect_shared_router_drift_snapshot(self, train_loader, use_new=True):
        if not self.uses_shared_router_drift():
            return None

        self.image_encoder.eval()
        count = 0
        feature_sum = None
        feature_sq_sum = None

        for batch_idx, (_, inputs, _) in enumerate(train_loader):
            if self.shared_router_drift_max_batches > 0 and batch_idx >= self.shared_router_drift_max_batches:
                break
            inputs = inputs.to(self._device)
            features = self.forward_shared_features(inputs, use_new=use_new).detach().float().cpu()
            if feature_sum is None:
                feature_sum = features.sum(dim=0)
                feature_sq_sum = features.pow(2).sum(dim=0)
            else:
                feature_sum += features.sum(dim=0)
                feature_sq_sum += features.pow(2).sum(dim=0)
            count += int(features.size(0))

        if count <= 0 or feature_sum is None:
            return None

        mean = feature_sum / float(count)
        second = feature_sq_sum / float(count)
        var = torch.clamp(second - mean.pow(2), min=float(self.shared_router_drift_eps))
        return {
            "mean": mean,
            "std": torch.sqrt(var),
            "count": int(count),
        }

    @torch.no_grad()
    def apply_shared_router_drift_transport(self, pre_stats, post_stats, current_task=None, beta=None):
        if not self.uses_shared_router_drift() or pre_stats is None or post_stats is None:
            return
        if not self.shared_router_bank:
            return

        beta = self.shared_router_drift_beta if beta is None else float(beta)
        beta = float(max(0.0, min(1.0, beta)))
        if beta <= 0.0:
            return

        pre_mean = pre_stats["mean"].float()
        post_mean = post_stats["mean"].float()
        pre_std = torch.clamp(pre_stats["std"].float(), min=float(self.shared_router_drift_eps))
        post_std = torch.clamp(post_stats["std"].float(), min=float(self.shared_router_drift_eps))

        mode = self.shared_router_drift_mode
        if mode in {"shift", "mean", "translation", "translate"}:
            scale = torch.ones_like(pre_std)
            bias = post_mean - pre_mean
        else:
            scale = post_std / pre_std
            if self.shared_router_drift_clip > 1.0:
                scale = torch.clamp(
                    scale,
                    min=1.0 / float(self.shared_router_drift_clip),
                    max=float(self.shared_router_drift_clip),
                )
            bias = post_mean - scale * pre_mean
            if mode in {"scale", "std", "std_only"}:
                bias = torch.zeros_like(bias)

        partial_scale = 1.0 + beta * (scale - 1.0)
        partial_bias = beta * bias
        skip_task = None if current_task is None else int(current_task)
        updated = 0
        for task_id, bank_entry in list(self.shared_router_bank.items()):
            task_id = int(task_id)
            if skip_task is not None and task_id >= skip_task:
                continue
            bank_entry["mean"] = bank_entry["mean"].float() * partial_scale + partial_bias
            if "var" in bank_entry:
                bank_entry["var"] = bank_entry["var"].float() * partial_scale.pow(2)
            updated += 1

        mean_shift = (post_mean - pre_mean).norm(p=2).item()
        scale_delta = (scale - 1.0).abs()
        logging.info(
            (
                "[cllora_hybrid][shared_router_drift] mode=%s beta=%.3f current_task=%s "
                "updated=%d count_pre=%d count_post=%d shift_norm=%.4f "
                "scale_abs_mean=%.5f scale_abs_max=%.5f clip=%.2f"
            ),
            mode,
            beta,
            str(current_task),
            int(updated),
            int(pre_stats.get("count", 0)),
            int(post_stats.get("count", 0)),
            float(mean_shift),
            float(scale_delta.mean().item()),
            float(scale_delta.max().item()),
            float(self.shared_router_drift_clip),
        )

    @torch.no_grad()
    def collect_router_drift_snapshot(self, train_loader, use_new=True):
        if not self.uses_router_drift():
            return None

        self.image_encoder.eval()
        if self.router_encoder is not None:
            self.router_encoder.eval()

        count = 0
        feature_sum = None
        feature_sq_sum = None

        for batch_idx, (_, inputs, _) in enumerate(train_loader):
            if self.router_drift_max_batches > 0 and batch_idx >= self.router_drift_max_batches:
                break
            inputs = inputs.to(self._device)
            features = self.forward_router_features(inputs, use_new=use_new).detach().float().cpu()
            if feature_sum is None:
                feature_sum = features.sum(dim=0)
                feature_sq_sum = features.pow(2).sum(dim=0)
            else:
                feature_sum += features.sum(dim=0)
                feature_sq_sum += features.pow(2).sum(dim=0)
            count += int(features.size(0))

        if count <= 0 or feature_sum is None:
            return None

        mean = feature_sum / float(count)
        second = feature_sq_sum / float(count)
        var = torch.clamp(second - mean.pow(2), min=float(self.router_drift_eps))
        return {
            "mean": mean,
            "std": torch.sqrt(var),
            "count": int(count),
        }

    @torch.no_grad()
    def apply_router_drift_transport(self, pre_stats, post_stats, current_task=None, beta=None):
        if not self.uses_router_drift() or pre_stats is None or post_stats is None:
            return
        if not self.router_bank:
            return

        beta = self.router_drift_beta if beta is None else float(beta)
        beta = float(max(0.0, min(1.0, beta)))
        if beta <= 0.0:
            return

        pre_mean = pre_stats["mean"].float()
        post_mean = post_stats["mean"].float()
        pre_std = torch.clamp(pre_stats["std"].float(), min=float(self.router_drift_eps))
        post_std = torch.clamp(post_stats["std"].float(), min=float(self.router_drift_eps))

        mode = self.router_drift_mode
        if mode in {"shift", "mean", "translation", "translate"}:
            scale = torch.ones_like(pre_std)
            bias = post_mean - pre_mean
        else:
            scale = post_std / pre_std
            if self.router_drift_clip > 1.0:
                scale = torch.clamp(
                    scale,
                    min=1.0 / float(self.router_drift_clip),
                    max=float(self.router_drift_clip),
                )
            bias = post_mean - scale * pre_mean
            if mode in {"scale", "std", "std_only"}:
                bias = torch.zeros_like(bias)

        partial_scale = 1.0 + beta * (scale - 1.0)
        partial_bias = beta * bias
        skip_task = None if current_task is None else int(current_task)
        updated = 0
        for entry_id, bank_entry in list(self.router_bank.items()):
            entry_task = int(bank_entry.get("task_id", entry_id))
            if skip_task is not None and entry_task >= skip_task:
                continue
            bank_entry["mean"] = bank_entry["mean"].float() * partial_scale + partial_bias
            if "var" in bank_entry:
                bank_entry["var"] = bank_entry["var"].float() * partial_scale.pow(2)
            updated += 1

        mean_shift = (post_mean - pre_mean).norm(p=2).item()
        scale_delta = (scale - 1.0).abs()
        logging.info(
            (
                "[cllora_hybrid][class_router_drift] mode=%s beta=%.3f current_task=%s "
                "updated=%d count_pre=%d count_post=%d shift_norm=%.4f "
                "scale_abs_mean=%.5f scale_abs_max=%.5f clip=%.2f"
            ),
            mode,
            beta,
            str(current_task),
            int(updated),
            int(pre_stats.get("count", 0)),
            int(post_stats.get("count", 0)),
            float(mean_shift),
            float(scale_delta.mean().item()),
            float(scale_delta.max().item()),
            float(self.router_drift_clip),
        )

    @torch.no_grad()
    def collect_router_distill_drift_snapshot(self, train_loader, use_new=True):
        if not self.uses_router_distill_drift():
            return None

        self.image_encoder.eval()
        if self.router_encoder is not None:
            self.router_encoder.eval()

        count = 0
        feature_sum = None
        feature_sq_sum = None

        for batch_idx, (_, inputs, _) in enumerate(train_loader):
            if self.router_distill_drift_max_batches > 0 and batch_idx >= self.router_distill_drift_max_batches:
                break
            inputs = inputs.to(self._device)
            features = self.forward_router_features(inputs, use_new=use_new).detach().float().cpu()
            if feature_sum is None:
                feature_sum = features.sum(dim=0)
                feature_sq_sum = features.pow(2).sum(dim=0)
            else:
                feature_sum += features.sum(dim=0)
                feature_sq_sum += features.pow(2).sum(dim=0)
            count += int(features.size(0))

        if count <= 0 or feature_sum is None:
            return None

        mean = feature_sum / float(count)
        second = feature_sq_sum / float(count)
        var = torch.clamp(second - mean.pow(2), min=float(self.router_distill_drift_eps))
        return {
            "mean": mean,
            "std": torch.sqrt(var),
            "count": int(count),
        }

    @torch.no_grad()
    def apply_router_distill_drift_transport(self, pre_stats, post_stats, current_task=None, beta=None):
        if not self.uses_router_distill_drift() or pre_stats is None or post_stats is None:
            return
        if not self.router_bank:
            return

        beta = self.router_distill_drift_beta if beta is None else float(beta)
        beta = float(max(0.0, min(1.0, beta)))
        if beta <= 0.0:
            return

        pre_mean = pre_stats["mean"].float()
        post_mean = post_stats["mean"].float()
        pre_std = torch.clamp(pre_stats["std"].float(), min=float(self.router_distill_drift_eps))
        post_std = torch.clamp(post_stats["std"].float(), min=float(self.router_distill_drift_eps))

        mode = self.router_distill_drift_mode
        if mode in {"shift", "mean", "translation", "translate"}:
            scale = torch.ones_like(pre_std)
            bias = post_mean - pre_mean
        else:
            scale = post_std / pre_std
            if self.router_distill_drift_clip > 1.0:
                scale = torch.clamp(
                    scale,
                    min=1.0 / float(self.router_distill_drift_clip),
                    max=float(self.router_distill_drift_clip),
                )
            bias = post_mean - scale * pre_mean
            if mode in {"scale", "std", "std_only"}:
                bias = torch.zeros_like(bias)

        partial_scale = 1.0 + beta * (scale - 1.0)
        partial_bias = beta * bias
        skip_task = None if current_task is None else int(current_task)
        updated = 0
        for entry_id, bank_entry in list(self.router_bank.items()):
            task_id = int(bank_entry.get("task_id", entry_id))
            if skip_task is not None and task_id >= skip_task:
                continue
            bank_entry["mean"] = bank_entry["mean"].float() * partial_scale + partial_bias
            if "var" in bank_entry:
                bank_entry["var"] = bank_entry["var"].float() * partial_scale.pow(2)
            updated += 1

        mean_shift = (post_mean - pre_mean).norm(p=2).item()
        scale_delta = (scale - 1.0).abs()
        logging.info(
            (
                "[cllora_hybrid][router_distill_drift] mode=%s beta=%.3f current_task=%s "
                "updated=%d count_pre=%d count_post=%d shift_norm=%.4f "
                "scale_abs_mean=%.5f scale_abs_max=%.5f clip=%.2f"
            ),
            mode,
            beta,
            str(current_task),
            int(updated),
            int(pre_stats.get("count", 0)),
            int(post_stats.get("count", 0)),
            float(mean_shift),
            float(scale_delta.mean().item()),
            float(scale_delta.max().item()),
            float(self.router_distill_drift_clip),
        )

    @torch.no_grad()
    def _shared_class_prototypes(self, train_loader, use_new=True):
        self.image_encoder.eval()
        sums = {}
        counts = {}
        for _, inputs, targets in train_loader:
            inputs = inputs.to(self._device)
            features = self.forward_shared_features(inputs, use_new=use_new).detach().cpu()
            targets = targets.detach().cpu()
            for cls in torch.unique(targets).tolist():
                cls = int(cls)
                mask = targets == cls
                cls_sum = features[mask].sum(dim=0)
                if cls not in sums:
                    sums[cls] = cls_sum
                    counts[cls] = int(mask.sum().item())
                else:
                    sums[cls] += cls_sum
                    counts[cls] += int(mask.sum().item())
        if not sums:
            return None
        class_ids = sorted(sums.keys())
        prototypes = torch.stack([sums[cls] / max(counts[cls], 1) for cls in class_ids], dim=0)
        return class_ids, prototypes

    def _sema_proto_score(self, current_prototypes, bank_entry):
        previous_prototypes = bank_entry["prototypes"]
        current = current_prototypes.float()
        previous = previous_prototypes.float()
        if self.sema_center_prototypes:
            center = torch.cat([current, previous], dim=0).mean(dim=0, keepdim=True)
            current = current - center
            previous = previous - center
        current = F.normalize(current, p=2, dim=1)
        previous = F.normalize(previous, p=2, dim=1)
        sims = (current @ previous.T).flatten()
        if sims.numel() == 0:
            return -1.0
        topk = max(1, min(int(self.sema_proto_topk), int(sims.numel())))
        return float(torch.topk(sims, k=topk, largest=True).values.mean().item())

    @torch.no_grad()
    def _rank_sema_sources(self, train_loader, task_id, max_sources=None, use_new=True):
        task_id = int(task_id)
        prev_tasks = sorted(task for task in self.sema_feature_bank.keys() if int(task) < task_id)
        if not prev_tasks:
            return []

        if self.sema_similarity in {"prototype", "prototypes", "class_proto", "class_prototype", "proto"}:
            current_proto = self._shared_class_prototypes(train_loader, use_new=use_new)
            if current_proto is not None and self.sema_proto_bank:
                _, current_prototypes = current_proto
                scores = []
                tasks = []
                for prev_task in prev_tasks:
                    bank_entry = self.sema_proto_bank.get(int(prev_task))
                    if bank_entry is None:
                        continue
                    tasks.append(int(prev_task))
                    scores.append(self._sema_proto_score(current_prototypes, bank_entry))
                if scores:
                    order = np.argsort(scores)[::-1]
                    ranked = [
                        {
                            "source_task": int(tasks[int(pos)]),
                            "similarity": float(scores[int(pos)]),
                            "metric": "class_proto",
                        }
                        for pos in order
                    ]
                    if max_sources is not None and int(max_sources) > 0:
                        ranked = ranked[: int(max_sources)]
                    return ranked

        current_mean = self._shared_feature_mean(train_loader, use_new=use_new)
        if current_mean is None:
            return []
        prev_means = torch.stack([self.sema_feature_bank[task] for task in prev_tasks], dim=0)
        scores = F.normalize(current_mean.view(1, -1), p=2, dim=1) @ F.normalize(prev_means, p=2, dim=1).T
        order = torch.argsort(scores[0], descending=True).detach().cpu().tolist()
        ranked = [
            {
                "source_task": int(prev_tasks[int(pos)]),
                "similarity": float(scores[0, int(pos)].item()),
                "metric": "mean",
            }
            for pos in order
        ]
        if max_sources is not None and int(max_sources) > 0:
            ranked = ranked[: int(max_sources)]
        return ranked

    @torch.no_grad()
    def _select_sema_source(self, train_loader, task_id, use_new=True):
        ranked = self._rank_sema_sources(train_loader, task_id, max_sources=1, use_new=use_new)
        if not ranked:
            return None
        return ranked[0]

    def _specific_reuse_proto_score(self, current_prototypes, bank_entry):
        previous = bank_entry["prototypes"].float()
        current = current_prototypes.float()
        if bool(self.specific_reuse_center_prototypes):
            center = torch.cat([current, previous], dim=0).mean(dim=0, keepdim=True)
            current = current - center
            previous = previous - center
        current = F.normalize(current, p=2, dim=1)
        previous = F.normalize(previous, p=2, dim=1)
        sims = (current @ previous.T).flatten()
        if sims.numel() == 0:
            return -1.0
        topk = max(1, min(int(self.specific_reuse_proto_topk), int(sims.numel())))
        return float(torch.topk(sims, k=topk, largest=True).values.mean().item())

    @torch.no_grad()
    def _rank_specific_reuse_sources(self, train_loader, task_id, max_sources=None, use_new=True):
        task_id = int(task_id)
        prev_tasks = sorted(task for task in self.specific_reuse_feature_bank.keys() if int(task) < task_id)
        if not prev_tasks:
            return []

        if self.specific_reuse_similarity in {"prototype", "prototypes", "class_proto", "class_prototype", "proto"}:
            current_proto = self._shared_class_prototypes(train_loader, use_new=use_new)
            if current_proto is not None and self.specific_reuse_proto_bank:
                _, current_prototypes = current_proto
                scores = []
                tasks = []
                for prev_task in prev_tasks:
                    bank_entry = self.specific_reuse_proto_bank.get(int(prev_task))
                    if bank_entry is None:
                        continue
                    tasks.append(int(prev_task))
                    scores.append(self._specific_reuse_proto_score(current_prototypes, bank_entry))
                if scores:
                    order = np.argsort(scores)[::-1]
                    ranked = [
                        {
                            "source_task": int(tasks[int(pos)]),
                            "similarity": float(scores[int(pos)]),
                            "metric": "class_proto",
                        }
                        for pos in order
                    ]
                    if max_sources is not None and int(max_sources) > 0:
                        ranked = ranked[: int(max_sources)]
                    return ranked

        current_mean = self._shared_feature_mean(train_loader, use_new=use_new)
        if current_mean is None:
            return []
        prev_means = torch.stack([self.specific_reuse_feature_bank[task] for task in prev_tasks], dim=0)
        scores = F.normalize(current_mean.view(1, -1), p=2, dim=1) @ F.normalize(prev_means, p=2, dim=1).T
        order = torch.argsort(scores[0], descending=True).detach().cpu().tolist()
        ranked = [
            {
                "source_task": int(prev_tasks[int(pos)]),
                "similarity": float(scores[0, int(pos)].item()),
                "metric": "mean",
            }
            for pos in order
        ]
        if max_sources is not None and int(max_sources) > 0:
            ranked = ranked[: int(max_sources)]
        return ranked

    @torch.no_grad()
    def assign_specific_reuse_adapter(self, train_loader, task_id, use_new=True):
        if not self.uses_specific_reuse():
            return

        task_id = int(task_id)
        if task_id == 0 or task_id < int(self.specific_reuse_min_task) or not self.specific_reuse_feature_bank:
            self.specific_reuse_assignments[task_id] = {
                "source_task": task_id,
                "similarity": 0.0,
                "copied": False,
                "metric": "none",
                "blend": 0.0,
            }
            logging.info(
                "[cllora_hybrid][specific_reuse] task=%d copied=0 source_task=%d sim=0.0000 metric=none bank=%d",
                task_id,
                task_id,
                len(self.specific_reuse_feature_bank),
            )
            return

        ranked = self._rank_specific_reuse_sources(train_loader, task_id, max_sources=1, use_new=use_new)
        if not ranked:
            self.specific_reuse_assignments[task_id] = {
                "source_task": task_id,
                "similarity": 0.0,
                "copied": False,
                "metric": "none",
                "blend": 0.0,
            }
            logging.info(
                "[cllora_hybrid][specific_reuse] task=%d copied=0 source_task=%d sim=0.0000 metric=none bank=%d",
                task_id,
                task_id,
                len(self.specific_reuse_feature_bank),
            )
            return

        source = ranked[0]
        source_task = int(source["source_task"])
        sim = float(source["similarity"])
        metric = str(source["metric"])
        blend = float(max(0.0, min(1.0, self.specific_reuse_blend)))
        copied = (
            blend > 0.0
            and source_task != task_id
            and (bool(self.specific_reuse_copy_adapter) or bool(self.specific_reuse_copy_block_weights))
        )
        if copied:
            self._copy_specific_adapter(
                source_task,
                task_id,
                blend=blend,
                copy_adapter=bool(self.specific_reuse_copy_adapter),
                copy_block_weights=bool(self.specific_reuse_copy_block_weights),
            )

        self.specific_reuse_assignments[task_id] = {
            "source_task": int(source_task),
            "similarity": float(sim),
            "copied": bool(copied),
            "metric": metric,
            "blend": float(blend),
        }
        logging.info(
            (
                "[cllora_hybrid][specific_reuse] task=%d copied=%d source_task=%d "
                "sim=%.4f metric=%s blend=%.3f copy_adapter=%d copy_block=%d bank=%d"
            ),
            task_id,
            int(copied),
            int(source_task),
            float(sim),
            metric,
            float(blend),
            int(self.specific_reuse_copy_adapter),
            int(self.specific_reuse_copy_block_weights),
            len(self.specific_reuse_feature_bank),
        )

    @torch.no_grad()
    def refresh_specific_reuse_bank(self, train_loader, task_id, use_new=True):
        if not self.uses_specific_reuse():
            return
        task_id = int(task_id)
        mean = self._shared_feature_mean(train_loader, use_new=use_new)
        if mean is None:
            return
        self.specific_reuse_feature_bank[task_id] = mean.clone()
        prototypes = self._shared_class_prototypes(train_loader, use_new=use_new)
        if prototypes is not None:
            class_ids, proto_tensor = prototypes
            self.specific_reuse_proto_bank[task_id] = {
                "class_ids": list(class_ids),
                "prototypes": proto_tensor.clone(),
            }
        assignment = self.specific_reuse_assignments.get(task_id, {})
        logging.info(
            (
                "[cllora_hybrid][specific_reuse_bank] task=%d source_task=%d copied=%d "
                "sim=%.4f bank=%d proto_bank=%d mean_norm=%.4f"
            ),
            task_id,
            int(assignment.get("source_task", task_id)),
            int(bool(assignment.get("copied", False))),
            float(assignment.get("similarity", 0.0)),
            len(self.specific_reuse_feature_bank),
            len(self.specific_reuse_proto_bank),
            float(mean.norm(p=2).item()),
        )

    def _is_tier_original_owner(self, task_id):
        task_id = int(task_id)
        if task_id not in self.tier_assignments:
            return True
        assignment = self.tier_assignments.get(task_id, {})
        return (
            int(assignment.get("source_task", task_id)) == task_id
            and int(assignment.get("path_task", task_id)) == task_id
            and int(assignment.get("adapter_id", task_id)) == task_id
        )

    def _tier_proto_score(self, current_prototypes, bank_entry):
        previous = bank_entry["prototypes"].float()
        current = current_prototypes.float()
        if self.tier_reuse_center_prototypes:
            center = torch.cat([current, previous], dim=0).mean(dim=0, keepdim=True)
            current = current - center
            previous = previous - center
        current = F.normalize(current, p=2, dim=1)
        previous = F.normalize(previous, p=2, dim=1)
        sims = (current @ previous.T).flatten()
        if sims.numel() == 0:
            return -1.0
        if self.tier_reuse_proto_reduce in {"max", "amax"}:
            return float(sims.max().item())
        topk = max(1, min(int(self.tier_reuse_proto_topk), int(sims.numel())))
        return float(torch.topk(sims, k=topk, largest=True).values.mean().item())

    @torch.no_grad()
    def _rank_tier_reuse_sources(self, train_loader, task_id, max_sources=None, use_new=True):
        task_id = int(task_id)
        prev_tasks = sorted(task for task in self.tier_feature_bank.keys() if int(task) < task_id)
        if self.tier_reuse_original_owner_only:
            prev_tasks = [task for task in prev_tasks if self._is_tier_original_owner(task)]
        if not prev_tasks:
            return []

        if self.tier_reuse_similarity in {"prototype", "prototypes", "class_proto", "class_prototype", "proto"}:
            current_proto = self._shared_class_prototypes(train_loader, use_new=use_new)
            if current_proto is not None and self.tier_proto_bank:
                _, current_prototypes = current_proto
                scores = []
                tasks = []
                for prev_task in prev_tasks:
                    bank_entry = self.tier_proto_bank.get(int(prev_task))
                    if bank_entry is None:
                        continue
                    tasks.append(int(prev_task))
                    scores.append(self._tier_proto_score(current_prototypes, bank_entry))
                if scores:
                    order = np.argsort(scores)[::-1]
                    ranked = [
                        {
                            "source_task": int(tasks[int(pos)]),
                            "similarity": float(scores[int(pos)]),
                            "metric": "class_proto",
                        }
                        for pos in order
                    ]
                    if max_sources is not None and int(max_sources) > 0:
                        ranked = ranked[: int(max_sources)]
                    return ranked

        current_mean = self._shared_feature_mean(train_loader, use_new=use_new)
        if current_mean is None:
            return []
        prev_means = torch.stack([self.tier_feature_bank[task] for task in prev_tasks], dim=0)
        scores = F.normalize(current_mean.view(1, -1), p=2, dim=1) @ F.normalize(prev_means, p=2, dim=1).T
        order = torch.argsort(scores[0], descending=True).detach().cpu().tolist()
        ranked = [
            {
                "source_task": int(prev_tasks[int(pos)]),
                "similarity": float(scores[0, int(pos)].item()),
                "metric": "mean",
            }
            for pos in order
        ]
        if max_sources is not None and int(max_sources) > 0:
            ranked = ranked[: int(max_sources)]
        return ranked

    @torch.no_grad()
    def assign_tier_reuse_adapter(self, train_loader, task_id, use_new=True):
        if not self.uses_tier_reuse():
            return

        task_id = int(task_id)
        self._ensure_tier_reuse_mapping(task_id)
        mode = str(self.tier_reuse_mode).lower()
        active = mode in {"t0_t3", "binary", "reuse", "t0", "hard_t0"}

        if task_id == 0 or task_id < self.tier_reuse_min_task or not self.tier_feature_bank:
            self.tier_task_to_adapter[task_id] = task_id
            self.tier_task_to_path[task_id] = task_id
            self.tier_assignments[task_id] = {
                "tier": "T3",
                "adapter_id": task_id,
                "path_task": task_id,
                "source_task": task_id,
                "similarity": 0.0,
                "reused": False,
                "metric": "none",
                "mode": mode,
            }
            logging.info(
                (
                    "[cllora_hybrid][tier_reuse] mode=%s task=%d tier=T3 adapter=%d "
                    "path=%d reused=0 source=%d sim=0.0000 threshold=%.4f unique_paths=%d map=%s"
                ),
                mode,
                task_id,
                task_id,
                task_id,
                task_id,
                self.tier_reuse_t0_threshold,
                len(set(self.tier_task_to_path[: task_id + 1])),
                self.tier_task_to_path,
            )
            return

        ranked = self._rank_tier_reuse_sources(train_loader, task_id, max_sources=3, use_new=use_new)
        if not ranked:
            self.tier_task_to_adapter[task_id] = task_id
            self.tier_task_to_path[task_id] = task_id
            return

        best = ranked[0]
        source_task = int(best["source_task"])
        best_sim = float(best["similarity"])
        metric = str(best["metric"])
        reuse = bool(active and best_sim >= float(self.tier_reuse_t0_threshold))

        if reuse:
            source_adapter = self.active_adapter_id(source_task)
            source_path = self.feature_path_task_id(source_task) if self.tier_reuse_reuse_block_weights else task_id
            self.tier_task_to_adapter[task_id] = int(source_adapter)
            self.tier_task_to_path[task_id] = int(source_path)
            tier = "T0"
        else:
            self.tier_task_to_adapter[task_id] = task_id
            self.tier_task_to_path[task_id] = task_id
            tier = "T3"

        self.tier_assignments[task_id] = {
            "tier": tier,
            "adapter_id": int(self.tier_task_to_adapter[task_id]),
            "path_task": int(self.tier_task_to_path[task_id]),
            "source_task": int(source_task),
            "similarity": float(best_sim),
            "reused": bool(reuse),
            "metric": metric,
            "mode": mode,
            "top_sources": ranked,
        }
        unique_paths = len({(int(p), int(a)) for p, a in zip(self.tier_task_to_path, self.tier_task_to_adapter)})
        top_read = ",".join(
            f"{int(item['source_task'])}:{float(item['similarity']):.4f}" for item in ranked[:3]
        )
        logging.info(
            (
                "[cllora_hybrid][tier_reuse] mode=%s metric=%s task=%d tier=%s adapter=%d path=%d "
                "reused=%d source=%d sim=%.4f threshold=%.4f unique_paths=%d top=%s map=%s"
            ),
            mode,
            metric,
            task_id,
            tier,
            int(self.tier_task_to_adapter[task_id]),
            int(self.tier_task_to_path[task_id]),
            int(reuse),
            source_task,
            best_sim,
            self.tier_reuse_t0_threshold,
            unique_paths,
            top_read,
            self.tier_task_to_path,
        )

    @torch.no_grad()
    def refresh_tier_reuse_bank(self, train_loader, task_id, use_new=True):
        if not self.uses_tier_reuse():
            return
        task_id = int(task_id)
        mean = self._shared_feature_mean(train_loader, use_new=use_new)
        if mean is not None:
            self.tier_feature_bank[task_id] = mean.clone()
        prototypes = self._shared_class_prototypes(train_loader, use_new=use_new)
        if prototypes is not None:
            class_ids, proto_tensor = prototypes
            self.tier_proto_bank[task_id] = {
                "class_ids": list(class_ids),
                "prototypes": proto_tensor.clone(),
            }
        assignment = self.tier_assignments.get(task_id, {})
        unique_paths = len({(int(p), int(a)) for p, a in zip(self.tier_task_to_path, self.tier_task_to_adapter)})
        logging.info(
            (
                "[cllora_hybrid][tier_reuse_bank] task=%d tier=%s adapter=%d path=%d "
                "bank=%d proto_bank=%d unique_paths=%d mean_norm=%.4f"
            ),
            task_id,
            str(assignment.get("tier", "T3")),
            int(assignment.get("adapter_id", self.active_adapter_id(task_id))),
            int(assignment.get("path_task", self.feature_path_task_id(task_id))),
            len(self.tier_feature_bank),
            len(self.tier_proto_bank),
            unique_paths,
            float(mean.norm(p=2).item()) if mean is not None else 0.0,
        )

    @torch.no_grad()
    def collect_tier_reuse_drift_snapshot(self, train_loader, use_new=True):
        if not self.uses_tier_reuse_drift():
            return None

        self.image_encoder.eval()
        count = 0
        feature_sum = None
        feature_sq_sum = None

        for batch_idx, (_, inputs, _) in enumerate(train_loader):
            if self.tier_reuse_drift_max_batches > 0 and batch_idx >= self.tier_reuse_drift_max_batches:
                break
            inputs = inputs.to(self._device)
            features = self.forward_shared_features(inputs, use_new=use_new).detach().float().cpu()
            if feature_sum is None:
                feature_sum = features.sum(dim=0)
                feature_sq_sum = features.pow(2).sum(dim=0)
            else:
                feature_sum += features.sum(dim=0)
                feature_sq_sum += features.pow(2).sum(dim=0)
            count += int(features.size(0))

        if count <= 0 or feature_sum is None:
            return None

        mean = feature_sum / float(count)
        second = feature_sq_sum / float(count)
        var = torch.clamp(second - mean.pow(2), min=float(self.tier_reuse_drift_eps))
        return {
            "mean": mean,
            "std": torch.sqrt(var),
            "count": int(count),
        }

    @torch.no_grad()
    def apply_tier_reuse_drift_transport(self, pre_stats, post_stats, current_task=None, beta=None):
        if not self.uses_tier_reuse_drift() or pre_stats is None or post_stats is None:
            return
        if not self.tier_feature_bank and not self.tier_proto_bank:
            return

        beta = self.tier_reuse_drift_beta if beta is None else float(beta)
        beta = float(max(0.0, min(1.0, beta)))
        if beta <= 0.0:
            return

        pre_mean = pre_stats["mean"].float()
        post_mean = post_stats["mean"].float()
        pre_std = torch.clamp(pre_stats["std"].float(), min=float(self.tier_reuse_drift_eps))
        post_std = torch.clamp(post_stats["std"].float(), min=float(self.tier_reuse_drift_eps))

        mode = self.tier_reuse_drift_mode
        if mode in {"shift", "mean", "translation", "translate"}:
            scale = torch.ones_like(pre_std)
            bias = post_mean - pre_mean
        else:
            scale = post_std / pre_std
            if self.tier_reuse_drift_clip > 1.0:
                scale = torch.clamp(
                    scale,
                    min=1.0 / float(self.tier_reuse_drift_clip),
                    max=float(self.tier_reuse_drift_clip),
                )
            bias = post_mean - scale * pre_mean
            if mode in {"scale", "std", "std_only"}:
                bias = torch.zeros_like(bias)

        partial_scale = 1.0 + beta * (scale - 1.0)
        partial_bias = beta * bias

        skip_task = None if current_task is None else int(current_task)
        updated_feature = 0
        updated_proto = 0
        for bank_task, mean in list(self.tier_feature_bank.items()):
            bank_task = int(bank_task)
            if skip_task is not None and bank_task >= skip_task:
                continue
            self.tier_feature_bank[bank_task] = mean.float() * partial_scale + partial_bias
            updated_feature += 1

        for bank_task, bank_entry in list(self.tier_proto_bank.items()):
            bank_task = int(bank_task)
            if skip_task is not None and bank_task >= skip_task:
                continue
            prototypes = bank_entry["prototypes"].float()
            bank_entry["prototypes"] = prototypes * partial_scale.view(1, -1) + partial_bias.view(1, -1)
            updated_proto += 1

        mean_shift = (post_mean - pre_mean).norm(p=2).item()
        scale_delta = (scale - 1.0).abs()
        logging.info(
            (
                "[cllora_hybrid][tier_reuse_drift] mode=%s beta=%.3f current_task=%s "
                "features=%d proto=%d count_pre=%d count_post=%d shift_norm=%.4f "
                "scale_abs_mean=%.5f scale_abs_max=%.5f clip=%.2f"
            ),
            mode,
            beta,
            str(current_task),
            int(updated_feature),
            int(updated_proto),
            int(pre_stats.get("count", 0)),
            int(post_stats.get("count", 0)),
            float(mean_shift),
            float(scale_delta.mean().item()),
            float(scale_delta.max().item()),
            float(self.tier_reuse_drift_clip),
        )

    @torch.no_grad()
    def _copy_specific_adapter(
        self,
        source_task,
        target_task,
        blend=1.0,
        copy_adapter=True,
        copy_block_weights=True,
    ):
        source_task = int(source_task)
        target_task = int(target_task)
        source_adapter = self.active_adapter_id(source_task)
        target_adapter = target_task
        if source_adapter == target_adapter:
            return

        blend = float(max(0.0, min(1.0, blend)))
        if copy_adapter:
            for block_idx in getattr(self.image_encoder, "specific_pos", []):
                attn = self.image_encoder.blocks[block_idx].attn
                for modules in [attn.lora_q, attn.lora_k, attn.lora_v]:
                    if modules is None:
                        continue
                    source_module = modules[int(source_adapter)]
                    target_module = modules[int(target_adapter)]
                    target_module.lora_A.weight.mul_(1.0 - blend).add_(source_module.lora_A.weight, alpha=blend)
                    target_module.lora_B.weight.mul_(1.0 - blend).add_(source_module.lora_B.weight, alpha=blend)

        if copy_block_weights:
            target_weights = self.image_encoder.block_weights[target_task]
            source_weights = self.image_encoder.block_weights[source_task]
            target_weights.mul_(1.0 - blend).add_(source_weights, alpha=blend)

    @torch.no_grad()
    def _backup_specific_adapter_state(self, task_id, copy_adapter=True, copy_block_weights=True):
        task_id = int(task_id)
        state = {"adapter": [], "block_weights": None}
        if copy_adapter:
            for block_idx in getattr(self.image_encoder, "specific_pos", []):
                attn = self.image_encoder.blocks[block_idx].attn
                for proj_name, modules in [("q", attn.lora_q), ("k", attn.lora_k), ("v", attn.lora_v)]:
                    if modules is None:
                        continue
                    module = modules[task_id]
                    state["adapter"].append(
                        (
                            int(block_idx),
                            proj_name,
                            module.lora_A.weight.detach().clone(),
                            module.lora_B.weight.detach().clone(),
                        )
                    )
        if copy_block_weights:
            state["block_weights"] = self.image_encoder.block_weights[task_id].detach().clone()
        return state

    @torch.no_grad()
    def _restore_specific_adapter_state(self, task_id, state):
        task_id = int(task_id)
        for block_idx, proj_name, weight_a, weight_b in state.get("adapter", []):
            attn = self.image_encoder.blocks[int(block_idx)].attn
            modules = {"q": attn.lora_q, "k": attn.lora_k, "v": attn.lora_v}[proj_name]
            module = modules[task_id]
            module.lora_A.weight.copy_(weight_a)
            module.lora_B.weight.copy_(weight_b)
        block_weights = state.get("block_weights")
        if block_weights is not None:
            self.image_encoder.block_weights[task_id].copy_(block_weights)

    def _adapter_delta_similarity(self, source_task, target_task):
        source_adapter = self.active_adapter_id(source_task)
        source_fp = self._adapter_delta_fingerprint(source_task, adapter_id=source_adapter)
        target_fp = self._adapter_delta_fingerprint(target_task, adapter_id=target_task)
        source_norm = F.normalize(source_fp.view(1, -1), p=2, dim=1)
        target_norm = F.normalize(target_fp.view(1, -1), p=2, dim=1)
        return float((source_norm @ target_norm.T).item())

    @torch.no_grad()
    def assign_sema_adapter(self, train_loader, task_id, use_new=True):
        if not self.sema_enabled:
            return

        task_id = int(task_id)
        while len(self.sema_task_to_adapter) <= task_id:
            self.sema_task_to_adapter.append(len(self.sema_task_to_adapter))

        if task_id == 0 or task_id < self.sema_min_reuse_task or not self.sema_feature_bank:
            self.sema_task_to_adapter[task_id] = task_id
            self.sema_assignments[task_id] = {
                "adapter_id": task_id,
                "source_task": task_id,
                "similarity": 0.0,
                "reused": False,
                "copied": False,
                "mode": self.sema_mode,
            }
            logging.info(
                "[cllora_hybrid][sema] mode=%s task=%d adapter=%d reused=0 copied=0 sim=0.0000 threshold=%.4f",
                self.sema_mode,
                task_id,
                task_id,
                self.sema_threshold,
            )
            return

        source = self._select_sema_source(train_loader, task_id, use_new=use_new)
        if source is None:
            self.sema_task_to_adapter[task_id] = task_id
            return

        best_task = int(source["source_task"])
        best_sim = float(source["similarity"])
        metric = str(source["metric"])
        copied = False
        reused = False

        if self.sema_mode in {"hard", "hard_reuse", "reuse"} and best_sim >= self.sema_threshold:
            adapter_id = self.active_adapter_id(best_task)
            reused = True
        else:
            adapter_id = task_id
            if self.sema_mode in {"copy", "copy_init", "init", "prototype_copy"} and best_sim >= self.sema_threshold:
                if self.sema_copy_adapter or self.sema_copy_block_weights:
                    self._copy_specific_adapter(
                        best_task,
                        task_id,
                        blend=self.sema_copy_blend,
                        copy_adapter=self.sema_copy_adapter,
                        copy_block_weights=self.sema_copy_block_weights,
                    )
                copied = True

        self.sema_task_to_adapter[task_id] = int(adapter_id)
        self.sema_assignments[task_id] = {
            "adapter_id": int(adapter_id),
            "source_task": int(best_task),
            "similarity": float(best_sim),
            "reused": bool(reused),
            "copied": bool(copied),
            "mode": self.sema_mode,
            "metric": metric,
        }
        logging.info(
            (
                "[cllora_hybrid][sema] mode=%s metric=%s task=%d adapter=%d reused=%d copied=%d "
                "source_task=%d sim=%.4f threshold=%.4f map=%s train_reused=%s"
            ),
            self.sema_mode,
            metric,
            task_id,
            int(adapter_id),
            int(reused),
            int(copied),
            int(best_task),
            best_sim,
            self.sema_threshold,
            self.sema_task_to_adapter,
            str(self.sema_reuse_trainable),
        )

    @torch.no_grad()
    def refresh_sema_feature_bank(self, train_loader, task_id, use_new=True):
        if not self.sema_enabled:
            return
        mean = self._shared_feature_mean(train_loader, use_new=use_new)
        if mean is None:
            return
        self.sema_feature_bank[int(task_id)] = mean.clone()
        prototypes = self._shared_class_prototypes(train_loader, use_new=use_new)
        if prototypes is not None:
            class_ids, proto_tensor = prototypes
            self.sema_proto_bank[int(task_id)] = {
                "class_ids": list(class_ids),
                "prototypes": proto_tensor.clone(),
            }
        assignment = self.sema_assignments.get(int(task_id), {})
        logging.info(
            "[cllora_hybrid][sema_bank] task=%d adapter=%d bank=%d proto_bank=%d mean_norm=%.4f",
            int(task_id),
            int(assignment.get("adapter_id", self.active_adapter_id(task_id))),
            len(self.sema_feature_bank),
            len(self.sema_proto_bank),
            float(mean.norm(p=2).item()),
        )

    def _sema_rd_key(self, task_id):
        return str(int(task_id))

    def _ensure_sema_rd_module(self, task_id):
        key = self._sema_rd_key(task_id)
        if key not in self.sema_rd_modules:
            module = SemaRDAutoEncoder(self.feature_dim, self.sema_rd_dim).to(self._device)
            self.sema_rd_modules[key] = module
        return self.sema_rd_modules[key]

    def _sema_rd_task_ids(self):
        task_ids = []
        for task_id in self.sema_rd_bank.keys():
            task_id = int(task_id)
            if task_id <= int(self._cur_task) and self._sema_rd_key(task_id) in self.sema_rd_modules:
                task_ids.append(task_id)
        return sorted(task_ids)

    def _feature_source_features(self, source, image, use_new=True):
        source = str(source).lower()
        if source in {"prefix", "prefix_cls", "core_prefix", "core_prefix_cls"}:
            if hasattr(self.image_encoder, "supports_prefix_suffix_routing") and self.image_encoder.supports_prefix_suffix_routing():
                return self.image_encoder.forward_prefix_tokens(image, use_new=use_new)[:, 0, :]
            return self.forward_shared_features(image, use_new=use_new)
        if source in {"prefix_mean", "prefix_tokens", "core_prefix_mean", "core_prefix_tokens"}:
            if hasattr(self.image_encoder, "supports_prefix_suffix_routing") and self.image_encoder.supports_prefix_suffix_routing():
                return self.image_encoder.forward_prefix_tokens(image, use_new=use_new).mean(dim=1)
            return self.image_encoder(image, shared=True, use_new=use_new).mean(dim=1)
        if source in {"core", "core_cls", "stable", "stable_cls"}:
            return self.forward_core_features(image, use_new=use_new)
        if source in {"core_mean", "core_tokens", "core_token_mean", "stable_mean"}:
            backups = self._proto_expert_drop_all_seen()
            try:
                task_id = max(0, int(self._cur_task))
                tokens = self.image_encoder.forward_features(image, task_id=task_id, use_new=use_new)
                return tokens.mean(dim=1)
            finally:
                self._proto_expert_restore_dropped(backups)
        if source in {"full", "full_cls", "specific", "specific_cls"}:
            task_id = max(0, int(self._cur_task))
            return self.encode_task_features(image, task_id, use_new=use_new)
        if source in {"full_mean", "full_tokens", "full_token_mean", "specific_mean", "specific_tokens", "specific_token_mean"}:
            task_id = max(0, int(self._cur_task))
            tokens = self.image_encoder.forward_features(image, task_id=task_id, use_new=use_new)
            return tokens.mean(dim=1)
        if source in {"shared_mean", "shared_tokens", "shared_token_mean"}:
            return self.image_encoder(image, shared=True, use_new=use_new).mean(dim=1)
        if source in {"frozen_ptm", "frozen_ptm_cls", "frozen_full", "frozen_full_cls"}:
            if self.router_encoder is None:
                return self.forward_shared_features(image, use_new=use_new)
            tokens = self.router_encoder.forward_features(image)
            return tokens[:, 0, :]
        if source in {
            "frozen_ptm_mean",
            "frozen_ptm_tokens",
            "frozen_ptm_token_mean",
            "frozen_full_mean",
            "frozen_full_tokens",
            "frozen_full_token_mean",
        }:
            if self.router_encoder is None:
                return self.image_encoder(image, shared=True, use_new=use_new).mean(dim=1)
            tokens = self.router_encoder.forward_features(image)
            return tokens.mean(dim=1)
        if source in {"router", "router_cls", "frozen", "frozen_cls"}:
            return self.forward_router_features(image, use_new=use_new)
        return self.forward_shared_features(image, use_new=use_new)

    def _sema_rd_features(self, image, use_new=True):
        return self._feature_source_features(self.sema_rd_source, image, use_new=use_new)

    @torch.no_grad()
    def _sema_rd_collect_losses(self, train_loader, rd_module, use_new=True, max_batches=0):
        rd_module.eval()
        losses = []
        count = 0
        for batch_idx, (_, inputs, _) in enumerate(train_loader):
            if int(max_batches) > 0 and batch_idx >= int(max_batches):
                break
            inputs = inputs.to(self._device)
            features = self._sema_rd_features(inputs, use_new=use_new).detach().float()
            batch_losses = rd_module.reconstruction_loss(features)
            losses.append(batch_losses.detach().cpu())
            count += int(features.size(0))
        if not losses:
            return None
        return torch.cat(losses, dim=0), count

    def _sema_rd_capture_rng(self):
        if not bool(self.sema_rd_preserve_rng):
            return None
        state = {"cpu": torch.get_rng_state()}
        if torch.cuda.is_available():
            state["cuda"] = torch.cuda.get_rng_state_all()
        return state

    def _sema_rd_restore_rng(self, state):
        if state is None:
            return
        torch.set_rng_state(state["cpu"])
        cuda_state = state.get("cuda", None)
        if cuda_state is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(cuda_state)

    def refresh_sema_rd_bank(self, train_loader, task_id, use_new=True):
        if not self.uses_sema_rd():
            return
        rng_state = self._sema_rd_capture_rng()
        try:
            return self._refresh_sema_rd_bank_impl(train_loader, task_id, use_new=use_new)
        finally:
            self._sema_rd_restore_rng(rng_state)

    def _refresh_sema_rd_bank_impl(self, train_loader, task_id, use_new=True):
        task_id = int(task_id)
        rd_module = self._ensure_sema_rd_module(task_id)
        rd_module.to(self._device)

        was_training = self.training
        self.eval()
        for param in rd_module.parameters():
            param.requires_grad_(True)

        epochs = max(0, int(self.sema_rd_epochs))
        seen_batches = 0
        final_loss = 0.0
        if epochs > 0:
            optimizer = torch.optim.AdamW(
                rd_module.parameters(),
                lr=float(self.sema_rd_lr),
                weight_decay=float(self.sema_rd_weight_decay),
            )
            rd_module.train()
            for _ in range(epochs):
                for batch_idx, (_, inputs, _) in enumerate(train_loader):
                    if int(self.sema_rd_max_batches) > 0 and batch_idx >= int(self.sema_rd_max_batches):
                        break
                    inputs = inputs.to(self._device)
                    with torch.no_grad():
                        features = self._sema_rd_features(inputs, use_new=use_new).detach().float()
                    optimizer.zero_grad(set_to_none=True)
                    loss = rd_module.reconstruction_loss(features).mean()
                    loss.backward()
                    optimizer.step()
                    final_loss = float(loss.detach().item())
                    seen_batches += 1

        losses_count = self._sema_rd_collect_losses(
            train_loader,
            rd_module,
            use_new=use_new,
            max_batches=int(self.sema_rd_max_batches),
        )
        if losses_count is not None:
            losses, count = losses_count
            mean = losses.mean()
            std = losses.std(unbiased=False).clamp_min(float(self.sema_rd_eps))
            self.sema_rd_bank[task_id] = {
                "mean": mean.detach().cpu(),
                "std": std.detach().cpu(),
                "count": int(count),
            }
            logging.info(
                (
                    "[cllora_hybrid][sema_rd_bank] task=%d source=%s dim=%d rd_dim=%d "
                    "epochs=%d batches=%d count=%d recon_mean=%.6f recon_std=%.6f final_loss=%.6f preserve_rng=%d"
                ),
                task_id,
                str(self.sema_rd_source),
                int(self.feature_dim),
                int(self.sema_rd_dim),
                int(epochs),
                int(seen_batches),
                int(count),
                float(mean.item()),
                float(std.item()),
                float(final_loss),
                int(bool(self.sema_rd_preserve_rng)),
            )

        rd_module.eval()
        for param in rd_module.parameters():
            param.requires_grad_(False)
        if was_training:
            self.train()

    @torch.no_grad()
    def _compute_sema_rd_route(self, image, use_new=True):
        task_ids = self._sema_rd_task_ids()
        if not self.uses_sema_rd() or not task_ids:
            return None

        features = self._sema_rd_features(image, use_new=use_new).detach().float()
        losses = []
        means = []
        stds = []
        for task_id in task_ids:
            rd_module = self.sema_rd_modules[self._sema_rd_key(task_id)]
            rd_module.eval()
            losses.append(rd_module.reconstruction_loss(features))
            stats = self.sema_rd_bank[int(task_id)]
            means.append(stats["mean"].to(device=image.device, dtype=features.dtype))
            stds.append(stats["std"].to(device=image.device, dtype=features.dtype))

        raw_losses = torch.stack(losses, dim=1)
        mean_tensor = torch.stack(means, dim=0).view(1, -1)
        std_tensor = torch.clamp(torch.stack(stds, dim=0).view(1, -1), min=float(self.sema_rd_eps))
        z_scores = torch.abs((raw_losses - mean_tensor) / std_tensor)
        costs = z_scores if bool(self.sema_rd_use_zscore) else raw_losses
        scores = -costs
        func_beta = float(self.sema_rd_func_score_beta)
        func_scores = None
        if func_beta != 0.0:
            func_scores = self._compute_pas_router_scores(image, use_new=use_new)
            if func_scores is not None:
                func_scores = func_scores[:, task_ids].to(device=image.device, dtype=scores.dtype)
                func_scores = (
                    func_scores - func_scores.mean(dim=1, keepdim=True)
                ) / torch.clamp(
                    func_scores.std(dim=1, unbiased=False, keepdim=True),
                    min=float(self.sema_rd_eps),
                )
                scores = scores + func_beta * func_scores
        temperature = max(float(self.sema_rd_temperature), float(self.sema_rd_eps))
        task_probs = torch.softmax(scores / temperature, dim=1)
        task_id_tensor = torch.as_tensor(task_ids, device=image.device, dtype=torch.long)
        ranked_pos = torch.argsort(scores, dim=1, descending=True)
        ranked_task_ids = task_id_tensor[ranked_pos]
        topk = max(1, min(int(self.sema_rd_topk), len(task_ids)))
        selected_pos = ranked_pos[:, :topk]
        selected_mask = torch.zeros_like(scores, dtype=torch.bool)
        selected_mask.scatter_(1, selected_pos, True)
        top_probs = torch.topk(task_probs, k=min(2, len(task_ids)), dim=1, largest=True).values
        if len(task_ids) > 1:
            margin = top_probs[:, 0] - top_probs[:, 1]
        else:
            margin = torch.ones(image.size(0), device=image.device, dtype=task_probs.dtype)
        entropy = -(task_probs * torch.log(torch.clamp(task_probs, min=float(self.sema_rd_eps)))).sum(dim=1)
        return {
            "task_ids": task_ids,
            "task_id_tensor": task_id_tensor,
            "raw_losses": raw_losses,
            "z_scores": z_scores,
            "costs": costs,
            "scores": scores,
            "func_scores": func_scores,
            "task_probs": task_probs,
            "ranked_task_ids": ranked_task_ids,
            "selected_mask": selected_mask,
            "topk": int(topk),
            "margin": margin,
            "entropy": entropy,
        }

    def _sema_rd_mode_id(self):
        mode = str(self.sema_rd_mode).lower()
        if mode in {"prior", "log_prior", "logit_prior", "soft_prior"}:
            return 1.0
        if mode in {"feature_residual_gate", "residual_gate", "gate"}:
            return 2.0
        if mode in {"feature_residual_mix", "residual_mix", "mix"}:
            return 3.0
        return 0.0

    @torch.no_grad()
    def _sema_rd_meta(self, route, outputs=None, target_task_ids=None, target_labels=None):
        task_probs = route["task_probs"]
        ranked_task_ids = route["ranked_task_ids"]
        selected_mask = route["selected_mask"]
        meta = {
            "mode": "sema_rd",
            "topk": float(route["topk"]),
            "num_seen_tasks": float(self._cur_task + 1),
            "fallback_rate": 0.0,
            "avg_specific_forwards": float(self._cur_task + 1),
            "relative_specific_cost": 1.0,
            "mean_margin": float(route["margin"].detach().mean().item()),
            "mean_entropy": float(route["entropy"].detach().mean().item()),
            "student_blend": 0.0,
            "rematch_enabled": 0.0,
            "sema_rd_mode_id": float(self._sema_rd_mode_id()),
            "sema_rd_bank_tasks": float(len(route["task_ids"])),
            "sema_rd_temperature": float(self.sema_rd_temperature),
            "sema_rd_prior_alpha": float(self.sema_rd_prior_alpha),
            "sema_rd_func_score_beta": float(self.sema_rd_func_score_beta),
            "sema_rd_top_prob": float(task_probs.detach().max(dim=1).values.mean().item()),
            "sema_rd_score_std": float(route["scores"].detach().std(dim=1, unbiased=False).mean().item()),
            "sema_rd_loss_mean": float(route["raw_losses"].detach().mean().item()),
            "sema_rd_z_mean": float(route["z_scores"].detach().mean().item()),
            "sema_rd_func_score_std": float(
                route["func_scores"].detach().std(dim=1, unbiased=False).mean().item()
            ) if route.get("func_scores", None) is not None else 0.0,
        }
        if target_task_ids is not None:
            target_task_ids = target_task_ids.to(ranked_task_ids.device, dtype=torch.long)
            hit1 = (ranked_task_ids[:, :1] == target_task_ids.view(-1, 1)).any(dim=1)
            hit2 = (ranked_task_ids[:, : min(2, ranked_task_ids.size(1))] == target_task_ids.view(-1, 1)).any(dim=1)
            hit3 = (ranked_task_ids[:, : min(3, ranked_task_ids.size(1))] == target_task_ids.view(-1, 1)).any(dim=1)
            task_pos = {int(task_id): idx for idx, task_id in enumerate(route["task_ids"])}
            selected_hit = torch.zeros_like(hit1)
            for task_id, pos in task_pos.items():
                mask = target_task_ids == int(task_id)
                if mask.any().item():
                    selected_hit[mask] = selected_mask[mask, int(pos)]
            meta["hit_at_1"] = float(hit1.float().mean().item())
            meta["hit_at_2"] = float(hit2.float().mean().item())
            meta["hit_at_3"] = float(hit3.float().mean().item())
            meta["hit_rate"] = float(selected_hit.float().mean().item())
            meta["missed_true_task_rate"] = float((~selected_hit).float().mean().item())
        if target_labels is not None and outputs is not None:
            target_labels = target_labels.to(outputs.device)
            meta["sema_rd_acc"] = float((outputs.argmax(dim=1) == target_labels).float().mean().item())
        return meta

    @torch.no_grad()
    def interface_sema_rd(self, image, use_new=True, target_task_ids=None, target_labels=None):
        route = self._compute_sema_rd_route(image, use_new=use_new)
        if route is None:
            outputs = self._interface_all_tasks(image, use_new=use_new)
            return outputs, {"mode": "all", "topk": self._cur_task + 1, "num_seen_tasks": self._cur_task + 1}

        mode = str(self.sema_rd_mode).lower()
        if mode in {"diag", "diagnostic", "diagnostics", "off"}:
            outputs = self._interface_all_tasks(image, use_new=use_new)
            return outputs, self._sema_rd_meta(route, outputs, target_task_ids, target_labels)

        task_probs = route["task_probs"]
        task_pos = {int(task_id): idx for idx, task_id in enumerate(route["task_ids"])}
        shared_logits = None
        if self.uses_universal_fusion() and self.shared_fc is not None:
            shared_logits = self.classify_shared(self.forward_shared_features(image, use_new=use_new))

        logits = []
        if mode in {"feature_residual_gate", "residual_gate", "gate", "feature_residual_mix", "residual_mix", "mix"}:
            core_features = self.forward_core_features(image, use_new=use_new).detach()
            task_features = []
            for task_id in range(self._cur_task + 1):
                task_features.append(self.encode_task_features(image, task_id, use_new=use_new))
            if mode in {"feature_residual_mix", "residual_mix", "mix"}:
                residual = torch.zeros_like(core_features)
                for task_id, features in enumerate(task_features):
                    pos = task_pos.get(int(task_id), None)
                    if pos is None:
                        weight = 1.0 / float(max(1, self._cur_task + 1))
                        residual = residual + weight * (features - core_features)
                    else:
                        residual = residual + task_probs[:, pos : pos + 1] * (features - core_features)
                mixed_features = core_features + residual
                for task_id in range(self._cur_task + 1):
                    task_logits = self.fc.forward_all(
                        mixed_features,
                        task_id,
                        inc=self.increment,
                        feature_dim=self.feature_dim,
                    )
                    if shared_logits is not None:
                        start_cls, end_cls = self._task_class_range(task_id)
                        task_logits = task_logits + self.universal_fusion_beta * shared_logits[:, start_cls:end_cls]
                    logits.append(self._apply_logit_calibration(task_logits, task_id))
            else:
                for task_id, features in enumerate(task_features):
                    pos = task_pos.get(int(task_id), None)
                    if pos is None:
                        weight = 1.0 / float(max(1, self._cur_task + 1))
                        fused_features = core_features + weight * (features - core_features)
                    else:
                        fused_features = core_features + task_probs[:, pos : pos + 1] * (features - core_features)
                    task_logits = self.fc.forward_all(
                        fused_features,
                        task_id,
                        inc=self.increment,
                        feature_dim=self.feature_dim,
                    )
                    if shared_logits is not None:
                        start_cls, end_cls = self._task_class_range(task_id)
                        task_logits = task_logits + self.universal_fusion_beta * shared_logits[:, start_cls:end_cls]
                    logits.append(self._apply_logit_calibration(task_logits, task_id))
        else:
            alpha = float(self.sema_rd_prior_alpha)
            for task_id in range(self._cur_task + 1):
                image_features = self.encode_task_features(image, task_id, use_new=use_new)
                task_logits = self.fc.forward_all(
                    image_features,
                    task_id,
                    inc=self.increment,
                    feature_dim=self.feature_dim,
                )
                if shared_logits is not None:
                    start_cls, end_cls = self._task_class_range(task_id)
                    task_logits = task_logits + self.universal_fusion_beta * shared_logits[:, start_cls:end_cls]
                task_logits = self._apply_logit_calibration(task_logits, task_id)
                pos = task_pos.get(int(task_id), None)
                if pos is not None and alpha != 0.0:
                    log_prior = torch.log(torch.clamp(task_probs[:, pos], min=float(self.sema_rd_eps)))
                    task_logits = task_logits + alpha * log_prior.view(-1, 1)
                logits.append(task_logits)

        outputs = torch.cat(logits, dim=1)
        return outputs, self._sema_rd_meta(route, outputs, target_task_ids, target_labels)

    @torch.no_grad()
    def backup_sema_rd_state(self):
        return {
            "modules": copy.deepcopy(self.sema_rd_modules),
            "bank": {
                int(task_id): {
                    key: value.clone() if torch.is_tensor(value) else copy.deepcopy(value)
                    for key, value in entry.items()
                }
                for task_id, entry in self.sema_rd_bank.items()
            },
        }

    @torch.no_grad()
    def restore_sema_rd_state(self, state):
        if state is None:
            return
        self.sema_rd_modules = copy.deepcopy(state.get("modules", nn.ModuleDict())).to(self._device)
        self.sema_rd_bank = {
            int(task_id): {
                key: value.clone() if torch.is_tensor(value) else copy.deepcopy(value)
                for key, value in entry.items()
            }
            for task_id, entry in state.get("bank", {}).items()
        }

    def _task_prob_route_from_scores(self, task_scores, task_ids, topk=3, temperature=1.0, eps=1e-6):
        if task_scores is None or len(task_ids) == 0:
            return None
        task_ids = [int(task_id) for task_id in task_ids]
        task_id_tensor = torch.as_tensor(task_ids, device=task_scores.device, dtype=torch.long)
        temperature = max(float(temperature), float(eps))
        task_probs = torch.softmax(task_scores / temperature, dim=1)
        ranked_pos = torch.argsort(task_scores, dim=1, descending=True)
        ranked_task_ids = task_id_tensor[ranked_pos]
        topk = max(1, min(int(topk), len(task_ids)))
        selected_pos = ranked_pos[:, :topk]
        selected_mask = torch.zeros_like(task_scores, dtype=torch.bool)
        selected_mask.scatter_(1, selected_pos, True)
        top_probs = torch.topk(task_probs, k=min(2, len(task_ids)), dim=1, largest=True).values
        if len(task_ids) > 1:
            margin = top_probs[:, 0] - top_probs[:, 1]
        else:
            margin = torch.ones(task_scores.size(0), device=task_scores.device, dtype=task_scores.dtype)
        entropy = -(task_probs * torch.log(torch.clamp(task_probs, min=float(eps)))).sum(dim=1)
        return {
            "task_ids": task_ids,
            "task_id_tensor": task_id_tensor,
            "scores": task_scores,
            "task_probs": task_probs,
            "ranked_task_ids": ranked_task_ids,
            "selected_mask": selected_mask,
            "topk": int(topk),
            "margin": margin,
            "entropy": entropy,
        }

    def _task_prob_meta(
        self,
        route,
        outputs=None,
        target_task_ids=None,
        target_labels=None,
        mode="task_prob",
        mode_id=0.0,
        temperature=1.0,
        prior_alpha=0.0,
        extra=None,
    ):
        task_probs = route["task_probs"]
        ranked_task_ids = route["ranked_task_ids"]
        selected_mask = route["selected_mask"]
        meta = {
            "mode": mode,
            "topk": float(route["topk"]),
            "num_seen_tasks": float(self._cur_task + 1),
            "fallback_rate": 0.0,
            "avg_specific_forwards": float(self._cur_task + 1),
            "relative_specific_cost": 1.0,
            "mean_margin": float(route["margin"].detach().mean().item()),
            "mean_entropy": float(route["entropy"].detach().mean().item()),
            "student_blend": 0.0,
            "rematch_enabled": 0.0,
            "task_prob_mode_id": float(mode_id),
            "task_prob_top_prob": float(task_probs.detach().max(dim=1).values.mean().item()),
            "task_prob_score_std": float(route["scores"].detach().std(dim=1, unbiased=False).mean().item()),
            "task_prob_temperature": float(temperature),
            "task_prob_prior_alpha": float(prior_alpha),
        }
        if extra:
            meta.update(extra)
        if target_task_ids is not None:
            target_task_ids = target_task_ids.to(ranked_task_ids.device, dtype=torch.long)
            hit1 = (ranked_task_ids[:, :1] == target_task_ids.view(-1, 1)).any(dim=1)
            hit2 = (ranked_task_ids[:, : min(2, ranked_task_ids.size(1))] == target_task_ids.view(-1, 1)).any(dim=1)
            hit3 = (ranked_task_ids[:, : min(3, ranked_task_ids.size(1))] == target_task_ids.view(-1, 1)).any(dim=1)
            task_pos = {int(task_id): idx for idx, task_id in enumerate(route["task_ids"])}
            selected_hit = torch.zeros_like(hit1)
            for task_id, pos in task_pos.items():
                mask = target_task_ids == int(task_id)
                if mask.any().item():
                    selected_hit[mask] = selected_mask[mask, int(pos)]
            meta["hit_at_1"] = float(hit1.float().mean().item())
            meta["hit_at_2"] = float(hit2.float().mean().item())
            meta["hit_at_3"] = float(hit3.float().mean().item())
            meta["hit_rate"] = float(selected_hit.float().mean().item())
            meta["missed_true_task_rate"] = float((~selected_hit).float().mean().item())
        if target_labels is not None and outputs is not None:
            target_labels = target_labels.to(outputs.device)
            meta[f"{mode}_acc"] = float((outputs.argmax(dim=1) == target_labels).float().mean().item())
        return meta

    @torch.no_grad()
    def _apply_task_prob_fusion(
        self,
        image,
        route,
        mode,
        use_new=True,
        prior_alpha=0.0,
        eps=1e-6,
    ):
        mode = str(mode).lower()
        task_probs = route["task_probs"]
        task_pos = {int(task_id): idx for idx, task_id in enumerate(route["task_ids"])}
        shared_logits = None
        if self.uses_universal_fusion() and self.shared_fc is not None:
            shared_logits = self.classify_shared(self.forward_shared_features(image, use_new=use_new))

        logits = []
        if mode in {"feature_residual_gate", "residual_gate", "gate", "feature_residual_mix", "residual_mix", "mix"}:
            core_features = self.forward_core_features(image, use_new=use_new).detach()
            task_features = [
                self.encode_task_features(image, task_id, use_new=use_new)
                for task_id in range(self._cur_task + 1)
            ]
            if mode in {"feature_residual_mix", "residual_mix", "mix"}:
                residual = torch.zeros_like(core_features)
                for task_id, features in enumerate(task_features):
                    pos = task_pos.get(int(task_id), None)
                    weight = (
                        1.0 / float(max(1, self._cur_task + 1))
                        if pos is None
                        else task_probs[:, pos : pos + 1]
                    )
                    residual = residual + weight * (features - core_features)
                mixed_features = core_features + residual
                for task_id in range(self._cur_task + 1):
                    task_logits = self.fc.forward_all(
                        mixed_features,
                        task_id,
                        inc=self.increment,
                        feature_dim=self.feature_dim,
                    )
                    if shared_logits is not None:
                        start_cls, end_cls = self._task_class_range(task_id)
                        task_logits = task_logits + self.universal_fusion_beta * shared_logits[:, start_cls:end_cls]
                    logits.append(self._apply_logit_calibration(task_logits, task_id))
            else:
                for task_id, features in enumerate(task_features):
                    pos = task_pos.get(int(task_id), None)
                    weight = (
                        1.0 / float(max(1, self._cur_task + 1))
                        if pos is None
                        else task_probs[:, pos : pos + 1]
                    )
                    fused_features = core_features + weight * (features - core_features)
                    task_logits = self.fc.forward_all(
                        fused_features,
                        task_id,
                        inc=self.increment,
                        feature_dim=self.feature_dim,
                    )
                    if shared_logits is not None:
                        start_cls, end_cls = self._task_class_range(task_id)
                        task_logits = task_logits + self.universal_fusion_beta * shared_logits[:, start_cls:end_cls]
                    logits.append(self._apply_logit_calibration(task_logits, task_id))
        else:
            for task_id in range(self._cur_task + 1):
                image_features = self.encode_task_features(image, task_id, use_new=use_new)
                task_logits = self.fc.forward_all(
                    image_features,
                    task_id,
                    inc=self.increment,
                    feature_dim=self.feature_dim,
                )
                if shared_logits is not None:
                    start_cls, end_cls = self._task_class_range(task_id)
                    task_logits = task_logits + self.universal_fusion_beta * shared_logits[:, start_cls:end_cls]
                task_logits = self._apply_logit_calibration(task_logits, task_id)
                pos = task_pos.get(int(task_id), None)
                if pos is not None and float(prior_alpha) != 0.0:
                    log_prior = torch.log(torch.clamp(task_probs[:, pos], min=float(eps)))
                    task_logits = task_logits + float(prior_alpha) * log_prior.view(-1, 1)
                logits.append(task_logits)
        return torch.cat(logits, dim=1)

    def _sema_proto_rebuild_matrices(self):
        total_classes = int(self.fc.out_features) if self.fc is not None else int(self._task_class_range(self._cur_task)[1])
        dim = int(self.feature_dim)
        prototypes = torch.zeros(total_classes, dim, dtype=torch.float32)
        valid = torch.zeros(total_classes, dtype=torch.bool)
        for class_id, proto in self.sema_class_proto_bank.items():
            class_id = int(class_id)
            if class_id < 0 or class_id >= total_classes:
                continue
            prototypes[class_id] = proto.detach().cpu().float()
            valid[class_id] = True
        self.sema_class_proto_matrix = F.normalize(prototypes, dim=1)
        self.sema_class_proto_valid = valid

    @torch.no_grad()
    def refresh_sema_proto_router_bank(self, train_loader, task_id, use_new=True):
        if not self.uses_sema_proto_router():
            return
        if self.fc is None:
            return
        was_training = self.training
        self.eval()
        task_id = int(task_id)
        start_cls, end_cls = self._task_class_range(task_id)
        class_count = int(end_cls - start_cls)
        dim = int(self.feature_dim)
        sums = torch.zeros(class_count, dim, dtype=torch.float32)
        counts = torch.zeros(class_count, dtype=torch.float32)
        for _, inputs, targets in train_loader:
            inputs = inputs.to(self._device)
            targets = targets.to(self._device)
            local_targets = (targets - int(start_cls)).detach().cpu().long()
            valid = (local_targets >= 0) & (local_targets < class_count)
            if not bool(valid.any().item()):
                continue
            features = self._feature_source_features(
                self.sema_proto_router_source,
                inputs,
                use_new=use_new,
            ).detach().float().cpu()
            local_valid = local_targets[valid]
            sums.index_add_(0, local_valid, features[valid])
            counts.index_add_(0, local_valid, torch.ones_like(local_valid, dtype=torch.float32))
        observed = counts > 0
        means = F.normalize(sums / torch.clamp(counts, min=1.0).view(-1, 1), dim=1)
        for local_idx, class_id in enumerate(range(start_cls, end_cls)):
            if bool(observed[local_idx].item()):
                self.sema_class_proto_bank[int(class_id)] = means[local_idx].detach().cpu()
        self._sema_proto_rebuild_matrices()
        logging.info(
            (
                "[cllora_hybrid][sema_proto_bank] task=%d source=%s classes=%d-%d "
                "samples=%d bank_classes=%d"
            ),
            int(task_id),
            str(self.sema_proto_router_source),
            int(start_cls),
            int(end_cls) - 1,
            int(counts.sum().item()),
            int(len(self.sema_class_proto_bank)),
        )
        if was_training:
            self.train()

    def _compute_sema_proto_route(self, image, use_new=True):
        if not self.uses_sema_proto_router_inference():
            return None
        features = self._feature_source_features(
            self.sema_proto_router_source,
            image,
            use_new=use_new,
        ).detach().float()
        features = F.normalize(features, dim=1)
        proto = self.sema_class_proto_matrix.to(device=image.device, dtype=features.dtype)
        valid = self.sema_class_proto_valid.to(device=image.device)
        sims = features @ proto.t()
        sims = sims.masked_fill(~valid.view(1, -1), -1e6)

        task_ids = []
        scores = []
        class_topk = max(1, int(self.sema_proto_router_class_topk))
        for task_id in range(self._cur_task + 1):
            start_cls, end_cls = self._task_class_range(task_id)
            cls_valid = valid[start_cls:end_cls]
            if not bool(cls_valid.any().item()):
                continue
            cls_scores = sims[:, start_cls:end_cls].masked_fill(~cls_valid.view(1, -1), -1e6)
            if self.sema_proto_router_task_score in {"mean", "avg"}:
                denom = torch.clamp(cls_valid.float().sum(), min=1.0)
                task_score = cls_scores.masked_fill(~cls_valid.view(1, -1), 0.0).sum(dim=1) / denom
            elif self.sema_proto_router_task_score in {"logsumexp", "lse", "energy"}:
                task_score = torch.logsumexp(
                    cls_scores / max(float(self.sema_proto_router_temperature), float(self.sema_proto_router_eps)),
                    dim=1,
                )
            elif self.sema_proto_router_task_score in {"topk_mean", "topk"}:
                k = min(class_topk, int(cls_valid.float().sum().item()))
                task_score = torch.topk(cls_scores, k=max(1, k), dim=1, largest=True).values.mean(dim=1)
            else:
                task_score = cls_scores.max(dim=1).values
            task_ids.append(int(task_id))
            scores.append(task_score)
        if not scores:
            return None
        task_scores = torch.stack(scores, dim=1)
        route = self._task_prob_route_from_scores(
            task_scores,
            task_ids,
            topk=int(self.sema_proto_router_topk),
            temperature=float(self.sema_proto_router_temperature),
            eps=float(self.sema_proto_router_eps),
        )
        if route is None:
            return None
        proto_pred = sims.argmax(dim=1)
        route["proto_pred_class"] = proto_pred
        route["class_scores"] = sims
        return route

    def _sema_proto_mode_id(self):
        mode = str(self.sema_proto_router_mode).lower()
        if mode in {"prior", "log_prior", "logit_prior", "soft_prior"}:
            return 1.0
        if mode in {"feature_residual_gate", "residual_gate", "gate"}:
            return 2.0
        if mode in {"feature_residual_mix", "residual_mix", "mix"}:
            return 3.0
        return 0.0

    @torch.no_grad()
    def interface_sema_proto_router(self, image, use_new=True, target_task_ids=None, target_labels=None):
        route = self._compute_sema_proto_route(image, use_new=use_new)
        if route is None:
            outputs = self._interface_all_tasks(image, use_new=use_new)
            return outputs, {"mode": "all", "topk": self._cur_task + 1, "num_seen_tasks": self._cur_task + 1}
        mode = str(self.sema_proto_router_mode).lower()
        if mode in {"diag", "diagnostic", "diagnostics", "off"}:
            outputs = self._interface_all_tasks(image, use_new=use_new)
        else:
            outputs = self._apply_task_prob_fusion(
                image,
                route,
                mode=mode,
                use_new=use_new,
                prior_alpha=float(self.sema_proto_router_prior_alpha),
                eps=float(self.sema_proto_router_eps),
            )
        extra = {
            "sema_proto_mode_id": float(self._sema_proto_mode_id()),
            "sema_proto_bank_classes": float(len(self.sema_class_proto_bank)),
            "sema_proto_temperature": float(self.sema_proto_router_temperature),
            "sema_proto_prior_alpha": float(self.sema_proto_router_prior_alpha),
            "sema_proto_top_prob": float(route["task_probs"].detach().max(dim=1).values.mean().item()),
            "sema_proto_score_std": float(route["scores"].detach().std(dim=1, unbiased=False).mean().item()),
        }
        if target_labels is not None and "proto_pred_class" in route:
            target_labels = target_labels.to(route["proto_pred_class"].device, dtype=torch.long)
            extra["sema_proto_class_acc"] = float((route["proto_pred_class"] == target_labels).float().mean().item())
        meta = self._task_prob_meta(
            route,
            outputs=outputs,
            target_task_ids=target_task_ids,
            target_labels=target_labels,
            mode="sema_proto",
            mode_id=float(self._sema_proto_mode_id()),
            temperature=float(self.sema_proto_router_temperature),
            prior_alpha=float(self.sema_proto_router_prior_alpha),
            extra=extra,
        )
        return outputs, meta

    @torch.no_grad()
    def backup_sema_proto_router_state(self):
        return {
            "bank": {
                int(class_id): proto.detach().cpu().clone()
                for class_id, proto in self.sema_class_proto_bank.items()
            },
            "matrix": None if self.sema_class_proto_matrix is None else self.sema_class_proto_matrix.detach().cpu().clone(),
            "valid": None if self.sema_class_proto_valid is None else self.sema_class_proto_valid.detach().cpu().clone(),
        }

    @torch.no_grad()
    def restore_sema_proto_router_state(self, state):
        if state is None:
            return
        self.sema_class_proto_bank = {
            int(class_id): proto.detach().cpu().clone()
            for class_id, proto in state.get("bank", {}).items()
        }
        self.sema_class_proto_matrix = (
            None if state.get("matrix", None) is None else state["matrix"].detach().cpu().clone()
        )
        self.sema_class_proto_valid = (
            None if state.get("valid", None) is None else state["valid"].detach().cpu().clone()
        )

    def _oracle_soft_fusion_mode_id(self):
        mode = str(self.oracle_soft_fusion_mode).lower()
        if mode in {"prior", "log_prior", "logit_prior", "soft_prior"}:
            return 1.0
        if mode in {"feature_residual_gate", "residual_gate", "gate"}:
            return 2.0
        if mode in {"feature_residual_mix", "residual_mix", "mix"}:
            return 3.0
        return 0.0

    @torch.no_grad()
    def interface_oracle_soft_fusion(self, image, use_new=True, target_task_ids=None, target_labels=None):
        if target_task_ids is None:
            outputs = self._interface_all_tasks(image, use_new=use_new)
            return outputs, {"mode": "all", "topk": self._cur_task + 1, "num_seen_tasks": self._cur_task + 1}
        task_ids = list(range(self._cur_task + 1))
        task_scores = torch.full(
            (image.size(0), len(task_ids)),
            -20.0,
            device=image.device,
            dtype=torch.float32,
        )
        target_task_ids = target_task_ids.to(device=image.device, dtype=torch.long).clamp(0, self._cur_task)
        task_scores.scatter_(1, target_task_ids.view(-1, 1), 20.0)
        route = self._task_prob_route_from_scores(
            task_scores,
            task_ids,
            topk=1,
            temperature=1.0,
            eps=float(self.sema_proto_router_eps),
        )
        smoothing = max(0.0, min(1.0, float(self.oracle_soft_fusion_smoothing)))
        if smoothing > 0.0 and len(task_ids) > 1:
            one_hot = torch.zeros_like(route["task_probs"])
            one_hot.scatter_(1, target_task_ids.view(-1, 1), 1.0)
            route["task_probs"] = one_hot * (1.0 - smoothing) + smoothing / float(len(task_ids))
            top_probs = torch.topk(route["task_probs"], k=2, dim=1, largest=True).values
            route["margin"] = top_probs[:, 0] - top_probs[:, 1]
            route["entropy"] = -(
                route["task_probs"]
                * torch.log(torch.clamp(route["task_probs"], min=float(self.sema_proto_router_eps)))
            ).sum(dim=1)
        mode = str(self.oracle_soft_fusion_mode).lower()
        outputs = self._apply_task_prob_fusion(
            image,
            route,
            mode=mode,
            use_new=use_new,
            prior_alpha=float(self.oracle_soft_fusion_prior_alpha),
            eps=float(self.sema_proto_router_eps),
        )
        extra = {
            "oracle_soft_mode_id": float(self._oracle_soft_fusion_mode_id()),
            "oracle_soft_smoothing": float(smoothing),
            "oracle_soft_prior_alpha": float(self.oracle_soft_fusion_prior_alpha),
            "oracle_soft_top_prob": float(route["task_probs"].detach().max(dim=1).values.mean().item()),
        }
        meta = self._task_prob_meta(
            route,
            outputs=outputs,
            target_task_ids=target_task_ids,
            target_labels=target_labels,
            mode="oracle_soft_fusion",
            mode_id=float(self._oracle_soft_fusion_mode_id()),
            temperature=1.0,
            prior_alpha=float(self.oracle_soft_fusion_prior_alpha),
            extra=extra,
        )
        return outputs, meta

    def _self_eval_mode_id(self):
        mode = str(self.self_eval_router_mode).lower()
        if mode in {"prior", "log_prior", "logit_prior", "soft_prior"}:
            return 1.0
        if mode in {"feature_residual_gate", "residual_gate", "gate"}:
            return 2.0
        if mode in {"feature_residual_mix", "residual_mix", "mix"}:
            return 3.0
        if mode in {"local_logprob", "local_log_prob", "bayes", "prob_mixture", "prob_mix"}:
            return 4.0
        return 0.0

    def _self_eval_score_id(self):
        score = str(self.self_eval_score).lower()
        if score in {"margin", "logit_margin"}:
            return 1.0
        if score in {"prob_margin", "probability_margin", "pmargin"}:
            return 2.0
        if score in {"neg_entropy", "entropy", "confidence_entropy"}:
            return 3.0
        if score in {"max_prob", "prob", "confidence"}:
            return 4.0
        if score in {"energy", "logsumexp", "lse"}:
            return 5.0
        return 0.0

    def _self_eval_recompute_route_stats(self, route):
        task_probs = route["task_probs"]
        eps = float(self.self_eval_eps)
        top_probs = torch.topk(task_probs, k=min(2, task_probs.size(1)), dim=1, largest=True).values
        if task_probs.size(1) > 1:
            route["margin"] = top_probs[:, 0] - top_probs[:, 1]
        else:
            route["margin"] = torch.ones(task_probs.size(0), device=task_probs.device, dtype=task_probs.dtype)
        route["entropy"] = -(task_probs * torch.log(torch.clamp(task_probs, min=eps))).sum(dim=1)
        return route

    def _self_eval_apply_topk_mask(self, route):
        topk = int(self.self_eval_topk)
        if topk <= 0 or topk >= len(route["task_ids"]):
            return route
        selected = route["selected_mask"].to(dtype=route["task_probs"].dtype)
        task_probs = route["task_probs"] * selected
        task_probs = task_probs / torch.clamp(task_probs.sum(dim=1, keepdim=True), min=float(self.self_eval_eps))
        route["task_probs"] = task_probs
        return self._self_eval_recompute_route_stats(route)

    def _self_eval_score_from_logits(self, task_logits):
        local_temp = max(float(self.self_eval_logit_temperature), float(self.self_eval_eps))
        scaled_logits = task_logits / local_temp
        probs = torch.softmax(scaled_logits, dim=1)
        score_mode = str(self.self_eval_score).lower()
        top2_logits = torch.topk(scaled_logits, k=min(2, scaled_logits.size(1)), dim=1, largest=True).values
        top2_probs = torch.topk(probs, k=min(2, probs.size(1)), dim=1, largest=True).values
        if top2_logits.size(1) == 1:
            logit_margin = top2_logits[:, 0]
            prob_margin = top2_probs[:, 0]
        else:
            logit_margin = top2_logits[:, 0] - top2_logits[:, 1]
            prob_margin = top2_probs[:, 0] - top2_probs[:, 1]
        entropy = -(probs * torch.log(torch.clamp(probs, min=float(self.self_eval_eps)))).sum(dim=1)
        entropy_norm = entropy / max(float(np.log(max(2, probs.size(1)))), float(self.self_eval_eps))
        if score_mode in {"margin", "logit_margin"}:
            return logit_margin, entropy_norm, prob_margin
        if score_mode in {"neg_entropy", "entropy", "confidence_entropy"}:
            return -entropy_norm, entropy_norm, prob_margin
        if score_mode in {"max_prob", "prob", "confidence"}:
            return probs.max(dim=1).values, entropy_norm, prob_margin
        if score_mode in {"energy", "logsumexp", "lse"}:
            return torch.logsumexp(scaled_logits, dim=1), entropy_norm, prob_margin
        return prob_margin, entropy_norm, prob_margin

    @torch.no_grad()
    def _compute_self_eval_route(self, image, use_new=True):
        task_ids = list(range(self._cur_task + 1))
        task_features = []
        task_logits = []
        scores = []
        entropy_values = []
        prob_margins = []
        shared_logits = None
        if self.uses_universal_fusion() and self.shared_fc is not None:
            shared_logits = self.classify_shared(self.forward_shared_features(image, use_new=use_new))

        prefix_tokens = None
        if hasattr(self.image_encoder, "supports_prefix_suffix_routing") and self.image_encoder.supports_prefix_suffix_routing():
            prefix_tokens = self.image_encoder.forward_prefix_tokens(image, use_new=use_new)
        for task_id in task_ids:
            features = self.encode_task_features(
                image,
                task_id,
                use_new=use_new,
                prefix_tokens=prefix_tokens,
            )
            local_logits = self.fc.forward_all(
                features,
                task_id,
                inc=self.increment,
                feature_dim=self.feature_dim,
            )
            if shared_logits is not None:
                start_cls, end_cls = self._task_class_range(task_id)
                local_logits = local_logits + self.universal_fusion_beta * shared_logits[:, start_cls:end_cls]
            calibrated_logits = self._apply_logit_calibration(local_logits, task_id)
            score_logits = calibrated_logits if bool(self.self_eval_score_calibrated) else local_logits
            score, entropy_norm, prob_margin = self._self_eval_score_from_logits(score_logits)
            task_features.append(features)
            task_logits.append(calibrated_logits)
            scores.append(score)
            entropy_values.append(entropy_norm)
            prob_margins.append(prob_margin)

        task_scores = torch.stack(scores, dim=1)
        topk = int(self.self_eval_topk)
        route = self._task_prob_route_from_scores(
            task_scores,
            task_ids,
            topk=(len(task_ids) if topk <= 0 else topk),
            temperature=float(self.self_eval_temperature),
            eps=float(self.self_eval_eps),
        )
        route = self._self_eval_apply_topk_mask(route)
        route["task_features"] = task_features
        route["task_logits"] = task_logits
        route["self_entropy_norm"] = torch.stack(entropy_values, dim=1)
        route["self_prob_margin"] = torch.stack(prob_margins, dim=1)
        return route

    @torch.no_grad()
    def interface_self_eval_router(self, image, use_new=True, target_task_ids=None, target_labels=None):
        route = self._compute_self_eval_route(image, use_new=use_new)
        task_probs = route["task_probs"]
        mode = str(self.self_eval_router_mode).lower()
        alpha = float(self.self_eval_prior_alpha)
        eps = float(self.self_eval_eps)
        logits = []

        if mode in {"diag", "diagnostic", "diagnostics", "off"}:
            outputs = torch.cat(route["task_logits"], dim=1)
        elif mode in {"feature_residual_mix", "residual_mix", "mix", "feature_residual_gate", "residual_gate", "gate"}:
            outputs = self._apply_task_prob_fusion(
                image,
                route,
                mode=mode,
                use_new=use_new,
                prior_alpha=alpha,
                eps=eps,
            )
        elif mode in {"local_logprob", "local_log_prob", "bayes", "prob_mixture", "prob_mix"}:
            local_temp = max(float(self.self_eval_logit_temperature), eps)
            for pos, task_logits in enumerate(route["task_logits"]):
                local_logprob = torch.log_softmax(task_logits / local_temp, dim=1)
                log_prior = torch.log(torch.clamp(task_probs[:, pos], min=eps)).view(-1, 1)
                logits.append(local_logprob + alpha * log_prior)
            outputs = torch.cat(logits, dim=1)
        else:
            for pos, task_logits in enumerate(route["task_logits"]):
                if alpha != 0.0:
                    log_prior = torch.log(torch.clamp(task_probs[:, pos], min=eps)).view(-1, 1)
                    task_logits = task_logits + alpha * log_prior
                logits.append(task_logits)
            outputs = torch.cat(logits, dim=1)

        extra = {
            "self_eval_mode_id": float(self._self_eval_mode_id()),
            "self_eval_score_id": float(self._self_eval_score_id()),
            "self_eval_top_prob": float(task_probs.detach().max(dim=1).values.mean().item()),
            "self_eval_score_std": float(route["scores"].detach().std(dim=1, unbiased=False).mean().item()),
            "self_eval_prob_margin": float(route["self_prob_margin"].detach().mean().item()),
            "self_eval_entropy_norm": float(route["self_entropy_norm"].detach().mean().item()),
            "self_eval_temperature": float(self.self_eval_temperature),
            "self_eval_prior_alpha": float(self.self_eval_prior_alpha),
            "self_eval_logit_temperature": float(self.self_eval_logit_temperature),
            "self_eval_score_calibrated": 1.0 if bool(self.self_eval_score_calibrated) else 0.0,
        }
        meta = self._task_prob_meta(
            route,
            outputs=outputs,
            target_task_ids=target_task_ids,
            target_labels=target_labels,
            mode="self_eval_router",
            mode_id=float(self._self_eval_mode_id()),
            temperature=float(self.self_eval_temperature),
            prior_alpha=alpha,
            extra=extra,
        )
        return outputs, meta

    @torch.no_grad()
    def _sema_eval_current_task_ce(self, train_loader, task_id, adapter_id=None, max_batches=0, use_new=True):
        task_id = int(task_id)
        adapter_id = task_id if adapter_id is None else int(adapter_id)
        start_cls, end_cls = self._task_class_range(task_id)
        was_training = self.training
        self.eval()

        total_loss = 0.0
        total = 0
        correct = 0
        seen_batches = 0

        for batch_idx, (_, inputs, targets) in enumerate(train_loader):
            if int(max_batches) > 0 and batch_idx >= int(max_batches):
                break
            inputs = inputs.to(self._device)
            targets = targets.to(self._device)
            mask = (targets >= start_cls) & (targets < end_cls)
            if not mask.any().item():
                continue

            inputs = inputs[mask]
            targets = targets[mask]
            if adapter_id == self.active_adapter_id(task_id):
                image_features = self.encode_task_features(inputs, task_id, use_new=use_new)
            else:
                image_features = self.image_encoder.forward_features_with_adapter(
                    inputs,
                    task_id=task_id,
                    adapter_id=adapter_id,
                    use_new=use_new,
                )[:, 0, :]
            task_logits = self.fc.forward_all(
                image_features,
                task_id,
                inc=self.increment,
                feature_dim=self.feature_dim,
            )
            local_targets = targets - start_cls
            loss = F.cross_entropy(task_logits, local_targets, reduction="sum")
            total_loss += float(loss.item())
            correct += int((task_logits.argmax(dim=1) == local_targets).sum().item())
            total += int(local_targets.numel())
            seen_batches += 1

        if was_training:
            self.train()
        avg_loss = total_loss / max(1, total)
        acc = float(correct) / max(1, total)
        return avg_loss, acc, total, seen_batches

    @torch.no_grad()
    def _maybe_apply_functional_sema_blend(self, train_loader, task_id, epoch, use_new=True):
        task_id = int(task_id)
        if not self.sema_functional_alphas:
            return False

        sources = self._rank_sema_sources(
            train_loader,
            task_id,
            max_sources=max(1, int(self.sema_functional_candidate_topk)),
            use_new=use_new,
        )
        if not sources:
            logging.info(
                "[cllora_hybrid][sema_functional] task=%d epoch=%d candidates=0 applied=0",
                task_id,
                int(epoch),
            )
            return False

        copy_adapter = bool(self.sema_copy_adapter)
        copy_block_weights = bool(self.sema_copy_block_weights)
        base_loss, base_acc, samples, batches = self._sema_eval_current_task_ce(
            train_loader,
            task_id,
            adapter_id=task_id,
            max_batches=self.sema_functional_max_batches,
            use_new=use_new,
        )
        if samples <= 0:
            logging.info(
                "[cllora_hybrid][sema_functional] task=%d epoch=%d samples=0 applied=0",
                task_id,
                int(epoch),
            )
            return False

        best = {
            "loss": float("inf"),
            "acc": 0.0,
            "alpha": 0.0,
            "source_task": -1,
            "source_loss": float("inf"),
            "source_acc": 0.0,
            "proto_sim": 0.0,
            "delta_sim": 0.0,
            "metric": "none",
        }

        for source in sources:
            source_task = int(source["source_task"])
            source_adapter = self.active_adapter_id(source_task)
            if source_adapter == task_id:
                continue

            source_loss, source_acc, _, _ = self._sema_eval_current_task_ce(
                train_loader,
                task_id,
                adapter_id=source_adapter,
                max_batches=self.sema_functional_max_batches,
                use_new=use_new,
            )
            delta_sim = self._adapter_delta_similarity(source_task, task_id)
            for alpha in self.sema_functional_alphas:
                state = self._backup_specific_adapter_state(
                    task_id,
                    copy_adapter=copy_adapter,
                    copy_block_weights=copy_block_weights,
                )
                self._copy_specific_adapter(
                    source_task,
                    task_id,
                    blend=alpha,
                    copy_adapter=copy_adapter,
                    copy_block_weights=copy_block_weights,
                )
                blend_loss, blend_acc, _, _ = self._sema_eval_current_task_ce(
                    train_loader,
                    task_id,
                    adapter_id=task_id,
                    max_batches=self.sema_functional_max_batches,
                    use_new=use_new,
                )
                self._restore_specific_adapter_state(task_id, state)

                if blend_loss < float(best["loss"]):
                    best.update(
                        {
                            "loss": float(blend_loss),
                            "acc": float(blend_acc),
                            "alpha": float(alpha),
                            "source_task": int(source_task),
                            "source_loss": float(source_loss),
                            "source_acc": float(source_acc),
                            "proto_sim": float(source["similarity"]),
                            "delta_sim": float(delta_sim),
                            "metric": str(source["metric"]),
                        }
                    )

        improvement = float(base_loss - float(best["loss"]))
        should_blend = (
            int(best["source_task"]) >= 0
            and improvement > float(self.sema_functional_min_delta)
        )
        if should_blend:
            self._copy_specific_adapter(
                int(best["source_task"]),
                task_id,
                blend=float(best["alpha"]),
                copy_adapter=copy_adapter,
                copy_block_weights=copy_block_weights,
            )

        assignment = self.sema_assignments.setdefault(task_id, {})
        assignment.update(
            {
                "adapter_id": task_id,
                "source_task": int(best["source_task"]),
                "similarity": float(best["proto_sim"]),
                "delta_similarity": float(best["delta_sim"]),
                "probe_epoch": int(epoch),
                "probe_blended": bool(should_blend),
                "functional_base_loss": float(base_loss),
                "functional_best_loss": float(best["loss"]),
                "functional_improvement": float(improvement),
                "functional_alpha": float(best["alpha"]),
                "mode": self.sema_mode,
                "metric": str(best["metric"]),
            }
        )
        logging.info(
            (
                "[cllora_hybrid][sema_functional] mode=%s task=%d epoch=%d candidates=%d "
                "samples=%d batches=%d source_task=%d metric=%s proto_sim=%.4f delta_sim=%.4f "
                "base_ce=%.5f source_ce=%.5f blend_ce=%.5f improve=%.5f min_delta=%.5f "
                "base_acc=%.4f source_acc=%.4f blend_acc=%.4f alpha=%.3f "
                "copy_adapter=%d copy_block=%d applied=%d"
            ),
            self.sema_mode,
            task_id,
            int(epoch),
            len(sources),
            int(samples),
            int(batches),
            int(best["source_task"]),
            str(best["metric"]),
            float(best["proto_sim"]),
            float(best["delta_sim"]),
            float(base_loss),
            float(best["source_loss"]),
            float(best["loss"]),
            float(improvement),
            float(self.sema_functional_min_delta),
            float(base_acc),
            float(best["source_acc"]),
            float(best["acc"]),
            float(best["alpha"]),
            int(copy_adapter),
            int(copy_block_weights),
            int(should_blend),
        )
        return bool(should_blend)

    @torch.no_grad()
    def maybe_apply_sema_probe_blend(self, train_loader, task_id, epoch, use_new=True):
        if not self.sema_enabled or self.sema_mode not in {
            "probe",
            "probe_blend",
            "stable",
            "functional",
            "functional_blend",
            "functional_sema",
        }:
            return False
        task_id = int(task_id)
        if task_id <= 0 or int(epoch) < max(1, int(self.sema_probe_epochs)):
            return False
        if self.sema_probe_done.get(task_id, False):
            return False

        self.sema_probe_done[task_id] = True
        if self.sema_mode in {"functional", "functional_blend", "functional_sema"}:
            return self._maybe_apply_functional_sema_blend(
                train_loader,
                task_id,
                epoch,
                use_new=use_new,
            )

        source = self._select_sema_source(train_loader, task_id, use_new=use_new)
        if source is None:
            return False

        source_task = int(source["source_task"])
        proto_sim = float(source["similarity"])
        delta_sim = self._adapter_delta_similarity(source_task, task_id)
        should_blend = proto_sim >= self.sema_threshold and delta_sim >= self.sema_probe_delta_threshold
        if should_blend and self.sema_probe_blend > 0.0:
            self._copy_specific_adapter(
                source_task,
                task_id,
                blend=self.sema_probe_blend,
                copy_adapter=self.sema_copy_adapter,
                copy_block_weights=self.sema_copy_block_weights,
            )

        assignment = self.sema_assignments.setdefault(task_id, {})
        assignment.update(
            {
                "adapter_id": task_id,
                "source_task": source_task,
                "similarity": proto_sim,
                "delta_similarity": delta_sim,
                "probe_epoch": int(epoch),
                "probe_blended": bool(should_blend),
                "mode": self.sema_mode,
                "metric": source["metric"],
            }
        )
        logging.info(
            (
                "[cllora_hybrid][sema_probe] mode=%s task=%d source_task=%d epoch=%d "
                "proto_sim=%.4f delta_sim=%.4f threshold=%.4f delta_threshold=%.4f "
                "blend=%.3f applied=%d"
            ),
            self.sema_mode,
            task_id,
            source_task,
            int(epoch),
            proto_sim,
            delta_sim,
            self.sema_threshold,
            self.sema_probe_delta_threshold,
            self.sema_probe_blend,
            int(should_blend),
        )
        return bool(should_blend)

    def classify_shared(self, shared_features):
        if self.shared_fc is None:
            raise RuntimeError("Shared classifier is unavailable while router mode requests shared-only fallback.")
        return self.shared_fc(shared_features)

    def _prepare_router_tensors(self, device):
        if not self.router_bank:
            return None

        entry_ids = sorted(self.router_bank.keys())
        means = torch.stack([self.router_bank[entry_id]["mean"] for entry_id in entry_ids], dim=0).to(device)
        vars_ = torch.stack([self.router_bank[entry_id]["var"] for entry_id in entry_ids], dim=0).to(device)
        reject_delta = torch.tensor(
            [self.router_bank[entry_id]["reject_delta"] for entry_id in entry_ids],
            device=device,
            dtype=means.dtype,
        )
        entry_ids_tensor = torch.tensor(entry_ids, device=device, dtype=torch.long)
        entry_task_ids = torch.tensor(
            [int(self.router_bank[entry_id].get("task_id", entry_id)) for entry_id in entry_ids],
            device=device,
            dtype=torch.long,
        )
        return entry_ids_tensor, entry_task_ids, means, vars_, reject_delta

    def _compute_router_distances(self, router_features):
        router_tensors = self._prepare_router_tensors(router_features.device)
        if router_tensors is None:
            return None

        entry_ids_tensor, entry_task_ids, means, vars_, reject_delta = router_tensors
        diff = router_features.unsqueeze(1) - means.unsqueeze(0)
        distances = (diff.pow(2) / torch.clamp(vars_.unsqueeze(0), min=self.router_eps)).sum(dim=-1)
        return {
            "entry_ids": entry_ids_tensor,
            "entry_task_ids": entry_task_ids,
            "means": means,
            "vars": vars_,
            "reject_delta": reject_delta,
            "distances": distances,
        }

    def _aggregate_router_task_scores(self, route_base, router_features):
        entry_task_ids = route_base["entry_task_ids"]
        task_ids_tensor = torch.unique(entry_task_ids, sorted=True)
        distances = route_base["distances"]
        entry_scores = self._compute_entry_scores(route_base, router_features)

        task_scores = []
        task_distances = []
        for task_id in task_ids_tensor.tolist():
            task_mask = entry_task_ids == int(task_id)
            task_scores.append(entry_scores[:, task_mask].max(dim=1).values)
            task_distances.append(distances[:, task_mask].min(dim=1).values)

        return (
            task_ids_tensor,
            torch.stack(task_scores, dim=1),
            torch.stack(task_distances, dim=1),
        )

    def _aggregate_class_router_task_scores(self, entry_scores, entry_task_ids, task_ids_tensor):
        task_scores = []
        for task_id in task_ids_tensor.tolist():
            task_mask = entry_task_ids == int(task_id)
            class_scores = entry_scores[:, task_mask]
            if class_scores.numel() == 0:
                task_scores.append(torch.full((entry_scores.size(0),), -1e9, device=entry_scores.device, dtype=entry_scores.dtype))
            elif self.router_class_score_agg in {"max", "top1"}:
                task_scores.append(class_scores.max(dim=1).values)
            elif self.router_class_score_agg in {"mean", "avg"}:
                task_scores.append(class_scores.mean(dim=1))
            else:
                task_scores.append(torch.logsumexp(class_scores, dim=1))
        return torch.stack(task_scores, dim=1)

    def _standardize_scores(self, scores):
        if scores.size(1) <= 1:
            return scores
        mean = scores.mean(dim=1, keepdim=True)
        std = scores.std(dim=1, keepdim=True, unbiased=False)
        return (scores - mean) / torch.clamp(std, min=self.router_eps)

    def _likelihood_ratio_scores(self, scores):
        if scores is None or scores.size(1) <= 1:
            return scores

        num_tasks = int(scores.size(1))
        if self.class_soft_router_lr_background in {"max", "hard", "nearest"}:
            masked = scores.unsqueeze(1).expand(-1, num_tasks, -1).clone()
            eye = torch.eye(num_tasks, device=scores.device, dtype=torch.bool).unsqueeze(0)
            masked = masked.masked_fill(eye, -torch.inf)
            background = masked.max(dim=2).values
        else:
            masked = scores.unsqueeze(1).expand(-1, num_tasks, -1).clone()
            eye = torch.eye(num_tasks, device=scores.device, dtype=torch.bool).unsqueeze(0)
            masked = masked.masked_fill(eye, -torch.inf)
            background = torch.logsumexp(masked, dim=2) - np.log(max(1, num_tasks - 1))
        return scores - background

    def _compute_feature_replay_router_prior(self, router_features, target_task_ids=None, source="feature_replay"):
        if (
            not self.uses_feature_replay_router()
            or self.feature_replay_router_steps <= 0
            or self._cur_task < 1
        ):
            return None

        task_ids_tensor = torch.arange(self._cur_task + 1, device=router_features.device, dtype=torch.long)
        logits = self.feature_replay_router(router_features)[:, : self._cur_task + 1]
        return self._build_class_soft_router_prior_from_scores(
            logits,
            task_ids_tensor,
            target_task_ids=target_task_ids,
            source=source,
            raw_scores=logits,
        )

    def _compute_entry_scores(self, route_base, router_features):
        distances = route_base["distances"]
        means = route_base["means"]

        if self.router_metric in {"mahalanobis", "diag_mahalanobis"}:
            return -distances
        return F.normalize(router_features, p=2, dim=1) @ F.normalize(means, p=2, dim=1).T

    def _student_task_scores(self, router_features, task_ids_tensor):
        if self.router_student is None or self.router_student_steps <= 0:
            return None
        logits = self.router_student(router_features)
        return logits.index_select(1, task_ids_tensor)

    def _route_feature_replay_router_topk(self, router_features, target_task_ids=None):
        if (
            not self.uses_feature_replay_direct_router()
            or self.feature_replay_router_steps <= 0
            or self._cur_task < 0
        ):
            return None

        num_tasks = int(self._cur_task + 1)
        if num_tasks <= 0:
            return None

        task_ids_tensor = torch.arange(num_tasks, device=router_features.device, dtype=torch.long)
        logits = self.feature_replay_router(router_features)[:, :num_tasks]
        task_scores = logits
        task_distances = -logits
        effective_topk = max(1, min(int(self.router_topk), num_tasks))

        task_probs = torch.softmax(
            task_scores / max(float(self.router_temperature), self.router_eps),
            dim=1,
        )
        ranked_probs, ranked_pos = torch.sort(task_probs, dim=1, descending=True)
        ranked_task_ids = task_ids_tensor[ranked_pos]
        topk_pos = ranked_pos[:, :effective_topk]
        topk_task_ids = task_ids_tensor[topk_pos]
        topk_scores = task_scores.gather(1, topk_pos)
        topk_distances = task_distances.gather(1, topk_pos)
        topk_prob_values = ranked_probs[:, : min(2, num_tasks)]
        if num_tasks > 1:
            route_margin = topk_prob_values[:, 0] - topk_prob_values[:, 1]
        else:
            route_margin = torch.ones(
                router_features.size(0),
                device=router_features.device,
                dtype=task_probs.dtype,
            )
        route_entropy = -(task_probs * torch.log(torch.clamp(task_probs, min=self.router_eps))).sum(dim=1)
        min_dist, _ = task_distances.min(dim=1)
        local_delta = torch.zeros_like(min_dist)
        selected_counts = torch.full(
            (router_features.size(0),),
            int(effective_topk),
            device=router_features.device,
            dtype=torch.long,
        )
        selected_mask = torch.ones_like(topk_pos, dtype=torch.bool)
        fallback_mask = torch.zeros(router_features.size(0), device=router_features.device, dtype=torch.bool)

        return {
            "topk": int(effective_topk),
            "topk_pos": topk_pos,
            "topk_task_ids": topk_task_ids,
            "topk_task_probs": task_probs.gather(1, topk_pos),
            "topk_scores": topk_scores,
            "topk_distances": topk_distances,
            "task_scores": task_scores,
            "descriptor_task_scores": task_scores,
            "student_task_scores": None,
            "task_distances": task_distances,
            "task_probs": task_probs,
            "route_margin": route_margin,
            "route_entropy": route_entropy,
            "min_dist": min_dist,
            "local_delta": local_delta,
            "task_ids": task_ids_tensor,
            "num_seen_tasks": num_tasks,
            "ranked_task_ids": ranked_task_ids,
            "selected_mask": selected_mask,
            "selected_counts": selected_counts,
            "fallback_mask": fallback_mask,
        }

    def _apply_candidate_calibration(
        self,
        candidate_logits,
        task_ids,
        candidate_task_probs,
        shared_logits=None,
    ):
        calibrated = candidate_logits.clone()
        use_calibration = self.router_candidate_use_calibration and self.router_task_log_temperature is not None

        for task_id in task_ids.unique(sorted=True).tolist():
            sample_mask = task_ids == int(task_id)
            if sample_mask.sum().item() == 0:
                continue

            start_cls, end_cls = self._task_class_range(int(task_id))
            slice_logits = calibrated[sample_mask, start_cls:end_cls]

            if use_calibration:
                temperature = torch.exp(self.router_task_log_temperature[int(task_id)]).clamp(min=self.router_eps)
                slice_logits = slice_logits / temperature
                slice_logits = slice_logits + self.router_task_bias[int(task_id)]

            if self.router_candidate_alpha != 0.0:
                log_prior = torch.log(torch.clamp(candidate_task_probs[sample_mask], min=self.router_eps)).unsqueeze(1)
                slice_logits = slice_logits + self.router_candidate_alpha * log_prior

            if self.router_candidate_shared_beta != 0.0 and shared_logits is not None:
                shared_slice = shared_logits[sample_mask, start_cls:end_cls]
                slice_logits = slice_logits + self.router_candidate_shared_beta * shared_slice

            calibrated[sample_mask, start_cls:end_cls] = slice_logits

        return calibrated

    def _route_topk(self, router_features, target_task_ids=None):
        if self.uses_feature_replay_direct_router():
            return self._route_feature_replay_router_topk(
                router_features,
                target_task_ids=target_task_ids,
            )

        route_base = self._compute_router_distances(router_features)
        if route_base is None:
            return None

        task_ids_tensor, descriptor_task_scores, task_distances = self._aggregate_router_task_scores(
            route_base,
            router_features,
        )
        task_scores = descriptor_task_scores
        entry_scores = self._compute_entry_scores(route_base, router_features)
        student_task_scores = self._student_task_scores(router_features, task_ids_tensor)
        if student_task_scores is not None and self.router_distill_score_blend > 0:
            blend = max(0.0, min(1.0, self.router_distill_score_blend))
            task_scores = (
                (1.0 - blend) * self._standardize_scores(descriptor_task_scores)
                + blend * self._standardize_scores(student_task_scores)
            )
        distances = route_base["distances"]
        num_tasks = int(task_ids_tensor.numel())
        if num_tasks <= 0:
            return None

        effective_topk = max(1, min(self.router_topk, num_tasks))
        if self.router_mode == "oracle":
            effective_topk = 1

        class_router_modes = {
            "class_retrieval",
            "class_router",
            "class_coverage",
            "class_retrieval_coverage",
            "coverage_class",
        }
        if self.router_mode == "random":
            noise = torch.rand(router_features.size(0), num_tasks, device=router_features.device)
            topk_pos = torch.topk(noise, k=effective_topk, dim=1, largest=True).indices
            topk = effective_topk
            topk_task_ids = task_ids_tensor[topk_pos]
            topk_scores = None
            topk_distances = task_distances.gather(1, topk_pos)
            task_probs = torch.softmax(noise, dim=1)
        elif self.router_mode == "oracle":
            if target_task_ids is None:
                raise ValueError("Oracle router requires target_task_ids during evaluation.")
            topk_pos = torch.clamp(target_task_ids.view(-1, 1), min=0, max=num_tasks - 1)
            topk = 1
            topk_task_ids = task_ids_tensor[topk_pos]
            topk_scores = None
            topk_distances = task_distances.gather(1, topk_pos)
            task_probs = torch.nn.functional.one_hot(topk_pos.squeeze(1), num_classes=num_tasks).to(
                device=router_features.device,
                dtype=router_features.dtype,
            )
        elif self.router_mode in class_router_modes:
            task_scores = self._aggregate_class_router_task_scores(
                entry_scores,
                route_base["entry_task_ids"],
                task_ids_tensor,
            )
            task_probs = torch.softmax(task_scores / max(self.router_temperature, self.router_eps), dim=1)
            ranked_probs, ranked_pos = torch.sort(task_probs, dim=1, descending=True)
            ranked_task_ids = task_ids_tensor[ranked_pos]

            if self.router_mode in {"class_coverage", "class_retrieval_coverage", "coverage_class"}:
                threshold = max(0.0, min(1.0, float(self.router_coverage_threshold)))
                min_k = max(1, min(int(self.router_coverage_min_k), num_tasks))
                max_k_cfg = int(self.router_coverage_max_k)
                max_k = num_tasks if max_k_cfg <= 0 else max(1, min(max_k_cfg, num_tasks))
                cumulative = ranked_probs.cumsum(dim=1)
                selected_counts = (cumulative < threshold).sum(dim=1) + 1
                selected_counts = torch.clamp(selected_counts, min=min_k, max=num_tasks)
                fallback_mask = (
                    selected_counts > max_k
                    if self.router_coverage_fallback
                    else torch.zeros(router_features.size(0), device=router_features.device, dtype=torch.bool)
                )
                selected_counts = torch.clamp(selected_counts, max=max_k)
                route_width = int(max(1, min(num_tasks, int(selected_counts.max().item()))))
                topk_pos = ranked_pos[:, :route_width]
                arange = torch.arange(route_width, device=router_features.device).view(1, -1)
                selected_mask = arange < selected_counts.view(-1, 1)
                if fallback_mask.any().item():
                    selected_mask = selected_mask & ~fallback_mask.view(-1, 1)
                topk = route_width
            else:
                topk = effective_topk
                topk_pos = ranked_pos[:, :topk]
                selected_counts = torch.full(
                    (router_features.size(0),),
                    int(topk),
                    device=router_features.device,
                    dtype=torch.long,
                )
                selected_mask = torch.ones(
                    router_features.size(0),
                    int(topk),
                    device=router_features.device,
                    dtype=torch.bool,
                )
                fallback_mask = torch.zeros(router_features.size(0), device=router_features.device, dtype=torch.bool)

            topk_scores = task_probs.gather(1, topk_pos)
            topk_task_ids = task_ids_tensor[topk_pos]
            topk_distances = task_distances.gather(1, topk_pos)
        else:
            topk_scores, topk_pos = torch.topk(task_scores, k=effective_topk, dim=1, largest=True)
            topk_task_ids = task_ids_tensor[topk_pos]
            topk_distances = task_distances.gather(1, topk_pos)
            task_probs = torch.softmax(task_scores / max(self.router_temperature, self.router_eps), dim=1)
            ranked_probs, ranked_pos = torch.sort(task_probs, dim=1, descending=True)
            ranked_task_ids = task_ids_tensor[ranked_pos]
            topk = effective_topk
            selected_counts = torch.full(
                (router_features.size(0),),
                int(effective_topk),
                device=router_features.device,
                dtype=torch.long,
            )
            selected_mask = torch.ones_like(topk_pos, dtype=torch.bool)
            fallback_mask = torch.zeros(router_features.size(0), device=router_features.device, dtype=torch.bool)

        if self.router_mode in {"random", "oracle"}:
            ranked_probs, ranked_pos = torch.sort(task_probs, dim=1, descending=True)
            ranked_task_ids = task_ids_tensor[ranked_pos]
            selected_counts = torch.full(
                (router_features.size(0),),
                int(effective_topk),
                device=router_features.device,
                dtype=torch.long,
            )
            selected_mask = torch.ones_like(topk_pos, dtype=torch.bool)
            fallback_mask = torch.zeros(router_features.size(0), device=router_features.device, dtype=torch.bool)

        min_dist, min_pos = distances.min(dim=1)
        local_delta = route_base["reject_delta"][min_pos]
        if self.router_reject_delta is not None:
            local_delta = torch.full_like(local_delta, self.router_reject_delta)

        top_prob_values = torch.topk(task_probs, k=min(2, num_tasks), dim=1, largest=True).values
        if num_tasks > 1:
            route_margin = top_prob_values[:, 0] - top_prob_values[:, 1]
        else:
            route_margin = torch.ones(router_features.size(0), device=router_features.device, dtype=task_probs.dtype)
        route_entropy = -(task_probs * torch.log(torch.clamp(task_probs, min=self.router_eps))).sum(dim=1)

        route_info = {
            "topk": int(topk),
            "topk_pos": topk_pos,
            "topk_task_ids": topk_task_ids,
            "topk_task_probs": task_probs.gather(1, topk_pos),
            "topk_scores": topk_scores,
            "topk_distances": topk_distances,
            "task_scores": task_scores,
            "descriptor_task_scores": descriptor_task_scores,
            "student_task_scores": student_task_scores,
            "task_distances": task_distances,
            "task_probs": task_probs,
            "route_margin": route_margin,
            "route_entropy": route_entropy,
            "min_dist": min_dist,
            "local_delta": local_delta,
            "task_ids": task_ids_tensor,
            "num_seen_tasks": num_tasks,
            "ranked_task_ids": ranked_task_ids,
            "selected_mask": selected_mask,
            "selected_counts": selected_counts,
            "fallback_mask": fallback_mask,
        }

        if self.router_mode in class_router_modes:
            route_info["retrieval_topm_classes"] = int(
                min(max(1, self.router_retrieval_topm_classes), int(entry_scores.size(1)))
            )
            route_info["class_score_agg"] = self.router_class_score_agg
            route_info["coverage_threshold"] = float(self.router_coverage_threshold)
            route_info["coverage_max_k"] = float(self.router_coverage_max_k)

        if self.router_mode == "reject":
            g0 = torch.sigmoid((min_dist - local_delta) / max(self.router_reject_tau, self.router_eps))
            spec_w = torch.softmax(-topk_distances / max(self.router_reject_tau, self.router_eps), dim=1)
            spec_w = spec_w * (1.0 - g0.unsqueeze(1))
            route_info["g0"] = g0
            route_info["spec_w"] = spec_w

        if self.router_mode == "fallback":
            fallback_mask = torch.zeros(router_features.size(0), device=router_features.device, dtype=torch.bool)
            if self.router_fallback_use_delta:
                fallback_mask = fallback_mask | (min_dist > local_delta)
            if self.router_fallback_threshold > 0 and num_tasks > 1:
                fallback_mask = fallback_mask | (route_margin < self.router_fallback_threshold)
            if self.router_fallback_entropy_threshold is not None:
                fallback_mask = fallback_mask | (route_entropy > self.router_fallback_entropy_threshold)
            route_info["fallback_mask"] = fallback_mask

        return route_info

    def _collect_task_slice_logits(self, image, task_ids, use_new=True, fill_value=0.0, prefix_tokens=None):
        batch_size = image.size(0)
        logits = torch.full(
            (batch_size, self.fc.out_features),
            fill_value,
            device=image.device,
            dtype=self.fc.weight.dtype,
        )

        for task_id in task_ids.unique(sorted=True).tolist():
            sample_mask = task_ids == int(task_id)
            if sample_mask.sum().item() == 0:
                continue

            if prefix_tokens is not None:
                prefix_tokens_task = prefix_tokens[sample_mask]
                image_features = self.encode_task_features(
                    None,
                    int(task_id),
                    use_new=use_new,
                    prefix_tokens=prefix_tokens_task,
                )
            else:
                image_features = self.encode_task_features(image[sample_mask], int(task_id), use_new=use_new)
            task_logits = self.fc.forward_all(
                image_features,
                int(task_id),
                inc=self.increment,
                feature_dim=self.feature_dim,
            )
            start_cls, end_cls = self._task_class_range(int(task_id))
            logits[sample_mask, start_cls:end_cls] = task_logits

        return logits

    def _task_slice_scores(self, candidate_logits, task_ids, score_mode):
        scores = torch.full(
            (candidate_logits.size(0),),
            -1e9,
            device=candidate_logits.device,
            dtype=candidate_logits.dtype,
        )
        direct_match = torch.zeros(candidate_logits.size(0), device=candidate_logits.device, dtype=torch.bool)

        for task_id in task_ids.unique(sorted=True).tolist():
            sample_mask = task_ids == int(task_id)
            if sample_mask.sum().item() == 0:
                continue

            start_cls, end_cls = self._task_class_range(int(task_id))
            task_logits = candidate_logits[sample_mask, start_cls:end_cls]
            local_pred = task_logits.argmax(dim=1)
            pred_classes = local_pred + start_cls
            direct_match[sample_mask] = self._targets_to_task_ids(pred_classes) == int(task_id)

            if score_mode in {"confidence", "max_prob", "prob"}:
                task_scores = torch.softmax(task_logits, dim=1).max(dim=1).values
            elif score_mode in {"max_logit", "logit", "max"}:
                task_scores = task_logits.max(dim=1).values
            elif score_mode in {"neg_entropy", "entropy"}:
                probs = torch.softmax(task_logits, dim=1)
                task_scores = (probs * torch.log(torch.clamp(probs, min=self.router_eps))).sum(dim=1)
            elif score_mode in {"margin", "prob_margin"}:
                probs = torch.softmax(task_logits, dim=1)
                top_values = torch.topk(probs, k=min(2, probs.size(1)), dim=1, largest=True).values
                task_scores = top_values[:, 0] - top_values[:, 1] if probs.size(1) > 1 else top_values[:, 0]
            else:
                energy = self._energy_from_logits(task_logits, self.router_rematch_energy)
                if self.router_rematch_use_energy_norm:
                    stat = self.adapter_prior_energy_bank.get(int(task_id))
                    if stat is not None:
                        mean = torch.as_tensor(stat["mean"], device=energy.device, dtype=energy.dtype)
                        std = torch.as_tensor(stat["std"], device=energy.device, dtype=energy.dtype)
                        energy = (energy - mean) / torch.clamp(std, min=self.adapter_prior_energy_stat_eps)
                task_scores = energy

            scores[sample_mask] = task_scores

        return scores, direct_match

    def _energy_from_logits(self, logits, energy_kind):
        if energy_kind in {"max", "top1"}:
            return logits.max(dim=1).values
        if energy_kind in {"mean", "avg"}:
            return logits.mean(dim=1)
        return torch.logsumexp(logits, dim=1)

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

    def _smooth_task_probs(self, task_probs):
        smoothing = max(0.0, min(1.0, float(self.router_distill_teacher_smoothing)))
        if smoothing <= 0.0 or task_probs.size(1) <= 1:
            return task_probs
        uniform = torch.full_like(task_probs, 1.0 / float(task_probs.size(1)))
        return (1.0 - smoothing) * task_probs + smoothing * uniform

    @torch.no_grad()
    def _oracle_teacher_probs(self, targets, task_id):
        num_tasks = int(task_id) + 1
        target_task_ids = self._targets_to_task_ids(targets).clamp(min=0, max=task_id)
        teacher_probs = F.one_hot(target_task_ids, num_classes=num_tasks).to(
            device=targets.device,
            dtype=torch.float32,
        )
        return self._smooth_task_probs(teacher_probs)

    @torch.no_grad()
    def _functional_teacher_scores(self, image, targets, task_id, use_new=True):
        num_tasks = int(task_id) + 1
        target_task_ids = self._targets_to_task_ids(targets).clamp(min=0, max=task_id)
        scores = torch.zeros(
            image.size(0),
            num_tasks,
            device=image.device,
            dtype=torch.float32,
        )

        for candidate_task in range(num_tasks):
            image_features = self.encode_task_features(image, candidate_task, use_new=use_new)
            logits = self.fc.forward_all(
                image_features,
                candidate_task,
                inc=self.increment,
                feature_dim=self.feature_dim,
            )
            wrong_score = -float(self.router_distill_functional_negative_weight) * self._logit_confidence(
                logits,
                metric="max_prob",
            )
            scores[:, candidate_task] = wrong_score.float()

            target_mask = target_task_ids == int(candidate_task)
            if not target_mask.any().item():
                continue

            start_cls, end_cls = self._task_class_range(candidate_task)
            local_targets = (targets[target_mask] - start_cls).clamp(min=0, max=end_cls - start_cls - 1)
            local_logits = logits[target_mask]
            if self.router_distill_functional_score in {"true_prob", "log_true_prob"}:
                probs = torch.softmax(local_logits, dim=1)
                true_prob = probs.gather(1, local_targets.view(-1, 1)).squeeze(1)
                task_score = torch.log(torch.clamp(true_prob, min=self.router_eps))
            elif self.router_distill_functional_score in {"margin", "true_margin"}:
                probs = torch.softmax(local_logits, dim=1)
                true_prob = probs.gather(1, local_targets.view(-1, 1)).squeeze(1)
                masked = probs.clone()
                masked.scatter_(1, local_targets.view(-1, 1), -1.0)
                task_score = true_prob - masked.max(dim=1).values
            else:
                task_score = -F.cross_entropy(local_logits, local_targets, reduction="none")
            scores[target_mask, candidate_task] = task_score.float()

        return scores

    @torch.no_grad()
    def _drift_context_scores(self, image, task_id, use_new=True):
        if not self.router_bank:
            return None

        router_features = self.forward_router_features(image, use_new=use_new)
        route_base = self._compute_router_distances(router_features)
        if route_base is None:
            return None

        task_ids_tensor, descriptor_scores, _ = self._aggregate_router_task_scores(
            route_base,
            router_features,
        )
        num_tasks = int(task_id) + 1
        if descriptor_scores.size(1) <= 0:
            return None

        scores = torch.zeros(
            image.size(0),
            num_tasks,
            device=image.device,
            dtype=descriptor_scores.dtype,
        )
        for pos, bank_task in enumerate(task_ids_tensor.tolist()):
            bank_task = int(bank_task)
            if 0 <= bank_task < num_tasks:
                scores[:, bank_task] = descriptor_scores[:, pos]
        return scores

    @torch.no_grad()
    def _router_distill_teacher_probs(self, image, targets, task_id, use_new=True):
        teacher = self.router_distill_teacher
        if teacher in {"oracle", "oracle_q", "label", "label_q"}:
            return self._oracle_teacher_probs(targets, task_id), {
                "kind": "oracle",
                "drift_used": 0.0,
            }

        if teacher in {"functional", "functional_q", "drift_functional", "drift_functional_q"}:
            scores = self._functional_teacher_scores(image, targets, task_id, use_new=use_new)
            drift_used = 0.0
            if teacher in {"drift_functional", "drift_functional_q"} and self.router_distill_drift_alpha != 0.0:
                drift_scores = self._drift_context_scores(image, task_id, use_new=use_new)
                if drift_scores is not None and drift_scores.shape == scores.shape:
                    scores = self._standardize_scores(scores) + float(self.router_distill_drift_alpha) * self._standardize_scores(
                        drift_scores
                    )
                    drift_used = 1.0

            temperature = max(float(self.router_distill_teacher_temperature), self.router_eps)
            teacher_probs = torch.softmax(scores / temperature, dim=1)
            return self._smooth_task_probs(teacher_probs), {
                "kind": teacher,
                "drift_used": drift_used,
            }

        return self._entropy_teacher_probs(image, use_new=use_new), {
            "kind": "entropy",
            "drift_used": 0.0,
        }

    @torch.no_grad()
    def _entropy_teacher_probs(self, image, use_new=True):
        entropies = []
        prefix_tokens = None
        if hasattr(self.image_encoder, "supports_prefix_suffix_routing") and self.image_encoder.supports_prefix_suffix_routing():
            prefix_tokens = self.image_encoder.forward_prefix_tokens(image, use_new=use_new)

        for task_id in range(self._cur_task + 1):
            if prefix_tokens is not None:
                image_features = self.encode_task_features(
                    None,
                    task_id,
                    use_new=use_new,
                    prefix_tokens=prefix_tokens,
                )
            else:
                image_features = self.encode_task_features(image, task_id, use_new=use_new)

            task_logits = self.fc.forward_all(
                image_features,
                task_id,
                inc=self.increment,
                feature_dim=self.feature_dim,
            )
            probs = torch.softmax(task_logits, dim=1)
            entropy = -(probs * torch.log(torch.clamp(probs, min=self.router_eps))).sum(dim=1)
            entropies.append(entropy)

        entropy_tensor = torch.stack(entropies, dim=1)
        return torch.softmax(-entropy_tensor / max(self.router_entropy_teacher_tau, self.router_eps), dim=1)

    def _router_memory_loss(self, device):
        if self.router_student is None or not self.router_bank:
            return None

        means, labels = [], []
        for desc in self.router_bank.values():
            task_id = int(desc.get("task_id", 0))
            if task_id > self._cur_task:
                continue
            means.append(desc["mean"])
            labels.append(task_id)

        if not means:
            return None

        memory_features = torch.stack(means, dim=0).to(device)
        memory_labels = torch.tensor(labels, device=device, dtype=torch.long)
        memory_logits = self.router_student(memory_features)[:, : self._cur_task + 1]
        return F.cross_entropy(memory_logits, memory_labels)

    def train_router_distiller(self, train_loader, task_id, use_new=True):
        if (
            not self.is_router_enabled()
            or not self.router_entropy_distill
            or self.router_student is None
            or self.router_distill_epochs <= 0
        ):
            return

        self.image_encoder.eval()
        if self.router_encoder is not None:
            self.router_encoder.eval()

        original_requires_grad = [(param, param.requires_grad) for param in self.parameters()]
        for param in self.parameters():
            param.requires_grad_(False)
        for param in self.router_student.parameters():
            param.requires_grad_(True)

        optimizer = torch.optim.AdamW(
            self.router_student.parameters(),
            lr=self.router_distill_lr,
            weight_decay=self.router_distill_weight_decay,
        )

        total_loss = 0.0
        total_kl = 0.0
        total_hard = 0.0
        total_proto = 0.0
        total_memory = 0.0
        total_teacher_hit = 0.0
        total_teacher_target_prob = 0.0
        total_student_hit = 0.0
        total_teacher_entropy = 0.0
        total_drift_used = 0.0
        seen_batches = 0
        temperature = max(self.router_distill_temperature, self.router_eps)

        self.router_student.train()
        for _ in range(self.router_distill_epochs):
            for batch_idx, (_, inputs, targets) in enumerate(train_loader):
                if self.router_distill_max_batches > 0 and batch_idx >= self.router_distill_max_batches:
                    break

                inputs = inputs.to(self._device)
                targets = targets.to(self._device)
                target_task_ids = self._targets_to_task_ids(targets).clamp(max=task_id)

                with torch.no_grad():
                    router_features = self.forward_router_features(inputs, use_new=use_new)
                    teacher_probs, teacher_meta = self._router_distill_teacher_probs(
                        inputs,
                        targets,
                        task_id,
                        use_new=use_new,
                    )
                    route_base = self._compute_router_distances(router_features)
                    descriptor_probs = None
                    if route_base is not None and self.router_distill_proto_weight > 0:
                        task_ids_tensor, descriptor_scores, _ = self._aggregate_router_task_scores(
                            route_base,
                            router_features,
                        )
                        if int(task_ids_tensor.numel()) == task_id + 1:
                            descriptor_probs = torch.softmax(
                                self._standardize_scores(descriptor_scores),
                                dim=1,
                            )

                student_logits = self.router_student(router_features.detach())[:, : task_id + 1]
                student_log_probs = F.log_softmax(student_logits / temperature, dim=1)
                loss_kl = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean") * (temperature ** 2)
                loss_hard = F.cross_entropy(student_logits, target_task_ids)
                loss = self.router_distill_kl_weight * loss_kl + self.router_distill_hard_weight * loss_hard

                if descriptor_probs is not None:
                    loss_proto = F.kl_div(
                        F.log_softmax(student_logits, dim=1),
                        descriptor_probs,
                        reduction="batchmean",
                    )
                    loss = loss + self.router_distill_proto_weight * loss_proto
                else:
                    loss_proto = torch.zeros((), device=self._device)

                memory_loss = self._router_memory_loss(self._device)
                if memory_loss is not None:
                    loss = loss + self.router_distill_memory_weight * memory_loss
                else:
                    memory_loss = torch.zeros((), device=self._device)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += float(loss.item())
                total_kl += float(loss_kl.item())
                total_hard += float(loss_hard.item())
                total_proto += float(loss_proto.item())
                total_memory += float(memory_loss.item())
                with torch.no_grad():
                    teacher_pred = teacher_probs.argmax(dim=1)
                    student_pred = student_logits.argmax(dim=1)
                    total_teacher_hit += float((teacher_pred == target_task_ids).float().mean().item())
                    total_teacher_target_prob += float(
                        teacher_probs.gather(1, target_task_ids.view(-1, 1)).mean().item()
                    )
                    total_student_hit += float((student_pred == target_task_ids).float().mean().item())
                    entropy = -(teacher_probs * torch.log(torch.clamp(teacher_probs, min=self.router_eps))).sum(dim=1)
                    total_teacher_entropy += float(entropy.mean().item())
                    total_drift_used += float(teacher_meta.get("drift_used", 0.0))
                seen_batches += 1

        self.router_student.eval()
        self.router_student_steps += seen_batches
        for param, requires_grad in original_requires_grad:
            param.requires_grad_(requires_grad)

        if seen_batches > 0:
            logging.info(
                (
                    "[cllora_hybrid][router_distill] task=%d batches=%d "
                    "teacher=%s drift_used=%.3f loss=%.4f kl=%.4f hard=%.4f proto=%.4f memory=%.4f "
                    "teacher_hit=%.4f teacher_target_prob=%.4f student_hit=%.4f teacher_entropy=%.4f "
                    "blend=%.2f"
                ),
                task_id,
                seen_batches,
                self.router_distill_teacher,
                total_drift_used / seen_batches,
                total_loss / seen_batches,
                total_kl / seen_batches,
                total_hard / seen_batches,
                total_proto / seen_batches,
                total_memory / seen_batches,
                total_teacher_hit / seen_batches,
                total_teacher_target_prob / seen_batches,
                total_student_hit / seen_batches,
                total_teacher_entropy / seen_batches,
                self.router_distill_score_blend,
            )

    def train_router_candidate_calibrator(self, train_loader, task_id, use_new=True):
        if (
            not self.is_router_enabled()
            or not self.router_candidate_use_calibration
            or self.router_candidate_calibration_epochs <= 0
            or self.router_task_log_temperature is None
            or self.router_task_bias is None
        ):
            return

        self.image_encoder.eval()
        if self.router_encoder is not None:
            self.router_encoder.eval()

        original_requires_grad = [(param, param.requires_grad) for param in self.parameters()]
        for param in self.parameters():
            param.requires_grad_(False)
        self.router_task_log_temperature.requires_grad_(True)
        self.router_task_bias.requires_grad_(True)

        optimizer = torch.optim.AdamW(
            [self.router_task_log_temperature, self.router_task_bias],
            lr=self.router_candidate_calibration_lr,
            weight_decay=self.router_candidate_calibration_weight_decay,
        )

        total_loss = 0.0
        seen_batches = 0

        for _ in range(self.router_candidate_calibration_epochs):
            for batch_idx, (_, inputs, targets) in enumerate(train_loader):
                if (
                    self.router_candidate_calibration_max_batches > 0
                    and batch_idx >= self.router_candidate_calibration_max_batches
                ):
                    break

                inputs = inputs.to(self._device)
                targets = targets.to(self._device)
                target_task_ids = self._targets_to_task_ids(targets).clamp(max=task_id)

                outputs, _ = self.interface(
                    inputs,
                    use_new=use_new,
                    target_task_ids=target_task_ids,
                    return_router_info=True,
                )
                loss = F.cross_entropy(outputs, targets)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += float(loss.item())
                seen_batches += 1

        self.image_encoder.eval()
        if self.router_encoder is not None:
            self.router_encoder.eval()
        for param, requires_grad in original_requires_grad:
            param.requires_grad_(requires_grad)

        if seen_batches > 0:
            logging.info(
                (
                    "[cllora_hybrid][router_calib] task=%d batches=%d "
                    "loss=%.4f alpha=%.2f beta=%.2f"
                ),
                task_id,
                seen_batches,
                total_loss / seen_batches,
                self.router_candidate_alpha,
                self.router_candidate_shared_beta,
            )

    @torch.no_grad()
    def refresh_feature_replay_router_bank(self, train_loader, task_id, use_new=True):
        if not self.uses_feature_replay_router():
            return

        self.image_encoder.eval()
        if self.router_encoder is not None:
            self.router_encoder.eval()

        feature_list, target_list = [], []
        for _, inputs, targets in train_loader:
            inputs = inputs.to(self._device)
            features = self.forward_router_features(inputs, use_new=use_new)
            feature_list.append(features.detach().cpu())
            target_list.append(targets.detach().cpu())

        if not feature_list:
            return

        features = torch.cat(feature_list, dim=0).float()
        targets = torch.cat(target_list, dim=0)
        updated = 0
        for cls in np.unique(targets.numpy()):
            cls = int(cls)
            data_idx = (targets == cls).nonzero().squeeze(-1)
            if data_idx.numel() == 0:
                continue
            cls_features = features[data_idx]
            self.feature_replay_router_bank[cls] = {
                "mean": cls_features.mean(dim=0).clone(),
                "var": cls_features.var(dim=0, unbiased=False).clamp_min(float(self.feature_replay_router_drift_eps)).clone(),
                "task_id": int(task_id),
                "class_id": int(cls),
                "count": int(cls_features.size(0)),
            }
            updated += 1

        logging.info(
            (
                "[cllora_hybrid][feature_replay_bank] task=%d updated=%d bank=%d "
                "mode=%s samples_per_task=%d drift=%s beta=%.3f"
            ),
            int(task_id),
            int(updated),
            len(self.feature_replay_router_bank),
            self.feature_replay_router_mode,
            int(self.feature_replay_router_samples_per_task),
            str(self.feature_replay_router_drift_enabled),
            float(self.feature_replay_router_drift_beta),
        )

    def _reset_feature_replay_router(self):
        if self.feature_replay_router is None:
            return
        for module in self.feature_replay_router.modules():
            if hasattr(module, "reset_parameters"):
                module.reset_parameters()
        self.feature_replay_router_steps = 0

    @torch.no_grad()
    def _feature_replay_router_linear_bases(self, task_id, device):
        if (
            not self.feature_replay_router_orthogonal_project
            or self.feature_replay_router is None
            or int(task_id) <= 0
            or not self.feature_replay_router_bank
        ):
            return []

        entries = [
            entry
            for entry in self.feature_replay_router_bank.values()
            if int(entry.get("task_id", -1)) < int(task_id)
        ]
        if not entries:
            return []

        features = torch.stack([entry["mean"].float() for entry in entries], dim=0).to(device=device)
        max_basis = max(1, int(self.feature_replay_router_orthogonal_max_basis))
        if features.size(0) > max_basis:
            idx = torch.linspace(0, features.size(0) - 1, steps=max_basis, device=features.device).long()
            features = features.index_select(0, idx)

        bases = []
        activations = features
        for module in self.feature_replay_router.children():
            if isinstance(module, nn.Linear):
                basis_source = activations.float()
                norms = basis_source.norm(p=2, dim=1, keepdim=True)
                valid = (norms.squeeze(1) > self.router_eps) & torch.isfinite(basis_source).all(dim=1)
                basis_input = basis_source[valid] / torch.clamp(norms[valid], min=self.router_eps)
                if basis_input.numel() > 0:
                    q, _ = torch.linalg.qr(basis_input.T.contiguous(), mode="reduced")
                    if q.numel() > 0:
                        bases.append((module, q[:, : min(q.size(1), max_basis)].detach()))
                activations = module(activations)
            else:
                activations = module(activations)
        return bases

    @torch.no_grad()
    def _project_feature_replay_router_gradients(self, linear_bases):
        if not linear_bases:
            return 0

        projected = 0
        linear_ids = {id(module) for module, _ in linear_bases}
        for module, basis in linear_bases:
            if module.weight.grad is None:
                continue
            grad = module.weight.grad
            if grad.dim() != 2 or grad.size(1) != basis.size(0):
                continue
            basis = basis.to(device=grad.device, dtype=grad.dtype)
            grad.sub_((grad @ basis) @ basis.T)
            if module.bias is not None and module.bias.grad is not None:
                module.bias.grad.zero_()
            projected += 1

        for module in self.feature_replay_router.modules():
            if id(module) in linear_ids:
                continue
            for param in module.parameters(recurse=False):
                if param.grad is not None:
                    param.grad.zero_()
        return projected

    def _sample_feature_replay_router_batch(self, task_id, device):
        if (
            self.feature_replay_router_mode
            in {
                "none",
                "off",
                "false",
                "current_only",
                "no_replay",
                "subspace_project",
                "subspace_only",
                "basis_only",
                "basis_project",
                "rf_moe",
                "rf_moe_lite",
                "rehearsal_free",
            }
            or int(task_id) <= 0
            or not self.feature_replay_router_bank
        ):
            return None, None

        samples_per_task = max(1, int(self.feature_replay_router_samples_per_task))
        features, labels = [], []
        for old_task in range(int(task_id)):
            entries = [
                entry
                for entry in self.feature_replay_router_bank.values()
                if int(entry.get("task_id", -1)) == old_task
            ]
            if not entries:
                continue
            entry_count = len(entries)
            for sample_idx in range(samples_per_task):
                entry = entries[sample_idx % entry_count]
                mean = entry["mean"].to(device=device)
                var = entry["var"].to(device=device).clamp_min(float(self.feature_replay_router_drift_eps))
                noise = torch.randn_like(mean) * torch.sqrt(var) * float(self.feature_replay_router_noise_scale)
                features.append(mean + noise)
                labels.append(int(old_task))

        if not features:
            return None, None
        return torch.stack(features, dim=0), torch.tensor(labels, device=device, dtype=torch.long)

    def train_feature_replay_router(self, train_loader, task_id, use_new=True):
        if (
            not self.uses_feature_replay_router()
            or self.feature_replay_router_epochs <= 0
            or self.feature_replay_router is None
        ):
            return

        consistency_weight = max(0.0, float(self.feature_replay_router_consistency_weight))
        teacher_router = None
        if consistency_weight > 0.0 and int(task_id) > 0 and self.feature_replay_router_steps > 0:
            teacher_router = copy.deepcopy(self.feature_replay_router).to(self._device)
            teacher_router.eval()
            for param in teacher_router.parameters():
                param.requires_grad_(False)

        if self.feature_replay_router_reset_each_task:
            self._reset_feature_replay_router()

        self.image_encoder.eval()
        if self.router_encoder is not None:
            self.router_encoder.eval()

        original_requires_grad = [(param, param.requires_grad) for param in self.parameters()]
        for param in self.parameters():
            param.requires_grad_(False)
        for param in self.feature_replay_router.parameters():
            param.requires_grad_(True)

        optimizer = torch.optim.AdamW(
            self.feature_replay_router.parameters(),
            lr=self.feature_replay_router_lr,
            weight_decay=self.feature_replay_router_weight_decay,
        )

        total_loss = 0.0
        total_real = 0.0
        total_replay = 0.0
        total_consistency = 0.0
        total_real_hit = 0.0
        total_replay_hit = 0.0
        replay_batches = 0
        seen_batches = 0
        linear_bases = self._feature_replay_router_linear_bases(task_id, self._device)
        projected_steps = 0

        self.feature_replay_router.train()
        for _ in range(self.feature_replay_router_epochs):
            for batch_idx, (_, inputs, targets) in enumerate(train_loader):
                if self.feature_replay_router_max_batches > 0 and batch_idx >= self.feature_replay_router_max_batches:
                    break

                inputs = inputs.to(self._device)
                targets = targets.to(self._device)
                with torch.no_grad():
                    real_features = self.forward_router_features(inputs, use_new=use_new).detach()
                    real_labels = self._targets_to_task_ids(targets).clamp(min=0, max=task_id)

                real_logits = self.feature_replay_router(real_features)[:, : task_id + 1]
                loss_real = F.cross_entropy(real_logits, real_labels)
                loss = loss_real

                replay_features, replay_labels = self._sample_feature_replay_router_batch(task_id, self._device)
                if replay_features is not None and replay_labels is not None:
                    replay_logits = self.feature_replay_router(replay_features)[:, : task_id + 1]
                    loss_replay = F.cross_entropy(replay_logits, replay_labels)
                    loss = loss + float(self.feature_replay_router_replay_weight) * loss_replay
                    if teacher_router is not None and int(task_id) > 0:
                        with torch.no_grad():
                            teacher_logits = teacher_router(replay_features)[:, :task_id]
                        if teacher_logits.size(1) > 0:
                            temperature = max(
                                float(self.feature_replay_router_consistency_temperature),
                                self.router_eps,
                            )
                            student_logits = replay_logits[:, :task_id]
                            loss_consistency = F.kl_div(
                                F.log_softmax(student_logits / temperature, dim=1),
                                F.softmax(teacher_logits / temperature, dim=1),
                                reduction="batchmean",
                            ) * (temperature ** 2)
                            loss = loss + consistency_weight * loss_consistency
                        else:
                            loss_consistency = torch.zeros((), device=self._device)
                    else:
                        loss_consistency = torch.zeros((), device=self._device)
                    replay_batches += 1
                else:
                    loss_replay = torch.zeros((), device=self._device)
                    loss_consistency = torch.zeros((), device=self._device)
                    replay_logits = None
                    replay_labels = None

                optimizer.zero_grad()
                loss.backward()
                if linear_bases:
                    projected = self._project_feature_replay_router_gradients(linear_bases)
                    if projected > 0:
                        projected_steps += 1
                if self.feature_replay_router_grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(
                        self.feature_replay_router.parameters(),
                        max_norm=float(self.feature_replay_router_grad_clip),
                    )
                optimizer.step()

                total_loss += float(loss.item())
                total_real += float(loss_real.item())
                total_replay += float(loss_replay.item())
                total_consistency += float(loss_consistency.item())
                with torch.no_grad():
                    total_real_hit += float((real_logits.argmax(dim=1) == real_labels).float().mean().item())
                    if replay_logits is not None:
                        total_replay_hit += float((replay_logits.argmax(dim=1) == replay_labels).float().mean().item())
                seen_batches += 1

        self.feature_replay_router.eval()
        self.feature_replay_router_steps += seen_batches
        for param, requires_grad in original_requires_grad:
            param.requires_grad_(requires_grad)
        del teacher_router

        if seen_batches > 0:
            logging.info(
                (
                    "[cllora_hybrid][feature_replay_router] task=%d batches=%d replay_batches=%d "
                    "mode=%s reset=%s loss=%.4f real=%.4f replay=%.4f real_hit=%.4f replay_hit=%.4f "
                    "consistency=%.4f consistency_w=%.3f ortho=%s ortho_layers=%d projected_steps=%d steps=%d"
                ),
                int(task_id),
                int(seen_batches),
                int(replay_batches),
                self.feature_replay_router_mode,
                str(self.feature_replay_router_reset_each_task),
                total_loss / seen_batches,
                total_real / seen_batches,
                total_replay / max(replay_batches, 1),
                total_real_hit / seen_batches,
                total_replay_hit / max(replay_batches, 1),
                total_consistency / max(replay_batches, 1),
                consistency_weight,
                str(self.feature_replay_router_orthogonal_project),
                int(len(linear_bases)),
                int(projected_steps),
                int(self.feature_replay_router_steps),
            )

    @torch.no_grad()
    def collect_feature_replay_router_drift_snapshot(self, train_loader, use_new=True):
        if not self.uses_feature_replay_router_drift():
            return None

        self.image_encoder.eval()
        if self.router_encoder is not None:
            self.router_encoder.eval()

        count = 0
        feature_sum = None
        feature_sq_sum = None
        for batch_idx, (_, inputs, _) in enumerate(train_loader):
            if (
                self.feature_replay_router_drift_max_batches > 0
                and batch_idx >= self.feature_replay_router_drift_max_batches
            ):
                break
            inputs = inputs.to(self._device)
            features = self.forward_router_features(inputs, use_new=use_new).detach().float().cpu()
            if feature_sum is None:
                feature_sum = features.sum(dim=0)
                feature_sq_sum = features.pow(2).sum(dim=0)
            else:
                feature_sum += features.sum(dim=0)
                feature_sq_sum += features.pow(2).sum(dim=0)
            count += int(features.size(0))

        if count <= 0 or feature_sum is None:
            return None

        mean = feature_sum / float(count)
        second = feature_sq_sum / float(count)
        var = torch.clamp(second - mean.pow(2), min=float(self.feature_replay_router_drift_eps))
        return {
            "mean": mean,
            "std": torch.sqrt(var),
            "count": int(count),
        }

    @torch.no_grad()
    def apply_feature_replay_router_drift_transport(self, pre_stats, post_stats, current_task=None, beta=None):
        if not self.uses_feature_replay_router_drift() or pre_stats is None or post_stats is None:
            return
        if not self.feature_replay_router_bank:
            return

        beta = self.feature_replay_router_drift_beta if beta is None else float(beta)
        beta = float(max(0.0, min(1.0, beta)))
        if beta <= 0.0:
            return

        pre_mean = pre_stats["mean"].float()
        post_mean = post_stats["mean"].float()
        pre_std = torch.clamp(pre_stats["std"].float(), min=float(self.feature_replay_router_drift_eps))
        post_std = torch.clamp(post_stats["std"].float(), min=float(self.feature_replay_router_drift_eps))

        mode = self.feature_replay_router_drift_mode
        if mode in {"shift", "mean", "translation", "translate"}:
            scale = torch.ones_like(pre_std)
            bias = post_mean - pre_mean
        else:
            scale = post_std / pre_std
            if self.feature_replay_router_drift_clip > 1.0:
                scale = torch.clamp(
                    scale,
                    min=1.0 / float(self.feature_replay_router_drift_clip),
                    max=float(self.feature_replay_router_drift_clip),
                )
            bias = post_mean - scale * pre_mean
            if mode in {"scale", "std", "std_only"}:
                bias = torch.zeros_like(bias)

        partial_scale = 1.0 + beta * (scale - 1.0)
        partial_bias = beta * bias
        skip_task = None if current_task is None else int(current_task)
        updated = 0
        for cls, entry in list(self.feature_replay_router_bank.items()):
            entry_task = int(entry.get("task_id", -1))
            if skip_task is not None and entry_task >= skip_task:
                continue
            entry["mean"] = entry["mean"].float() * partial_scale + partial_bias
            if "var" in entry:
                entry["var"] = entry["var"].float() * partial_scale.pow(2)
            updated += 1

        mean_shift = (post_mean - pre_mean).norm(p=2).item()
        scale_delta = (scale - 1.0).abs()
        logging.info(
            (
                "[cllora_hybrid][feature_replay_drift] mode=%s beta=%.3f current_task=%s "
                "updated=%d count_pre=%d count_post=%d shift_norm=%.4f "
                "scale_abs_mean=%.5f scale_abs_max=%.5f clip=%.2f"
            ),
            mode,
            float(beta),
            str(current_task),
            int(updated),
            int(pre_stats.get("count", 0)),
            int(post_stats.get("count", 0)),
            float(mean_shift),
            float(scale_delta.mean().item()),
            float(scale_delta.max().item()),
            float(self.feature_replay_router_drift_clip),
        )

    def interface_routed(self, image, use_new=True, target_task_ids=None, target_labels=None):
        router_features = self.forward_router_features(image, use_new=use_new)
        route_info = self._route_topk(router_features, target_task_ids=target_task_ids)
        if route_info is None:
            outputs = self._interface_all_tasks(image, use_new=use_new)
            return outputs, {"mode": "all", "topk": self._cur_task + 1, "num_seen_tasks": self._cur_task + 1}

        batch_size = image.size(0)
        total_classes = self.fc.out_features
        use_shared_base = self.router_include_shared and self.shared_fc is not None
        need_shared_features = self.router_mode == "reject" or use_shared_base or self.router_candidate_shared_beta != 0.0
        shared_features = self.forward_shared_features(image, use_new=use_new) if need_shared_features else None
        shared_logits = self.classify_shared(shared_features) if shared_features is not None and self.shared_fc is not None else None
        prefix_tokens = None
        if hasattr(self.image_encoder, "supports_prefix_suffix_routing") and self.image_encoder.supports_prefix_suffix_routing():
            prefix_tokens = self.image_encoder.forward_prefix_tokens(image, use_new=use_new)

        rematch_mode = self.router_rematch_mode
        rematch_enabled = (
            rematch_mode not in {"", "none", "off", "false", "union"}
            and self.router_mode not in {"reject", "fallback"}
        )
        candidate_logits_for_rematch = []
        candidate_scores_for_rematch = []
        candidate_direct_matches = []

        if self.router_mode == "reject":
            logits = route_info["g0"].unsqueeze(1) * shared_logits
            fill_value = 0.0
        elif use_shared_base:
            logits = shared_logits.clone()
            fill_value = -1e9
        else:
            logits = torch.full(
                (batch_size, total_classes),
                -1e9,
                device=image.device,
                dtype=self.fc.weight.dtype,
            )
            fill_value = -1e9

        route_selected_mask = route_info.get("selected_mask", None)
        for idx in range(route_info["topk_task_ids"].shape[1]):
            task_ids = route_info["topk_task_ids"][:, idx]
            if route_selected_mask is not None:
                active_mask = route_selected_mask[:, idx].to(device=image.device, dtype=torch.bool)
            else:
                active_mask = torch.ones(batch_size, device=image.device, dtype=torch.bool)
            if not active_mask.any().item():
                continue

            if active_mask.all().item():
                candidate_logits = self._collect_task_slice_logits(
                    image,
                    task_ids,
                    use_new=use_new,
                    fill_value=fill_value,
                    prefix_tokens=prefix_tokens,
                )
            else:
                candidate_logits = torch.full(
                    (batch_size, total_classes),
                    fill_value,
                    device=image.device,
                    dtype=self.fc.weight.dtype,
                )
                active_prefix = prefix_tokens[active_mask] if prefix_tokens is not None else None
                active_logits = self._collect_task_slice_logits(
                    image[active_mask],
                    task_ids[active_mask],
                    use_new=use_new,
                    fill_value=fill_value,
                    prefix_tokens=active_prefix,
                )
                candidate_logits[active_mask] = active_logits
            if self.router_mode != "reject":
                candidate_logits = self._apply_candidate_calibration(
                    candidate_logits,
                    task_ids,
                    route_info["topk_task_probs"][:, idx],
                    shared_logits=shared_logits,
                )
            if self.router_mode == "reject":
                logits = logits + route_info["spec_w"][:, idx : idx + 1] * candidate_logits
            else:
                if rematch_enabled:
                    candidate_scores, direct_match = self._task_slice_scores(
                        candidate_logits,
                        task_ids,
                        self.router_rematch_score,
                    )
                    candidate_logits_for_rematch.append(candidate_logits)
                    candidate_scores_for_rematch.append(candidate_scores)
                    candidate_direct_matches.append(direct_match)
                valid_mask = candidate_logits > -1e8
                valid_mask = valid_mask & active_mask.view(-1, 1)
                logits[valid_mask] = candidate_logits[valid_mask]

        if rematch_enabled and candidate_logits_for_rematch:
            union_logits = logits
            candidate_stack = torch.stack(candidate_logits_for_rematch, dim=1)
            score_stack = torch.stack(candidate_scores_for_rematch, dim=1)
            direct_stack = torch.stack(candidate_direct_matches, dim=1)
            use_direct = "direct" in rematch_mode
            if use_direct:
                score_stack = score_stack.masked_fill(~direct_stack, -1e9)
                all_filtered = torch.isneginf(score_stack).all(dim=1) | (score_stack <= -1e8).all(dim=1)
                if all_filtered.any().item():
                    fallback_scores = torch.stack(candidate_scores_for_rematch, dim=1)
                    score_stack[all_filtered] = fallback_scores[all_filtered]

            batch_idx = torch.arange(batch_size, device=image.device)
            selected_pos = score_stack.argmax(dim=1)
            primary_pos = selected_pos
            selected_mask = None
            topm = max(1, min(int(self.router_rematch_topm), int(score_stack.size(1))))
            if "top2" in rematch_mode:
                topm = min(2, int(score_stack.size(1)))
            elif "top3" in rematch_mode:
                topm = min(3, int(score_stack.size(1)))
            elif rematch_mode in {"weighted", "soft", "softmax", "weighted_all", "soft_all"}:
                topm = int(score_stack.size(1))

            use_weighted = any(token in rematch_mode for token in ("weighted", "soft", "softmax"))
            use_topm_union = topm > 1 or use_weighted
            if use_topm_union:
                topm_pos = torch.topk(score_stack, k=topm, dim=1, largest=True).indices
                selected_mask = torch.zeros_like(score_stack, dtype=torch.bool)
                selected_mask.scatter_(1, topm_pos, True)
                primary_pos = topm_pos[:, 0]

                rematched_logits = torch.full_like(union_logits, -1e9)
                if use_shared_base and shared_logits is not None:
                    rematched_logits = shared_logits.clone()

                if use_weighted:
                    temperature = max(float(self.router_rematch_temperature), self.router_eps)
                    masked_scores = score_stack.masked_fill(~selected_mask, -1e9)
                    weights = torch.softmax(masked_scores / temperature, dim=1)
                    log_weights = torch.log(torch.clamp(weights, min=self.router_eps))
                else:
                    log_weights = None

                for idx in range(candidate_stack.size(1)):
                    valid_mask = (candidate_stack[:, idx, :] > -1e8) & selected_mask[:, idx].view(-1, 1)
                    if not valid_mask.any().item():
                        continue
                    candidate_logits = candidate_stack[:, idx, :]
                    if use_weighted:
                        candidate_logits = candidate_logits + log_weights[:, idx].view(-1, 1)
                    rematched_logits[valid_mask] = candidate_logits[valid_mask]
                logits = rematched_logits
            else:
                logits = candidate_stack[batch_idx, selected_pos]
        else:
            union_logits = logits
            selected_pos = None
            primary_pos = None
            selected_mask = None
            topm = 1
            use_weighted = False
            direct_stack = None
            candidate_stack = None

        fallback_mask = route_info.get("fallback_mask", None)
        if fallback_mask is not None and fallback_mask.any().item():
            logits[fallback_mask] = self._interface_all_tasks(
                image[fallback_mask],
                use_new=use_new,
            )

        router_meta = {
            "mode": self.router_mode,
            "topk": int(route_info["topk"]),
            "num_seen_tasks": int(route_info["num_seen_tasks"]),
            "mean_margin": float(route_info["route_margin"].mean().item()),
            "mean_entropy": float(route_info["route_entropy"].mean().item()),
            "retrieval_topm_classes": float(route_info.get("retrieval_topm_classes", 0)),
            "coverage_threshold": float(route_info.get("coverage_threshold", 0.0)),
            "coverage_max_k": float(route_info.get("coverage_max_k", 0.0)),
            "student_blend": float(
                self.router_distill_score_blend
                if route_info.get("student_task_scores", None) is not None
                else 0.0
            ),
        }
        if target_task_ids is not None:
            selected_mask = route_info.get("selected_mask", torch.ones_like(route_info["topk_task_ids"], dtype=torch.bool))
            target_task_ids = target_task_ids.to(route_info["topk_task_ids"].device)
            selected_hit = (
                (route_info["topk_task_ids"] == target_task_ids.unsqueeze(1)) & selected_mask
            ).any(dim=1)
            fallback_mask = route_info.get("fallback_mask", None)
            if fallback_mask is not None:
                final_hit = selected_hit | fallback_mask.to(selected_hit.device)
            else:
                final_hit = selected_hit
            ranked_task_ids = route_info.get("ranked_task_ids", route_info["topk_task_ids"])
            router_meta["hit_rate"] = float(selected_hit.float().mean().item())
            router_meta["hit_at_1"] = float((ranked_task_ids[:, :1] == target_task_ids.unsqueeze(1)).any(dim=1).float().mean().item())
            router_meta["hit_at_2"] = float((ranked_task_ids[:, : min(2, ranked_task_ids.size(1))] == target_task_ids.unsqueeze(1)).any(dim=1).float().mean().item())
            router_meta["hit_at_3"] = float((ranked_task_ids[:, : min(3, ranked_task_ids.size(1))] == target_task_ids.unsqueeze(1)).any(dim=1).float().mean().item())
            router_meta["missed_true_task_rate"] = float((~final_hit).float().mean().item())
        if rematch_enabled and selected_pos is not None:
            router_meta["rematch_enabled"] = 1.0
            router_meta["rematch_direct"] = float("direct" in rematch_mode)
            router_meta["rematch_topm"] = float(topm)
            router_meta["rematch_weighted"] = float(use_weighted)
            router_meta["rematch_direct_keep_rate"] = float(direct_stack.float().mean().item())
            router_meta["rematch_switch_rate"] = float((primary_pos != 0).float().mean().item())
            selected_task_ids = route_info["topk_task_ids"].gather(1, primary_pos.view(-1, 1)).squeeze(1)
            if target_task_ids is not None:
                if selected_mask is not None:
                    target_selected = (
                        (route_info["topk_task_ids"] == target_task_ids.unsqueeze(1)) & selected_mask
                    ).any(dim=1)
                    router_meta["rematch_selected_task_hit"] = float(target_selected.float().mean().item())
                else:
                    router_meta["rematch_selected_task_hit"] = float((selected_task_ids == target_task_ids).float().mean().item())
            if target_labels is not None:
                target_labels = target_labels.to(image.device)
                rematch_preds = logits.argmax(dim=1)
                union_preds = union_logits.argmax(dim=1)
                candidate_preds = candidate_stack.argmax(dim=2)
                oracle_hit = (candidate_preds == target_labels.view(-1, 1)).any(dim=1).float()
                router_meta["rematch_acc"] = float((rematch_preds == target_labels).float().mean().item())
                router_meta["rematch_union_acc"] = float((union_preds == target_labels).float().mean().item())
                router_meta["rematch_oracle_acc"] = float(oracle_hit.mean().item())
                router_meta["rematch_oracle_gap"] = float(
                    (oracle_hit - (union_preds == target_labels).float()).mean().item()
                )
        else:
            router_meta["rematch_enabled"] = 0.0
        if self.router_mode == "reject":
            router_meta["mean_g0"] = float(route_info["g0"].mean().item())
            router_meta["reject_rate"] = float((route_info["g0"] > 0.5).float().mean().item())
            router_meta["spec_mass"] = float(route_info["spec_w"].sum(dim=1).mean().item())
        if self.router_mode == "fallback" or route_info.get("fallback_mask", None) is not None:
            fallback_mask = route_info.get("fallback_mask")
            fallback_rate = float(fallback_mask.float().mean().item()) if fallback_mask is not None else 0.0
            selected_counts = route_info.get("selected_counts", None)
            if selected_counts is not None:
                avg_selected = float(selected_counts.float().mean().item())
                if fallback_mask is not None:
                    avg_specific = float(
                        (
                            (~fallback_mask).float() * selected_counts.float()
                            + fallback_mask.float() * int(route_info["num_seen_tasks"])
                        )
                        .mean()
                        .item()
                    )
                else:
                    avg_specific = avg_selected
            else:
                avg_specific = (1.0 - fallback_rate) * int(route_info["topk"]) + fallback_rate * int(route_info["num_seen_tasks"])
            router_meta["fallback_rate"] = fallback_rate
            router_meta["avg_specific_forwards"] = float(avg_specific)
            router_meta["relative_specific_cost"] = float(avg_specific / max(1, int(route_info["num_seen_tasks"])))
        elif self.router_mode in {"class_retrieval", "class_router", "class_coverage", "class_retrieval_coverage", "coverage_class"}:
            avg_specific = float(route_info["topk"])
            router_meta["avg_specific_forwards"] = avg_specific
            router_meta["relative_specific_cost"] = float(avg_specific / max(1, int(route_info["num_seen_tasks"])))
        elif self.router_mode != "reject":
            avg_specific = float(route_info["topk"])
            router_meta["avg_specific_forwards"] = avg_specific
            router_meta["relative_specific_cost"] = float(avg_specific / max(1, int(route_info["num_seen_tasks"])))

        return logits, router_meta

    def generate_fc(self, in_dim, out_dim):
        return CosineLinear(in_dim, out_dim)

    @torch.no_grad()
    def save_old_shared_lora(self):
        for module in self.shared_attn_modules:
            module.save_old_shared_lora()

    @torch.no_grad()
    def save_new_as_old_shared_lora(self):
        for module in self.shared_attn_modules:
            module.save_new_as_old_shared_lora()

    @torch.no_grad()
    def reinit_shared_new_lora(self):
        for module in self.shared_attn_modules:
            module.reinit_new_shared_lora()

    def compute_wsar_loss(self):
        total = None
        count = 0
        for module in self.shared_attn_modules:
            loss = module.wsar_loss().to(self._device)
            total = loss if total is None else total + loss
            count += 1
        if total is None:
            return torch.tensor(0.0, device=self._device)
        return total / max(1, count)

    def prepare_wsar_basis(self):
        for module in self.shared_attn_modules:
            module.prepare_wsar_basis()

    def invalidate_wsar_basis(self):
        for module in self.shared_attn_modules:
            module.invalidate_wsar_basis()

    @torch.no_grad()
    def reset_task_precision(self):
        for module in self.shared_attn_modules:
            module.reset_task_precision()

    @torch.no_grad()
    def accumulate_task_precision(self):
        for module in self.shared_attn_modules:
            module.accumulate_task_precision()

    @torch.no_grad()
    def finalize_task_precision(self, seen_batches):
        for module in self.shared_attn_modules:
            module.finalize_task_precision(seen_batches)

    @torch.no_grad()
    def reset_fisher_b_orth_specific_task_precision(self):
        self._fisher_b_orth_specific_task_precision = {}

    @torch.no_grad()
    def accumulate_fisher_b_orth_specific_task_precision(self, task_id):
        adapter_id = self.active_adapter_id(int(task_id))
        acc = getattr(self, "_fisher_b_orth_specific_task_precision", None)
        if acc is None:
            acc = {}
            self._fisher_b_orth_specific_task_precision = acc

        for proj in ["q", "k", "v"]:
            for layer_idx, modules, _ in self._iter_specific_lora_modules_for_proj(proj):
                if adapter_id < 0 or adapter_id >= len(modules):
                    continue
                grad = modules[adapter_id].lora_B.weight.grad
                if grad is None:
                    continue
                precision = grad.detach().float().pow(2).mean(dim=0)
                key = (str(proj), int(layer_idx), int(adapter_id))
                previous = acc.get(key, None)
                acc[key] = precision if previous is None else previous.to(precision.device) + precision

    @torch.no_grad()
    def finalize_fisher_b_orth_specific_task_precision(
        self,
        task_id,
        seen_batches,
        normalize=True,
        eps=1e-12,
    ):
        adapter_id = self.active_adapter_id(int(task_id))
        acc = getattr(self, "_fisher_b_orth_specific_task_precision", {})
        bank = getattr(self, "_fisher_b_orth_specific_precision", {})
        seen_batches = max(0, int(seen_batches))
        eps = float(eps)
        updated = 0
        max_values = []
        mean_values = []

        for proj in ["q", "k", "v"]:
            for layer_idx, modules, _ in self._iter_specific_lora_modules_for_proj(proj):
                if adapter_id < 0 or adapter_id >= len(modules):
                    continue
                key = (str(proj), int(layer_idx), int(adapter_id))
                precision = acc.get(key, None)
                if precision is None:
                    width = modules[adapter_id].lora_B.weight.size(1)
                    precision = torch.ones(
                        width,
                        device=modules[adapter_id].lora_B.weight.device,
                        dtype=torch.float32,
                    )
                else:
                    precision = precision.float() / max(1, seen_batches)
                    precision = torch.clamp(precision, min=0.0)
                    if bool(normalize) and precision.numel() > 0:
                        max_value = float(precision.max().item())
                        if max_value > eps:
                            precision = precision / max_value

                precision_cpu = precision.detach().float().cpu()
                for precision_task_id in {int(task_id), int(adapter_id)}:
                    bank[(str(proj), int(layer_idx), int(precision_task_id))] = precision_cpu.clone()
                updated += 1
                if precision_cpu.numel() > 0:
                    max_values.append(float(precision_cpu.max().item()))
                    mean_values.append(float(precision_cpu.mean().item()))

        self._fisher_b_orth_specific_precision = bank
        self._fisher_b_orth_specific_task_precision = {}
        return {
            "updated": int(updated),
            "seen_batches": int(seen_batches),
            "mean_precision_max": float(np.mean(max_values)) if max_values else 0.0,
            "mean_precision_mean": float(np.mean(mean_values)) if mean_values else 0.0,
        }

    def _fisher_b_orth_specific_precision_for(self, proj, layer_idx, old_task, device, dtype):
        bank = getattr(self, "_fisher_b_orth_specific_precision", {})
        precision = bank.get((str(proj), int(layer_idx), int(old_task)), None)
        if precision is None:
            return None
        return precision.to(device=device, dtype=dtype)

    @torch.no_grad()
    def mtdc_stable_basis(self, max_dim=128, fisher_weight=True, eps=1e-8):
        vecs = []
        for module in self.shared_attn_modules:
            for branch in module.iter_shared_branches():
                basis = branch.core.lora_B.weight.detach().float()
                if bool(fisher_weight):
                    precision = branch.precision.detach().float().to(basis.device)
                    if precision.numel() == basis.size(1) and float(precision.max().item()) > 0.0:
                        weights = torch.sqrt(torch.clamp(precision, min=float(eps)))
                    else:
                        weights = torch.ones(basis.size(1), device=basis.device, dtype=basis.dtype)
                    basis = basis * weights.view(1, -1)
                vecs.append(basis)
        if not vecs:
            return None
        mat = torch.cat(vecs, dim=1)
        col_norm = mat.norm(p=2, dim=0)
        keep = col_norm > float(eps)
        if not bool(keep.any().item()):
            return None
        mat = mat[:, keep]
        try:
            u, _, _ = torch.linalg.svd(mat, full_matrices=False)
        except RuntimeError:
            u, _ = torch.linalg.qr(mat, mode="reduced")
        k = min(int(max_dim), int(u.size(1)))
        if k <= 0:
            return None
        return u[:, :k].contiguous()

    def _specific_lora_modules_for_proj(self, proj):
        modules = []
        for _, loras, _ in self._iter_specific_lora_modules_for_proj(proj):
            modules.append(loras)
        return modules

    def _iter_specific_lora_modules_for_proj(self, proj):
        branch_idx = {"q": 0, "k": 1, "v": 2}.get(str(proj), 0)
        attr = f"lora_{proj}"
        for layer_idx, block_idx in enumerate(getattr(self.image_encoder, "specific_pos", [])):
            block = self.image_encoder.blocks[int(block_idx)]
            attn = getattr(block, "attn", None)
            loras = None if attn is None else getattr(attn, attr, None)
            if loras is not None:
                yield layer_idx, loras, branch_idx

    def uses_absorption(self):
        return bool(getattr(self, "absorption_enabled", False))

    def _absorbed_lora_for_proj(self, layer_idx, proj):
        try:
            block_idx = getattr(self.image_encoder, "specific_pos", [])[int(layer_idx)]
            block = self.image_encoder.blocks[int(block_idx)]
            attn = getattr(block, "attn", None)
            return None if attn is None else getattr(attn, f"absorbed_{proj}", None)
        except Exception:
            return None

    @torch.no_grad()
    def _factorize_delta_to_lora(self, target, lora_module, active_rank=None):
        if lora_module is None:
            return 0
        B_weight = lora_module.lora_B.weight
        A_weight = lora_module.lora_A.weight
        rank = int(B_weight.size(1))
        active_rank = rank if active_rank is None else max(0, min(rank, int(active_rank)))
        B_next = torch.zeros_like(B_weight)
        A_next = torch.zeros_like(A_weight)
        if active_rank > 0 and float(target.norm().item()) > float(getattr(self, "absorption_eps", 1e-6)):
            try:
                U, S, Vh = torch.linalg.svd(target.float(), full_matrices=False)
            except RuntimeError:
                U, S, Vh = torch.linalg.svd(target.float().cpu(), full_matrices=False)
                U = U.to(device=target.device)
                S = S.to(device=target.device)
                Vh = Vh.to(device=target.device)
            keep = min(active_rank, int(S.numel()))
            if keep > 0:
                sqrt_s = torch.sqrt(torch.clamp(S[:keep], min=0.0))
                B_next[:, :keep] = (U[:, :keep] * sqrt_s.view(1, -1)).to(dtype=B_next.dtype)
                A_next[:keep, :] = (sqrt_s.view(-1, 1) * Vh[:keep, :]).to(dtype=A_next.dtype)
        B_weight.copy_(B_next)
        A_weight.copy_(A_next)
        for param in lora_module.parameters():
            param.requires_grad_(False)
        return int(active_rank)

    @torch.no_grad()
    def _compact_delta_norm_sq(self, left, right):
        if left is None or right is None or left.numel() == 0 or right.numel() == 0:
            return torch.tensor(0.0, device=self._device)
        gram_left = left.T @ left
        gram_right = right @ right.T
        return torch.clamp((gram_left * gram_right).sum(), min=0.0)

    @torch.no_grad()
    def _factorize_compact_delta_to_lora(self, left, right, lora_module, active_rank=None):
        if lora_module is None:
            return 0
        B_weight = lora_module.lora_B.weight
        A_weight = lora_module.lora_A.weight
        rank = int(B_weight.size(1))
        active_rank = rank if active_rank is None else max(0, min(rank, int(active_rank)))
        B_next = torch.zeros_like(B_weight)
        A_next = torch.zeros_like(A_weight)

        eps = float(getattr(self, "absorption_eps", 1e-6))
        if left is not None and right is not None and active_rank > 0:
            left = left.detach().float().to(device=B_weight.device)
            right = right.detach().float().to(device=B_weight.device)
            if left.numel() > 0 and right.numel() > 0:
                left_norm = left.norm(p=2, dim=0)
                right_norm = right.norm(p=2, dim=1)
                keep_cols = (left_norm > eps) & (right_norm > eps)
                if bool(keep_cols.any().item()):
                    left = left[:, keep_cols]
                    right = right[keep_cols, :]
                    try:
                        q_left, r_left = torch.linalg.qr(left, mode="reduced")
                        q_right, r_right = torch.linalg.qr(right.T, mode="reduced")
                        small = r_left @ r_right.T
                        u_small, s, vh_small = torch.linalg.svd(small, full_matrices=False)
                    except RuntimeError:
                        left_cpu = left.cpu()
                        right_cpu = right.cpu()
                        q_left, r_left = torch.linalg.qr(left_cpu, mode="reduced")
                        q_right, r_right = torch.linalg.qr(right_cpu.T, mode="reduced")
                        small = r_left @ r_right.T
                        u_small, s, vh_small = torch.linalg.svd(small, full_matrices=False)
                        q_left = q_left.to(device=B_weight.device)
                        q_right = q_right.to(device=B_weight.device)
                        u_small = u_small.to(device=B_weight.device)
                        s = s.to(device=B_weight.device)
                        vh_small = vh_small.to(device=B_weight.device)
                    active = s > eps
                    if bool(active.any().item()):
                        active_idx = torch.nonzero(active, as_tuple=False).flatten()
                        keep = min(active_rank, int(active_idx.numel()))
                        active_idx = active_idx[:keep]
                        sqrt_s = torch.sqrt(torch.clamp(s[active_idx], min=0.0))
                        u = q_left @ u_small[:, active_idx]
                        vh = vh_small[active_idx, :] @ q_right.T
                        B_next[:, :keep] = (u[:, :keep] * sqrt_s.view(1, -1)).to(dtype=B_next.dtype)
                        A_next[:keep, :] = (sqrt_s.view(-1, 1) * vh[:keep, :]).to(dtype=A_next.dtype)

        B_weight.copy_(B_next)
        A_weight.copy_(A_next)
        for param in lora_module.parameters():
            param.requires_grad_(False)
        return int(active_rank)

    @torch.no_grad()
    def _absorption_gamma(self, task_id, layer_idx, branch_idx):
        try:
            values = self.image_encoder._effective_block_weights(int(task_id)).detach()
            return float(values[int(layer_idx), int(branch_idx)].item())
        except Exception:
            return 1.0

    @torch.no_grad()
    def absorb_specific_mean(self, task_id=None):
        if not self.uses_absorption():
            return {"enabled": False}

        task_id = int(self._cur_task if task_id is None else task_id)
        seen_tasks = task_id + 1
        if seen_tasks < int(getattr(self, "absorption_min_tasks", 2)):
            return {
                "enabled": True,
                "skipped": True,
                "reason": "min_tasks",
                "seen_tasks": int(seen_tasks),
            }

        eps = float(getattr(self, "absorption_eps", 1e-6))
        residual_rank = int(getattr(self, "absorption_residual_rank", 0))
        branches = set(getattr(self, "absorption_branches", ("q", "v")))
        update_mode = str(getattr(self, "absorption_update_mode", "rewrite_all")).lower()
        no_rewrite_modes = {
            "mean_no_rewrite",
            "no_rewrite",
            "ema_no_rewrite",
            "mean_ema_no_rewrite",
            "current_ema_no_rewrite",
        }
        stats = []

        for proj in ["q", "k", "v"]:
            if proj not in branches:
                continue
            for layer_idx, modules, branch_idx in self._iter_specific_lora_modules_for_proj(proj):
                absorbed = self._absorbed_lora_for_proj(layer_idx, proj)
                if absorbed is None:
                    continue
                upto = min(seen_tasks, len(modules))
                if upto <= 0:
                    continue

                device = absorbed.lora_B.weight.device
                absorbed_B = absorbed.lora_B.weight.detach().float().to(device=device)
                absorbed_A = absorbed.lora_A.weight.detach().float().to(device=device)

                if update_mode in no_rewrite_modes:
                    if update_mode == "current_ema_no_rewrite":
                        source_tasks = [min(max(task_id, 0), upto - 1)]
                    else:
                        source_tasks = list(range(upto))

                    source_left_parts = []
                    source_right_parts = []
                    source_norms = []
                    for old_task in source_tasks:
                        module = modules[old_task]
                        B_old = module.lora_B.weight.detach().float().to(device=device)
                        A_old = module.lora_A.weight.detach().float().to(device=device)
                        gamma = float(self._absorption_gamma(old_task, layer_idx, branch_idx))
                        source_left_parts.append((gamma / float(len(source_tasks))) * B_old)
                        source_right_parts.append(A_old)
                        source_norms.append(self._compact_delta_norm_sq(gamma * B_old, A_old))

                    if not source_left_parts:
                        continue

                    source_left = torch.cat(source_left_parts, dim=1)
                    source_right = torch.cat(source_right_parts, dim=0)
                    source_norm_sq = self._compact_delta_norm_sq(source_left, source_right)
                    denom = torch.clamp(torch.stack(source_norms).mean(), min=eps)
                    shared_ratio = float((source_norm_sq / denom).item())

                    if update_mode in {
                        "ema_no_rewrite",
                        "mean_ema_no_rewrite",
                        "current_ema_no_rewrite",
                    }:
                        rho = max(0.0, min(1.0, float(getattr(self, "absorption_update_rho", 0.2))))
                        update_left = torch.cat(
                            [
                                (1.0 - rho) * absorbed_B,
                                rho * source_left,
                            ],
                            dim=1,
                        )
                        update_right = torch.cat([absorbed_A, source_right], dim=0)
                    else:
                        update_left = source_left
                        update_right = source_right

                    update_norm_sq = self._compact_delta_norm_sq(update_left, update_right)
                    self._factorize_compact_delta_to_lora(
                        update_left,
                        update_right,
                        absorbed,
                        active_rank=absorbed.lora_B.weight.size(1),
                    )

                    stats.append(
                        {
                            "proj": proj,
                            "layer_idx": int(layer_idx),
                            "seen_tasks": int(upto),
                            "mode": update_mode,
                            "rewrote_specific": False,
                            "shared_ratio": shared_ratio,
                            "absorbed_norm": float(torch.sqrt(update_norm_sq).item()),
                        }
                    )
                    continue

                specific_factors = []
                mean_left_parts = [absorbed_B]
                mean_right_parts = [absorbed_A]
                total_norms = []
                for old_task in range(upto):
                    module = modules[old_task]
                    B_old = module.lora_B.weight.detach().float().to(device=device)
                    A_old = module.lora_A.weight.detach().float().to(device=device)
                    gamma = self._absorption_gamma(old_task, layer_idx, branch_idx)
                    gamma = float(gamma)
                    specific_factors.append((module, B_old, A_old, gamma))
                    mean_left_parts.append((gamma / float(upto)) * B_old)
                    mean_right_parts.append(A_old)
                    total_left = torch.cat([absorbed_B, gamma * B_old], dim=1)
                    total_right = torch.cat([absorbed_A, A_old], dim=0)
                    total_norms.append(self._compact_delta_norm_sq(total_left, total_right))

                mean_left = torch.cat(mean_left_parts, dim=1)
                mean_right = torch.cat(mean_right_parts, dim=0)
                mean_norm_sq = self._compact_delta_norm_sq(mean_left, mean_right)
                denom = torch.clamp(torch.stack(total_norms).mean(), min=eps)
                shared_ratio = float((mean_norm_sq / denom).item())

                self._factorize_compact_delta_to_lora(
                    mean_left,
                    mean_right,
                    absorbed,
                    active_rank=absorbed.lora_B.weight.size(1),
                )

                for module, B_old, A_old, gamma in specific_factors:
                    if abs(gamma) <= eps:
                        residual_left = None
                        residual_right = None
                    else:
                        residual_left = torch.cat(
                            [
                                absorbed_B / gamma,
                                B_old,
                                -mean_left / gamma,
                            ],
                            dim=1,
                        )
                        residual_right = torch.cat([absorbed_A, A_old, mean_right], dim=0)
                    self._factorize_compact_delta_to_lora(
                        residual_left,
                        residual_right,
                        module,
                        active_rank=residual_rank,
                    )

                stats.append(
                    {
                        "proj": proj,
                        "layer_idx": int(layer_idx),
                        "seen_tasks": int(upto),
                        "mode": update_mode,
                        "rewrote_specific": True,
                        "shared_ratio": shared_ratio,
                        "absorbed_norm": float(torch.sqrt(mean_norm_sq).item()),
                    }
                )

        if not stats:
            return {"enabled": True, "updated": 0, "seen_tasks": int(seen_tasks)}
        return {
            "enabled": True,
            "updated": int(len(stats)),
            "seen_tasks": int(seen_tasks),
            "mode": update_mode,
            "rewrote_specific": bool(any(s.get("rewrote_specific", False) for s in stats)),
            "shared_ratio_mean": float(np.mean([s["shared_ratio"] for s in stats])),
            "absorbed_norm_mean": float(np.mean([s["absorbed_norm"] for s in stats])),
        }

    @torch.no_grad()
    def _fisher_b_orth_specific_gamma(self, old_task, layer_idx, branch_idx):
        if not bool(getattr(self, "fisher_b_orth_specific_gamma_weight", True)):
            return 1.0
        try:
            values = self.image_encoder._effective_block_weights(int(old_task)).detach()
            return float(values[int(layer_idx), int(branch_idx)].item())
        except Exception:
            return 1.0

    @torch.no_grad()
    def prepare_fisher_b_orth_basis(
        self,
        task_id,
        source="core",
        max_basis=32,
        eps=1e-8,
    ):
        source = str(source or "core").lower()
        max_basis = int(max_basis)
        eps = float(eps)
        self._fisher_b_orth_basis = {}
        self._fisher_b_orth_meta = {}
        if max_basis <= 0:
            return {}

        for proj in ["q", "k", "v"]:
            vecs = []
            specific_fisher_cols = 0
            if "core" in source:
                for module in self.shared_attn_modules:
                    for branch_name, branch in module.iter_named_shared_branches():
                        if branch_name != proj:
                            continue
                        basis = branch.core.lora_B.weight.detach().float()
                        precision = branch.precision.detach().float().to(basis.device)
                        if precision.numel() == basis.size(1) and float(precision.max().item()) > 0.0:
                            weights = torch.sqrt(torch.clamp(precision, min=eps))
                            basis = basis * weights.view(1, -1)
                        vecs.append(basis)

            if "specific" in source:
                for layer_idx, modules, branch_idx in self._iter_specific_lora_modules_for_proj(proj):
                    upto = min(int(task_id), len(modules))
                    for old_task in range(upto):
                        basis = modules[old_task].lora_B.weight.detach().float()
                        gamma = self._fisher_b_orth_specific_gamma(old_task, layer_idx, branch_idx)
                        basis = basis * float(gamma)
                        if bool(getattr(self, "fisher_b_orth_specific_fisher_weight", False)):
                            precision = self._fisher_b_orth_specific_precision_for(
                                proj,
                                layer_idx,
                                old_task,
                                basis.device,
                                basis.dtype,
                            )
                            if (
                                precision is not None
                                and precision.numel() == basis.size(1)
                                and float(precision.max().item()) > 0.0
                            ):
                                weights = torch.sqrt(torch.clamp(precision, min=0.0))
                                basis = basis * weights.view(1, -1)
                                specific_fisher_cols += int(basis.size(1))
                        vecs.append(basis)

            if not vecs:
                continue
            mat = torch.cat(vecs, dim=1)
            col_norm = mat.norm(p=2, dim=0)
            keep = col_norm > eps
            if not bool(keep.any().item()):
                continue
            mat = mat[:, keep]
            try:
                u, s, _ = torch.linalg.svd(mat, full_matrices=False)
                active = s > eps
                if bool(active.any().item()):
                    u = u[:, active]
            except RuntimeError:
                u, _ = torch.linalg.qr(mat, mode="reduced")
            k = min(max_basis, int(u.size(1)))
            if k <= 0:
                continue
            basis = u[:, :k].contiguous().to(self._device)
            self._fisher_b_orth_basis[proj] = basis
            self._fisher_b_orth_meta[proj] = {
                "basis_dim": int(k),
                "raw_cols": int(mat.size(1)),
                "specific_fisher_cols": int(specific_fisher_cols),
            }
        logging.info(
            "[cllora_hybrid][fborth] task=%d source=%s basis=%s",
            int(task_id),
            source,
            self._fisher_b_orth_meta,
        )
        return self._fisher_b_orth_meta

    def compute_fisher_b_orth_loss(self, task_id, normalize_b=True, eps=1e-8):
        if not self._fisher_b_orth_basis:
            return torch.tensor(0.0, device=self._device)

        adapter_id = self.active_adapter_id(int(task_id))
        total = None
        count = 0
        eps = float(eps)
        for proj, basis in self._fisher_b_orth_basis.items():
            basis = basis.to(self._device)
            for _, modules, _ in self._iter_specific_lora_modules_for_proj(proj):
                if adapter_id < 0 or adapter_id >= len(modules):
                    continue
                weight = modules[adapter_id].lora_B.weight
                if not getattr(weight, "requires_grad", False):
                    continue
                weight_f = weight.float()
                if bool(normalize_b):
                    denom = torch.clamp(weight_f.norm(p=2, dim=0, keepdim=True), min=eps)
                    weight_f = weight_f / denom
                proj_weight = basis.T @ weight_f
                loss = proj_weight.pow(2).mean()
                total = loss if total is None else total + loss
                count += 1
        if total is None:
            return torch.tensor(0.0, device=self._device)
        return total / max(1, count)

    @torch.no_grad()
    def merge_shared_new_into_core(
        self,
        variant="closed",
        damping=1e-3,
        rho=0.9,
        merge_weight=None,
        task_index=None,
        update_precision=True,
        reset_new=True,
    ):
        stats = []
        for module in self.shared_attn_modules:
            stats.append(
                module.merge_shared_new_into_core(
                    variant=variant,
                    damping=damping,
                    rho=rho,
                    merge_weight=merge_weight,
                    task_index=task_index,
                    update_precision=update_precision,
                    reset_new=reset_new,
                )
            )
        return stats

    @torch.no_grad()
    def backup_shared_state(self):
        return [copy.deepcopy(module.state_dict()) for module in self.shared_attn_modules]

    @torch.no_grad()
    def restore_shared_state(self, states):
        for module, state in zip(self.shared_attn_modules, states):
            module.load_state_dict(state)

    @torch.no_grad()
    def backup_router_state(self):
        router_bank = {
            int(task_id): {
                key: value.clone() if torch.is_tensor(value) else copy.deepcopy(value)
                for key, value in desc.items()
            }
            for task_id, desc in self.router_bank.items()
        }
        shared_router_bank = {
            int(task_id): {
                key: value.clone() if torch.is_tensor(value) else copy.deepcopy(value)
                for key, value in desc.items()
            }
            for task_id, desc in self.shared_router_bank.items()
        }
        shared_fc_state = copy.deepcopy(self.shared_fc.state_dict()) if self.shared_fc is not None else None
        router_student_state = (
            copy.deepcopy(self.router_student.state_dict()) if self.router_student is not None else None
        )
        feature_replay_router_bank = {
            int(cls): {
                key: value.clone() if torch.is_tensor(value) else copy.deepcopy(value)
                for key, value in desc.items()
            }
            for cls, desc in self.feature_replay_router_bank.items()
        }
        feature_replay_router_state = (
            copy.deepcopy(self.feature_replay_router.state_dict())
            if self.feature_replay_router is not None
            else None
        )
        return {
            "router_bank": router_bank,
            "shared_router_bank": shared_router_bank,
            "shared_fc_state": shared_fc_state,
            "router_student_state": router_student_state,
            "router_student_steps": int(self.router_student_steps),
            "feature_replay_router_bank": feature_replay_router_bank,
            "feature_replay_router_state": feature_replay_router_state,
            "feature_replay_router_steps": int(self.feature_replay_router_steps),
        }

    @torch.no_grad()
    def restore_router_state(self, state):
        self.router_bank = {
            int(task_id): {
                key: value.clone() if torch.is_tensor(value) else copy.deepcopy(value)
                for key, value in desc.items()
            }
            for task_id, desc in state["router_bank"].items()
        }
        self.shared_router_bank = {
            int(task_id): {
                key: value.clone() if torch.is_tensor(value) else copy.deepcopy(value)
                for key, value in desc.items()
            }
            for task_id, desc in state.get("shared_router_bank", {}).items()
        }
        if self.shared_fc is not None and state["shared_fc_state"] is not None:
            self.shared_fc.load_state_dict(state["shared_fc_state"])
        if self.router_student is not None and state.get("router_student_state", None) is not None:
            self.router_student.load_state_dict(state["router_student_state"])
        self.router_student_steps = int(state.get("router_student_steps", self.router_student_steps))
        self.feature_replay_router_bank = {
            int(cls): {
                key: value.clone() if torch.is_tensor(value) else copy.deepcopy(value)
                for key, value in desc.items()
            }
            for cls, desc in state.get("feature_replay_router_bank", {}).items()
        }
        if self.feature_replay_router is not None and state.get("feature_replay_router_state", None) is not None:
            self.feature_replay_router.load_state_dict(state["feature_replay_router_state"])
        self.feature_replay_router_steps = int(
            state.get("feature_replay_router_steps", self.feature_replay_router_steps)
        )
