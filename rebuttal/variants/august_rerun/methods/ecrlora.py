import copy
import json
import logging
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from methods.base import BaseLearner
from models.intrinsic_lora_keys import (
    activation_row_basis,
    historical_key_bases,
    intrinsic_key_classification_loss,
    key_subspace_orthogonality_loss,
    lifetime_future_negative_margin_loss,
    normalized_key_response,
    normalized_operator_response,
    principal_activation_rows,
)
from models.carm_activation_protection import (
    energy_separated_activation_rows,
    project_rows_to_complement,
    relative_overlap,
)
from models.net_ecrlora import ECRLoRANet
from models.core_functional_trust import CoreFunctionalTrustSGD
from utils.toolkit import tensor2numpy


class _OptimizerBundle:
    """Expose two optimizers through the small interface used by the trainer.

    Online affine-head experiments keep ECR's SGD update for LoRA/block
    weights and use Adam only for the current task head.  A bundle avoids
    changing the shared training loop or stepping either parameter twice.
    """

    def __init__(self, *optimizers):
        self.optimizers = tuple(optimizer for optimizer in optimizers if optimizer is not None)
        if not self.optimizers:
            raise ValueError("optimizer bundle cannot be empty")
        self.param_groups = [
            group
            for optimizer in self.optimizers
            for group in optimizer.param_groups
        ]

    def zero_grad(self, set_to_none=True):
        for optimizer in self.optimizers:
            optimizer.zero_grad(set_to_none=set_to_none)

    def step(self):
        for optimizer in self.optimizers:
            optimizer.step()


class _SchedulerBundle:
    def __init__(self, *schedulers):
        self.schedulers = tuple(scheduler for scheduler in schedulers if scheduler is not None)

    def step(self):
        for scheduler in self.schedulers:
            scheduler.step()


def _fisher_importance_loss(logits, targets, logit_reversal=False):
    """Cross-entropy used only to estimate task-boundary Fisher precision.

    EWC-DR observes that a well-classified sample produces nearly vanishing
    gradients under ordinary cross-entropy.  Reversing the logits for the
    Fisher-only backward pass keeps the ground-truth gradient informative.
    The deployed model logits and all ordinary training losses are unchanged.
    """

    fisher_logits = -logits if bool(logit_reversal) else logits
    return F.cross_entropy(fisher_logits, targets)


def _incremental_task_class_range(task_id, init_cls, increment):
    """Return the half-open class range for an incremental task.

    Some protocols (for example OmniBenchmark-1K B100/Inc6) use a large
    initial task followed by smaller equal increments.  Treating every task as
    ``increment`` classes silently shifts every task boundary after task zero.
    """

    task_id = int(task_id)
    init_cls = int(init_cls)
    increment = int(increment)
    if task_id < 0:
        raise ValueError("task_id must be non-negative")
    if init_cls <= 0 or increment <= 0:
        raise ValueError("init_cls and increment must be positive")
    if task_id == 0:
        return 0, init_cls
    start = init_cls + (task_id - 1) * increment
    return start, start + increment


def _incremental_task_ids(class_ids, init_cls, increment):
    """Map global class IDs to task IDs for equal or unequal first tasks."""

    if not torch.is_tensor(class_ids):
        class_ids = torch.as_tensor(class_ids)
    if bool((class_ids < 0).any()):
        raise ValueError("class_ids must be non-negative")
    init_cls = int(init_cls)
    increment = int(increment)
    if init_cls <= 0 or increment <= 0:
        raise ValueError("init_cls and increment must be positive")

    task_ids = torch.zeros_like(class_ids, dtype=torch.long)
    later = class_ids >= init_cls
    task_ids[later] = 1 + torch.div(
        class_ids[later] - init_cls,
        increment,
        rounding_mode="floor",
    ).long()
    return task_ids


def _task_aware_predictions(outputs, true_task_ids, init_cls, increment):
    """Predict inside each sample's true task without equal-size assumptions."""

    if outputs.ndim != 2:
        raise ValueError("outputs must be a [batch, classes] tensor")
    true_task_ids = torch.as_tensor(
        true_task_ids,
        device=outputs.device,
        dtype=torch.long,
    ).view(-1)
    if int(true_task_ids.numel()) != int(outputs.size(0)):
        raise ValueError("true_task_ids must contain one task ID per sample")

    predictions = torch.empty_like(true_task_ids)
    for task_id in true_task_ids.unique(sorted=True).tolist():
        start, end = _incremental_task_class_range(
            task_id,
            init_cls,
            increment,
        )
        if end > int(outputs.size(1)):
            raise ValueError(
                f"task {task_id} requires logits [{start}:{end}], but only "
                f"{outputs.size(1)} classes are available"
            )
        rows = true_task_ids == int(task_id)
        predictions[rows] = outputs[rows, start:end].argmax(dim=1) + start
    return predictions


def _incremental_grouped_accuracy(
    y_pred,
    y_true,
    known_classes,
    init_cls,
    increment,
):
    """Grouped accuracy with correct boundaries for B0 and Bx protocols."""

    y_pred = np.asarray(y_pred).reshape(-1)
    y_true = np.asarray(y_true).reshape(-1)
    if len(y_pred) != len(y_true):
        raise ValueError("Data length error")
    if len(y_true) == 0:
        raise ValueError("Cannot evaluate an empty prediction set")

    grouped = {
        "total": np.around(
            (y_pred == y_true).sum() * 100.0 / len(y_true),
            decimals=2,
        )
    }
    max_class = int(np.max(y_true))
    task_id = 0
    while True:
        start, end = _incremental_task_class_range(
            task_id,
            init_cls,
            increment,
        )
        if start > max_class:
            break
        rows = np.where((y_true >= start) & (y_true < end))[0]
        if len(rows) > 0:
            label = "{}-{}".format(
                str(start).rjust(2, "0"),
                str(end - 1).rjust(2, "0"),
            )
            grouped[label] = np.around(
                (y_pred[rows] == y_true[rows]).sum() * 100.0 / len(rows),
                decimals=2,
            )
        task_id += 1

    old_rows = np.where(y_true < int(known_classes))[0]
    grouped["old"] = (
        0
        if len(old_rows) == 0
        else np.around(
            (y_pred[old_rows] == y_true[old_rows]).sum()
            * 100.0
            / len(old_rows),
            decimals=2,
        )
    )
    new_rows = np.where(y_true >= int(known_classes))[0]
    grouped["new"] = (
        0
        if len(new_rows) == 0
        else np.around(
            (y_pred[new_rows] == y_true[new_rows]).sum()
            * 100.0
            / len(new_rows),
            decimals=2,
        )
    )
    return grouped


def _block_weight_orthogonality_loss(previous, current, epsilon=1e-8):
    loss = 0.0
    current_norm = torch.norm(current.flatten())
    current_normalized = current.flatten() / (current_norm + epsilon)

    for weights in previous:
        previous_norm = torch.norm(weights.flatten())
        previous_normalized = weights.flatten() / (previous_norm + epsilon)
        loss += torch.abs(torch.sum(previous_normalized * current_normalized))

    if len(previous) > 0:
        loss /= len(previous)
    return loss


class ECRLoRA(BaseLearner):
    """ECR-LoRA continual learner."""

    def __init__(self, args):
        super().__init__(args)
        self.topk = 1
        self.network = ECRLoRANet(args)
        self.msa = args["msa"]
        self.online_affine_head_enabled = bool(
            args.get("online_affine_head_enabled", False)
        )
        self.online_affine_head_lr = float(
            args.get("online_affine_head_lr", 5.0e-3)
        )
        self.online_affine_head_weight_decay = float(
            args.get("online_affine_head_weight_decay", 0.0)
        )
        if self.online_affine_head_lr <= 0.0:
            raise ValueError("online affine head learning rate must be positive")
        if self.online_affine_head_weight_decay < 0.0:
            raise ValueError("online affine head weight decay must be non-negative")
        self.task_end_affine_head_enabled = bool(
            args.get("task_end_affine_head_enabled", False)
        )
        self.task_end_affine_head_lr = float(
            args.get("task_end_affine_head_lr", 5.0e-3)
        )
        self.task_end_affine_head_weight_decay = float(
            args.get("task_end_affine_head_weight_decay", 0.0)
        )
        self.task_end_affine_head_epochs = int(
            args.get("task_end_affine_head_epochs", 10)
        )
        self.task_end_affine_head_batch_size = int(
            args.get("task_end_affine_head_batch_size", 128)
        )
        self.task_end_affine_head_init_seed = int(
            args.get("task_end_affine_head_init_seed", 270923)
        )
        if self.online_affine_head_enabled and self.task_end_affine_head_enabled:
            raise ValueError(
                "online affine and task-end affine classifiers are mutually exclusive"
            )
        if self.task_end_affine_head_lr <= 0.0:
            raise ValueError("task-end affine head learning rate must be positive")
        if self.task_end_affine_head_weight_decay < 0.0:
            raise ValueError("task-end affine weight decay must be non-negative")
        if self.task_end_affine_head_epochs <= 0:
            raise ValueError("task-end affine epochs must be positive")
        if self.task_end_affine_head_batch_size <= 0:
            raise ValueError("task-end affine batch size must be positive")
        self.core_functional_trust = bool(
            args.get("core_functional_trust", False)
        )
        self.core_functional_trust_ratio = float(
            args.get("core_functional_trust_ratio", 0.25)
        )
        if not 0.0 < self.core_functional_trust_ratio <= 1.0:
            raise ValueError("core_functional_trust_ratio must be in (0, 1]")
        if self.core_functional_trust:
            if self.online_affine_head_enabled:
                raise ValueError(
                    "online affine head and CoreTrust optimizer bundles are not combined"
                )
            if str(args.get("optimizer", "")).lower() != "sgd":
                raise ValueError("CoreTrust currently requires matched SGD")
            if not bool(args.get("seed_A_from_core", True)):
                raise ValueError("CoreTrust requires seed_A_from_core=true")
            if not bool(args.get("freeze_A_new", True)):
                raise ValueError("CoreTrust requires freeze_A_new=true")
            for attention in self.network.shared_attn_modules:
                for branch in attention.iter_shared_branches():
                    branch.enable_functional_trust()
        self._core_trust_task_diagnostics = {}
        self.carm_activation_protection = bool(
            args.get("carm_activation_protection", False)
        )
        self.sier_enabled = bool(args.get("sier_enabled", False))
        self.sier_candidate_rank = int(args.get("sier_candidate_rank", 40))
        self.sier_ridge = float(args.get("sier_ridge", 0.05))
        self.sier_max_batches = int(args.get("sier_max_batches", 0))
        self.carm_activation_token_mode = str(
            args.get("carm_activation_token_mode", "cls_mean")
        ).lower().replace("-", "_")

        self.seed_A_from_core = bool(args.get("seed_A_from_core", True))
        self.freeze_A_new = bool(args.get("freeze_A_new", True))
        self.freeze_A_new_task0 = bool(args.get("freeze_A_new_task0", self.freeze_A_new))
        self.freeze_A_specific = bool(args.get("freeze_A_specific", False))
        if self.sier_enabled and not self.freeze_A_specific:
            raise ValueError("SIER requires freeze_A_specific=true")
        if self.sier_enabled and self.carm_activation_protection:
            raise ValueError("SIER and strict CARM activation protection are mutually exclusive")
        self.shared_new_freeze_layers = self._parse_int_set(args.get("shared_new_freeze_layers", []))
        self.shared_new_freeze_layers_after_task0 = bool(
            args.get("shared_new_freeze_layers_after_task0", False)
        )

        self.sar_lambda = float(args.get("sar_lambda", 0.0))
        self.sar_warmup = int(args.get("sar_warmup", 0))

        self.fisher_damping = float(args.get("fisher_damping", 1e-3))
        self.fisher_precision_rho = float(args.get("fisher_precision_rho", 0.90))
        self.fisher_batches = int(args.get("fisher_batches", 4))
        # Opt-in EWC Done Right importance estimation.  This affects only the
        # Fisher backward pass used by Core consolidation; false is bitwise
        # equivalent to the original ECR-LoRA behavior.
        self.fisher_logit_reversal = bool(
            args.get("fisher_logit_reversal", False)
        )
        self.activation_energy_batches = int(args.get("activation_energy_batches", 0))
        self.core_merge_energy_gamma = float(args.get("core_merge_energy_gamma", 1.0))
        self.evaluate_merged = bool(args.get("evaluate_merged", True))
        self.feature_drift_audit = bool(args.get("feature_drift_audit", False))
        self.feature_drift_max_samples = max(
            1, int(args.get("feature_drift_max_samples", 128))
        )
        self.router_diagnostics_enabled = bool(
            args.get("router_diagnostics_enabled", False)
        )
        # Optional Sparse Fisher Core Consolidation.  This changes only the
        # task-boundary merge; false preserves the original ECR-LoRA path.
        self.core_merge_sparse_parameter_budget = bool(
            args.get("core_merge_sparse_parameter_budget", False)
        )
        self.core_merge_sparse_selection = str(
            args.get("core_merge_sparse_selection", "magnitude")
        ).lower().replace("-", "_")
        if self.core_merge_sparse_selection not in {"magnitude", "rank_fisher"}:
            raise ValueError(
                "core_merge_sparse_selection must be magnitude or rank_fisher"
            )
        self.core_merge_mode = str(
            args.get("core_merge_mode", "svd_scalar")
        ).lower().replace("-", "_")
        if self.core_merge_mode not in {
            "svd_scalar",
            "basis_scalar",
            "basis_rank_fisher",
            "basis_energy",
        }:
            raise ValueError(
                "core_merge_mode must be svd_scalar, basis_scalar, "
                "basis_rank_fisher, or basis_energy"
            )
        self._activation_energy_ready = False

        self.disable_learned_block_weight = bool(args.get("disable_learned_block_weight", False))
        self.freeze_block_weight = bool(args.get("freeze_block_weight", False))
        self.block_weight_clamp_min = self._maybe_float(args.get("block_weight_clamp_min", None))
        self.block_weight_clamp_max = self._maybe_float(args.get("block_weight_clamp_max", None))
        self.block_weight_orth_lambda = float(args.get("block_weight_orth_lambda", 0.0))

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

        # Optional Bounded Cross-Residual Classification (BCRC).  This is a
        # replacement for the task-local Residual CE, not another auxiliary
        # loss.  On current-task images, the current Residual competes against
        # a small batch-shared set of historical Residuals selected by the
        # already-available causal OAS descriptor.  Historical paths are
        # detached: BCRC teaches the current Residual to be comparable without
        # corrupting frozen experts or encouraging the evolving Core to make
        # historical paths fail.  All defaults preserve the original trainer.
        self.bounded_candidate_global_ce = bool(
            args.get("bounded_candidate_global_ce", False)
        )
        self.bounded_candidate_train_k = max(
            1, int(args.get("bounded_candidate_train_k", 8))
        )
        self.bounded_candidate_temperature = float(
            args.get("bounded_candidate_temperature", 0.1)
        )
        self.bounded_candidate_core_weighting = bool(
            args.get("bounded_candidate_core_weighting", False)
        )
        self.bounded_candidate_core_weight_floor = float(
            args.get("bounded_candidate_core_weight_floor", 0.5)
        )
        self.bounded_candidate_core_weight_mode = str(
            args.get("bounded_candidate_core_weight_mode", "wrong")
        ).lower().replace("-", "_")
        if self.bounded_candidate_temperature <= 0.0:
            raise ValueError("bounded_candidate_temperature must be positive")
        if not 0.0 <= self.bounded_candidate_core_weight_floor <= 1.0:
            raise ValueError(
                "bounded_candidate_core_weight_floor must be in [0, 1]"
            )
        if self.bounded_candidate_core_weight_mode not in {
            "wrong",
            "true_prob",
            "entropy",
            "margin",
        }:
            raise ValueError(
                "bounded_candidate_core_weight_mode must be wrong, "
                "true_prob, entropy, or margin"
            )
        self.terminal_router_lambda = float(
            args.get("terminal_router_lambda", 0.0)
        )
        self.terminal_interface_distill_lambda = float(
            args.get("terminal_interface_distill_lambda", 0.0)
        )
        self.terminal_interface_distill_warmup_ratio = float(
            args.get("terminal_interface_distill_warmup_ratio", 0.2)
        )
        self.hierarchical_cp_lambda = float(
            args.get("hierarchical_cp_lambda", 1.0)
        )
        if self.hierarchical_cp_lambda < 0.0:
            raise ValueError("hierarchical_cp_lambda must be non-negative")

        # Optional Residual-to-Core Routing Distillation (RCRD).  The current
        # task residual is a detached teacher for a core-only student.  This
        # does not add an inference module: it only asks the evolving core to
        # absorb task-local semantic structure that can later serve as cheap
        # residual-routing evidence.  Zero keeps the original training graph.
        self.core_residual_distill_lambda = float(
            args.get("core_residual_distill_lambda", 0.0)
        )
        self.core_residual_distill_warmup_ratio = float(
            args.get("core_residual_distill_warmup_ratio", 0.2)
        )
        self.core_residual_distill_feature_ratio = float(
            args.get("core_residual_distill_feature_ratio", 0.5)
        )
        if not 0.0 <= self.core_residual_distill_feature_ratio <= 1.0:
            raise ValueError(
                "core_residual_distill_feature_ratio must lie in [0, 1]"
            )

        # Optional Prototype-Anchored Inter-Task Core Separation (PAICS).
        # Historical diagonal classifier prototypes are frozen negative
        # anchors for current core-only features.  Current proxy weights are
        # detached in this auxiliary loss, so it cannot be satisfied merely by
        # moving the classifier instead of improving the evolving core.
        self.core_history_contrast_lambda = float(
            args.get("core_history_contrast_lambda", 0.0)
        )
        self.core_history_contrast_warmup_ratio = float(
            args.get("core_history_contrast_warmup_ratio", 0.2)
        )
        self.core_history_contrast_temperature = float(
            args.get("core_history_contrast_temperature", 0.1)
        )
        if self.core_history_contrast_temperature <= 0.0:
            raise ValueError("core_history_contrast_temperature must be positive")

        # Optional OAS-Anchored Route-Aware Consolidation (ORAC).  Unlike
        # PAICS, whose historical anchors are residual-conditioned classifier
        # weights, ORAC uses the exact mean-transported descriptor bank that
        # drives the deployed OAS shortlist.  The current Core candidate is
        # trained to keep its class-positive direction above historical OAS
        # anchors before that candidate is Fisher-consolidated.  The default
        # remains the original task-centroid pilot; class-mean and
        # covariance-aware discriminant anchors are opt-in fallback probes.
        self.core_route_margin_lambda = float(
            args.get("core_route_margin_lambda", 0.0)
        )
        self.core_route_margin_warmup_ratio = float(
            args.get("core_route_margin_warmup_ratio", 0.2)
        )
        self.core_route_margin_temperature = float(
            args.get("core_route_margin_temperature", 0.1)
        )
        self.core_route_margin = float(args.get("core_route_margin", 0.1))
        self.core_route_margin_anchor_mode = str(
            args.get("core_route_margin_anchor_mode", "task_centroid")
        ).lower()
        if self.core_route_margin_temperature <= 0.0:
            raise ValueError("core_route_margin_temperature must be positive")
        if self.core_route_margin < 0.0:
            raise ValueError("core_route_margin must be non-negative")
        if self.core_route_margin_anchor_mode not in {
            "task_centroid",
            "class_mean",
            "precision_class",
        }:
            raise ValueError(
                "core_route_margin_anchor_mode must be task_centroid, "
                "class_mean, or precision_class"
            )

        # Optional Self-Indexing Residual LoRA (SIR-LoRA).  ``lora_a`` uses a
        # fixed prefix of the functional rank; ``shadow`` uses append-only
        # silent keys that never enter the Transformer forward.  All defaults
        # preserve the original training path.
        self.intrinsic_key_routing_lambda = float(
            args.get("intrinsic_key_routing_lambda", 0.0)
        )
        self.intrinsic_key_orth_lambda = float(
            args.get("intrinsic_key_orth_lambda", 0.0)
        )
        self.intrinsic_key_warmup_ratio = float(
            args.get("intrinsic_key_warmup_ratio", 0.2)
        )
        self.intrinsic_key_rank = int(args.get("intrinsic_key_rank", 2))
        self.intrinsic_key_temperature = float(
            args.get("intrinsic_key_temperature", 1.0e-3)
        )
        self.intrinsic_key_token_mode = str(
            args.get("intrinsic_key_token_mode", "all")
        ).lower()
        self.intrinsic_key_score_mode = str(
            args.get("intrinsic_key_score_mode", "a_subspace")
        ).lower().replace("-", "_")
        self.intrinsic_key_storage = str(
            args.get("intrinsic_key_storage", "lora_a")
        ).lower().replace("-", "_")
        self.intrinsic_key_hard_project = bool(
            args.get("intrinsic_key_hard_project", False)
        )
        self.intrinsic_key_projection_basis = str(
            args.get("intrinsic_key_projection_basis", "key")
        ).lower().replace("-", "_")
        self.intrinsic_activation_basis_rank = int(
            args.get("intrinsic_activation_basis_rank", self.intrinsic_key_rank)
        )
        projection_value = args.get("intrinsic_key_projections", ["q", "v"])
        if isinstance(projection_value, str):
            projection_value = projection_value.replace(";", ",").split(",")
        self.intrinsic_key_projections = tuple(
            str(item).strip().lower() for item in projection_value if str(item).strip()
        )
        self.intrinsic_key_update_core = bool(
            args.get("intrinsic_key_update_core", False)
        )
        self.intrinsic_key_basis_tolerance = float(
            args.get("intrinsic_key_basis_tolerance", 1.0e-5)
        )
        # Forward-Compatible Residual Indexing (FCRI). Current-task routing is
        # causally one-sided: a future key never sees old inputs and can later
        # steal them. FCRI stores only fixed-rank split-activation descriptors
        # and constrains every newly appended silent key on historical geometry.
        self.intrinsic_key_lifetime_lambda = float(
            args.get("intrinsic_key_lifetime_lambda", 0.0)
        )
        self.intrinsic_key_lifetime_warmup_ratio = float(
            args.get(
                "intrinsic_key_lifetime_warmup_ratio",
                self.intrinsic_key_warmup_ratio,
            )
        )
        self.intrinsic_key_lifetime_margin = float(
            args.get("intrinsic_key_lifetime_margin", 0.02)
        )
        if self.intrinsic_key_rank <= 0:
            raise ValueError("intrinsic_key_rank must be positive")
        if self.intrinsic_key_temperature <= 0.0:
            raise ValueError("intrinsic_key_temperature must be positive")
        if not self.intrinsic_key_projections:
            raise ValueError("intrinsic_key_projections cannot be empty")
        if self.intrinsic_key_score_mode not in {"a_subspace", "ba_operator"}:
            raise ValueError(
                "intrinsic_key_score_mode must be a_subspace or ba_operator"
            )
        if self.intrinsic_key_storage not in {"lora_a", "shadow"}:
            raise ValueError("intrinsic_key_storage must be lora_a or shadow")
        if self.intrinsic_key_projection_basis not in {"key", "activation"}:
            raise ValueError("intrinsic_key_projection_basis must be key or activation")
        if self.intrinsic_activation_basis_rank <= 0:
            raise ValueError("intrinsic_activation_basis_rank must be positive")
        if self.intrinsic_key_lifetime_lambda < 0.0:
            raise ValueError("intrinsic_key_lifetime_lambda must be non-negative")
        if self.intrinsic_key_lifetime_margin < 0.0:
            raise ValueError("intrinsic_key_lifetime_margin must be non-negative")
        if (
            self.intrinsic_key_lifetime_lambda > 0.0
            and self.intrinsic_key_storage != "shadow"
        ):
            raise ValueError("lifetime-compatible indexing requires silent shadow keys")
        if self.intrinsic_key_hard_project and self.intrinsic_key_storage != "shadow":
            raise ValueError(
                "hard intrinsic-key projection is supported only for silent shadow keys"
            )
        if (
            self.intrinsic_key_projection_basis == "activation"
            and not self.intrinsic_key_hard_project
        ):
            raise ValueError("activation projection basis requires hard projection")
        if (
            self.intrinsic_key_storage == "shadow"
            and self.intrinsic_key_score_mode == "ba_operator"
        ):
            raise ValueError("shadow intrinsic keys support only a_subspace scores")
        if (
            self.intrinsic_key_routing_lambda > 0.0
            or self.intrinsic_key_orth_lambda > 0.0
        ) and self.freeze_A_specific and self.intrinsic_key_storage == "lora_a":
            raise ValueError("intrinsic key training requires trainable specific LoRA-A")
        self._intrinsic_key_bases = tuple()

        self._precision_ready = False

        # Optional training-time historical LoRA recycling.  ``none`` is the
        # original ECR-LoRA behavior and remains the default.
        self.recycle_mode = str(args.get("historical_lora_recycle_mode", "none")).lower()
        self.recycle_topk = int(args.get("historical_lora_recycle_topk", 4))
        self.recycle_temperature = float(args.get("historical_lora_recycle_temperature", 0.05))
        self.recycle_scale = float(args.get("historical_lora_recycle_scale", 0.5))
        self.recycle_fit_fraction = float(args.get("historical_lora_recycle_fit_fraction", 0.6))
        self.recycle_max_batches = int(args.get("historical_lora_recycle_max_batches", 0))
        self.recycle_min_normalized_score = self._maybe_float(
            args.get("historical_lora_reuse_min_normalized_score", None)
        )
        self.recycle_tail_init = str(
            args.get("historical_lora_tail_init", "fresh")
        ).lower()
        if self.recycle_tail_init not in {"fresh", "copy_selected"}:
            raise ValueError(
                "historical_lora_tail_init must be 'fresh' or 'copy_selected'"
            )
        self.recycle_max_tasks_per_trunk = max(
            0, int(args.get("historical_lora_max_tasks_per_trunk", 0))
        )
        self.freeze_shared_on_reuse = bool(
            args.get("historical_lora_freeze_shared_on_reuse", False)
        )
        self.recycle_history = []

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

    @staticmethod
    def _normalize_transfer_score(score, class_count):
        """Normalize prototype accuracy above chance across task granularity."""
        class_count = max(2, int(class_count))
        chance = 1.0 / float(class_count)
        return float(np.clip((float(score) - chance) / (1.0 - chance), 0.0, 1.0))

    @classmethod
    def _admit_historical_reuse(cls, score, class_count, minimum):
        if minimum is None:
            return True
        return cls._normalize_transfer_score(score, class_count) >= float(minimum)

    @staticmethod
    def _is_current_block_weight_parameter(name, task_id):
        return str(name).endswith("block_weights.{}".format(int(task_id)))

    @staticmethod
    def _capacity_eligible_history(scores, task_route_ids, max_tasks_per_trunk):
        """Return score-sorted logical tasks whose physical trunk has capacity."""
        scores = [float(value) for value in scores]
        task_route_ids = [int(value) for value in task_route_ids]
        maximum = int(max_tasks_per_trunk)
        occupancy = {}
        for route_id in task_route_ids:
            occupancy[route_id] = occupancy.get(route_id, 0) + 1
        order = sorted(range(len(scores)), key=lambda task_id: (-scores[task_id], task_id))
        if maximum <= 0:
            return order, occupancy
        eligible = [
            task_id
            for task_id in order
            if occupancy[task_route_ids[task_id]] < maximum
        ]
        return eligible, occupancy

    def _active_network(self):
        return self.network.module if isinstance(self.network, nn.DataParallel) else self.network

    def _iter_core_trust_branches(self):
        network = self._active_network()
        for attention in network.shared_attn_modules:
            for _, branch in attention.iter_named_shared_branches():
                yield branch

    def build_optimizer(self, parameters):
        if self.online_affine_head_enabled:
            trainable = [
                parameter for parameter in parameters if parameter.requires_grad
            ]
            if not trainable:
                raise ValueError("No trainable parameters found!")
            network = self._active_network()
            head_parameters = [
                parameter
                for parameter in network.current_online_affine_head().parameters()
                if parameter.requires_grad
            ]
            head_ids = {id(parameter) for parameter in head_parameters}
            body_parameters = [
                parameter for parameter in trainable if id(parameter) not in head_ids
            ]
            if len(head_parameters) != 2:
                raise RuntimeError("online affine head must expose weight and bias")
            if not body_parameters:
                raise RuntimeError("online affine experiment has no ECR body parameters")

            # Preserve the original ECR optimizer and scheduler for LoRA,
            # learned block weights, and all other trainable body parameters.
            body_optimizer, body_scheduler = super().build_optimizer(body_parameters)
            # The affine head uses the low-rank-cl EWC classifier optimizer,
            # stretched over ECR's full epoch horizon so it tracks the jointly
            # evolving feature space through the final epoch.
            head_optimizer = torch.optim.Adam(
                head_parameters,
                lr=self.online_affine_head_lr,
                weight_decay=self.online_affine_head_weight_decay,
                betas=(0.9, 0.999),
            )
            head_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                head_optimizer,
                T_max=self.epochs,
                eta_min=0,
            )
            logging.info(
                "[ecrlora][online-affine] task=%d body=%s lr=%.6g wd=%.6g "
                "head=adam lr=%.6g wd=%.6g epochs=%d",
                self.cur_task,
                self.optimizer,
                self.lrate,
                self.weight_decay,
                self.online_affine_head_lr,
                self.online_affine_head_weight_decay,
                self.epochs,
            )
            return (
                _OptimizerBundle(body_optimizer, head_optimizer),
                _SchedulerBundle(body_scheduler, head_scheduler),
            )
        if not self.core_functional_trust:
            return super().build_optimizer(parameters)
        trainable = [parameter for parameter in parameters if parameter.requires_grad]
        if not trainable:
            raise ValueError("No trainable parameters found!")
        constraint_map = {}
        for branch_index, branch in enumerate(self._iter_core_trust_branches()):
            parameter = branch.new.lora_B.weight
            if parameter.requires_grad:
                constraint_map[id(parameter)] = (
                    branch.functional_history_metric(),
                    branch_index,
                )
        optimizer = CoreFunctionalTrustSGD(
            trainable,
            lr=self.lrate,
            momentum=0.9,
            weight_decay=self.weight_decay,
            constraint_map=constraint_map,
            drift_budget_ratio=self.core_functional_trust_ratio,
        )
        if self.scheduler == "constant":
            scheduler = None
        elif self.scheduler == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=self.epochs, eta_min=0
            )
        elif self.scheduler == "steplr":
            scheduler = torch.optim.lr_scheduler.MultiStepLR(
                optimizer, milestones=self.milestone, gamma=self.lrate_decay
            )
        else:
            raise ValueError("Unknown scheduler: {}".format(self.scheduler))
        return optimizer, scheduler

    def _record_core_trust_diagnostics(self, optimizer):
        if not self.core_functional_trust or not hasattr(
            optimizer, "consume_diagnostics"
        ):
            return
        for branch, rows in optimizer.consume_diagnostics().items():
            aggregate = self._core_trust_task_diagnostics.setdefault(
                int(branch),
                {
                    "count": 0,
                    "raw_drift": 0.0,
                    "safe_drift": 0.0,
                    "raw_update_norm": 0.0,
                    "safe_update_norm": 0.0,
                    "lambda_nonzero": 0,
                },
            )
            for row in rows:
                aggregate["count"] += 1
                aggregate["raw_drift"] += float(row["raw_drift"])
                aggregate["safe_drift"] += float(row["safe_drift"])
                aggregate["raw_update_norm"] += float(row["raw_update_norm"])
                aggregate["safe_update_norm"] += float(row["safe_update_norm"])
                aggregate["lambda_nonzero"] += int(float(row["lambda"]) > 0.0)

    @torch.no_grad()
    def _collect_current_core_functional_metric(self):
        """Collect class-balanced ``E[(Ah)(Ah)^T]`` in the pre-merge basis."""
        if not self.core_functional_trust:
            return None
        if not hasattr(self, "train_loader_for_protonet"):
            raise RuntimeError("CoreTrust needs the deterministic current-task loader")
        branches = list(self._iter_core_trust_branches())
        if not branches:
            raise RuntimeError("CoreTrust found no shared LoRA branches")
        rank = int(branches[0].rank)
        class_count = int(self.total_classes - self.known_classes)
        if class_count <= 0:
            raise RuntimeError("CoreTrust current task has no classes")
        device = torch.device(self.device)
        sums = torch.zeros(
            class_count,
            len(branches),
            rank,
            rank,
            device=device,
            dtype=torch.float32,
        )
        counts = torch.zeros(class_count, device=device, dtype=torch.float32)
        captured = {}
        handles = []

        def make_hook(index):
            def hook(module, arguments):
                if index in captured:
                    raise RuntimeError("a shared branch executed twice in one metric pass")
                values = arguments[0].detach().float()
                captured[index] = F.linear(
                    values,
                    module.new.lora_A.weight.detach().float(),
                )
            return hook

        for index, branch in enumerate(branches):
            handles.append(branch.register_forward_pre_hook(make_hook(index)))

        python_state = random.getstate()
        numpy_state = np.random.get_state()
        torch_state = torch.get_rng_state()
        cuda_state = (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        )
        network = self._active_network()
        was_training = bool(network.training)
        network.eval()
        batches = 0
        try:
            for _, inputs, targets in self.train_loader_for_protonet:
                captured.clear()
                inputs = inputs.to(self.device, non_blocking=True)
                targets = targets.to(self.device, non_blocking=True).long()
                network(inputs, self.cur_task)
                if len(captured) != len(branches):
                    raise RuntimeError("CoreTrust did not observe every shared branch")
                local_targets = targets - int(self.known_classes)
                if bool(
                    ((local_targets < 0) | (local_targets >= class_count)).any()
                ):
                    raise ValueError("CoreTrust loader contains a non-current label")
                sample_moments = torch.stack(
                    [
                        torch.einsum("bnr,bns->brs", captured[index], captured[index])
                        / float(captured[index].size(1))
                        for index in range(len(branches))
                    ],
                    dim=1,
                )
                for class_id in local_targets.unique(sorted=True).tolist():
                    rows = local_targets == int(class_id)
                    sums[int(class_id)].add_(sample_moments[rows].sum(dim=0))
                    counts[int(class_id)].add_(float(rows.sum()))
                batches += 1
        finally:
            for handle in handles:
                handle.remove()
            network.train(was_training)
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            torch.set_rng_state(torch_state)
            if cuda_state is not None:
                torch.cuda.set_rng_state_all(cuda_state)

        if batches <= 0 or bool((counts <= 0).any()):
            raise RuntimeError("CoreTrust metric collection missed data or classes")
        class_means = sums / counts[:, None, None, None]
        for branch_index, branch in enumerate(branches):
            branch.consolidate_functional_metric(
                class_means[:, branch_index].sum(dim=0), class_count
            )
        return {
            "classes": class_count,
            "batches": batches,
            "branches": len(branches),
            "history_classes": int(branches[0].functional_class_count.item()),
        }

    def _finish_core_trust_task(self, metric_record):
        if not self.core_functional_trust:
            return None
        rows = list(self._core_trust_task_diagnostics.values())
        raw_norm = sum(row["raw_update_norm"] for row in rows)
        safe_norm = sum(row["safe_update_norm"] for row in rows)
        raw_drift = sum(row["raw_drift"] for row in rows)
        safe_drift = sum(row["safe_drift"] for row in rows)
        count = sum(int(row["count"]) for row in rows)
        record = {
            "task": int(self.cur_task),
            "metric": metric_record,
            "updates": count,
            "update_norm_ratio": 1.0 if raw_norm <= 1.0e-12 else safe_norm / raw_norm,
            "drift_ratio": 1.0 if raw_drift <= 1.0e-20 else safe_drift / raw_drift,
            "constrained_fraction": (
                0.0
                if count <= 0
                else sum(row["lambda_nonzero"] for row in rows) / float(count)
            ),
            "state_bytes": int(
                sum(
                    branch.functional_metric_sum.numel()
                    * branch.functional_metric_sum.element_size()
                    + branch.functional_class_count.numel()
                    * branch.functional_class_count.element_size()
                    for branch in self._iter_core_trust_branches()
                )
            ),
        }
        logging.info("[ecrlora][core-trust] %s", json.dumps(record, sort_keys=True))
        output = Path(str(self.args["logfilename"]) + "_core_trust.jsonl")
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        return record

    def _skip_shared_consolidation_current(self):
        if not self.freeze_shared_on_reuse or self.cur_task < 0:
            return False
        network = self._active_network()
        return network.active_adapter_id(self.cur_task) != int(self.cur_task)

    def before_task(self, data_manager):
        super().before_task(data_manager)
        self._core_trust_task_diagnostics = {}
        self._active_network().initialize_intrinsic_shadow_key(self.cur_task)
        self._precision_ready = False
        self._activation_energy_ready = False
        self._force_current_block_weights_identity()
        self._project_current_carm_residual(restore_norm=True)

    def incremental_train(self, data_manager):
        if self.sier_enabled:
            self.build_train_loader(data_manager)
            logging.info(
                "Task %d learning on class %d-%d",
                self.cur_task,
                self.known_classes,
                self.total_classes,
            )
            # SIER observes a separate deterministic current-task view.  Reusing
            # ``self.train_loader`` here would advance its sampler/worker RNG and
            # silently destroy paired minibatch equivalence with the control.
            sier_loader = self._build_current_sier_observation_loader(data_manager)
            self._initialize_current_sier_residual(sier_loader)
            self._train(self.train_loader)
        elif bool(
            getattr(
                self._active_network(),
                "sparse_composition_training",
                False,
            )
        ):
            self.build_train_loader(data_manager)
            logging.info(
                "Task %d learning on class %d-%d",
                self.cur_task,
                self.known_classes,
                self.total_classes,
            )
            self._initialize_sparse_composition_support(data_manager)
            self._train(self.train_loader)
        elif self.recycle_mode in {"none", "off", "disabled"} or self.cur_task <= 0:
            super().incremental_train(data_manager)
        else:
            self.build_train_loader(data_manager)
            logging.info(
                "Task %d learning on class %d-%d",
                self.cur_task,
                self.known_classes,
                self.total_classes,
            )
            self._initialize_current_specific_from_history(data_manager)
            self._train(self.train_loader)
        self.build_train_loader_for_protonet(data_manager)
        self.network.replace_fc(self.train_loader_for_protonet)
        self._fit_current_task_end_affine_head("premerge_task_end")

    @staticmethod
    def _prototype_transfer_score(features, targets, fit_fraction):
        features = F.normalize(features.float(), dim=1)
        targets = targets.long()
        fit_indices = []
        eval_indices = []
        classes = torch.unique(targets, sorted=True)
        for class_id in classes.tolist():
            indices = (targets == int(class_id)).nonzero().view(-1)
            if indices.numel() < 2:
                fit_indices.extend(indices.tolist())
                eval_indices.extend(indices.tolist())
                continue
            fit_count = int(round(float(indices.numel()) * float(fit_fraction)))
            fit_count = max(1, min(int(indices.numel()) - 1, fit_count))
            fit_indices.extend(indices[:fit_count].tolist())
            eval_indices.extend(indices[fit_count:].tolist())

        fit_indices = torch.tensor(fit_indices, dtype=torch.long)
        eval_indices = torch.tensor(eval_indices, dtype=torch.long)
        prototypes = []
        for class_id in classes.tolist():
            mask = targets[fit_indices] == int(class_id)
            prototype = features[fit_indices[mask]].mean(dim=0)
            prototypes.append(F.normalize(prototype, dim=0))
        prototypes = torch.stack(prototypes, dim=0)
        logits = features[eval_indices] @ prototypes.transpose(0, 1)
        class_to_local = {int(class_id): idx for idx, class_id in enumerate(classes.tolist())}
        local_targets = torch.tensor(
            [class_to_local[int(value)] for value in targets[eval_indices].tolist()],
            dtype=torch.long,
        )
        return float((logits.argmax(dim=1) == local_targets).float().mean().item())

    @torch.no_grad()
    def _score_historical_residual_transfer(self, data_manager):
        network = self._active_network()
        network.to(self.device)
        network.eval()
        dataset = data_manager.get_dataset(
            np.arange(self.known_classes, self.total_classes),
            source="train",
            mode="test",
        )
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
        )
        feature_lists = [[] for _ in range(self.cur_task)]
        target_list = []
        for batch_index, (_, inputs, targets) in enumerate(loader):
            if self.recycle_max_batches > 0 and batch_index >= self.recycle_max_batches:
                break
            inputs = inputs.to(self.device, non_blocking=True)
            prefix = network.image_encoder.forward_prefix_tokens(inputs, use_new=True)
            for historical_task in range(self.cur_task):
                features = network.encode_task_features(
                    inputs,
                    historical_task,
                    use_new=True,
                    prefix_tokens=prefix,
                )
                feature_lists[historical_task].append(features.cpu())
            target_list.append(targets.cpu())

        targets = torch.cat(target_list, dim=0)
        scores = []
        for historical_task, chunks in enumerate(feature_lists):
            features = torch.cat(chunks, dim=0)
            score = self._prototype_transfer_score(
                features,
                targets,
                fit_fraction=self.recycle_fit_fraction,
            )
            scores.append(score)
            logging.info(
                "[ecrlora][recycle-probe] current_task=%d history_task=%d prototype_acc=%.4f",
                self.cur_task,
                historical_task,
                score,
            )
        return scores, int(targets.numel())

    @torch.no_grad()
    def _initialize_sparse_composition_support(self, data_manager):
        """Choose one frozen support residual using current-task data only."""
        network = self._active_network()
        if bool(
            getattr(
                network,
                "sparse_composition_random_support_training",
                False,
            )
        ):
            network.set_sparse_composition_support(self.cur_task, -1)
            logging.info(
                "[ecrlora][sparse-composition] task=%d support=random_causal "
                "primary_weight=%.4f",
                self.cur_task,
                float(network.sparse_composition_primary_weight),
            )
            return
        if self.cur_task <= 0:
            network.set_sparse_composition_support(self.cur_task, -1)
            return
        python_rng_state = random.getstate()
        numpy_rng_state = np.random.get_state()
        torch_rng_state = torch.get_rng_state()
        cuda_rng_state = (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        )
        try:
            scores, sample_count = self._score_historical_residual_transfer(
                data_manager
            )
        finally:
            random.setstate(python_rng_state)
            np.random.set_state(numpy_rng_state)
            torch.set_rng_state(torch_rng_state)
            if cuda_rng_state is not None:
                torch.cuda.set_rng_state_all(cuda_rng_state)
        support = min(
            range(len(scores)),
            key=lambda task_id: (-float(scores[task_id]), int(task_id)),
        )
        network.set_sparse_composition_support(self.cur_task, support)
        logging.info(
            "[ecrlora][sparse-composition] task=%d support=%d "
            "prototype_acc=%.6f samples=%d primary_weight=%.4f",
            self.cur_task,
            support,
            float(scores[support]),
            int(sample_count),
            float(network.sparse_composition_primary_weight),
        )

    @torch.no_grad()
    def _initialize_current_specific_from_history(self, data_manager):
        supported = {
            "prototype_top1",
            "prototype_topk_svd",
            "prototype",
            "prototype_reuse_frozen",
            "prototype_reuse_terminal",
            "prototype_reuse_lastblock",
        }
        if self.recycle_mode not in supported:
            raise ValueError(
                "unknown historical_lora_recycle_mode={!r}; expected one of {}".format(
                    self.recycle_mode,
                    sorted(supported | {"none"}),
                )
            )
        if (
            self.recycle_mode == "prototype_reuse_terminal"
            and int(getattr(self._active_network(), "terminal_novelty_rank", 0)) <= 0
        ):
            raise ValueError(
                "prototype_reuse_terminal requires historical_lora_terminal_novelty_rank > 0"
            )
        # The admission probe creates a DataLoader iterator, which consumes
        # global RNG state even with shuffle=False.  Preserve every RNG source
        # so a rejected admission is a strict training-path no-op relative to
        # the original ECR-LoRA task-boundary continuation.
        python_rng_state = random.getstate()
        numpy_rng_state = np.random.get_state()
        torch_rng_state = torch.get_rng_state()
        cuda_rng_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        try:
            scores, sample_count = self._score_historical_residual_transfer(data_manager)
        finally:
            random.setstate(python_rng_state)
            np.random.set_state(numpy_rng_state)
            torch.set_rng_state(torch_rng_state)
            if cuda_rng_state is not None:
                torch.cuda.set_rng_state_all(cuda_rng_state)
        topk = (
            1
            if self.recycle_mode
            in {
                "prototype_top1",
                "prototype_reuse_frozen",
                "prototype_reuse_terminal",
                "prototype_reuse_lastblock",
            }
            else self.recycle_topk
        )
        topk = max(1, min(int(topk), int(self.cur_task)))
        network = self._active_network()
        reuse_route = self.recycle_mode in {
            "prototype_reuse_frozen",
            "prototype_reuse_terminal",
            "prototype_reuse_lastblock",
        }
        score_tensor = torch.tensor(scores, dtype=torch.float32)
        capacity_available = True
        route_occupancy = {}
        if reuse_route:
            historical_route_ids = [
                int(network.active_adapter_id(task_id))
                for task_id in range(self.cur_task)
            ]
            eligible_ids, route_occupancy = self._capacity_eligible_history(
                scores,
                historical_route_ids,
                self.recycle_max_tasks_per_trunk,
            )
            capacity_available = bool(eligible_ids)
            if capacity_available:
                chosen_ids = eligible_ids[:topk]
            else:
                chosen_ids = sorted(
                    range(len(scores)),
                    key=lambda task_id: (-float(scores[task_id]), task_id),
                )[:topk]
            selected_ids = torch.tensor(chosen_ids, dtype=torch.long)
            selected_scores = score_tensor[selected_ids]
        else:
            selected_scores, selected_ids = torch.topk(
                score_tensor,
                k=topk,
                largest=True,
                sorted=True,
            )
        if topk == 1:
            weights = torch.ones(1, dtype=torch.float32)
        else:
            temperature = max(float(self.recycle_temperature), 1e-6)
            weights = torch.softmax(selected_scores / temperature, dim=0)
        selected_task_id = int(selected_ids[0].item())
        candidate_route_id = (
            int(network.active_adapter_id(selected_task_id))
            if reuse_route
            else int(selected_task_id)
        )
        current_class_count = max(2, int(self.total_classes - self.known_classes))
        normalized_transfer_score = self._normalize_transfer_score(
            float(selected_scores[0].item()), current_class_count
        )
        reuse_admitted = reuse_route and capacity_available and self._admit_historical_reuse(
            float(selected_scores[0].item()),
            current_class_count,
            self.recycle_min_normalized_score,
        )
        # ``selected_ids`` indexes historical *tasks*.  After the first
        # admission, a task can already point at an older physical trunk, so
        # binding the new task to the task index would incorrectly select an
        # untrained placeholder trunk.  Always inherit the representative's
        # resolved physical route.  This is a no-op for legacy/identity maps
        # and is essential for repeated consolidation in 20/50-task runs.
        selected_route_id = (
            candidate_route_id
            if reuse_admitted
            else int(self.cur_task)
        )
        if reuse_admitted:
            # Admission control: the new task receives its own classifier block,
            # but is bound to the best frozen historical residual route.  No new
            # effective residual is trained or evaluated for this task.
            network.bind_task_to_route(
                self.cur_task,
                selected_route_id,
                tail_id=(
                    self.cur_task
                    if self.recycle_mode == "prototype_reuse_lastblock"
                    else selected_route_id
                ),
            )
            if (
                self.recycle_mode == "prototype_reuse_lastblock"
                and self.recycle_tail_init == "copy_selected"
            ):
                compile_stats = network.initialize_task_tail_from_task(
                    self.cur_task,
                    selected_task_id,
                )
            else:
                compile_stats = []
        elif reuse_route:
            # Low-confidence tasks keep the original full residual path.  This
            # makes trunk-bank growth adaptive: only tasks demonstrably covered
            # by a historical representation are consolidated.
            compile_stats = []
        else:
            compile_stats = network.recycle_specific_lora(
                current_task=self.cur_task,
                history_ids=selected_ids.tolist(),
                weights=weights.tolist(),
                scale=self.recycle_scale,
            )
        record = {
            "task": int(self.cur_task),
            "mode": self.recycle_mode,
            "sample_count": int(sample_count),
            "scores": [float(value) for value in scores],
            "selected_history": [int(value) for value in selected_ids.tolist()],
            "selected_scores": [float(value) for value in selected_scores.tolist()],
            "weights": [float(value) for value in weights.tolist()],
            "scale": float(self.recycle_scale),
            "mean_retained_energy": (
                float(np.mean([item["retained_energy"] for item in compile_stats]))
                if compile_stats
                else None
            ),
            "mean_delta_norm": (
                float(np.mean([item["delta_norm"] for item in compile_stats]))
                if compile_stats
                else None
            ),
            "bound_route": (
                selected_route_id
                if reuse_admitted
                else int(self.cur_task)
            ),
            "normalized_transfer_score": float(normalized_transfer_score),
            "reuse_min_normalized_score": self.recycle_min_normalized_score,
            "reuse_admitted": bool(reuse_admitted),
            "capacity_available": bool(capacity_available),
            "candidate_route": int(candidate_route_id),
            "candidate_route_cluster_size": int(
                route_occupancy.get(candidate_route_id, 0)
            ),
            "max_tasks_per_trunk": int(self.recycle_max_tasks_per_trunk),
            "route_occupancy_before": {
                str(route_id): int(count)
                for route_id, count in sorted(route_occupancy.items())
            },
            "effective_residual_count": int(network.effective_residual_count(self.cur_task)),
            "avoided_new_residual": bool(reuse_admitted),
            "terminal_novelty_rank": int(getattr(network, "terminal_novelty_rank", 0)),
            "tail_adapter": int(network.active_tail_adapter_id(self.cur_task)),
            "tail_depth": int(getattr(network.image_encoder, "residual_task_tail_depth", 1)),
            "tail_init": self.recycle_tail_init,
            "freeze_shared_on_reuse": bool(self.freeze_shared_on_reuse),
        }
        self.recycle_history.append(record)
        logging.info("[ecrlora][recycle] %s", json.dumps(record, sort_keys=True))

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

    def _fit_current_task_end_affine_head(self, reason):
        """Fit a causal low-rank-cl-style linear readout on current-task data.

        Ordinary ECR training remains untouched: its cosine proxy trains the
        representation and this method runs only after that optimization.  No
        historical image or feature is revisited.  RNG restoration keeps the
        following continual task paired with the original ECR control.
        """
        if not self.task_end_affine_head_enabled:
            return None
        if not hasattr(self, "train_loader_for_protonet"):
            raise RuntimeError("task-end affine fitting requires current-task data")

        python_state = random.getstate()
        numpy_state = np.random.get_state()
        torch_state = torch.get_rng_state()
        cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        network = self._active_network()
        was_training = bool(network.training)
        start, end = network._task_class_range(self.cur_task)
        feature_chunks = []
        target_chunks = []
        try:
            network.eval()
            with torch.no_grad():
                for _, inputs, targets in self.train_loader_for_protonet:
                    inputs = inputs.to(self.device, non_blocking=True)
                    _, features_by_task = network.interface(
                        inputs,
                        use_new=True,
                        return_features=True,
                    )
                    feature_chunks.append(
                        features_by_task[int(self.cur_task)].detach().float().cpu()
                    )
                    target_chunks.append(targets.detach().long().cpu())
            if not feature_chunks:
                raise RuntimeError("cannot fit task-end affine head on an empty task")
            features = torch.cat(feature_chunks, dim=0)
            global_targets = torch.cat(target_chunks, dim=0)
            if bool(((global_targets < start) | (global_targets >= end)).any()):
                raise RuntimeError("task-end affine loader contains non-current classes")
            targets = global_targets - int(start)

            fit_seed = (
                int(self.task_end_affine_head_init_seed)
                + 1000003 * int(self.args.get("seed", 0))
                + 101 * int(self.cur_task)
            )
            cuda_devices = []
            fit_device = torch.device(self.device)
            if fit_device.type == "cuda":
                cuda_devices = [fit_device.index or 0]
            with torch.random.fork_rng(devices=cuda_devices):
                torch.manual_seed(fit_seed)
                if fit_device.type == "cuda":
                    torch.cuda.manual_seed_all(fit_seed)
                fitted = nn.Linear(
                    int(features.size(1)),
                    int(end - start),
                    bias=True,
                ).to(fit_device)
                optimizer = torch.optim.Adam(
                    fitted.parameters(),
                    lr=self.task_end_affine_head_lr,
                    weight_decay=self.task_end_affine_head_weight_decay,
                    betas=(0.9, 0.999),
                )
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=self.task_end_affine_head_epochs,
                    eta_min=0,
                )
                order_generator = torch.Generator().manual_seed(fit_seed + 104729)
                final_epoch_loss = float("nan")
                for _ in range(self.task_end_affine_head_epochs):
                    order = torch.randperm(
                        int(features.size(0)), generator=order_generator
                    )
                    loss_sum = 0.0
                    sample_count = 0
                    for offset in range(
                        0,
                        int(features.size(0)),
                        self.task_end_affine_head_batch_size,
                    ):
                        rows = order[
                            offset : offset + self.task_end_affine_head_batch_size
                        ]
                        batch_features = features.index_select(0, rows).to(
                            fit_device, non_blocking=True
                        )
                        batch_targets = targets.index_select(0, rows).to(
                            fit_device, non_blocking=True
                        )
                        loss = F.cross_entropy(fitted(batch_features), batch_targets)
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        optimizer.step()
                        loss_sum += float(loss.detach().item()) * int(rows.numel())
                        sample_count += int(rows.numel())
                    scheduler.step()
                    final_epoch_loss = loss_sum / max(1, sample_count)

                stored = network.current_task_end_affine_head()
                stored.load_state_dict(fitted.state_dict())
                stored.requires_grad_(False)
                stored.eval()
                correct = 0
                eval_count = 0
                with torch.no_grad():
                    for offset in range(0, int(features.size(0)), 512):
                        batch_features = features[offset : offset + 512].to(
                            fit_device, non_blocking=True
                        )
                        batch_targets = targets[offset : offset + 512].to(
                            fit_device, non_blocking=True
                        )
                        correct += int(
                            (stored(batch_features).argmax(dim=1) == batch_targets)
                            .sum()
                            .item()
                        )
                        eval_count += int(batch_targets.numel())
            record = {
                "task": int(self.cur_task),
                "reason": str(reason),
                "samples": int(features.size(0)),
                "classes": int(end - start),
                "epochs": int(self.task_end_affine_head_epochs),
                "batch_size": int(self.task_end_affine_head_batch_size),
                "optimizer": "adam",
                "lr": float(self.task_end_affine_head_lr),
                "weight_decay": float(self.task_end_affine_head_weight_decay),
                "final_epoch_loss": float(final_epoch_loss),
                "train_accuracy": float(100.0 * correct / max(1, eval_count)),
            }
            logging.info(
                "[ecrlora][task-end-affine] %s",
                json.dumps(record, sort_keys=True),
            )
            output = Path(str(self.args["logfilename"]) + "_task_end_affine.jsonl")
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
            return record
        finally:
            if was_training:
                network.train()
            else:
                network.eval()
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            torch.set_rng_state(torch_state)
            if cuda_state is not None:
                torch.cuda.set_rng_state_all(cuda_state)

    def after_task(self):
        skip_shared_consolidation = self._skip_shared_consolidation_current()
        if not self._precision_ready:
            if skip_shared_consolidation:
                self._precision_ready = True
            else:
                self._estimate_current_precision()
        if (
            self.core_merge_mode == "basis_energy"
            and not self._activation_energy_ready
            and not skip_shared_consolidation
        ):
            self._estimate_current_activation_energy()

        # Legacy DSIR had no Task-0 routing gradient and therefore reseeded its
        # first silent key from functional LoRA-A. FCRI trains Task 0 directly;
        # do not overwrite that learned descriptor at the task boundary.
        if (
            self.cur_task == 0
            and self.intrinsic_key_storage == "shadow"
            and self.intrinsic_key_lifetime_lambda <= 0.0
        ):
            self._active_network().initialize_intrinsic_shadow_key(0)
        core_trust_metric = self._collect_current_core_functional_metric()
        super().after_task()
        if not skip_shared_consolidation:
            merge_stats = self.network.merge_shared_new_into_core(
                damping=self.fisher_damping,
                rho=self.fisher_precision_rho,
                update_precision=True,
                reset_new=True,
                sparse_parameter_budget=self.core_merge_sparse_parameter_budget,
                sparse_selection=self.core_merge_sparse_selection,
                merge_mode=self.core_merge_mode,
                merge_energy_gamma=self.core_merge_energy_gamma,
            )
            if self.core_functional_trust:
                trust_merge_rows = [
                    value for block in merge_stats for value in block.values()
                ]
                core_trust_metric["transport_error_mean"] = float(
                    np.mean(
                        [row["functional_transport_error"] for row in trust_merge_rows]
                    )
                )
                core_trust_metric["transport_error_max"] = float(
                    np.max(
                        [row["functional_transport_error"] for row in trust_merge_rows]
                    )
                )
            if self.core_merge_sparse_parameter_budget:
                branch_stats = [
                    value
                    for block in merge_stats
                    for value in block.values()
                ]
                logging.info(
                    "[ecrlora][sparse-core-merge] task=%d branches=%d "
                    "selection=%s density=%.6f retained_energy=%.6f "
                    "retained_importance=%.6f",
                    self.cur_task,
                    len(branch_stats),
                    self.core_merge_sparse_selection,
                    float(np.mean([row["coordinate_density"] for row in branch_stats])),
                    float(np.mean([row["retained_update_energy"] for row in branch_stats])),
                    float(np.mean([row["retained_importance_energy"] for row in branch_stats])),
                )
            elif self.core_merge_mode.startswith("basis_"):
                branch_stats = [
                    value
                    for block in merge_stats
                    for value in block.values()
                ]
                logging.info(
                    "[ecrlora][fabp-core-merge] task=%d mode=%s branches=%d "
                    "gamma_mean=%.6f gamma_min=%.6f gamma_max=%.6f",
                    self.cur_task,
                    self.core_merge_mode,
                    len(branch_stats),
                    float(np.mean([row["gamma"] for row in branch_stats])),
                    float(np.min([row["gamma_min"] for row in branch_stats])),
                    float(np.max([row["gamma_max"] for row in branch_stats])),
                )
            if hasattr(self, "train_loader_for_protonet"):
                self.network.replace_fc(self.train_loader_for_protonet)
                self._fit_current_task_end_affine_head("postmerge_deploy")
        network = self._active_network()
        if bool(getattr(network, "lookahead_oas_enabled", False)):
            lookahead_stats = network.update_lookahead_oas_statistics(
                self.train_loader_for_protonet,
                self.cur_task,
            )
            logging.info(
                "[ecrlora][lookahead-oas] task=%d stats=%s",
                self.cur_task,
                json.dumps(lookahead_stats, sort_keys=True),
            )
        self._collect_current_carm_activation_sketch()
        self.network.save_old_shared_lora()
        self._collect_current_intrinsic_activation_basis()
        self.network.invalidate_sar_basis()
        self._precision_ready = False
        self._activation_energy_ready = False
        self._finish_core_trust_task(core_trust_metric)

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

    def _terminal_interface_distill_weight(self, epoch, total_epochs):
        return self._scheduled_weight(
            self.terminal_interface_distill_lambda,
            self.terminal_interface_distill_warmup_ratio,
            epoch,
            total_epochs,
        )

    def _core_residual_distill_weight(self, epoch, total_epochs):
        return self._scheduled_weight(
            self.core_residual_distill_lambda,
            self.core_residual_distill_warmup_ratio,
            epoch,
            total_epochs,
        )

    def _core_history_contrast_weight(self, epoch, total_epochs):
        return self._scheduled_weight(
            self.core_history_contrast_lambda,
            self.core_history_contrast_warmup_ratio,
            epoch,
            total_epochs,
        )

    def _core_route_margin_weight(self, epoch, total_epochs):
        return self._scheduled_weight(
            float(getattr(self, "core_route_margin_lambda", 0.0)),
            float(getattr(self, "core_route_margin_warmup_ratio", 0.2)),
            epoch,
            total_epochs,
        )

    def _intrinsic_key_weights(self, epoch, total_epochs):
        return (
            self._scheduled_weight(
                self.intrinsic_key_routing_lambda,
                self.intrinsic_key_warmup_ratio,
                epoch,
                total_epochs,
            ),
            self._scheduled_weight(
                self.intrinsic_key_orth_lambda,
                self.intrinsic_key_warmup_ratio,
                epoch,
                total_epochs,
            ),
        )

    def _intrinsic_key_lifetime_weight(self, epoch, total_epochs):
        return self._scheduled_weight(
            self.intrinsic_key_lifetime_lambda,
            self.intrinsic_key_lifetime_warmup_ratio,
            epoch,
            total_epochs,
        )

    def _intrinsic_key_enabled(self):
        return (
            self.intrinsic_key_lifetime_lambda > 0.0
            or (
                self.cur_task > 0
                and (
                    self.intrinsic_key_routing_lambda > 0.0
                    or self.intrinsic_key_orth_lambda > 0.0
                )
            )
        )

    def _needs_prefix_tokens(self):
        return (
            self._intrinsic_key_enabled()
            or self.core_residual_distill_lambda > 0.0
            or self.core_history_contrast_lambda > 0.0
            or float(getattr(self, "core_route_margin_lambda", 0.0)) > 0.0
            or self.bounded_candidate_global_ce
        )

    @torch.no_grad()
    def _prepare_intrinsic_key_bases(self):
        if not self._intrinsic_key_enabled():
            self._intrinsic_key_bases = tuple()
            return
        if self.cur_task <= 0:
            self._intrinsic_key_bases = tuple()
            return
        network = self._active_network()
        if self.intrinsic_key_projection_basis == "activation":
            historical = network.historical_intrinsic_activation_rows(
                self.cur_task
            ).detach()
            shared_basis = activation_row_basis(
                historical,
                relative_tolerance=self.intrinsic_key_basis_tolerance,
            )
            self._intrinsic_key_bases = tuple(
                shared_basis for _ in self.intrinsic_key_projections
            )
        else:
            historical = network.intrinsic_key_bank(
                self.cur_task,
                key_rank=self.intrinsic_key_rank,
                projections=self.intrinsic_key_projections,
            ).detach()
            self._intrinsic_key_bases = historical_key_bases(
                historical,
                relative_tolerance=self.intrinsic_key_basis_tolerance,
            )
        self._project_current_intrinsic_shadow_key()
        logging.info(
            "[ecrlora][intrinsic-key] task=%d storage=%s mode=%s rank=%d projections=%s basis_source=%s basis_dims=%s",
            self.cur_task,
            self.intrinsic_key_storage,
            self.intrinsic_key_score_mode,
            self.intrinsic_key_rank,
            ",".join(self.intrinsic_key_projections),
            self.intrinsic_key_projection_basis,
            [int(basis.size(1)) for basis in self._intrinsic_key_bases],
        )

    @torch.no_grad()
    def _collect_current_intrinsic_activation_basis(self):
        """Compress current normalized split activations after core merge.

        Only the current task loader is revisited.  Historical images or
        features are never retained; the checkpoint stores fixed-rank right
        singular rows that future silent keys can reject structurally.
        """
        if (
            self.intrinsic_key_projection_basis != "activation"
            and float(getattr(self, "intrinsic_key_lifetime_lambda", 0.0)) <= 0.0
        ):
            return None
        if not hasattr(self, "train_loader_for_protonet"):
            raise RuntimeError("activation protection requires the current task loader")
        network = self._active_network()
        was_training = network.training
        network.eval()
        summaries = []
        try:
            for _, inputs, _ in self.train_loader_for_protonet:
                inputs = inputs.to(self.device, non_blocking=True)
                prefix = network.image_encoder.forward_prefix_tokens(inputs, use_new=True)
                tokens = network.intrinsic_key_tokens(
                    prefix,
                    token_mode=self.intrinsic_key_token_mode,
                ).float()
                if tokens.ndim == 3:
                    tokens = tokens.mean(dim=1)
                summaries.append(tokens)
        finally:
            if was_training:
                network.train()
        if not summaries:
            raise RuntimeError("cannot build an activation basis from an empty task")
        rows = principal_activation_rows(
            torch.cat(summaries, dim=0),
            rank=self.intrinsic_activation_basis_rank,
        )
        network.store_intrinsic_activation_basis(self.cur_task, rows)
        logging.info(
            "[ecrlora][intrinsic-activation] task=%d samples=%d rank=%d",
            self.cur_task,
            sum(int(chunk.size(0)) for chunk in summaries),
            int(rows.size(0)),
        )
        return rows

    @torch.no_grad()
    def _project_current_carm_residual(self, gradient=False, restore_norm=False):
        """Keep the current residual LoRA-A in historical activation nullspaces."""
        if not self.carm_activation_protection or self.cur_task <= 0:
            return None
        network = self._active_network()
        overlaps = []
        for block_index, branches in enumerate(
            network.current_carm_residual_a_branches(self.cur_task)
        ):
            basis = network.carm_historical_activation_basis(block_index)
            if basis.size(0) == 0:
                continue
            for parameter in branches.values():
                target = parameter.grad if gradient else parameter.data
                if target is None:
                    continue
                target.copy_(
                    project_rows_to_complement(
                        target.float(),
                        basis.float(),
                        restore_norm=bool(restore_norm and not gradient),
                    ).to(dtype=target.dtype)
                )
                overlaps.append(
                    relative_overlap(target.float(), basis.float()).detach()
                )
        if not overlaps:
            return None
        return torch.stack(overlaps).mean()

    @torch.no_grad()
    def _build_current_sier_observation_loader(self, data_manager):
        """Build a causal stable-view loader without touching training RNG."""
        dataset = data_manager.get_dataset(
            np.arange(self.known_classes, self.total_classes),
            source="train",
            mode="test",
        )
        generator = torch.Generator().manual_seed(
            20260831 + 1009 * int(self.args.get("seed", 0)) + int(self.cur_task)
        )
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            persistent_workers=(self.persistent_workers and self.num_workers > 0),
            generator=generator,
        )

    @torch.no_grad()
    def _observe_current_sier_activations(self, loader):
        """Observe the arriving task before its zero-B Residual is trained."""
        network = self._active_network()
        network.to(self.device)
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        torch_state = torch.random.get_rng_state()
        cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        for attention in network.specific_attn_modules:
            attention.begin_carm_activation_collection(self.carm_activation_token_mode)
        was_training = bool(network.training)
        network.eval()
        try:
            for batch_index, (_, inputs, _) in enumerate(loader):
                if self.sier_max_batches > 0 and batch_index >= self.sier_max_batches:
                    break
                inputs = inputs.to(self.device, non_blocking=True)
                network(inputs, self.cur_task)
        finally:
            observations = [
                attention.end_carm_activation_collection()
                for attention in network.specific_attn_modules
            ]
            network.train(was_training)
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            torch.random.set_rng_state(torch_state)
            if cuda_states is not None:
                torch.cuda.set_rng_state_all(cuda_states)
        if any(values.size(0) == 0 for values in observations):
            raise RuntimeError("SIER failed to observe every Residual block")
        return observations

    @torch.no_grad()
    def _initialize_current_sier_residual(self, loader=None):
        """Closed-form current-aware, history-separated LoRA-A initialization."""
        network = self._active_network()
        observations = self._observe_current_sier_activations(
            self.train_loader if loader is None else loader
        )
        records = []
        branches = network.current_carm_residual_a_branches(self.cur_task)
        for block_index, (values, per_projection) in enumerate(zip(observations, branches)):
            if not per_projection:
                continue
            reference = next(iter(per_projection.values()))
            rank = int(reference.size(0))
            rows, stats = energy_separated_activation_rows(
                values.to(device=reference.device, dtype=torch.float32),
                network.carm_historical_activation_basis(block_index).float(),
                network.carm_historical_activation_energy(block_index).float(),
                rank=rank,
                candidate_rank=max(rank, self.sier_candidate_rank),
                ridge=self.sier_ridge,
                seed=1741 + 97 * int(self.cur_task) + block_index,
            )
            projection_norms = []
            for parameter in per_projection.values():
                target_norm = parameter.data.float().norm(dim=1).mean()
                initialized = rows * target_norm.clamp_min(1.0e-8)
                parameter.data.copy_(initialized.to(dtype=parameter.dtype))
                projection_norms.append(float(target_norm.item()))
            stats.update(
                {
                    "block": int(block_index),
                    "samples": int(values.size(0)),
                    "row_norm": float(np.mean(projection_norms)),
                }
            )
            records.append(stats)
        logging.info(
            "[ecrlora][sier-init] task=%d records=%s",
            self.cur_task,
            json.dumps(records, sort_keys=True),
        )
        return records

    @torch.no_grad()
    def _collect_current_carm_activation_sketch(self):
        """Update one fixed-rank layer-wise activation sketch at task boundary."""
        if not (self.carm_activation_protection or self.sier_enabled):
            return None
        if not hasattr(self, "train_loader_for_protonet"):
            raise RuntimeError("CARM activation protection requires current task data")
        network = self._active_network()
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        torch_state = torch.random.get_rng_state()
        cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        for attention in network.specific_attn_modules:
            attention.begin_carm_activation_collection(
                self.carm_activation_token_mode
            )
        was_training = network.training
        network.eval()
        observations = None
        try:
            for _, inputs, _ in self.train_loader_for_protonet:
                inputs = inputs.to(self.device, non_blocking=True)
                if self.sier_enabled:
                    network(inputs, self.cur_task)
                else:
                    network.forward_additive_memory_features(
                        image=inputs,
                        task_count=self.cur_task + 1,
                        normalization="raw",
                        use_new=True,
                    )
        finally:
            observations = [
                attention.end_carm_activation_collection()
                for attention in network.specific_attn_modules
            ]
            if was_training:
                network.train()
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            torch.random.set_rng_state(torch_state)
            if cuda_states is not None:
                torch.cuda.set_rng_state_all(cuda_states)
        if any(values.size(0) == 0 for values in observations):
            raise RuntimeError("failed to observe every CARM residual block")
        records = network.update_carm_activation_sketch(observations, self.cur_task)
        logging.info(
            "[ecrlora][carm-activation] task=%d token_mode=%s ranks=%s samples=%s",
            self.cur_task,
            self.carm_activation_token_mode,
            [int(row["rank"]) for row in records],
            [int(row["samples"]) for row in records],
        )
        return records

    @torch.no_grad()
    def _project_current_intrinsic_shadow_key(self):
        """Keep the current silent key in the exact historical complement.

        Soft IKO can be overwhelmed by the low-temperature routing objective.
        Projected optimization makes the constraint structural while leaving
        every functional LoRA parameter and every frozen historical key intact.
        Row norms are restored because the response is scale invariant and a
        shrinking key would otherwise make projected SGD numerically brittle.
        """
        if (
            not self.intrinsic_key_hard_project
            or self.cur_task <= 0
            or not self._intrinsic_key_bases
        ):
            return None
        network = self._active_network()
        if network.intrinsic_key_storage != "shadow":
            raise RuntimeError("hard intrinsic-key projection requires shadow storage")
        current = network.intrinsic_shadow_keys[self.cur_task]
        if current.size(0) != len(self._intrinsic_key_bases):
            raise RuntimeError("shadow projections and historical bases differ")
        overlaps = []
        for projection, basis in enumerate(self._intrinsic_key_bases):
            if basis.size(1) == 0:
                overlaps.append(current.new_zeros(()))
                continue
            keys = current[projection].float()
            basis = basis.to(device=keys.device, dtype=keys.dtype)
            original_norm = keys.norm(dim=1, keepdim=True)
            projected = keys - (keys @ basis) @ basis.transpose(0, 1)
            projected_norm = projected.norm(dim=1, keepdim=True)
            safe = projected_norm > 1.0e-8
            restored = torch.where(
                safe,
                projected * (original_norm / projected_norm.clamp_min(1.0e-8)),
                projected,
            )
            current[projection].copy_(restored.to(dtype=current.dtype))
            overlap = (current[projection].float() @ basis).pow(2).sum()
            overlap = overlap / current[projection].float().pow(2).sum().clamp_min(1.0e-8)
            overlaps.append(overlap)
        return torch.stack(overlaps).mean()

    @torch.no_grad()
    def _project_current_intrinsic_shadow_gradient(self):
        """Project the silent-key gradient before SGD/momentum updates.

        Parameter-only projection is feasible but lets momentum repeatedly
        accumulate forbidden historical components. Projecting the gradient
        as well keeps momentum and weight decay inside the same complement.
        """
        if (
            not self.intrinsic_key_hard_project
            or self.cur_task <= 0
            or not self._intrinsic_key_bases
        ):
            return None
        network = self._active_network()
        current = network.intrinsic_shadow_keys[self.cur_task]
        if current.grad is None:
            return None
        overlaps = []
        for projection, basis in enumerate(self._intrinsic_key_bases):
            gradient = current.grad[projection].float()
            if basis.size(1) == 0:
                overlaps.append(gradient.new_zeros(()))
                continue
            basis = basis.to(device=gradient.device, dtype=gradient.dtype)
            projected = gradient - (gradient @ basis) @ basis.transpose(0, 1)
            current.grad[projection].copy_(projected.to(dtype=current.grad.dtype))
            overlap = (current.grad[projection].float() @ basis).pow(2).sum()
            overlap = overlap / current.grad[projection].float().pow(2).sum().clamp_min(1.0e-8)
            overlaps.append(overlap)
        return torch.stack(overlaps).mean()

    def _compute_intrinsic_key_loss(self, prefix_tokens, epoch, total_epochs):
        if not self._intrinsic_key_enabled() or prefix_tokens is None:
            return None, None
        route_weight, orth_weight = self._intrinsic_key_weights(
            epoch, total_epochs
        )
        lifetime_weight = self._intrinsic_key_lifetime_weight(
            epoch, total_epochs
        )
        if route_weight <= 0.0 and orth_weight <= 0.0 and lifetime_weight <= 0.0:
            return None, None

        network = self._active_network()
        tokens = network.intrinsic_key_tokens(
            prefix_tokens,
            token_mode=self.intrinsic_key_token_mode,
        )
        if not self.intrinsic_key_update_core:
            tokens = tokens.detach()
        key_bank = network.intrinsic_key_bank(
            self.cur_task + 1,
            key_rank=self.intrinsic_key_rank,
            projections=self.intrinsic_key_projections,
        )
        if self.intrinsic_key_score_mode == "ba_operator":
            operator_a, operator_b = network.intrinsic_operator_bank(
                self.cur_task + 1,
                key_rank=self.intrinsic_key_rank,
                projections=self.intrinsic_key_projections,
            )
            response = normalized_operator_response(
                tokens, operator_a, operator_b
            )
        else:
            response = normalized_key_response(tokens, key_bank)
        if route_weight > 0.0 and self.intrinsic_key_lifetime_lambda > 0.0:
            positive = response[:, self.cur_task]
            if self.cur_task > 0:
                historical_max = response[:, : self.cur_task].max(dim=1).values
                route_raw = F.relu(
                    float(self.intrinsic_key_lifetime_margin)
                    + historical_max
                    - positive
                ).mean()
            else:
                # The first key has no negatives but must still be a learned
                # content descriptor; normalized responses are in [0,1].
                historical_max = positive.new_zeros(positive.shape)
                route_raw = (1.0 - positive).mean()
        elif route_weight > 0.0:
            route_raw = intrinsic_key_classification_loss(
                response,
                self.cur_task,
                self.intrinsic_key_temperature,
            )
        else:
            route_raw = response.sum() * 0.0
        if self._intrinsic_key_bases:
            orth_raw = key_subspace_orthogonality_loss(
                key_bank[self.cur_task],
                self._intrinsic_key_bases,
            )
        else:
            orth_raw = route_raw * 0.0
        if lifetime_weight > 0.0 and self.cur_task > 0:
            anchors, anchor_owners = network.intrinsic_lifetime_anchor_bank(
                self.cur_task
            )
            anchors = anchors.detach().to(
                device=key_bank.device,
                dtype=key_bank.dtype,
            )
            anchor_owners = anchor_owners.to(device=key_bank.device)
            anchor_response = normalized_key_response(anchors, key_bank)
            lifetime_raw = lifetime_future_negative_margin_loss(
                anchor_response,
                anchor_owners,
                self.cur_task,
                self.intrinsic_key_lifetime_margin,
            )
            with torch.no_grad():
                anchor_rows = torch.arange(
                    anchor_response.size(0), device=anchor_response.device
                )
                owner_response = anchor_response[
                    anchor_rows, anchor_owners
                ]
                future_response = anchor_response[:, self.cur_task]
                future_steal = (future_response >= owner_response).float().mean()
                lifetime_satisfied = (
                    owner_response - future_response
                    >= float(self.intrinsic_key_lifetime_margin)
                ).float().mean()
        else:
            lifetime_raw = route_raw * 0.0
            future_steal = response.new_zeros(())
            lifetime_satisfied = response.new_zeros(())
        total = (
            route_weight * route_raw
            + orth_weight * orth_raw
            + lifetime_weight * lifetime_raw
        )
        with torch.no_grad():
            positive = response[:, self.cur_task]
            if self.cur_task > 0:
                historical_max = response[:, : self.cur_task].max(dim=1).values
            else:
                historical_max = positive.new_zeros(positive.shape)
            top1 = (response.argmax(dim=1) == self.cur_task).float().mean()
        return total, {
            "routing_loss": float(route_raw.detach().item()),
            "orth_loss": float(orth_raw.detach().item()),
            "lifetime_loss": float(lifetime_raw.detach().item()),
            "future_steal": float(future_steal.detach().item()),
            "lifetime_satisfied": float(lifetime_satisfied.detach().item()),
            "positive_response": float(positive.mean().item()),
            "hard_negative_response": float(historical_max.mean().item()),
            "top1": float(top1.item()),
            "routing_weight": float(route_weight),
            "orth_weight": float(orth_weight),
            "lifetime_weight": float(lifetime_weight),
        }

    def _compute_aux_core_features(
        self,
        inputs,
        epoch,
        total_epochs,
        prefix_tokens=None,
        core_student_features=None,
    ):
        need_cer = (
            self._cer_weight(epoch, total_epochs) > 0.0
            and self.cer_use_new_for_weight
        )
        need_mix = self._mix_weight(epoch, total_epochs) > 0.0 and self.cur_task > 0
        if not (need_cer or need_mix):
            return None
        if core_student_features is not None:
            return core_student_features.detach()
        with torch.no_grad():
            return self._active_network().forward_core_features(
                inputs if prefix_tokens is None else None,
                use_new=True,
                prefix_tokens=(
                    None if prefix_tokens is None else prefix_tokens.detach()
                ),
            ).detach()

    def _compute_core_student_features(
        self, inputs, epoch, total_epochs, prefix_tokens=None
    ):
        if (
            self._core_residual_distill_weight(epoch, total_epochs) <= 0.0
            and self._core_history_contrast_weight(epoch, total_epochs) <= 0.0
            and self._core_route_margin_weight(epoch, total_epochs) <= 0.0
        ):
            return None
        return self._active_network().forward_core_features(
            inputs if prefix_tokens is None else None,
            use_new=True,
            prefix_tokens=prefix_tokens,
        )

    def _compute_core_residual_distill_loss(
        self,
        targets,
        current_features,
        core_student_features,
        epoch,
        total_epochs,
    ):
        """Teach the core-only path with the current specialized residual.

        The hard-label term prevents a weak early residual from being the only
        supervisor.  Feature cosine transfers the residual's class geometry
        without allowing the student loss to update the teacher branch.
        """
        weight = self._core_residual_distill_weight(epoch, total_epochs)
        if (
            weight <= 0.0
            or current_features is None
            or core_student_features is None
        ):
            return None, None

        network = self._active_network()
        core_logits = network.proxy_fc(core_student_features)
        core_ce = F.cross_entropy(core_logits, targets)
        teacher_features = current_features.detach()
        feature_loss = (
            1.0
            - F.cosine_similarity(
                core_student_features.float(),
                teacher_features.float(),
                dim=1,
                eps=1.0e-8,
            )
        ).mean()
        feature_ratio = float(self.core_residual_distill_feature_ratio)
        raw_loss = (1.0 - feature_ratio) * core_ce + feature_ratio * feature_loss
        with torch.no_grad():
            core_acc = (core_logits.argmax(dim=1) == targets).float().mean()
            feature_cosine = 1.0 - feature_loss
        return weight * raw_loss, {
            "loss": float(raw_loss.detach().item()),
            "core_ce": float(core_ce.detach().item()),
            "feature_cosine": float(feature_cosine.detach().item()),
            "core_acc": float(core_acc.detach().item()),
            "weight": float(weight),
        }

    def _compute_core_history_contrast_loss(
        self,
        targets,
        core_student_features,
        epoch,
        total_epochs,
    ):
        """Separate current core features from frozen historical prototypes."""
        weight = self._core_history_contrast_weight(epoch, total_epochs)
        if weight <= 0.0 or self.cur_task <= 0 or core_student_features is None:
            return None, None

        network = self._active_network()
        feature_dim = int(network.feature_dim)
        historical_weights = []
        for task_id in range(int(self.cur_task)):
            start, end = network._task_class_range(task_id)
            block_start = int(task_id) * feature_dim
            block_end = block_start + feature_dim
            historical_weights.append(
                network.fc.weight[
                    int(start) : int(end), block_start:block_end
                ].detach()
            )
        if not historical_weights:
            return None, None

        # proxy_fc receives its ordinary gradient from the residual CE.  Its
        # detached weights are only semantic positive anchors here.
        current_weights = network.proxy_fc.weight.detach()
        anchor_weights = torch.cat(historical_weights + [current_weights], dim=0)
        normalized_features = F.normalize(
            core_student_features.float(), p=2, dim=1
        )
        normalized_anchors = F.normalize(anchor_weights.float(), p=2, dim=1)
        temperature = max(float(self.core_history_contrast_temperature), 1.0e-6)
        logits = normalized_features @ normalized_anchors.transpose(0, 1)
        logits = logits / temperature
        historical_class_count = sum(
            int(weights.size(0)) for weights in historical_weights
        )
        global_targets = targets.long() + int(historical_class_count)
        raw_loss = F.cross_entropy(logits, global_targets)
        with torch.no_grad():
            prediction = logits.argmax(dim=1)
            task_acc = (prediction == global_targets).float().mean()
            old_max = logits[:, : int(historical_class_count)].max(dim=1).values
            true_logit = logits.gather(1, global_targets[:, None]).squeeze(1)
            old_margin = true_logit - old_max
        return weight * raw_loss, {
            "loss": float(raw_loss.detach().item()),
            "core_global_acc": float(task_acc.detach().item()),
            "current_vs_old_margin": float(old_margin.mean().detach().item()),
            "historical_classes": float(historical_class_count),
            "weight": float(weight),
        }

    def _compute_core_route_margin_loss(
        self,
        targets,
        core_student_features,
        epoch,
        total_epochs,
    ):
        """Preserve a task-discriminative OAS interface during Core evolution.

        Historical negatives come from the causally stored, mean-transported
        OAS state: task centroids by default, or opt-in class means / shared-
        covariance discriminant directions.  The positive anchor is the
        detached current class proxy weight.  Only the Core candidate receives
        gradients; no replay image, historical Router, or inference parameter
        is introduced.
        """
        weight = self._core_route_margin_weight(epoch, total_epochs)
        if weight <= 0.0 or self.cur_task <= 0 or core_student_features is None:
            return None, None

        network = self._active_network()
        if not bool(getattr(network, "lookahead_oas_enabled", False)):
            return None, None
        historical_class_count = int(self.known_classes)
        ready = int(getattr(network, "lookahead_oas_ready_classes").item())
        if historical_class_count <= 0 or ready < historical_class_count:
            return None, None

        historical_means = network.lookahead_oas_means[
            :historical_class_count
        ].detach().float()
        anchor_mode = str(
            getattr(self, "core_route_margin_anchor_mode", "task_centroid")
        ).lower()
        if anchor_mode == "task_centroid":
            anchor_rows = []
            for task_id in range(int(self.cur_task)):
                start, end = network._task_class_range(task_id)
                start = max(0, int(start))
                end = min(historical_class_count, int(end))
                if end <= start:
                    continue
                rows = F.normalize(historical_means[start:end], p=2, dim=1)
                anchor_rows.append(F.normalize(rows.mean(dim=0), p=2, dim=0))
            if not anchor_rows:
                return None, None
            historical_anchors = torch.stack(anchor_rows, dim=0)
        elif anchor_mode == "class_mean":
            historical_anchors = F.normalize(historical_means, p=2, dim=1)
        elif anchor_mode == "precision_class":
            precision_means = getattr(network, "lookahead_oas_precision_means", None)
            if precision_means is None:
                raise RuntimeError(
                    "precision_class ORAC requires lookahead OAS discriminant state"
                )
            historical_anchors = F.normalize(
                precision_means[:historical_class_count].detach().float(),
                p=2,
                dim=1,
            )
        else:
            raise ValueError(f"unknown ORAC anchor mode: {anchor_mode}")

        normalized_features = F.normalize(
            core_student_features.float(), p=2, dim=1
        )
        historical_anchors = historical_anchors.to(
            device=normalized_features.device,
            dtype=normalized_features.dtype,
        )
        negative_scores = normalized_features @ historical_anchors.transpose(0, 1)
        hard_negative = negative_scores.max(dim=1).values

        current_weights = F.normalize(
            network.proxy_fc.weight.detach().float(), p=2, dim=1
        ).to(device=normalized_features.device, dtype=normalized_features.dtype)
        positive_anchor = current_weights.index_select(0, targets.long())
        positive_score = (normalized_features * positive_anchor).sum(dim=1)

        temperature = max(float(self.core_route_margin_temperature), 1.0e-6)
        violation = (
            hard_negative - positive_score + float(self.core_route_margin)
        ) / temperature
        raw_loss = F.softplus(violation).mean()
        with torch.no_grad():
            margin = positive_score - hard_negative
            satisfied = (margin >= float(self.core_route_margin)).float().mean()
        return weight * raw_loss, {
            "loss": float(raw_loss.detach().item()),
            "margin": float(margin.mean().detach().item()),
            "satisfied": float(satisfied.detach().item()),
            "historical_tasks": float(self.cur_task),
            "historical_anchors": float(historical_anchors.size(0)),
            "anchor_mode": anchor_mode,
            "weight": float(weight),
        }

    def _compute_cer_features(
        self, inputs, core_features, epoch, total_epochs, prefix_tokens=None
    ):
        if self._cer_weight(epoch, total_epochs) <= 0.0:
            return None
        if self.cer_use_new_for_weight:
            if core_features is not None:
                return core_features
            with torch.no_grad():
                return self._active_network().forward_core_features(
                    inputs if prefix_tokens is None else None,
                    use_new=True,
                    prefix_tokens=(
                        None if prefix_tokens is None else prefix_tokens.detach()
                    ),
                ).detach()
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
            core_logits = network.proxy_fc(core_features) / temp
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
        prefix_tokens=None,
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
                if bool(getattr(network, "terminal_residual_only", False)):
                    old_features = network.apply_terminal_novelty(
                        core_features,
                        int(old_task),
                    ).detach()
                else:
                    old_features = network.encode_task_features(
                        inputs if prefix_tokens is None else None,
                        int(old_task),
                        use_new=True,
                        prefix_tokens=(
                            None if prefix_tokens is None else prefix_tokens.detach()
                        ),
                    ).detach()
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

        mixed_features = current_features + alpha * old_residual.detach()
        raw_loss = F.cross_entropy(network.proxy_fc(mixed_features), targets)
        return weight * raw_loss, {
            "loss": float(raw_loss.detach().item()),
            "alpha": float(alpha.detach().mean().item()),
            "old_count": float(num_old),
        }

    @staticmethod
    def _unit_cosine_logits(features, weights):
        """Cosine logits without a head-specific learned scale.

        The continual proxy head is replaced by class prototypes after each
        task, so calibrating its temporary ``sigma`` would not survive.  BCRC
        therefore optimizes the persistent geometry only.
        """

        return F.linear(
            F.normalize(features.float(), p=2, dim=1),
            F.normalize(weights.float(), p=2, dim=1),
        )

    @torch.no_grad()
    def _bounded_candidate_historical_tasks(self, prefix_tokens):
        """Select a batch-shared hard historical set before suffix execution."""

        if self.cur_task <= 0:
            return [], None
        network = self._active_network()
        if not bool(getattr(network, "lookahead_oas_enabled", False)):
            raise RuntimeError(
                "bounded candidate CE requires lookahead_oas_enabled=true"
            )
        if prefix_tokens is None:
            raise RuntimeError("bounded candidate CE requires cached prefix tokens")

        core_features = network.forward_residual_free_lookahead_features(
            image=None,
            prefix_tokens=prefix_tokens.detach(),
            use_new=True,
        ).detach()
        class_logits = network.lookahead_oas_class_logits(
            core_features,
            task_count=int(self.cur_task),
        )
        evidence = []
        for task_id in range(int(self.cur_task)):
            start, end = network._task_class_range(task_id)
            local = class_logits[:, start:end]
            # Log-mean-exp is less sensitive than a maximum to one accidental
            # class outlier, and matches the bounded-competition motivation.
            evidence.append(
                torch.logsumexp(local, dim=1) - np.log(float(end - start))
            )
        task_evidence = torch.stack(evidence, dim=1)
        historical_k = min(
            max(0, int(self.bounded_candidate_train_k) - 1),
            int(self.cur_task),
        )
        if historical_k <= 0:
            return [], core_features
        batch_score = task_evidence.mean(dim=0)
        selected = torch.topk(
            batch_score,
            k=historical_k,
            largest=True,
            sorted=True,
        ).indices
        return [int(value) for value in selected.cpu().tolist()], core_features

    def _bounded_candidate_core_weights(self, core_features, targets):
        if not self.bounded_candidate_core_weighting:
            return torch.ones(
                targets.size(0),
                device=targets.device,
                dtype=torch.float32,
            )
        network = self._active_network()
        with torch.no_grad():
            logits = self._unit_cosine_logits(
                core_features,
                network.proxy_fc.weight.detach(),
            ) / float(self.bounded_candidate_temperature)
            probabilities = torch.softmax(logits, dim=1)
            true_prob = probabilities.gather(1, targets[:, None]).squeeze(1)
            prediction = probabilities.argmax(dim=1)
            mode = self.bounded_candidate_core_weight_mode
            if mode == "wrong":
                difficulty = (prediction != targets).float()
            elif mode == "true_prob":
                difficulty = 1.0 - true_prob
            elif mode == "margin":
                values = torch.topk(
                    probabilities,
                    k=min(2, int(probabilities.size(1))),
                    dim=1,
                ).values
                margin = (
                    values[:, 0] - values[:, 1]
                    if int(values.size(1)) > 1
                    else values[:, 0]
                )
                difficulty = 1.0 - margin
            else:
                entropy = -(
                    probabilities * probabilities.clamp_min(1.0e-8).log()
                ).sum(dim=1)
                difficulty = entropy / np.log(
                    float(max(2, int(probabilities.size(1))))
                )
            floor = float(self.bounded_candidate_core_weight_floor)
            weights = floor + (1.0 - floor) * difficulty.clamp(0.0, 1.0)
            return weights / weights.mean().clamp_min(1.0e-6)

    def _compute_bounded_candidate_global_ce(
        self,
        targets,
        current_features,
        prefix_tokens,
    ):
        """Replace local CE with one CE over current and hard old paths.

        Current-task data are the only images used.  The current Residual is
        differentiable, whereas historical Residual features/logits are
        detached competitors.  This gives one causal, bounded objective that
        contains ordinary within-task classification as its current block.
        """

        if not self.bounded_candidate_global_ce or self.cur_task <= 0:
            return None, None
        if current_features is None:
            raise RuntimeError("bounded candidate CE requires current features")

        network = self._active_network()
        selected, core_features = self._bounded_candidate_historical_tasks(
            prefix_tokens
        )
        temperature = float(self.bounded_candidate_temperature)
        current_logits = self._unit_cosine_logits(
            current_features,
            network.proxy_fc.weight,
        ) / temperature
        candidate_logits = [current_logits]
        detached_prefix = prefix_tokens.detach()
        with torch.no_grad():
            for task_id in selected:
                historical_features = network.encode_task_features(
                    image=None,
                    task_id=int(task_id),
                    use_new=True,
                    prefix_tokens=detached_prefix,
                )
                start, end = network._task_class_range(task_id)
                classifier = network.fc.weight[
                    start:end,
                    int(task_id) * network.feature_dim :
                    (int(task_id) + 1) * network.feature_dim,
                ]
                candidate_logits.append(
                    self._unit_cosine_logits(
                        historical_features,
                        classifier,
                    ) / temperature
                )

        joint_logits = torch.cat(candidate_logits, dim=1)
        per_sample = F.cross_entropy(joint_logits, targets, reduction="none")
        weights = self._bounded_candidate_core_weights(core_features, targets)
        raw_loss = (weights.to(per_sample) * per_sample).mean()
        with torch.no_grad():
            true_score = current_logits.gather(1, targets[:, None]).squeeze(1)
            if len(candidate_logits) > 1:
                wrong_max = torch.cat(candidate_logits[1:], dim=1).max(dim=1).values
                true_win = (true_score > wrong_max).float().mean()
                margin = (true_score - wrong_max).mean()
            else:
                true_win = true_score.new_ones(())
                margin = true_score.new_zeros(())
        return raw_loss, {
            "loss": float(raw_loss.detach().item()),
            "historical_count": int(len(selected)),
            "historical_tasks": selected,
            "true_win": float(true_win.item()),
            "true_margin": float(margin.item()),
            "core_weight_mean": float(weights.mean().item()),
        }

    def _train_function(self, train_loader, optimizer, scheduler):
        effective_epochs = int(self.epochs)
        prog_bar = tqdm(range(effective_epochs))
        if self.cur_task >= self.sar_warmup and self.sar_lambda > 0.0:
            self._active_network().prepare_sar_basis()
        self._prepare_intrinsic_key_bases()

        for epoch in prog_bar:
            self.network.train()
            total_loss = correct = total = 0
            ce_sum = sar_sum = cer_sum = mix_sum = rcrd_sum = paics_sum = 0.0
            orac_sum = orac_margin_sum = orac_satisfied_sum = 0.0
            rcrd_core_ce_sum = rcrd_cosine_sum = rcrd_acc_sum = 0.0
            paics_acc_sum = paics_margin_sum = 0.0
            key_route_sum = key_orth_sum = key_top1_sum = 0.0
            key_lifetime_sum = key_future_steal_sum = 0.0
            terminal_router_sum = terminal_router_top1_sum = 0.0
            terminal_interface_distill_sum = 0.0
            hierarchical_cp_sum = 0.0
            bcrc_sum = bcrc_true_win_sum = bcrc_margin_sum = 0.0
            cer_count = mix_count = rcrd_count = paics_count = key_count = 0
            orac_count = bcrc_count = 0

            for _, inputs, targets in train_loader:
                inputs = inputs.to(self.device, non_blocking=True)
                targets = targets.to(self.device, non_blocking=True)
                mask = (targets >= self.known_classes).nonzero().view(-1)
                if mask.numel() == 0:
                    continue
                inputs = torch.index_select(inputs, 0, mask)
                targets = torch.index_select(targets, 0, mask) - self.known_classes

                optimizer.zero_grad(set_to_none=True)
                outputs = self.network(
                    inputs,
                    self.cur_task,
                    return_prefix_tokens=self._needs_prefix_tokens(),
                )
                logits = outputs["logits"]
                features = outputs.get("features")
                prefix_tokens = outputs.get("prefix_tokens")

                local_ce_loss = F.cross_entropy(logits, targets)
                bcrc_loss, bcrc_meta = self._compute_bounded_candidate_global_ce(
                    targets,
                    features,
                    prefix_tokens,
                )
                ce_loss = local_ce_loss if bcrc_loss is None else bcrc_loss
                loss = ce_loss
                if bcrc_meta is not None:
                    bcrc_sum += float(bcrc_meta["loss"])
                    bcrc_true_win_sum += float(bcrc_meta["true_win"])
                    bcrc_margin_sum += float(bcrc_meta["true_margin"])
                    bcrc_count += 1

                hierarchical_cp_logits = outputs.get("hierarchical_cp_logits")
                if hierarchical_cp_logits is not None:
                    hierarchical_cp_loss = F.cross_entropy(
                        hierarchical_cp_logits,
                        targets,
                    )
                    loss = loss + self.hierarchical_cp_lambda * hierarchical_cp_loss
                    hierarchical_cp_sum += float(
                        hierarchical_cp_loss.detach().item()
                    )

                if (
                    self.terminal_router_lambda > 0.0
                    and bool(
                        getattr(
                            self._active_network(),
                            "terminal_router_enabled",
                            False,
                        )
                    )
                ):
                    terminal_router_loss, terminal_router_meta = (
                        self._active_network().terminal_router_loss(
                            outputs["core_features"],
                            self.cur_task,
                        )
                    )
                    loss = loss + self.terminal_router_lambda * terminal_router_loss
                    terminal_router_sum += float(
                        terminal_router_loss.detach().item()
                    )
                    terminal_router_top1_sum += float(
                        terminal_router_meta["top1"].item()
                    )

                interface_weight = self._terminal_interface_distill_weight(
                    epoch, effective_epochs
                )
                if (
                    interface_weight > 0.0
                    and self.cur_task > 0
                    and bool(
                        getattr(
                            self._active_network(),
                            "terminal_residual_only",
                            False,
                        )
                    )
                ):
                    with torch.no_grad():
                        previous_core_features = (
                            self._active_network().forward_core_features(
                                inputs,
                                use_new=False,
                            )
                        )
                    interface_loss = (
                        self._active_network().terminal_interface_distillation_loss(
                            outputs["core_features"],
                            previous_core_features,
                            task_count=self.cur_task,
                        )
                    )
                    loss = loss + interface_weight * interface_loss
                    terminal_interface_distill_sum += float(
                        interface_loss.detach().item()
                    )

                core_student_features = self._compute_core_student_features(
                    inputs,
                    epoch,
                    effective_epochs,
                    prefix_tokens=prefix_tokens,
                )
                core_features = self._compute_aux_core_features(
                    inputs,
                    epoch,
                    effective_epochs,
                    prefix_tokens=prefix_tokens,
                    core_student_features=core_student_features,
                )

                rcrd_loss, rcrd_meta = self._compute_core_residual_distill_loss(
                    targets,
                    features,
                    core_student_features,
                    epoch,
                    effective_epochs,
                )
                if rcrd_loss is not None:
                    loss = loss + rcrd_loss
                    rcrd_sum += float(rcrd_meta["loss"])
                    rcrd_core_ce_sum += float(rcrd_meta["core_ce"])
                    rcrd_cosine_sum += float(rcrd_meta["feature_cosine"])
                    rcrd_acc_sum += float(rcrd_meta["core_acc"])
                    rcrd_count += 1

                paics_loss, paics_meta = self._compute_core_history_contrast_loss(
                    targets,
                    core_student_features,
                    epoch,
                    effective_epochs,
                )
                if paics_loss is not None:
                    loss = loss + paics_loss
                    paics_sum += float(paics_meta["loss"])
                    paics_acc_sum += float(paics_meta["core_global_acc"])
                    paics_margin_sum += float(
                        paics_meta["current_vs_old_margin"]
                    )
                    paics_count += 1

                orac_loss, orac_meta = self._compute_core_route_margin_loss(
                    targets,
                    core_student_features,
                    epoch,
                    effective_epochs,
                )
                if orac_loss is not None:
                    loss = loss + orac_loss
                    orac_sum += float(orac_meta["loss"])
                    orac_margin_sum += float(orac_meta["margin"])
                    orac_satisfied_sum += float(orac_meta["satisfied"])
                    orac_count += 1
                cer_features = self._compute_cer_features(
                    inputs,
                    core_features,
                    epoch,
                    effective_epochs,
                    prefix_tokens=prefix_tokens,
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
                    prefix_tokens=prefix_tokens,
                )
                if mix_loss is not None:
                    loss = loss + mix_loss
                    mix_sum += float(mix_meta["loss"])
                    mix_count += 1

                key_loss, key_meta = self._compute_intrinsic_key_loss(
                    prefix_tokens,
                    epoch,
                    effective_epochs,
                )
                if key_loss is not None:
                    loss = loss + key_loss
                    key_route_sum += float(key_meta["routing_loss"])
                    key_orth_sum += float(key_meta["orth_loss"])
                    key_top1_sum += float(key_meta["top1"])
                    key_lifetime_sum += float(key_meta["lifetime_loss"])
                    key_future_steal_sum += float(key_meta["future_steal"])
                    key_count += 1

                if self.cur_task > 0 and self.block_weight_orth_lambda > 0.0:
                    block_weights = self._active_network().image_encoder.block_weights
                    loss = loss + self.block_weight_orth_lambda * _block_weight_orthogonality_loss(
                        block_weights[: self.cur_task],
                        block_weights[self.cur_task],
                    )

                if self.cur_task >= self.sar_warmup and self.sar_lambda > 0.0:
                    sar_loss = self._active_network().compute_sar_loss()
                    loss = loss + self.sar_lambda * sar_loss
                    sar_sum += float(sar_loss.detach().item())

                loss.backward()
                self._project_current_intrinsic_shadow_gradient()
                self._project_current_carm_residual(gradient=True)
                optimizer.step()
                self._record_core_trust_diagnostics(optimizer)
                self._project_current_intrinsic_shadow_key()
                self._project_current_carm_residual()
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
                "[ecrlora][train] task=%d epoch=%d/%d loss=%.4f ce=%.4f cp=%.4f sar=%.4f cer=%.4f mix=%.4f rcrd=%.4f rcrd_core_ce=%.4f rcrd_cos=%.4f rcrd_core_acc=%.3f paics=%.4f paics_acc=%.3f paics_margin=%.4f orac=%.4f orac_margin=%.4f orac_satisfied=%.3f ikr=%.4f iko=%.4f ik_lifetime=%.4f ik_future_steal=%.3f ik_top1=%.3f terminal_router=%.4f terminal_router_top1=%.3f rsid=%.4f acc=%.2f",
                self.cur_task,
                epoch + 1,
                effective_epochs,
                total_loss / max(1, total),
                ce_sum / max(1, total),
                hierarchical_cp_sum / max(1, len(train_loader)),
                sar_sum / max(1, len(train_loader)),
                cer_sum / max(1, cer_count),
                mix_sum / max(1, mix_count),
                rcrd_sum / max(1, rcrd_count),
                rcrd_core_ce_sum / max(1, rcrd_count),
                rcrd_cosine_sum / max(1, rcrd_count),
                rcrd_acc_sum / max(1, rcrd_count),
                paics_sum / max(1, paics_count),
                paics_acc_sum / max(1, paics_count),
                paics_margin_sum / max(1, paics_count),
                orac_sum / max(1, orac_count),
                orac_margin_sum / max(1, orac_count),
                orac_satisfied_sum / max(1, orac_count),
                key_route_sum / max(1, key_count),
                key_orth_sum / max(1, key_count),
                key_lifetime_sum / max(1, key_count),
                key_future_steal_sum / max(1, key_count),
                key_top1_sum / max(1, key_count),
                terminal_router_sum / max(1, len(train_loader)),
                terminal_router_top1_sum / max(1, len(train_loader)),
                terminal_interface_distill_sum / max(1, len(train_loader)),
                acc,
            )
            if bcrc_count > 0:
                logging.info(
                    "[ecrlora][bcrc] task=%d epoch=%d/%d candidate_ce=%.4f "
                    "true_win=%.3f true_margin=%.4f historical_k=%d "
                    "core_weighted=%s",
                    self.cur_task,
                    epoch + 1,
                    effective_epochs,
                    bcrc_sum / bcrc_count,
                    bcrc_true_win_sum / bcrc_count,
                    bcrc_margin_sum / bcrc_count,
                    min(
                        max(0, int(self.bounded_candidate_train_k) - 1),
                        int(self.cur_task),
                    ),
                    str(bool(self.bounded_candidate_core_weighting)),
                )

        if self._skip_shared_consolidation_current():
            # An admitted task is represented by a frozen physical trunk plus
            # its private trainable tail.  Do not let its gradients alter the
            # evolving core or its Fisher state; consolidation is triggered
            # only when admission creates a new physical trunk.
            self._active_network().zero_grad(set_to_none=True)
            self._precision_ready = True
            logging.info(
                "[ecrlora][event-consolidation] task=%d shared_core_update=skipped",
                self.cur_task,
            )
        else:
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
            _fisher_importance_loss(
                logits,
                targets,
                logit_reversal=self.fisher_logit_reversal,
            ).backward()
            network.accumulate_task_precision()
            seen += 1

        network.finalize_task_precision(seen)
        network.zero_grad(set_to_none=True)
        for param, requires_grad in original_requires_grad:
            param.requires_grad_(requires_grad)
        logging.info(
            "[ecrlora][fisher] task=%d estimated from %d batches mode=%s",
            self.cur_task,
            seen,
            "logit_reversal" if self.fisher_logit_reversal else "standard",
        )
        self._precision_ready = True

    def _estimate_current_activation_energy(self):
        """Measure final-model LoRA-A projection energy on current-task data.

        This is enabled only for ``basis_energy`` consolidation.  Accumulation
        happens inside each shared LoRA branch, so every layer observes the
        exact LayerNorm activation that its q/v update consumes.  A value of
        zero for ``activation_energy_batches`` means the complete loader.
        """
        network = self._active_network()
        if not getattr(network, "shared_attn_modules", []):
            self._activation_energy_ready = True
            return
        if not hasattr(self, "train_loader"):
            raise RuntimeError("activation-energy estimation requires train_loader")

        network.to(self.device)
        was_training = bool(network.training)
        network.eval()
        network.begin_task_activation_energy()
        seen = 0
        maximum = int(self.activation_energy_batches)
        try:
            with torch.no_grad():
                for _, inputs, targets in self.train_loader:
                    if maximum > 0 and seen >= maximum:
                        break
                    inputs = inputs.to(self.device, non_blocking=True)
                    targets = targets.to(self.device, non_blocking=True)
                    mask = (targets >= self.known_classes).nonzero().view(-1)
                    if mask.numel() == 0:
                        continue
                    inputs = torch.index_select(inputs, 0, mask)
                    network(inputs, self.cur_task)
                    seen += 1
        finally:
            counts = network.finalize_task_activation_energy()
            network.train(was_training)

        if counts and min(int(value) for value in counts) <= 0:
            raise RuntimeError("activation-energy estimator observed no tokens")
        logging.info(
            "[ecrlora][activation-energy] task=%d estimated from %d batches "
            "tokens_per_branch=%d",
            self.cur_task,
            seen,
            min(counts) if counts else 0,
        )
        self._activation_energy_ready = True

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
        current_route_is_shared = (
            self.cur_task >= 0
            and network.active_adapter_id(self.cur_task) != int(self.cur_task)
        )
        freeze_shared_for_event = (
            current_route_is_shared and self.freeze_shared_on_reuse
        )
        train_terminal_novelty = (
            int(getattr(network, "terminal_novelty_rank", 0)) > 0
            and (
                bool(getattr(network, "terminal_residual_only", False))
                or (
                    current_route_is_shared
                    and self.recycle_mode == "prototype_reuse_terminal"
                )
            )
        )
        train_lastblock_tail = (
            current_route_is_shared
            and self.recycle_mode == "prototype_reuse_lastblock"
        )
        tail_block_index = int(network.image_encoder.residual_tail_start_index())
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
            # Exact suffix matching is required once task ids reach two
            # digits: ``block_weights.1`` must not unfreeze 10..19.
            is_block_weight = self._is_current_block_weight_parameter(name, self.cur_task)
            is_proxy = name.startswith("proxy_fc.") or (
                self.online_affine_head_enabled
                and name.startswith(
                    "online_affine_heads.{}.".format(int(self.cur_task))
                )
            )
            is_terminal_novelty = (
                name.startswith(f"terminal_novelty_A.{self.cur_task}.")
                or name.startswith(f"terminal_novelty_B.{self.cur_task}.")
            )
            is_intrinsic_shadow = (
                name == "intrinsic_shadow_keys.{}".format(self.cur_task)
            )
            is_terminal_router_key = (
                name == "terminal_router_keys.{}".format(self.cur_task)
            )

            if is_current_specific and (
                not current_route_is_shared
                or (
                    train_lastblock_tail
                    and any(
                        f"blocks.{block_index}." in name
                        for block_index in range(tail_block_index, len(network.image_encoder.blocks))
                    )
                )
            ):
                if ".lora_A." in name and self.freeze_A_specific:
                    continue
                param.requires_grad_(True)
            elif is_shared_new:
                if freeze_shared_for_event:
                    continue
                if ".lora_A." in name and freeze_shared_A:
                    continue
                freeze_list_active = (
                    not self.shared_new_freeze_layers_after_task0
                    or self.cur_task > 0
                )
                if freeze_list_active and any(
                    f"blocks.{idx}." in name
                    for idx in self.shared_new_freeze_layers
                ):
                    continue
                param.requires_grad_(True)
            elif is_block_weight and (not current_route_is_shared or train_lastblock_tail):
                param.requires_grad_(not (self.freeze_block_weight or self.disable_learned_block_weight))
            elif is_proxy:
                param.requires_grad_(True)
            elif is_terminal_novelty and train_terminal_novelty:
                param.requires_grad_(True)
            elif is_intrinsic_shadow:
                param.requires_grad_(True)
            elif is_terminal_router_key and self.terminal_router_lambda > 0.0:
                param.requires_grad_(True)
            elif (
                bool(getattr(network, "hierarchical_lora_router_enabled", False))
                and (
                    name.startswith(
                        "hierarchical_class_perceptrons.{}.".format(self.cur_task)
                    )
                    or name.startswith(
                        "hierarchical_policy_routers.{}.".format(self.cur_task)
                    )
                )
            ):
                param.requires_grad_(True)

    @torch.no_grad()
    def _capture_premerge_feature_interface(self, test_loader, network):
        if not self.feature_drift_audit or self.cur_task <= 0:
            return None
        image_parts = []
        target_parts = []
        feature_parts = []
        seen_tasks = int(self.cur_task) + 1
        quota = max(1, int(self.feature_drift_max_samples) // seen_tasks)
        counts = torch.zeros(seen_tasks, dtype=torch.long)
        was_training = bool(network.training)
        network.eval()
        for _, inputs, targets in test_loader:
            if bool((counts >= quota).all()):
                break
            targets = targets.long()
            batch_tasks = torch.div(
                targets,
                self.increment,
                rounding_mode="floor",
            )
            selected_rows = []
            for task_id in batch_tasks.unique(sorted=True).tolist():
                task_id = int(task_id)
                if not 0 <= task_id < seen_tasks:
                    continue
                available = quota - int(counts[task_id].item())
                if available <= 0:
                    continue
                rows = torch.nonzero(
                    batch_tasks == task_id,
                    as_tuple=False,
                ).flatten()[:available]
                selected_rows.append(rows)
                counts[task_id] += int(rows.numel())
            if not selected_rows:
                continue
            selected_rows = torch.cat(selected_rows, dim=0).sort().values
            inputs = inputs.index_select(0, selected_rows)
            targets = targets.index_select(0, selected_rows)
            task_ids = torch.div(targets, self.increment, rounding_mode="floor")
            gpu_inputs = inputs.to(self.device, non_blocking=True)
            features = network.oracle_task_interface_features(
                gpu_inputs,
                task_ids.to(self.device),
                use_new=False,
            )
            image_parts.append(inputs.detach().cpu().clone())
            target_parts.append(targets.detach().cpu().clone())
            feature_parts.append(features.detach().float().cpu())
        network.train(was_training)
        return {
            "images": torch.cat(image_parts, dim=0),
            "targets": torch.cat(target_parts, dim=0),
            "features": torch.cat(feature_parts, dim=0),
        }

    @torch.no_grad()
    def _finish_feature_interface_audit(self, reference, network):
        if reference is None:
            return None
        images = reference["images"]
        targets = reference["targets"]
        post_parts = []
        was_training = bool(network.training)
        network.eval()
        for offset in range(0, int(images.size(0)), self.batch_size):
            batch = images[offset : offset + self.batch_size].to(
                self.device, non_blocking=True
            )
            batch_targets = targets[offset : offset + self.batch_size]
            task_ids = torch.div(
                batch_targets,
                self.increment,
                rounding_mode="floor",
            ).to(self.device)
            post_parts.append(
                network.oracle_task_interface_features(
                    batch,
                    task_ids,
                    use_new=True,
                ).detach().float().cpu()
            )
        network.train(was_training)
        before = reference["features"]
        after = torch.cat(post_parts, dim=0)
        cosine = torch.nn.functional.cosine_similarity(before, after, dim=1)
        relative_l2 = (after - before).norm(dim=1) / before.norm(dim=1).clamp_min(
            1.0e-8
        )
        task_ids = torch.div(targets, self.increment, rounding_mode="floor")

        def summarize(rows):
            if not bool(rows.any()):
                return {
                    "samples": 0,
                    "cosine_mean": None,
                    "relative_l2_mean": None,
                }
            return {
                "samples": int(rows.sum().item()),
                "cosine_mean": float(cosine[rows].mean().item()),
                "relative_l2_mean": float(relative_l2[rows].mean().item()),
            }

        payload = {
            "task": int(self.cur_task),
            "mode": "forced_true_residual_premerge_core_vs_postmerge_core",
            "overall": summarize(torch.ones_like(task_ids, dtype=torch.bool)),
            "historical": summarize(task_ids < int(self.cur_task)),
            "current": summarize(task_ids == int(self.cur_task)),
            "per_task": {
                str(task_id): summarize(task_ids == int(task_id))
                for task_id in task_ids.unique(sorted=True).tolist()
            },
        }
        logging.info(
            "[ecrlora][feature-drift] %s",
            json.dumps(payload, sort_keys=True),
        )
        output = Path(str(self.args["logfilename"]) + "_feature_drift.jsonl")
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, sort_keys=True) + "\n")
        return payload

    @torch.no_grad()
    def _collect_indexed_core_features(self, network, use_new):
        """Collect a deterministic current-task Core view without retaining images."""
        if not hasattr(self, "train_loader_for_protonet"):
            raise RuntimeError("classifier alignment transport needs the current loader")
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        torch_state = torch.get_rng_state()
        cuda_state = (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        )
        was_training = bool(network.training)
        index_parts = []
        feature_parts = []
        network.eval()
        try:
            for indices, inputs, _ in self.train_loader_for_protonet:
                inputs = inputs.to(self.device, non_blocking=True)
                features = network.forward_core_features(
                    inputs,
                    use_new=bool(use_new),
                )
                index_parts.append(torch.as_tensor(indices).detach().long().cpu())
                feature_parts.append(features.detach().float().cpu())
        finally:
            network.train(was_training)
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            torch.set_rng_state(torch_state)
            if cuda_state is not None:
                torch.cuda.set_rng_state_all(cuda_state)
        return {
            "indices": torch.cat(index_parts, dim=0),
            "features": torch.cat(feature_parts, dim=0),
        }

    @staticmethod
    def _match_indexed_core_features(old_reference, new_reference):
        old_indices = old_reference["indices"].long()
        new_indices = new_reference["indices"].long()
        old_order = old_indices.argsort()
        new_order = new_indices.argsort()
        old_indices = old_indices.index_select(0, old_order)
        new_indices = new_indices.index_select(0, new_order)
        if old_indices.shape != new_indices.shape or not torch.equal(
            old_indices,
            new_indices,
        ):
            raise RuntimeError("Core transport passes observed different samples")
        if int(torch.unique(old_indices).numel()) != int(old_indices.numel()):
            raise RuntimeError("Core transport loader contains duplicate sample indices")
        return (
            old_reference["features"].index_select(0, old_order),
            new_reference["features"].index_select(0, new_order),
        )

    def _test(self, test_loader):
        restore_shared = None
        fc_state = None
        network = self._active_network()
        alignment_transport_reference = None
        if (
            bool(getattr(network, "classifier_alignment_enabled", False))
            and bool(
                getattr(network, "classifier_alignment_transport_enabled", False)
            )
            and self.cur_task > 0
        ):
            alignment_transport_reference = self._collect_indexed_core_features(
                network,
                use_new=False,
            )
        drift_reference = self._capture_premerge_feature_interface(
            test_loader,
            network,
        )
        if self.evaluate_merged and not self._skip_shared_consolidation_current():
            if not self._precision_ready:
                self._estimate_current_precision()
            if (
                self.core_merge_mode == "basis_energy"
                and not self._activation_energy_ready
            ):
                self._estimate_current_activation_energy()
            restore_shared = network.backup_shared_state()
            fc_state = copy.deepcopy(network.fc.state_dict()) if getattr(network, "fc", None) is not None else None
            network.merge_shared_new_into_core(
                damping=self.fisher_damping,
                rho=self.fisher_precision_rho,
                update_precision=False,
                reset_new=True,
                sparse_parameter_budget=self.core_merge_sparse_parameter_budget,
                sparse_selection=self.core_merge_sparse_selection,
                merge_mode=self.core_merge_mode,
                merge_energy_gamma=self.core_merge_energy_gamma,
            )
            if hasattr(self, "train_loader_for_protonet"):
                network.replace_fc(self.train_loader_for_protonet)
                self._fit_current_task_end_affine_head("temporary_merged_eval")

        alignment_transport = None
        if alignment_transport_reference is not None:
            new_reference = self._collect_indexed_core_features(
                network,
                use_new=True,
            )
            old_features, new_features = self._match_indexed_core_features(
                alignment_transport_reference,
                new_reference,
            )
            alignment_transport = network.transport_classifier_alignment_statistics(
                old_features,
                new_features,
                historical_class_count=self.known_classes,
            )

        self._finish_feature_interface_audit(drift_reference, network)

        if bool(getattr(network, "classifier_alignment_enabled", False)):
            # The alignment pass is an evaluation-only stage.  Iterating its
            # train loader must not advance the global RNG and silently change
            # the augmentation trajectory of the next continual task.
            alignment_python_rng = random.getstate()
            alignment_numpy_rng = np.random.get_state()
            alignment_torch_rng = torch.get_rng_state()
            alignment_cuda_rng = (
                torch.cuda.get_rng_state_all()
                if torch.cuda.is_available()
                else None
            )
            try:
                statistics = network.update_classifier_alignment_statistics(
                    self.train_loader_for_protonet,
                    self.cur_task,
                    use_new=True,
                )
                alignment = network.fit_classifier_alignment(
                    task_count=self.cur_task + 1,
                    seed=1009 + int(self.cur_task),
                )
            finally:
                random.setstate(alignment_python_rng)
                np.random.set_state(alignment_numpy_rng)
                torch.set_rng_state(alignment_torch_rng)
                if alignment_cuda_rng is not None:
                    torch.cuda.set_rng_state_all(alignment_cuda_rng)
            logging.info(
                "[ecrlora][classifier-alignment] transport=%s stats=%s fit=%s",
                json.dumps(alignment_transport, sort_keys=True),
                json.dumps(statistics, sort_keys=True),
                json.dumps(alignment, sort_keys=True),
            )

        self.network.eval()
        y_pred, y_true = [], []
        y_pred_with_task = []
        y_task_pred, y_task_true = [], []
        router_selected = []
        router_policy_selected = []
        router_evidence = []
        router_true_tasks = []
        # Kept for compatibility with BaseLearner consumers.  Task mapping and
        # task-aware slicing below use the real initial/incremental boundaries.
        self.class_num = self.increment

        try:
            for _, inputs, targets in test_loader:
                inputs = inputs.to(self.device, non_blocking=True)
                targets = targets.to(self.device, non_blocking=True)
                with torch.no_grad():
                    if self.router_diagnostics_enabled:
                        outputs, route_info = network.interface(
                            inputs,
                            return_info=True,
                        )
                    else:
                        outputs = network.interface(inputs)
                        route_info = None

                predicts = torch.topk(outputs, k=self.topk, dim=1, largest=True, sorted=True)[1]
                y_pred.append(tensor2numpy(predicts.view(-1)))
                y_true.append(tensor2numpy(targets))

                task_pred = _incremental_task_ids(
                    predicts.view(-1),
                    self.init_cls,
                    self.increment,
                )
                task_true = _incremental_task_ids(
                    targets,
                    self.init_cls,
                    self.increment,
                )
                y_task_pred.append(task_pred.cpu())
                y_task_true.append(task_true.cpu())
                if route_info is not None:
                    selected = route_info.get("selected_task_ids")
                    selected_policies = route_info.get("selected_policy_ids")
                    evidence = route_info.get("task_evidence")
                    if selected is not None:
                        router_selected.append(
                            torch.as_tensor(selected).detach().long().cpu()
                        )
                        router_true_tasks.append(task_true.detach().long().cpu())
                    if selected_policies is not None:
                        router_policy_selected.append(
                            torch.as_tensor(selected_policies).detach().long().cpu()
                        )
                    if evidence is not None:
                        router_evidence.append(
                            torch.as_tensor(evidence).detach().float().cpu()
                        )

                task_aware = _task_aware_predictions(
                    outputs,
                    task_true,
                    self.init_cls,
                    self.increment,
                )
                y_pred_with_task.append(tensor2numpy(task_aware))
        finally:
            if restore_shared is not None:
                network.restore_shared_state(restore_shared)
            if fc_state is not None:
                network.fc.load_state_dict(fc_state)

        if router_selected:
            selected = torch.cat(router_selected, dim=0)
            if selected.ndim == 1:
                selected = selected[:, None]
            true_tasks = torch.cat(router_true_tasks, dim=0)
            primary_correct = selected[:, 0] == true_tasks
            payload = {
                "task": int(self.cur_task),
                "samples": int(true_tasks.numel()),
                "residuals_per_sample": int(selected.size(1)),
                "primary_task_recall": float(
                    primary_correct.float().mean().item() * 100.0
                ),
                "true_task_candidate_coverage": float(
                    (selected == true_tasks[:, None]).any(dim=1).float().mean().item()
                    * 100.0
                ),
            }
            policy_selected = None
            if router_policy_selected:
                policy_selected = torch.cat(router_policy_selected, dim=0)
                if policy_selected.ndim == 1:
                    policy_selected = policy_selected[:, None]
                payload.update(
                    {
                        "policies_per_sample": int(policy_selected.size(1)),
                        "level1_policy_top1_recall": float(
                            (policy_selected[:, 0] == true_tasks)
                            .float()
                            .mean()
                            .item()
                            * 100.0
                        ),
                        "level1_policy_candidate_coverage": float(
                            (policy_selected == true_tasks[:, None])
                            .any(dim=1)
                            .float()
                            .mean()
                            .item()
                            * 100.0
                        ),
                    }
                )
            if router_evidence:
                evidence = torch.cat(router_evidence, dim=0)
                order = evidence.argsort(dim=1, descending=True)
                true_rank = (order == true_tasks[:, None]).nonzero(
                    as_tuple=False
                )[:, 1]
                top_values = evidence.topk(
                    min(2, int(evidence.size(1))), dim=1
                ).values
                margin = (
                    top_values[:, 0] - top_values[:, 1]
                    if int(top_values.size(1)) > 1
                    else torch.full_like(top_values[:, 0], float("inf"))
                )
                evidence_primary_correct = primary_correct
                if policy_selected is not None:
                    evidence_primary_correct = policy_selected[:, 0] == true_tasks
                correct_margin = margin[evidence_primary_correct]
                incorrect_margin = margin[~evidence_primary_correct]
                payload.update(
                    {
                        "mean_reciprocal_rank": float(
                            (1.0 / (true_rank.float() + 1.0)).mean().item()
                        ),
                        "top1_margin_mean": float(margin.mean().item()),
                        "correct_primary_margin_mean": (
                            float(correct_margin.mean().item())
                            if int(correct_margin.numel()) > 0
                            else None
                        ),
                        "incorrect_primary_margin_mean": (
                            float(incorrect_margin.mean().item())
                            if int(incorrect_margin.numel()) > 0
                            else None
                        ),
                        "rank_recall": {
                            str(k): float(
                                (true_rank < k).float().mean().item() * 100.0
                            )
                            for k in range(
                                1,
                                min(5, int(evidence.size(1))) + 1,
                            )
                        },
                    }
                )
            logging.info(
                "[ecrlora][router-diagnostics] %s",
                json.dumps(payload, sort_keys=True),
            )
            output = Path(
                str(self.args["logfilename"]) + "_router_diagnostics.jsonl"
            )
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, sort_keys=True) + "\n")

        return (
            np.concatenate(y_pred),
            np.concatenate(y_pred_with_task),
            np.concatenate(y_true),
            torch.cat(y_task_pred),
            torch.cat(y_task_true),
        )

    def _evaluate(self, y_pred, y_true):
        grouped = _incremental_grouped_accuracy(
            y_pred,
            y_true,
            self.known_classes,
            self.init_cls,
            self.increment,
        )
        return {"grouped": grouped, "top1": grouped["total"]}
