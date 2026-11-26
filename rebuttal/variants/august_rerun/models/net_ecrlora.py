import copy
import math

import numpy as np
import torch
import torch.nn as nn

from models.modules.linears import CosineLinear
from models.carm_activation_protection import update_fixed_rank_activation_sketch
from models.forward_mixture_transport import (
    balanced_sinkhorn_mixture,
    fit_shared_low_rank_transport,
    transport_diagonal_mixture,
)
from models.vit_ecrlora import (
    Attention_LoRA,
    _create_vision_transformer,
    _weighted_lora_sum_to_lora,
)


def factorized_core_prior_logits(residual_logits, core_classifier_logits, ranges):
    """Combine a joint Core task posterior with Residual within-task posteriors."""
    if residual_logits.ndim != 2 or core_classifier_logits.ndim != 2:
        raise ValueError("classifier logits must be rank-two tensors")
    if residual_logits.shape != core_classifier_logits.shape:
        raise ValueError("Core and Residual logits must have identical shapes")
    if not ranges:
        raise ValueError("at least one task range is required")
    task_log_evidence = torch.stack(
        [
            torch.logsumexp(core_classifier_logits[:, start:end], dim=1)
            for start, end in ranges
        ],
        dim=1,
    )
    task_log_prior = torch.log_softmax(task_log_evidence, dim=1)
    return torch.cat(
        [
            torch.log_softmax(residual_logits[:, start:end], dim=1)
            + task_log_prior[:, task_id : task_id + 1]
            for task_id, (start, end) in enumerate(ranges)
        ],
        dim=1,
    )


def additive_core_prior_logits(
    residual_logits,
    core_classifier_logits,
    ranges,
    beta=1.0,
    prior_score="log_probability",
):
    """Add a Core-CA task log-prior to raw Residual class logits."""
    if residual_logits.ndim != 2 or core_classifier_logits.ndim != 2:
        raise ValueError("classifier logits must be rank-two tensors")
    if residual_logits.shape != core_classifier_logits.shape:
        raise ValueError("Core and Residual logits must have identical shapes")
    if not ranges:
        raise ValueError("at least one task range is required")
    task_log_evidence = torch.stack(
        [
            torch.logsumexp(core_classifier_logits[:, start:end], dim=1)
            for start, end in ranges
        ],
        dim=1,
    )
    prior_score = str(prior_score).lower().replace("-", "_")
    if prior_score == "log_probability":
        task_prior = torch.log_softmax(task_log_evidence, dim=1)
    elif prior_score == "probability":
        task_prior = torch.softmax(task_log_evidence, dim=1)
    else:
        raise ValueError("unsupported additive Core prior score")
    beta = float(beta)
    return torch.cat(
        [
            residual_logits[:, start:end]
            + beta * task_prior[:, task_id : task_id + 1]
            for task_id, (start, end) in enumerate(ranges)
        ],
        dim=1,
    )


def future_class_intrusion_loss(
    cosine_logits,
    targets,
    class_task_ids,
    margin=0.0,
    temperature=0.05,
):
    """Keep future-task classifiers outside regions occupied by old classes.

    ``cosine_logits`` are unscaled cosine similarities from a normalized Core
    feature to every normalized class weight.  For an old-class feature, the
    loss compares its true-class similarity with the strongest class that was
    introduced in a later task.  Samples from the latest task have no future
    competitor and therefore contribute no loss.

    The softplus is a smooth angular hinge.  A positive ``margin`` requires the
    true old-class similarity to exceed every future-class similarity by that
    amount.  Keeping this helper independent of the model makes the temporal
    direction of the constraint explicit and testable.
    """
    if cosine_logits.ndim != 2:
        raise ValueError("cosine logits must be a rank-two tensor")
    targets = torch.as_tensor(targets, device=cosine_logits.device, dtype=torch.long)
    class_task_ids = torch.as_tensor(
        class_task_ids,
        device=cosine_logits.device,
        dtype=torch.long,
    )
    if targets.ndim != 1 or int(targets.numel()) != int(cosine_logits.size(0)):
        raise ValueError("targets must contain one class id per logit row")
    if class_task_ids.ndim != 1 or int(class_task_ids.numel()) != int(
        cosine_logits.size(1)
    ):
        raise ValueError("class task ids must contain one task id per class")
    if not 0.0 < float(temperature):
        raise ValueError("intrusion temperature must be positive")
    if float(margin) < 0.0:
        raise ValueError("intrusion margin must be non-negative")
    if targets.numel() and (
        int(targets.min().item()) < 0
        or int(targets.max().item()) >= int(cosine_logits.size(1))
    ):
        raise ValueError("targets contain a class outside the logit range")

    target_tasks = class_task_ids.index_select(0, targets)
    future_mask = class_task_ids.view(1, -1) > target_tasks.view(-1, 1)
    valid = future_mask.any(dim=1)
    if not bool(valid.any()):
        # Preserve a differentiable zero so this helper is safe at task one.
        return cosine_logits.sum() * 0.0

    valid_logits = cosine_logits[valid]
    valid_targets = targets[valid]
    future_max = valid_logits.masked_fill(~future_mask[valid], -torch.inf).max(dim=1).values
    true_similarity = valid_logits.gather(1, valid_targets[:, None]).squeeze(1)
    violation = future_max - true_similarity + float(margin)
    return torch.nn.functional.softplus(violation / float(temperature)).mean()


@torch.no_grad()
def _realign_classifier_blocks_for_routes(
    weight,
    route_ids,
    classes_per_task,
    feature_dim,
):
    """Return classifier weights aligned to a causal residual-route map.

    ECR's expanding cosine classifier already stores, for every newly arrived
    class, a prototype in every residual coordinate that existed at that
    boundary.  Hence task ``t`` can be rebound post training to any causal
    route ``r <= t`` by copying its class rows from feature block ``r`` into
    the diagonal block consumed by ``forward_all(..., task_id=t)``.

    Route representatives must be fixed points.  This makes the operation a
    pure coordinate relabeling and prevents silently copying prototypes from a
    residual that is itself redirected elsewhere.
    """
    if weight.ndim != 2:
        raise ValueError("classifier weight must be a matrix")
    route_ids = [int(value) for value in route_ids]
    task_count = len(route_ids)
    classes_per_task = int(classes_per_task)
    feature_dim = int(feature_dim)
    if task_count <= 0 or classes_per_task <= 0 or feature_dim <= 0:
        raise ValueError("task, class, and feature dimensions must be positive")
    if int(weight.size(0)) < task_count * classes_per_task:
        raise ValueError("classifier has too few class rows for the route map")
    if int(weight.size(1)) < task_count * feature_dim:
        raise ValueError("classifier has too few feature blocks for the route map")
    for task_id, route_id in enumerate(route_ids):
        if not 0 <= route_id <= task_id:
            raise ValueError("every route must be causal: 0 <= route[t] <= t")
        if route_ids[route_id] != route_id:
            raise ValueError("route representatives must map to themselves")

    source = weight.detach().clone()
    output = weight.detach().clone()
    for task_id, route_id in enumerate(route_ids):
        class_start = task_id * classes_per_task
        class_end = class_start + classes_per_task
        source_start = route_id * feature_dim
        source_end = source_start + feature_dim
        target_start = task_id * feature_dim
        target_end = target_start + feature_dim
        prototype_block = source[
            class_start:class_end,
            source_start:source_end,
        ]
        if not bool((prototype_block.float().norm(dim=1) > 0.0).all()):
            raise ValueError(
                "requested route lacks causal prototypes for task {}".format(
                    task_id
                )
            )
        output[class_start:class_end, target_start:target_end].copy_(
            prototype_block
        )
    return output


class ECRLoRANet(nn.Module):
    """Evolving shared-core and task-residual network."""

    def __init__(self, args):
        super().__init__()
        self.init_cls = int(args["init_cls"])
        self.increment = int(args["increment"])
        self.fc = None
        self.proxy_fc = None
        self._cur_task = -1
        self._device = args["device"][0]
        self._num_tasks = int(args["sessions"])
        self.online_affine_head_enabled = bool(
            args.get("online_affine_head_enabled", False)
        )
        self.online_affine_head_init_seed = int(
            args.get("online_affine_head_init_seed", 260923)
        )
        self.online_affine_experiment_seed = int(args.get("seed", 0))
        self.online_affine_heads = nn.ModuleList()
        self.task_end_affine_head_enabled = bool(
            args.get("task_end_affine_head_enabled", False)
        )
        if self.online_affine_head_enabled and self.task_end_affine_head_enabled:
            raise ValueError(
                "online affine and task-end affine classifiers are mutually exclusive"
            )
        # These heads are fitted only after the ordinary ECR optimization has
        # finished.  They never send gradients into the feature extractor.
        self.task_end_affine_heads = nn.ModuleList()

        # A task normally owns one residual route.  Optional admission-control
        # experiments may bind a new task to a frozen historical route instead.
        # The buffer makes that decision checkpoint-persistent, while the Python
        # list avoids a GPU synchronization for every route lookup at inference.
        self.register_buffer(
            "_task_route_state",
            torch.arange(self._num_tasks, dtype=torch.long),
        )
        self.register_buffer(
            "_task_tail_state",
            torch.arange(self._num_tasks, dtype=torch.long),
        )
        self._task_route_ids = list(range(self._num_tasks))
        self._task_tail_ids = list(range(self._num_tasks))

        self.feature_dim = 768
        self.angular_loss_enabled = bool(args.get("angular_loss_enabled", False))
        self.angular_temperature = float(args.get("angular_temperature", 0.1))
        if self.angular_temperature <= 0.0:
            raise ValueError("angular temperature must be positive")
        self.seed_A_from_core = bool(args.get("seed_A_from_core", True))
        self.reinit_shared_new_each_task = bool(args.get("reinit_shared_new_each_task", True))
        self.exact_prefix_cache_enabled = bool(args.get("exact_prefix_cache_enabled", False))
        # Opt-in training-aligned additive residual memory.  Ordinary ECR keeps
        # one nonlinear suffix per task.  In this mode every new residual is
        # trained in the presence of the frozen historical residual bank, so
        # deployment can evaluate their exact sum in one suffix.  The default
        # remains false to preserve all existing checkpoints and inference.
        self.additive_residual_training = bool(
            args.get("additive_residual_training", False)
        )
        self.sparse_composition_training = bool(
            args.get("sparse_composition_training", False)
        )
        self.sparse_composition_primary_weight = float(
            args.get("sparse_composition_primary_weight", 0.75)
        )
        self.sparse_composition_adaptive_inference_weight = bool(
            args.get("sparse_composition_adaptive_inference_weight", False)
        )
        self.sparse_composition_adaptive_weight_temperature = float(
            args.get("sparse_composition_adaptive_weight_temperature", 2.0)
        )
        jitter_min = args.get("sparse_composition_train_weight_min", None)
        jitter_max = args.get("sparse_composition_train_weight_max", None)
        if (jitter_min is None) != (jitter_max is None):
            raise ValueError(
                "sparse composition train weight bounds must be set together"
            )
        self.sparse_composition_train_weight_min = (
            None if jitter_min is None else float(jitter_min)
        )
        self.sparse_composition_train_weight_max = (
            None if jitter_max is None else float(jitter_max)
        )
        self.sparse_composition_random_support_training = bool(
            args.get("sparse_composition_random_support_training", False)
        )
        self.sparse_composition_dynamic_causal_support = bool(
            args.get("sparse_composition_dynamic_causal_support", False)
        )
        # Training remains causal because future residuals do not yet exist.
        # At final task-agnostic inference, however, an old input may reuse a
        # later residual (the useful CaRE asymmetry).  This opt-in diagnostic
        # selects the strongest non-primary task regardless of task age and is
        # deliberately disabled by default for checkpoint compatibility.
        self.sparse_composition_noncausal_inference = bool(
            args.get("sparse_composition_noncausal_inference", False)
        )
        self.sparse_composition_use_lookahead_oas_router = bool(
            args.get("sparse_composition_use_lookahead_oas_router", False)
        )
        # The original sparse selector uses cosine similarity to class means
        # and a per-task maximum.  This is intentionally retained as the
        # default.  The opt-in LDA selector additionally models within-class
        # scatter at the same cheap routing interface, so no extra backbone or
        # learned router is introduced.
        self.sparse_router_score_mode = str(
            args.get("sparse_router_score_mode", "cosine")
        ).lower().replace("-", "_")
        self.sparse_router_task_evidence = str(
            args.get("sparse_router_task_evidence", "max")
        ).lower().replace("-", "_")
        self.sparse_router_variance_floor = float(
            args.get("sparse_router_variance_floor", 1.0e-4)
        )
        self.sparse_router_variance_shrinkage = float(
            args.get("sparse_router_variance_shrinkage", 0.1)
        )
        # CaRE-inspired two-level policy routing for the 6/6 single-path
        # experiment.  Level 1 selects task-owned policies with normalized CP
        # entropy; selected policies then assign probabilities to historical
        # Residual LoRAs.  Their Top-K LoRAs are fused before MHSA, so this is
        # sparse computation rather than post-hoc sparse aggregation.
        self.hierarchical_lora_router_enabled = bool(
            args.get("hierarchical_lora_router_enabled", False)
        )
        self.hierarchical_router_topm = max(
            1, int(args.get("hierarchical_router_topm", 2))
        )
        self.hierarchical_router_topk = max(
            1, int(args.get("hierarchical_router_topk", 2))
        )
        self.hierarchical_router_temperature = float(
            args.get("hierarchical_router_temperature", 1.0)
        )
        self.hierarchical_router_feature_mode = str(
            args.get("hierarchical_router_feature_mode", "prefix")
        ).lower().replace("-", "_")
        self.hierarchical_router_proxy_scale = float(
            args.get("hierarchical_router_proxy_scale", 0.25)
        )
        self.hierarchical_router_owner_floor = float(
            args.get("hierarchical_router_owner_floor", 0.5)
        )
        if self.hierarchical_router_temperature <= 0.0:
            raise ValueError("hierarchical router temperature must be positive")
        if self.hierarchical_router_feature_mode not in {"prefix", "intrinsic_lora"}:
            raise ValueError("hierarchical router feature mode is unsupported")
        if not 0.0 <= self.hierarchical_router_owner_floor <= 1.0:
            raise ValueError("hierarchical router owner floor must be in [0, 1]")
        if self.sparse_router_score_mode not in {"cosine", "shared_diagonal_lda"}:
            raise ValueError("unsupported sparse router score mode")
        if self.sparse_router_task_evidence not in {"max", "logmeanexp"}:
            raise ValueError("sparse router task evidence must be max or logmeanexp")
        if self.sparse_router_variance_floor <= 0.0:
            raise ValueError("sparse router variance floor must be positive")
        if not 0.0 <= self.sparse_router_variance_shrinkage <= 1.0:
            raise ValueError("sparse router variance shrinkage must be in [0, 1]")
        if (
            self.sparse_composition_use_lookahead_oas_router
            and not bool(args.get("lookahead_oas_enabled", False))
        ):
            raise ValueError(
                "lookahead OAS routing requires lookahead_oas_enabled=true"
            )
        # Full-depth functional decomposition: every Transformer block owns
        # both an evolving shared Core LoRA and a task Residual LoRA.  Routing
        # is completed from the already-required patch tokens before block 0;
        # selected Residual LoRAs are then summed inside Q/K/V, preserving one
        # 12-block trajectory.  It is strictly opt-in and leaves legacy 6/6
        # prefix/suffix routing untouched.
        self.full_depth_sparse_composition = bool(
            args.get("full_depth_sparse_composition", False)
        )
        # Full-depth evolving Core with a routed task-residual suffix.  The
        # first residual position supplies a contextual, already-computed CLS
        # feature for routing; the selected LoRAs are then mixed in Q/K/V and
        # the remaining blocks execute once.  This differs from legacy 6/6
        # sparse composition, which evaluates an extra core-only suffix before
        # routing, and from block-0 full-depth composition, which must route on
        # raw patch tokens.
        self.single_path_sparse_suffix_composition = bool(
            args.get("single_path_sparse_suffix_composition", False)
        )
        if not 0.5 <= self.sparse_composition_primary_weight <= 1.0:
            raise ValueError(
                "sparse_composition_primary_weight must be in [0.5, 1.0]"
            )
        if self.sparse_composition_adaptive_weight_temperature <= 0.0:
            raise ValueError(
                "sparse composition adaptive weight temperature must be positive"
            )
        if self.sparse_composition_train_weight_min is not None:
            if not (
                0.5
                <= self.sparse_composition_train_weight_min
                <= self.sparse_composition_train_weight_max
                <= 1.0
            ):
                raise ValueError(
                    "sparse composition train weight bounds must satisfy "
                    "0.5 <= min <= max <= 1.0"
                )
        if self.additive_residual_training and self.sparse_composition_training:
            raise ValueError(
                "dense additive and sparse composition training are mutually exclusive"
            )
        if self.full_depth_sparse_composition:
            expected_positions = list(range(12))
            if not self.sparse_composition_training:
                raise ValueError(
                    "full_depth_sparse_composition requires sparse_composition_training"
                )
            if list(args.get("shared_pos", [])) != expected_positions:
                raise ValueError(
                    "full_depth_sparse_composition requires shared_pos=[0,...,11]"
                )
            if list(args.get("specific_pos", [])) != expected_positions:
                raise ValueError(
                    "full_depth_sparse_composition requires specific_pos=[0,...,11]"
                )
        if self.single_path_sparse_suffix_composition:
            specific_positions = list(args.get("specific_pos", []))
            if not self.sparse_composition_training:
                raise ValueError(
                    "single_path_sparse_suffix_composition requires sparse_composition_training"
                )
            if self.full_depth_sparse_composition:
                raise ValueError(
                    "single_path_sparse_suffix_composition and full_depth_sparse_composition are mutually exclusive"
                )
            split = min(specific_positions) if specific_positions else -1
            shared_positions = list(args.get("shared_pos", []))
            required_prefix = list(range(split))
            if not all(position in shared_positions for position in required_prefix):
                raise ValueError(
                    "single_path_sparse_suffix_composition requires a fully shared routing prefix"
                )
            if not specific_positions or specific_positions != list(
                range(min(specific_positions), 12)
            ):
                raise ValueError(
                    "single_path_sparse_suffix_composition requires a contiguous non-empty specific suffix"
                )
            if min(specific_positions) <= 0:
                raise ValueError(
                    "single_path_sparse_suffix_composition requires a contextual shared prefix"
                )
        if self.hierarchical_lora_router_enabled:
            if not self.single_path_sparse_suffix_composition:
                raise ValueError(
                    "hierarchical LoRA routing requires single-path sparse suffix composition"
                )
            if self.hierarchical_router_topk > self._num_tasks:
                raise ValueError("hierarchical router Top-K exceeds the task bank")
        self.register_buffer(
            "sparse_composition_support_ids",
            torch.full((self._num_tasks,), -1, dtype=torch.long),
        )
        # Routing and classification deliberately use different feature
        # interfaces.  The former sees a cheap core-only suffix, whereas the
        # latter sees the selected pre-attention LoRA mixture.  Keeping a
        # separate prototype bank prevents comparing core features against
        # prototypes fitted in the routed-mixture coordinate system.
        total_classes = self.init_cls + (self._num_tasks - 1) * self.increment
        # Optional causal statistics for Residual-free semantic look-ahead
        # routing.  Each task contributes only its arriving images after the
        # Core merge.  The stored state is sufficient statistics, not replay.
        self.lookahead_oas_enabled = bool(
            args.get("lookahead_oas_enabled", False)
        )
        self.lookahead_oas_transport_enabled = bool(
            args.get("lookahead_oas_transport_enabled", False)
        )
        self.lookahead_oas_transport_temperature = float(
            args.get("lookahead_oas_transport_temperature", 0.05)
        )
        self.lookahead_oas_transport_rank = int(
            args.get("lookahead_oas_transport_rank", 8)
        )
        self.lookahead_oas_transport_ridge = float(
            args.get("lookahead_oas_transport_ridge", 0.01)
        )
        self.lookahead_oas_transport_mode = str(
            args.get("lookahead_oas_transport_mode", "local")
        )
        # Opt-in MSTC sidecar.  It compresses paired residual-free descriptor
        # drift observed on the arriving task immediately before/after a Core
        # merge.  No images or per-sample descriptors are retained, and the
        # default ECR-LoRA path remains unchanged.
        self.mstc_drift_basis_enabled = bool(
            args.get("mstc_drift_basis_enabled", False)
        )
        self.mstc_drift_rank = max(
            1, int(args.get("mstc_drift_rank", 8))
        )
        # Optional forward-compatible semantic index.  Current classes are
        # summarized once by balanced entropic-OT components.  After every
        # later Core merge, a shared low-rank map fitted from paired current-
        # task descriptors transports all historical component moments.
        self.forward_mixture_enabled = bool(
            args.get("forward_mixture_enabled", False)
        )
        self.forward_mixture_components = max(
            1, int(args.get("forward_mixture_components", 8))
        )
        self.forward_mixture_ot_epsilon = float(
            args.get("forward_mixture_ot_epsilon", 0.05)
        )
        self.forward_mixture_ot_outer_iterations = max(
            1, int(args.get("forward_mixture_ot_outer_iterations", 8))
        )
        self.forward_mixture_ot_sinkhorn_iterations = max(
            1, int(args.get("forward_mixture_ot_sinkhorn_iterations", 40))
        )
        self.forward_mixture_transport_rank = max(
            1, int(args.get("forward_mixture_transport_rank", 8))
        )
        self.forward_mixture_transport_ridge = float(
            args.get("forward_mixture_transport_ridge", 0.01)
        )
        # OAS descriptors are also useful as a retrieval-only sidecar for the
        # unchanged ECR residual bank.  Sparse composition consumes them for a
        # fused path, while exact-shortlist inference consumes the same causal
        # statistics without changing Residual training or execution.
        if self.lookahead_oas_transport_enabled and not self.lookahead_oas_enabled:
            raise ValueError("lookahead OAS transport requires lookahead OAS routing")
        if self.lookahead_oas_transport_temperature <= 0.0:
            raise ValueError("lookahead OAS transport temperature must be positive")
        if self.lookahead_oas_transport_rank <= 0:
            raise ValueError("lookahead OAS transport rank must be positive")
        if self.lookahead_oas_transport_ridge < 0.0:
            raise ValueError("lookahead OAS transport ridge must be non-negative")
        if self.lookahead_oas_transport_mode not in {
            "local",
            "entropy_shrunk_local",
            "low_rank_affine",
            "low_rank_affine_moments",
        }:
            raise ValueError("unknown lookahead OAS transport mode")
        if self.forward_mixture_enabled and not self.lookahead_oas_enabled:
            raise ValueError("forward mixture requires lookahead OAS descriptors")
        if self.forward_mixture_ot_epsilon <= 0.0:
            raise ValueError("forward mixture OT epsilon must be positive")
        if self.forward_mixture_transport_ridge < 0.0:
            raise ValueError("forward mixture transport ridge must be non-negative")
        if self.lookahead_oas_enabled:
            self.register_buffer(
                "lookahead_oas_counts",
                torch.zeros(total_classes, dtype=torch.long),
            )
            self.register_buffer(
                "lookahead_oas_means",
                torch.zeros(total_classes, self.feature_dim),
            )
            self.register_buffer(
                "lookahead_oas_within_scatter",
                torch.zeros(self.feature_dim, self.feature_dim),
            )
            self.register_buffer(
                "lookahead_oas_sample_count",
                torch.zeros((), dtype=torch.long),
            )
            self.register_buffer(
                "lookahead_oas_precision_means",
                torch.zeros(total_classes, self.feature_dim),
            )
            self.register_buffer(
                "lookahead_oas_intercept",
                torch.zeros(total_classes),
            )
            self.register_buffer(
                "lookahead_oas_ready_classes",
                torch.zeros((), dtype=torch.long),
            )
            self.register_buffer(
                "lookahead_oas_shrinkage",
                torch.zeros(()),
            )
        else:
            for name in (
                "lookahead_oas_counts",
                "lookahead_oas_means",
                "lookahead_oas_within_scatter",
                "lookahead_oas_sample_count",
                "lookahead_oas_precision_means",
                "lookahead_oas_intercept",
                "lookahead_oas_ready_classes",
                "lookahead_oas_shrinkage",
            ):
                self.register_buffer(name, None)
        if self.forward_mixture_enabled:
            mixture_shape = (
                total_classes,
                self.forward_mixture_components,
                self.feature_dim,
            )
            weight_shape = (total_classes, self.forward_mixture_components)
            self.register_buffer(
                "forward_mixture_means", torch.zeros(mixture_shape)
            )
            self.register_buffer(
                "forward_mixture_variances", torch.zeros(mixture_shape)
            )
            self.register_buffer(
                "forward_mixture_weights", torch.zeros(weight_shape)
            )
            # Initial moments are retained only as a compact diagnostic
            # control; they are still O(classes * components * dimension) and
            # contain no images or per-example descriptors.
            self.register_buffer(
                "forward_mixture_initial_means", torch.zeros(mixture_shape)
            )
            self.register_buffer(
                "forward_mixture_initial_variances", torch.zeros(mixture_shape)
            )
            self.register_buffer(
                "forward_mixture_ready", torch.zeros(total_classes, dtype=torch.bool)
            )
            self.register_buffer(
                "forward_mixture_transport_updates", torch.zeros((), dtype=torch.long)
            )
            self.register_buffer(
                "forward_mixture_last_explained", torch.zeros(())
            )
            self.register_buffer(
                "forward_mixture_last_mean_shift", torch.zeros(())
            )
        else:
            for name in (
                "forward_mixture_means",
                "forward_mixture_variances",
                "forward_mixture_weights",
                "forward_mixture_initial_means",
                "forward_mixture_initial_variances",
                "forward_mixture_ready",
                "forward_mixture_transport_updates",
                "forward_mixture_last_explained",
                "forward_mixture_last_mean_shift",
            ):
                self.register_buffer(name, None)
        if self.mstc_drift_basis_enabled:
            self.register_buffer(
                "mstc_drift_basis",
                torch.zeros(self.feature_dim, self.mstc_drift_rank),
            )
            self.register_buffer(
                "mstc_drift_singular_values",
                torch.zeros(self.mstc_drift_rank),
            )
            self.register_buffer(
                "mstc_drift_ready_rank",
                torch.zeros((), dtype=torch.long),
            )
            self.register_buffer(
                "mstc_drift_last_task",
                torch.full((), -1, dtype=torch.long),
            )
            self.register_buffer(
                "mstc_drift_updates",
                torch.zeros((), dtype=torch.long),
            )
        else:
            for name in (
                "mstc_drift_basis",
                "mstc_drift_singular_values",
                "mstc_drift_ready_rank",
                "mstc_drift_last_task",
                "mstc_drift_updates",
            ):
                self.register_buffer(name, None)
        # Optional single-interface classifier alignment.  Statistics are
        # collected only from the arriving task, in the exact routed feature
        # space used at deployment.  A balanced diagonal-Gaussian replay then
        # updates only this global head; the legacy block-cosine classifier is
        # retained as a checkpoint-local control and as routing evidence.
        self.classifier_alignment_enabled = bool(
            args.get("classifier_alignment_enabled", False)
        )
        self.classifier_alignment_samples_per_class = max(
            1, int(args.get("classifier_alignment_samples_per_class", 256))
        )
        self.classifier_alignment_epochs = max(
            1, int(args.get("classifier_alignment_epochs", 20))
        )
        self.classifier_alignment_batch_size = max(
            1, int(args.get("classifier_alignment_batch_size", 256))
        )
        self.classifier_alignment_lr = float(
            args.get("classifier_alignment_lr", 0.05)
        )
        self.classifier_alignment_weight_decay = float(
            args.get("classifier_alignment_weight_decay", 1.0e-4)
        )
        self.classifier_alignment_variance_floor = float(
            args.get("classifier_alignment_variance_floor", 1.0e-4)
        )
        self.classifier_alignment_shrinkage = float(
            args.get("classifier_alignment_shrinkage", 0.1)
        )
        self.classifier_alignment_topk = max(
            1, int(args.get("classifier_alignment_topk", 2))
        )
        self.classifier_alignment_score_mode = str(
            args.get("classifier_alignment_score_mode", "max_logit")
        ).lower().replace("-", "_")
        self.classifier_alignment_router_temperature = float(
            args.get("classifier_alignment_router_temperature", 1.0)
        )
        self.classifier_alignment_residual_scale = float(
            args.get("classifier_alignment_residual_scale", 1.0)
        )
        self.classifier_alignment_fit_mode = str(
            args.get("classifier_alignment_fit_mode", "sgd_gaussian")
        ).lower().replace("-", "_")
        self.classifier_alignment_feature_space = str(
            args.get("classifier_alignment_feature_space", "deployment")
        ).lower().replace("-", "_")
        self.classifier_alignment_output_mode = str(
            args.get("classifier_alignment_output_mode", "replace")
        ).lower().replace("-", "_")
        self.classifier_alignment_prior_combination = str(
            args.get("classifier_alignment_prior_combination", "additive")
        ).lower().replace("-", "_")
        self.classifier_alignment_prior_beta = float(
            args.get("classifier_alignment_prior_beta", 1.0)
        )
        self.classifier_alignment_prior_score = str(
            args.get(
                "classifier_alignment_prior_score",
                "log_probability",
            )
        ).lower().replace("-", "_")
        self.classifier_alignment_head_temperature = float(
            args.get("classifier_alignment_head_temperature", 0.0)
        )
        self.classifier_alignment_intrusion_weight = float(
            args.get("classifier_alignment_intrusion_weight", 0.0)
        )
        self.classifier_alignment_intrusion_margin = float(
            args.get("classifier_alignment_intrusion_margin", 0.0)
        )
        self.classifier_alignment_intrusion_temperature = float(
            args.get("classifier_alignment_intrusion_temperature", 0.05)
        )
        self.classifier_alignment_transport_enabled = bool(
            args.get("classifier_alignment_transport_enabled", False)
        )
        self.classifier_alignment_transport_rank = max(
            1, int(args.get("classifier_alignment_transport_rank", 8))
        )
        self.classifier_alignment_transport_ridge = float(
            args.get("classifier_alignment_transport_ridge", 0.01)
        )
        self.classifier_alignment_head = None
        if self.classifier_alignment_enabled:
            core_task_prior = (
                self.classifier_alignment_feature_space == "core"
                and self.classifier_alignment_output_mode == "core_task_prior"
            )
            if self.classifier_alignment_feature_space not in {"deployment", "core"}:
                raise ValueError("unsupported classifier alignment feature space")
            if self.classifier_alignment_output_mode not in {"replace", "core_task_prior"}:
                raise ValueError("unsupported classifier alignment output mode")
            if self.classifier_alignment_prior_combination not in {
                "additive",
                "factorized",
            }:
                raise ValueError("unsupported classifier alignment prior combination")
            if self.classifier_alignment_prior_score not in {
                "log_probability",
                "probability",
            }:
                raise ValueError("unsupported classifier alignment prior score")
            if self.classifier_alignment_head_temperature < 0.0:
                raise ValueError("classifier alignment head temperature must be non-negative")
            if self.classifier_alignment_intrusion_weight < 0.0:
                raise ValueError("classifier alignment intrusion weight must be non-negative")
            if self.classifier_alignment_intrusion_margin < 0.0:
                raise ValueError("classifier alignment intrusion margin must be non-negative")
            if self.classifier_alignment_intrusion_temperature <= 0.0:
                raise ValueError("classifier alignment intrusion temperature must be positive")
            if (
                self.classifier_alignment_intrusion_weight > 0.0
                and self.classifier_alignment_head_temperature <= 0.0
            ):
                raise ValueError(
                    "classifier alignment intrusion protection requires an angular head"
                )
            if self.classifier_alignment_transport_ridge <= 0.0:
                raise ValueError("classifier alignment transport ridge must be positive")
            if self.classifier_alignment_output_mode == "core_task_prior" and not core_task_prior:
                raise ValueError("core-task-prior alignment requires Core features")
            if not core_task_prior and not (
                bool(args.get("terminal_residual_only", False))
                or self.sparse_composition_training
                or self.single_path_sparse_suffix_composition
                or self.full_depth_sparse_composition
            ):
                raise ValueError(
                    "classifier alignment requires a single-feature inference path"
                )
            if not 0.0 <= self.classifier_alignment_shrinkage <= 1.0:
                raise ValueError("classifier alignment shrinkage must be in [0, 1]")
            if self.classifier_alignment_lr <= 0.0:
                raise ValueError("classifier alignment learning rate must be positive")
            if self.classifier_alignment_fit_mode not in {
                "sgd_gaussian",
                "nearest_mean_cosine",
                "shared_diagonal_lda",
            }:
                raise ValueError("unsupported classifier alignment fit mode")
            self.classifier_alignment_head = nn.Linear(
                self.feature_dim,
                total_classes,
                bias=True,
            )
            nn.init.zeros_(self.classifier_alignment_head.weight)
            nn.init.zeros_(self.classifier_alignment_head.bias)
            self.register_buffer(
                "classifier_alignment_means",
                torch.zeros(total_classes, self.feature_dim),
            )
            self.register_buffer(
                "classifier_alignment_variances",
                torch.ones(total_classes, self.feature_dim),
            )
            self.register_buffer(
                "classifier_alignment_counts",
                torch.zeros(total_classes, dtype=torch.long),
            )
            self.register_buffer(
                "classifier_alignment_ready",
                torch.zeros((), dtype=torch.uint8),
            )
        self.register_buffer(
            "sparse_composition_core_prototypes",
            torch.zeros(total_classes, self.feature_dim),
        )
        self.register_buffer(
            "sparse_composition_patch_prototypes",
            torch.zeros(total_classes, self.feature_dim),
        )
        # Keep ordinary ECR checkpoints byte-for-byte free of experimental
        # LDA state.  ``None`` buffers remain addressable but are omitted from
        # state_dict; sparse-composition runs receive the real moment bank.
        if self.sparse_composition_training:
            self.register_buffer(
                "sparse_router_core_variances",
                torch.ones(total_classes, self.feature_dim),
            )
            self.register_buffer(
                "sparse_router_patch_variances",
                torch.ones(total_classes, self.feature_dim),
            )
            self.register_buffer(
                "sparse_router_class_counts",
                torch.zeros(total_classes, dtype=torch.long),
            )
        else:
            self.register_buffer("sparse_router_core_variances", None)
            self.register_buffer("sparse_router_patch_variances", None)
            self.register_buffer("sparse_router_class_counts", None)
        # Optional Nullspace-Protected CARM.  It stores one fixed-rank
        # cumulative activation sketch per residual block and constrains only
        # the newly arriving residual LoRA-A rows.  The ordinary ECR/CARM
        # checkpoint schema is unchanged when this flag is false.
        self.carm_activation_protection = bool(
            args.get("carm_activation_protection", False)
        )
        self.sier_enabled = bool(args.get("sier_enabled", False))
        self.carm_activation_rank = int(args.get("carm_activation_rank", 64))
        self.carm_activation_token_mode = str(
            args.get("carm_activation_token_mode", "cls_mean")
        ).lower().replace("-", "_")
        if self.carm_activation_protection and not self.additive_residual_training:
            raise ValueError("CARM activation protection requires additive training")
        if self.carm_activation_rank <= 0:
            raise ValueError("carm_activation_rank must be positive")
        if self.carm_activation_token_mode not in {"cls", "cls_mean", "all"}:
            raise ValueError("CARM activation token mode must be cls, cls_mean, or all")
        self.residual_tail_batch_size = max(
            1, int(args.get("historical_lora_tail_batch_size", 1))
        )
        self.terminal_novelty_rank = int(args.get("historical_lora_terminal_novelty_rank", 0))
        self.terminal_novelty_scale = float(args.get("historical_lora_terminal_novelty_scale", 1.0))
        # Opt-in functional core/residual decomposition.  Unlike the legacy
        # terminal novelty used only after route recycling, this mode trains a
        # private low-rank feature correction for every task on top of one
        # full-depth shared trajectory.  The default is false so existing 6/6
        # ECR checkpoints and inference remain byte-for-byte compatible.
        self.terminal_residual_only = bool(args.get("terminal_residual_only", False))
        if bool(getattr(self, "terminal_residual_only", False)):
            expected_shared = list(range(12))
            if list(args.get("shared_pos", [])) != expected_shared:
                raise ValueError(
                    "terminal_residual_only requires shared_pos=[0,...,11]"
                )
            if list(args.get("specific_pos", [])):
                raise ValueError("terminal_residual_only requires specific_pos=[]")
            if self.terminal_novelty_rank <= 0:
                raise ValueError(
                    "terminal_residual_only requires historical_lora_terminal_novelty_rank > 0"
                )
        self.terminal_novelty_A = nn.ModuleList()
        self.terminal_novelty_B = nn.ModuleList()
        if self.terminal_novelty_rank > 0:
            for _ in range(self._num_tasks):
                down = nn.Linear(self.feature_dim, self.terminal_novelty_rank, bias=False)
                up = nn.Linear(self.terminal_novelty_rank, self.feature_dim, bias=False)
                nn.init.kaiming_uniform_(down.weight, a=np.sqrt(5))
                nn.init.zeros_(up.weight)
                self.terminal_novelty_A.append(down)
                self.terminal_novelty_B.append(up)
        self.terminal_router_enabled = bool(args.get("terminal_router_enabled", False))
        self.terminal_router_temperature = float(
            args.get("terminal_router_temperature", 0.1)
        )
        if self.terminal_router_temperature <= 0.0:
            raise ValueError("terminal_router_temperature must be positive")
        if self.terminal_router_enabled and not self.terminal_residual_only:
            raise ValueError("terminal_router_enabled requires terminal_residual_only")
        self.terminal_router_keys = nn.ParameterList()
        if self.terminal_router_enabled:
            # A private generator is essential for paired ablations: enabling
            # the router must not perturb the subsequent ViT/LoRA RNG stream.
            for task_index in range(self._num_tasks):
                key = nn.Parameter(torch.empty(self.feature_dim))
                generator = torch.Generator(device="cpu")
                generator.manual_seed(1729 + int(task_index))
                with torch.no_grad():
                    key.copy_(
                        torch.randn(
                            self.feature_dim,
                            generator=generator,
                            dtype=key.dtype,
                        )
                        * 0.02
                    )
                self.terminal_router_keys.append(key)

        self.bounded_residual_enabled = bool(args.get("bounded_residual_enabled", False))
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
        self.bounded_residual_norm_target = float(args.get("bounded_residual_norm_target", 0.0))
        self.bounded_residual_norm_eps = float(args.get("bounded_residual_norm_eps", 1e-6))

        model_kwargs = dict(
            patch_size=16,
            embed_dim=self.feature_dim,
            depth=12,
            num_heads=12,
            n_tasks=int(args["sessions"]),
            rank=int(args["rank"]),
            specific_rank=int(args.get("specific_rank", args["rank"])),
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
            residual_task_tail_depth=int(args.get("historical_lora_tail_depth", 1)),
        )
        self.image_encoder = _create_vision_transformer(
            args["load"],
            pretrained=bool(args.get("pretrained", True)),
            **model_kwargs,
        )
        if isinstance(getattr(self.image_encoder, "head", None), nn.Linear):
            self.image_encoder.head = nn.Identity()

        self.hierarchical_class_perceptrons = nn.ModuleList()
        self.hierarchical_policy_routers = nn.ModuleList()
        if self.hierarchical_lora_router_enabled:
            # Preserve the paired ECR initialization stream.  These sidecars
            # are experimental and must not change any subsequent baseline
            # parameter initialization merely by being enabled.
            rng_state = torch.get_rng_state()
            try:
                for task_id in range(self._num_tasks):
                    class_count = self.init_cls if task_id == 0 else self.increment
                    cp = nn.Linear(self.feature_dim, class_count)
                    policy = nn.Linear(self.feature_dim, task_id + 1)
                    nn.init.trunc_normal_(cp.weight, std=0.02)
                    nn.init.zeros_(cp.bias)
                    nn.init.trunc_normal_(policy.weight, std=0.02)
                    nn.init.zeros_(policy.bias)
                    self.hierarchical_class_perceptrons.append(cp)
                    self.hierarchical_policy_routers.append(policy)
            finally:
                torch.set_rng_state(rng_state)

        for module in self.image_encoder.modules():
            if isinstance(module, Attention_LoRA):
                module.init_param()

        self.shared_attn_modules = [
            module
            for module in self.image_encoder.modules()
            if isinstance(module, Attention_LoRA) and module.is_shared
        ]
        self.specific_attn_modules = [
            module
            for module in self.image_encoder.modules()
            if isinstance(module, Attention_LoRA) and module.is_specific
        ]
        if self.carm_activation_protection or self.sier_enabled:
            self.register_buffer(
                "carm_activation_basis_state",
                torch.zeros(
                    len(self.specific_attn_modules),
                    self.carm_activation_rank,
                    self.feature_dim,
                ),
            )
            self.register_buffer(
                "carm_activation_energy_state",
                torch.zeros(
                    len(self.specific_attn_modules), self.carm_activation_rank
                ),
            )
            self.register_buffer(
                "carm_activation_rank_state",
                torch.zeros(len(self.specific_attn_modules), dtype=torch.long),
            )

        # Optional decoupled self-indexing keys.  These parameters are copied
        # from the first residual LoRA-A only for initialization and never
        # participate in the Transformer forward.  Consequently routing loss
        # cannot perturb the functional LoRA rank or its classifier output.
        self.intrinsic_key_storage = str(
            args.get("intrinsic_key_storage", "lora_a")
        ).lower().replace("-", "_")
        self.intrinsic_key_rank = int(args.get("intrinsic_key_rank", 2))
        self.intrinsic_key_projection_basis = str(
            args.get("intrinsic_key_projection_basis", "key")
        ).lower().replace("-", "_")
        self.intrinsic_activation_basis_rank = int(
            args.get("intrinsic_activation_basis_rank", self.intrinsic_key_rank)
        )
        if self.intrinsic_key_projection_basis not in {"key", "activation"}:
            raise ValueError("intrinsic_key_projection_basis must be key or activation")
        if self.intrinsic_activation_basis_rank <= 0:
            raise ValueError("intrinsic_activation_basis_rank must be positive")
        projection_value = args.get("intrinsic_key_projections", ["q", "v"])
        if isinstance(projection_value, str):
            projection_value = projection_value.replace(";", ",").split(",")
        self.intrinsic_key_projection_names = tuple(
            str(item).strip().lower()
            for item in projection_value
            if str(item).strip()
        )
        if self.intrinsic_key_storage not in {"lora_a", "shadow"}:
            raise ValueError("intrinsic_key_storage must be lora_a or shadow")
        self.intrinsic_shadow_keys = nn.ParameterList()
        if self.intrinsic_key_storage == "shadow":
            if not self.specific_attn_modules:
                raise ValueError("shadow intrinsic keys require a residual block")
            for task_id in range(self._num_tasks):
                self.intrinsic_shadow_keys.append(
                    nn.Parameter(self._functional_key_rows(task_id).detach().clone())
                )
        self.intrinsic_key_lifetime_enabled = (
            float(args.get("intrinsic_key_lifetime_lambda", 0.0)) > 0.0
        )
        if (
            self.intrinsic_key_projection_basis == "activation"
            or self.intrinsic_key_lifetime_enabled
        ):
            self.register_buffer(
                "intrinsic_activation_basis_state",
                torch.zeros(
                    self._num_tasks,
                    self.intrinsic_activation_basis_rank,
                    self.feature_dim,
                ),
            )
            self.register_buffer(
                "intrinsic_activation_basis_rank_state",
                torch.zeros(self._num_tasks, dtype=torch.long),
            )

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        # Legacy checkpoints predate route sharing.  Treat their missing route
        # state as the identity map so the original method loads unchanged.
        route_key = prefix + "_task_route_state"
        if route_key not in state_dict:
            state_dict[route_key] = self._task_route_state.detach().clone()
        tail_key = prefix + "_task_tail_state"
        if tail_key not in state_dict:
            # Route-sharing checkpoints written before tail routing used the
            # same adapter for the complete suffix.
            state_dict[tail_key] = state_dict[route_key].detach().clone()
        # Optional terminal novelty adapters are deliberately absent from old
        # ECR checkpoints.  Inject their zero-initialized defaults when loading
        # such a boundary checkpoint with the experimental mode enabled.
        for local_key, value in self.state_dict().items():
            if not local_key.startswith(
                (
                    "terminal_novelty_A.",
                    "terminal_novelty_B.",
                    "intrinsic_shadow_keys.",
                    "intrinsic_activation_basis_state",
                    "intrinsic_activation_basis_rank_state",
                    "carm_activation_basis_state",
                    "carm_activation_energy_state",
                    "carm_activation_rank_state",
                    "sparse_composition_support_ids",
                    "sparse_composition_core_prototypes",
                    "sparse_composition_patch_prototypes",
                    "sparse_router_core_variances",
                    "sparse_router_patch_variances",
                    "sparse_router_class_counts",
                )
            ):
                continue
            full_key = prefix + local_key
            if full_key not in state_dict:
                state_dict[full_key] = value.detach().clone()
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        route_values = state_dict[route_key].detach().cpu().tolist()
        self._task_route_ids = [int(value) for value in route_values]
        tail_values = state_dict[tail_key].detach().cpu().tolist()
        self._task_tail_ids = [int(value) for value in tail_values]

    @torch.no_grad()
    def bind_task_to_route(self, task_id, route_id, tail_id=None):
        """Make ``task_id`` reuse one existing residual feature route.

        Classifier blocks remain task-specific.  Only the expensive residual
        feature path is shared, so tasks bound to the same route can be evaluated
        with one suffix forward and several cheap classifier projections.
        """
        task_id = int(task_id)
        route_id = int(route_id)
        tail_id = route_id if tail_id is None else int(tail_id)
        if not 0 <= task_id < self._num_tasks:
            raise ValueError("task_id is outside the configured task range")
        if not 0 <= route_id <= task_id:
            raise ValueError("route_id must refer to the current or a historical task")
        if not 0 <= tail_id <= task_id:
            raise ValueError("tail_id must refer to the current or a historical task")
        self._task_route_state[task_id] = route_id
        self._task_tail_state[task_id] = tail_id
        self._task_route_ids[task_id] = route_id
        self._task_tail_ids[task_id] = tail_id

    @torch.no_grad()
    def bind_tasks_with_prototype_realign(self, route_ids):
        """Opt-in post-training route sharing with classifier realignment.

        The ordinary identity route map is untouched unless this method is
        called explicitly.  It is intended for checkpoint-only compression
        pilots and for a future task-boundary late-binding policy.
        """
        route_ids = [int(value) for value in route_ids]
        task_count = len(route_ids)
        if task_count <= 0 or task_count > self._cur_task + 1:
            raise ValueError("route map must cover currently visible tasks")
        if self.init_cls != self.increment:
            raise ValueError(
                "prototype-realigned late binding currently requires equal task sizes"
            )
        self.fc.weight.data.copy_(
            _realign_classifier_blocks_for_routes(
                self.fc.weight.data,
                route_ids,
                self.increment,
                self.feature_dim,
            )
        )
        for task_id, route_id in enumerate(route_ids):
            self.bind_task_to_route(task_id, route_id, tail_id=route_id)
        return {
            "task_count": int(task_count),
            "route_ids": route_ids,
            "unique_routes": sorted(set(route_ids)),
            "effective_residuals": int(len(set(route_ids))),
        }

    def effective_residual_count(self, upto_task=None):
        if upto_task is None:
            upto_task = self._cur_task
        upto_task = int(upto_task)
        if upto_task < 0:
            return 0
        if bool(
            getattr(self, "additive_residual_training", False)
            or getattr(self, "sparse_composition_training", False)
        ):
            # All logical adapters are concatenated into one low-rank bank and
            # evaluated inside a single nonlinear suffix.  Sparse composition
            # likewise fuses its selected logical LoRAs before MHSA; the
            # optional residual-free look-ahead is an auxiliary router probe,
            # not another task Residual execution.
            return 1
        if bool(
            getattr(self, "full_depth_sparse_composition", False)
            or getattr(self, "single_path_sparse_suffix_composition", False)
        ):
            # Top-K low-rank branches are fused before each MHSA, yielding one
            # nonlinear Transformer trajectory regardless of task count.
            return 1
        return len(set(self._task_route_ids[: upto_task + 1]))

    def residual_block_equivalents(self, upto_task=None):
        if upto_task is None:
            upto_task = self._cur_task
        task_count = max(0, int(upto_task) + 1)
        if task_count == 0:
            return 0
        total_depth = len(self.image_encoder.blocks)
        if bool(
            getattr(self, "full_depth_sparse_composition", False)
            or getattr(self, "single_path_sparse_suffix_composition", False)
        ):
            return int(total_depth)
        split_value = self.image_encoder.routing_split_index()
        if split_value is None:
            if bool(getattr(self, "full_depth_sparse_composition", False)):
                return int(total_depth)
            raise RuntimeError(
                "residual block accounting requires a clean split or full-depth composition"
            )
        split = int(split_value)
        uses_task_tails = any(
            self._task_tail_ids[task_id] != self._task_route_ids[task_id]
            for task_id in range(task_count)
        )
        if not uses_task_tails:
            return (total_depth - split) * self.effective_residual_count(upto_task)
        tail = int(self.image_encoder.residual_tail_start_index())
        return (
            (tail - split) * self.effective_residual_count(upto_task)
            + (total_depth - tail) * task_count
        )

    def inference_block_equivalents(self, upto_task=None):
        """Report actual Transformer blocks executed per input.

        ``residual_block_equivalents`` intentionally counts only the variable
        task-Residual portion used in comparisons with all-scan.  This method
        includes the shared prefix and any residual-free look-ahead path, so a
        legacy 6/6 sparse-composition model reports 18 rather than either 6 or
        the size of its stored Residual bank.
        """
        if upto_task is None:
            upto_task = self._cur_task
        if int(upto_task) < 0:
            return 0
        total_depth = len(self.image_encoder.blocks)
        if bool(getattr(self, "sparse_composition_training", False)):
            if bool(
                getattr(self, "full_depth_sparse_composition", False)
                or getattr(self, "single_path_sparse_suffix_composition", False)
            ):
                return int(total_depth)
            split_value = self.image_encoder.routing_split_index()
            if split_value is None:
                raise RuntimeError(
                    "legacy sparse-composition accounting requires a clean split"
                )
            # One ordinary Core trajectory supplies the residual-free routing
            # descriptor, then one fused task-Residual suffix starts at split.
            return int(total_depth + (total_depth - int(split_value)))
        split_value = self.image_encoder.routing_split_index()
        if split_value is None:
            return int(total_depth)
        return int(int(split_value) + self.residual_block_equivalents(upto_task))

    @torch.no_grad()
    def recycle_specific_lora(self, current_task, history_ids, weights, scale=1.0):
        """Warm-start one residual by compiling selected historical LoRAs.

        This only changes the current task's preallocated specific LoRA.  Old
        residuals, the shared core, and the checkpoint format remain untouched.
        """
        current_task = int(current_task)
        history_ids = [int(task_id) for task_id in history_ids]
        if current_task <= 0 or not history_ids:
            return []
        if any(task_id < 0 or task_id >= current_task for task_id in history_ids):
            raise ValueError("history_ids must refer to tasks before current_task")

        stats = []
        for layer_index, module in enumerate(self.specific_attn_modules):
            for projection in ("q", "k", "v"):
                bank = getattr(module, "lora_{}".format(projection), None)
                if bank is None:
                    continue
                current = bank[current_task]
                selected = [bank[task_id] for task_id in history_ids]
                compiled_B, compiled_A, active, retained = _weighted_lora_sum_to_lora(
                    selected,
                    weights,
                    rank=current.r,
                    scale=scale,
                    fallback_rows=current.lora_A.weight,
                )
                current.lora_B.weight.copy_(compiled_B)
                current.lora_A.weight.copy_(compiled_A)
                stats.append(
                    {
                        "specific_layer_index": int(layer_index),
                        "projection": projection,
                        "active_rank": int(active),
                        "retained_energy": float(retained),
                        "delta_norm": float((compiled_B.float() @ compiled_A.float()).norm().item()),
                    }
                )
        return stats

    @torch.no_grad()
    def initialize_task_tail_from_task(self, current_task, source_task):
        """Copy only the cheap task-tail LoRA from a selected logical task.

        A transfer probe may prefer a logical task because of its task-specific
        tail even when several tasks share the same physical trunk.  Cloning
        that tail into the new task makes the admitted path initially match the
        representation that was actually scored, while the clone remains fully
        trainable and does not add another heavy trunk.
        """
        current_task = int(current_task)
        source_task = int(source_task)
        if not 0 <= source_task < current_task < self._num_tasks:
            raise ValueError("source_task must be historical and current_task must be configured")
        source_tail = self.active_tail_adapter_id(source_task)
        current_tail = self.active_tail_adapter_id(current_task)
        if current_tail != current_task:
            raise ValueError("the current task must own its task-tail adapter")

        depth = min(
            int(self.image_encoder.residual_task_tail_depth),
            len(self.specific_attn_modules),
        )
        stats = []
        for relative_index, module in enumerate(self.specific_attn_modules[-depth:]):
            for projection in ("q", "k", "v"):
                bank = getattr(module, "lora_{}".format(projection), None)
                if bank is None:
                    continue
                bank[current_tail].lora_A.weight.copy_(bank[source_tail].lora_A.weight)
                bank[current_tail].lora_B.weight.copy_(bank[source_tail].lora_B.weight)
                stats.append(
                    {
                        "specific_layer_index": int(len(self.specific_attn_modules) - depth + relative_index),
                        "projection": projection,
                        "retained_energy": 1.0,
                        "delta_norm": float(
                            (
                                bank[current_tail].lora_B.weight.float()
                                @ bank[current_tail].lora_A.weight.float()
                            )
                            .norm()
                            .item()
                        ),
                    }
                )

        # Tail gates belong to the logical task, so copy only their raw suffix
        # entries.  Trunk gates continue to come from the resolved physical
        # route and are deliberately left untouched.
        block_weights = getattr(self.image_encoder, "block_weights", None)
        if block_weights is not None and depth > 0:
            block_weights[current_task].data[-depth:].copy_(
                block_weights[source_task].data[-depth:]
            )
        return stats

    def generate_fc(self, in_dim, out_dim):
        if self.angular_loss_enabled:
            return CosineLinear(
                in_dim,
                out_dim,
                sigma=False,
                fixed_scale=1.0 / self.angular_temperature,
            )
        return CosineLinear(in_dim, out_dim)

    def update_fc(self, nb_classes):
        self._cur_task += 1
        cur_classes = self.init_cls if self._cur_task == 0 else self.increment
        if self.online_affine_head_enabled:
            if len(self.online_affine_heads) != int(self._cur_task):
                raise RuntimeError(
                    "online affine head bank must grow exactly once per task"
                )
            # Consume the same global RNG draws as the original cosine proxy.
            # This keeps DataLoader order and later ECR initialization streams
            # paired with the baseline; the experimental affine head itself is
            # initialized from an isolated task-specific stream.
            _legacy_proxy_for_rng_pairing = self.generate_fc(
                self.feature_dim, cur_classes
            )
            del _legacy_proxy_for_rng_pairing
            cpu_rng_state = torch.get_rng_state()
            cuda_rng_state = (
                torch.cuda.get_rng_state_all()
                if torch.cuda.is_available()
                else None
            )
            try:
                torch.manual_seed(
                    int(self.online_affine_head_init_seed)
                    + 1009 * int(self.online_affine_experiment_seed)
                    + int(self._cur_task)
                )
                affine_head = nn.Linear(
                    self.feature_dim,
                    cur_classes,
                    bias=True,
                ).to(self._device)
            finally:
                torch.set_rng_state(cpu_rng_state)
                if cuda_rng_state is not None:
                    torch.cuda.set_rng_state_all(cuda_rng_state)
            self.online_affine_heads.append(affine_head)
            # The training code historically addresses the current classifier
            # as ``proxy_fc``.  Keep a non-registering alias so parameters occur
            # exactly once in state_dict/named_parameters, under the append-only
            # online head bank.
            object.__setattr__(self, "proxy_fc", affine_head)
        else:
            self.proxy_fc = self.generate_fc(
                self.feature_dim, cur_classes
            ).to(self._device)

        if self.task_end_affine_head_enabled:
            if len(self.task_end_affine_heads) != int(self._cur_task):
                raise RuntimeError(
                    "task-end affine head bank must grow exactly once per task"
                )
            # Isolate initialization so enabling this readout control cannot
            # steer ECR's DataLoader, LoRA, or block-weight RNG streams.
            cuda_devices = []
            device = torch.device(self._device)
            if device.type == "cuda":
                cuda_devices = [device.index or 0]
            with torch.random.fork_rng(devices=cuda_devices):
                torch.manual_seed(
                    270923
                    + 1009 * int(self.online_affine_experiment_seed)
                    + int(self._cur_task)
                )
                if device.type == "cuda":
                    torch.cuda.manual_seed_all(
                        270923
                        + 1009 * int(self.online_affine_experiment_seed)
                        + int(self._cur_task)
                    )
                head = nn.Linear(
                    self.feature_dim,
                    cur_classes,
                    bias=True,
                ).to(self._device)
            head.requires_grad_(False)
            self.task_end_affine_heads.append(head)

        new_fc = self.generate_fc(self.feature_dim * (self._cur_task + 1), nb_classes).to(self._device)
        new_fc.reset_parameters_to_zero()
        if self.fc is not None:
            old_classes = self.fc.out_features
            if new_fc.sigma is not None and self.fc.sigma is not None:
                new_fc.sigma.data.copy_(self.fc.sigma.data)
            new_fc.weight.data[:old_classes, :-self.feature_dim].copy_(self.fc.weight.data)
        self.fc = new_fc

        if self.reinit_shared_new_each_task:
            self.reinit_shared_new_lora()

    def current_online_affine_head(self):
        if not self.online_affine_head_enabled:
            raise RuntimeError("online affine head is disabled")
        if not 0 <= int(self._cur_task) < len(self.online_affine_heads):
            raise RuntimeError("current online affine head is unavailable")
        return self.online_affine_heads[int(self._cur_task)]

    def current_task_end_affine_head(self):
        if not self.task_end_affine_head_enabled:
            raise RuntimeError("task-end affine head is disabled")
        if not 0 <= int(self._cur_task) < len(self.task_end_affine_heads):
            raise RuntimeError("current task-end affine head is unavailable")
        return self.task_end_affine_heads[int(self._cur_task)]

    @torch.no_grad()
    def replace_fc(self, train_loader):
        self.image_encoder.eval()
        if bool(getattr(self, "sparse_composition_training", False)):
            feature_chunks = []
            core_feature_chunks = []
            target_chunks = []
            sample_offset = 0
            for _, inputs, targets in train_loader:
                inputs = inputs.to(self._device, non_blocking=True)
                if self.full_depth_sparse_composition:
                    prefix, route_features = (
                        self.image_encoder.prepare_tokens_with_router_feature(inputs)
                    )
                else:
                    prefix = self.image_encoder.forward_prefix_tokens(
                        inputs,
                        use_new=True,
                    )
                    route_features = (
                        self.image_encoder.norm(prefix)[:, 0, :]
                        if self.single_path_sparse_suffix_composition
                        else None
                    )
                if self.hierarchical_lora_router_enabled:
                    selected, coefficients, _ = self.hierarchical_lora_route(
                        prefix,
                        force_policy_id=int(self._cur_task),
                    )
                    features, _, _ = self.encode_sparse_selected_features(
                        prefix,
                        selected,
                        coefficients,
                        use_new=True,
                    )
                else:
                    primary = torch.full(
                        (int(inputs.size(0)),),
                        int(self._cur_task),
                        device=inputs.device,
                        dtype=torch.long,
                    )
                    support = None
                    if (
                        self.sparse_composition_random_support_training
                        and int(self._cur_task) > 0
                    ):
                        # Fit the prototype to the same support distribution seen
                        # in training, but use a deterministic cyclic assignment
                        # so classifier replacement does not consume RNG state.
                        support = torch.arange(
                            sample_offset,
                            sample_offset + int(inputs.size(0)),
                            device=inputs.device,
                            dtype=torch.long,
                        ) % int(self._cur_task)
                    features, _, _ = self.encode_sparse_composition_features(
                        prefix,
                        primary,
                        use_new=True,
                        support_task_ids=support,
                    )
                if self.full_depth_sparse_composition:
                    # Patch prototypes are the deployable pre-block router.
                    # No second Transformer path is needed at inference.
                    core_features = route_features
                elif self.single_path_sparse_suffix_composition:
                    # Routing happens at the shared-prefix boundary and the
                    # suffix is consumed exactly once by the selected mixture.
                    core_features = route_features
                else:
                    core_features = self.forward_core_features(
                        image=None,
                        use_new=True,
                        prefix_tokens=prefix,
                    )
                feature_chunks.append(features.cpu())
                core_feature_chunks.append(core_features.cpu())
                target_chunks.append(targets.cpu())
                sample_offset += int(inputs.size(0))
            features = torch.cat(feature_chunks, dim=0)
            core_features = torch.cat(core_feature_chunks, dim=0)
            targets = torch.cat(target_chunks, dim=0)
            start = int(self._cur_task) * self.feature_dim
            end = start + self.feature_dim
            for cls in torch.unique(targets, sorted=True).tolist():
                index = targets == int(cls)
                prototype = features[index].mean(dim=0).to(self._device)
                self.fc.weight.data[int(cls), start:end] = prototype
                core_prototype = core_features[index].mean(dim=0).to(self._device)
                self.sparse_composition_core_prototypes[int(cls)] = core_prototype
                core_variance = core_features[index].float().var(
                    dim=0,
                    unbiased=False,
                ).clamp_min(self.sparse_router_variance_floor)
                self.sparse_router_core_variances[int(cls)] = core_variance.to(
                    self._device
                )
                self.sparse_router_class_counts[int(cls)] = int(index.sum().item())
                if self.full_depth_sparse_composition:
                    self.sparse_composition_patch_prototypes[int(cls)] = core_prototype
                    self.sparse_router_patch_variances[int(cls)] = core_variance.to(
                        self._device
                    )
            return
        feature_lists = [[] for _ in range(self._cur_task + 1)]
        target_list = []
        for _, inputs, targets in train_loader:
            inputs = inputs.to(self._device, non_blocking=True)
            _, batch_features = self.interface(
                inputs,
                use_new=True,
                return_features=True,
            )
            for task_id, features in enumerate(batch_features):
                feature_lists[task_id].append(features.cpu())
            target_list.append(targets.cpu())

        targets = torch.cat(target_list, dim=0)
        for task_id, feature_list in enumerate(feature_lists):
            features = torch.cat(feature_list, dim=0)
            for cls in np.unique(targets):
                cls = int(cls)
                idx = (targets == cls).nonzero().squeeze(-1)
                proto = features[idx].mean(dim=0).to(self._device)
                start = task_id * self.feature_dim
                end = start + self.feature_dim
                self.fc.weight.data[cls, start:end] = proto

    def active_adapter_id(self, task_id):
        return int(self._task_route_ids[int(task_id)])

    def feature_path_task_id(self, task_id):
        return int(self._task_route_ids[int(task_id)])

    def active_tail_adapter_id(self, task_id):
        return int(self._task_tail_ids[int(task_id)])

    @torch.no_grad()
    def set_sparse_composition_support(self, task_id, support_task_id):
        task_id = int(task_id)
        support_task_id = int(support_task_id)
        if not 0 <= task_id < self._num_tasks:
            raise ValueError("task_id is outside the composition state")
        if support_task_id >= task_id or support_task_id < -1:
            raise ValueError("support must be a previous task or -1")
        self.sparse_composition_support_ids[task_id] = support_task_id

    def sparse_composition_route(
        self,
        primary_task_ids,
        support_task_ids=None,
        task_evidence=None,
    ):
        """Return primary/support route and fixed or evidence-adaptive weights."""
        primary = torch.as_tensor(
            primary_task_ids,
            device=self.sparse_composition_support_ids.device,
            dtype=torch.long,
        ).reshape(-1)
        if bool(((primary < 0) | (primary > int(self._cur_task))).any()):
            raise ValueError("primary_task_ids contains an unseen task")
        if support_task_ids is None:
            support = self.sparse_composition_support_ids.index_select(0, primary)
        else:
            support = torch.as_tensor(
                support_task_ids,
                device=primary.device,
                dtype=torch.long,
            ).reshape(-1)
            if tuple(support.shape) != tuple(primary.shape):
                raise ValueError("support_task_ids must match primary_task_ids")
            if bool(
                getattr(self, "sparse_composition_noncausal_inference", False)
            ) and not self.training:
                invalid = (
                    (support < -1)
                    | (support > int(self._cur_task))
                    | ((support >= 0) & (support == primary))
                )
            else:
                invalid = (support < -1) | (support >= primary)
            if bool(invalid.any()):
                raise ValueError(
                    "support must be -1 or satisfy the configured inference policy"
                )
        has_support = support >= 0
        safe_support = torch.where(has_support, support, primary)
        selected = torch.stack((primary, safe_support), dim=1)
        primary_weight = primary.new_full(
            primary.shape,
            float(self.sparse_composition_primary_weight),
            dtype=torch.float32,
        )
        if (
            not self.training
            and bool(
                getattr(
                    self,
                    "sparse_composition_adaptive_inference_weight",
                    False,
                )
            )
            and task_evidence is not None
            and bool(has_support.any())
        ):
            evidence = torch.as_tensor(
                task_evidence,
                device=primary.device,
                dtype=torch.float32,
            )
            if evidence.ndim != 2 or int(evidence.size(0)) != int(primary.numel()):
                raise ValueError("task evidence must have shape [batch, tasks]")
            if int(evidence.size(1)) <= int(selected.max()):
                raise ValueError("task evidence does not cover selected tasks")
            # Per-sample normalization makes the locked temperature comparable
            # as the number of seen tasks grows.  This is the production form
            # of the post-hoc score-margin rule validated on ImageNet-R T20/T50.
            normalized = evidence - evidence.mean(dim=1, keepdim=True)
            normalized = normalized / normalized.std(
                dim=1,
                keepdim=True,
                unbiased=False,
            ).clamp_min(1.0e-6)
            pair = normalized.gather(1, selected)
            primary_weight = torch.sigmoid(
                (pair[:, 0] - pair[:, 1])
                / float(
                    getattr(
                        self,
                        "sparse_composition_adaptive_weight_temperature",
                        2.0,
                    )
                )
            ).clamp(0.05, 0.95)
        train_weight_min = getattr(
            self,
            "sparse_composition_train_weight_min",
            None,
        )
        if (
            self.training
            and train_weight_min is not None
            and bool(has_support.any())
        ):
            train_weight_max = getattr(
                self,
                "sparse_composition_train_weight_max",
                train_weight_min,
            )
            primary_weight = torch.empty_like(primary_weight).uniform_(
                float(train_weight_min),
                float(train_weight_max),
            )
        primary_weight = torch.where(
            has_support,
            primary_weight,
            torch.ones_like(primary_weight),
        )
        coefficients = torch.stack(
            (primary_weight, 1.0 - primary_weight),
            dim=1,
        )
        return selected, coefficients

    @staticmethod
    def select_dynamic_causal_support(task_evidence, primary_task_ids):
        """Choose the best already-existing support below each primary ID."""
        evidence = torch.as_tensor(task_evidence)
        primary = torch.as_tensor(
            primary_task_ids,
            device=evidence.device,
            dtype=torch.long,
        ).reshape(-1)
        if evidence.ndim != 2 or int(evidence.size(0)) != int(primary.numel()):
            raise ValueError("task evidence must have shape [batch, tasks]")
        task_ids = torch.arange(evidence.size(1), device=evidence.device)
        causal = task_ids[None, :] < primary[:, None]
        masked = evidence.masked_fill(~causal, float("-inf"))
        support = masked.argmax(dim=1)
        return torch.where(primary > 0, support, support.new_full(support.shape, -1))

    @staticmethod
    def select_dynamic_noncausal_support(task_evidence, primary_task_ids):
        """Choose the strongest task other than the primary, independent of age."""
        evidence = torch.as_tensor(task_evidence)
        primary = torch.as_tensor(
            primary_task_ids,
            device=evidence.device,
            dtype=torch.long,
        ).reshape(-1)
        if evidence.ndim != 2 or int(evidence.size(0)) != int(primary.numel()):
            raise ValueError("task evidence must have shape [batch, tasks]")
        if int(evidence.size(1)) <= 1:
            return primary.new_full(primary.shape, -1)
        masked = evidence.clone()
        masked.scatter_(1, primary[:, None], float("-inf"))
        return masked.argmax(dim=1)

    def encode_sparse_composition_features(
        self,
        prefix_tokens,
        primary_task_ids,
        use_new=True,
        support_task_ids=None,
        routing_task_evidence=None,
    ):
        primary = torch.as_tensor(
            primary_task_ids,
            device=prefix_tokens.device,
            dtype=torch.long,
        ).reshape(-1)
        selected, coefficients = self.sparse_composition_route(
            primary,
            support_task_ids=support_task_ids,
            task_evidence=routing_task_evidence,
        )
        selected = selected.to(device=prefix_tokens.device)
        coefficients = coefficients.to(
            device=prefix_tokens.device,
            dtype=prefix_tokens.dtype,
        )
        return self.encode_sparse_selected_features(
            prefix_tokens,
            selected,
            coefficients,
            use_new=use_new,
        )

    def encode_sparse_selected_features(
        self,
        prefix_tokens,
        selected_task_ids,
        coefficients,
        use_new=True,
    ):
        """Execute one suffix using an already-computed Residual selection."""
        selected = torch.as_tensor(
            selected_task_ids,
            device=prefix_tokens.device,
            dtype=torch.long,
        )
        coefficients = torch.as_tensor(
            coefficients,
            device=prefix_tokens.device,
            dtype=prefix_tokens.dtype,
        )
        if selected.ndim != 2 or int(selected.size(0)) != int(prefix_tokens.size(0)):
            raise ValueError("selected_task_ids must have shape [batch, topk]")
        if tuple(coefficients.shape) != tuple(selected.shape):
            raise ValueError("coefficients must match selected_task_ids")
        if bool(((selected < 0) | (selected > int(self._cur_task))).any()):
            raise ValueError("selected_task_ids contains an unseen task")
        # At task 0 the support slot is structurally absent.  Do not keep a
        # duplicate adapter with a zero coefficient: even though the algebra
        # is identical, the extra batched einsum changes the floating-point
        # training path and breaks the required task-0 baseline equivalence.
        active_columns = coefficients.abs().sum(dim=0) > 0
        selected = selected[:, active_columns]
        coefficients = coefficients[:, active_columns]
        physical = torch.empty_like(selected)
        for task_id in selected.unique().detach().cpu().tolist():
            physical[selected == int(task_id)] = int(
                self.active_adapter_id(int(task_id))
            )
        # Preserve the production ECR kernel path when every sample uses the
        # same single residual (notably the complete Task-0 training stage).
        # The routed einsum is algebraically equivalent at K=1, but using the
        # ordinary LoRA Linear modules here also preserves the exact backward
        # floating-point trajectory of the baseline.
        if int(selected.size(1)) == 1 and int(selected.unique().numel()) == 1:
            logical_task = int(selected[0, 0].item())
            if bool(getattr(self, "full_depth_sparse_composition", False)):
                tokens = self.image_encoder.forward_feature_with_adapter(
                    prefix_tokens,
                    task_id=logical_task,
                    adapter_id=int(physical[0, 0].item()),
                    use_new=use_new,
                )
                tokens = self.image_encoder.norm(tokens)
            else:
                tokens = self.image_encoder.forward_feature_from_prefix_tokens_with_adapter(
                    prefix_tokens,
                    task_id=logical_task,
                    adapter_id=int(physical[0, 0].item()),
                    use_new=use_new,
                )
            return tokens[:, 0, :], selected, coefficients
        if bool(getattr(self, "full_depth_sparse_composition", False)):
            tokens = self.image_encoder.forward_feature_from_tokens_routed(
                prefix_tokens,
                adapter_ids=physical,
                task_ids=selected,
                coefficients=coefficients,
                use_new=use_new,
            )
        else:
            tokens = self.image_encoder.forward_feature_from_prefix_tokens_routed(
                prefix_tokens,
                adapter_ids=physical,
                task_ids=selected,
                coefficients=coefficients,
                use_new=use_new,
            )
        return tokens[:, 0, :], selected, coefficients

    def diagonal_classifier_logits(self, features):
        """Apply every class prototype in the shared routed feature space."""
        weights = torch.cat(
            [
                self.fc.weight[
                    start:end,
                    task_id * self.feature_dim : (task_id + 1) * self.feature_dim,
                ]
                for task_id in range(int(self._cur_task) + 1)
                for start, end in [self._task_class_range(task_id)]
            ],
            dim=0,
        )
        logits = torch.nn.functional.linear(
            torch.nn.functional.normalize(features.float(), dim=1),
            torch.nn.functional.normalize(weights.float(), dim=1),
        )
        if self.fc.sigma is not None:
            logits = logits * self.fc.sigma
        elif self.fc.fixed_scale is not None:
            logits = logits * self.fc.fixed_scale
        return logits

    def classifier_alignment_logits(self, features):
        if not self.classifier_alignment_enabled:
            raise RuntimeError("classifier alignment is disabled")
        if not bool(self.classifier_alignment_ready.item()):
            raise RuntimeError("classifier alignment head has not been fitted")
        class_count = self._task_class_range(int(self._cur_task))[1]
        features = features.float()
        if (
            getattr(self, "classifier_alignment_fit_mode", "sgd_gaussian")
            == "nearest_mean_cosine"
        ):
            return torch.nn.functional.linear(
                torch.nn.functional.normalize(features, dim=1),
                torch.nn.functional.normalize(
                    self.classifier_alignment_head.weight[:class_count].float(),
                    dim=1,
                ),
                self.classifier_alignment_head.bias[:class_count].float(),
            )
        head_temperature = float(
            getattr(self, "classifier_alignment_head_temperature", 0.0)
        )
        if head_temperature > 0.0:
            return torch.nn.functional.linear(
                torch.nn.functional.normalize(features, dim=1),
                torch.nn.functional.normalize(
                    self.classifier_alignment_head.weight[:class_count].float(),
                    dim=1,
                ),
            ) / head_temperature
        return self.classifier_alignment_head(features)[:, :class_count]

    def core_classifier_alignment_prior_logits(self, residual_logits, core_features):
        """Use the jointly aligned Core head only as a cross-task prior."""
        if self.classifier_alignment_output_mode != "core_task_prior":
            raise RuntimeError("classifier alignment is not configured as a Core prior")
        core_logits = self.classifier_alignment_logits(core_features)
        ranges = [
            self._task_class_range(task_id)
            for task_id in range(int(self._cur_task) + 1)
        ]
        if self.classifier_alignment_prior_combination == "factorized":
            return factorized_core_prior_logits(residual_logits, core_logits, ranges)
        return additive_core_prior_logits(
            residual_logits,
            core_logits,
            ranges,
            beta=self.classifier_alignment_prior_beta,
            prior_score=self.classifier_alignment_prior_score,
        )

    @torch.no_grad()
    def unified_deployment_features(self, image, use_new=True):
        """Return the one feature consumed by the optional global classifier."""
        if self.classifier_alignment_feature_space == "core":
            return self.forward_core_features(image, use_new=use_new)
        if self.terminal_residual_only:
            _, info = self.interface_terminal_composed(
                image,
                topk=self.classifier_alignment_topk,
                use_new=use_new,
                score_mode=self.classifier_alignment_score_mode,
                router_temperature=self.classifier_alignment_router_temperature,
                residual_scale=self.classifier_alignment_residual_scale,
                return_info=True,
            )
            return info["features"]
        if self.sparse_composition_training:
            _, _, features = self.interface(
                image,
                use_new=use_new,
                return_info=True,
                return_features=True,
            )
            return features[0]
        raise RuntimeError("no unified deployment feature is configured")

    @torch.no_grad()
    def oracle_task_interface_features(self, image, task_ids, use_new=True):
        """Feature drift probe with the true Residual fixed across Core merges.

        Fixing the logical task removes Router changes from the measurement,
        so pre/post differences isolate movement of the Residual interface.
        This method is analysis-only and is never called by normal inference.
        """
        task_ids = torch.as_tensor(
            task_ids,
            device=image.device,
            dtype=torch.long,
        ).reshape(-1)
        if int(task_ids.numel()) != int(image.size(0)):
            raise ValueError("one task id is required per image")
        if bool(((task_ids < 0) | (task_ids > int(self._cur_task))).any()):
            raise ValueError("task_ids contains an unseen task")
        if self.terminal_residual_only:
            tokens = self.image_encoder.forward_prefix_tokens(
                image,
                use_new=use_new,
            )
            core = self.image_encoder.norm(tokens)[:, 0, :]
            features = torch.empty_like(core)
            for task_id in task_ids.unique(sorted=True).detach().cpu().tolist():
                rows = torch.nonzero(task_ids == int(task_id), as_tuple=False).flatten()
                features[rows] = self.apply_terminal_novelty(
                    core.index_select(0, rows),
                    int(task_id),
                )
            return features
        if self.sparse_composition_training:
            if self.full_depth_sparse_composition:
                prefix = self.image_encoder.prepare_tokens(image)
            else:
                prefix = self.image_encoder.forward_prefix_tokens(
                    image,
                    use_new=use_new,
                )
            no_support = torch.full_like(task_ids, -1)
            features, _, _ = self.encode_sparse_composition_features(
                prefix,
                task_ids,
                use_new=use_new,
                support_task_ids=no_support,
            )
            return features
        raise RuntimeError("feature drift audit requires a single-path architecture")

    @torch.no_grad()
    def update_classifier_alignment_statistics(self, train_loader, task_id, use_new=True):
        """Store current-task class moments without retaining any image."""
        if not self.classifier_alignment_enabled:
            return None
        task_id = int(task_id)
        start, end = self._task_class_range(task_id)
        feature_parts = []
        target_parts = []
        was_training = bool(self.training)
        self.eval()
        for _, inputs, targets in train_loader:
            inputs = inputs.to(self._device, non_blocking=True)
            features = self.unified_deployment_features(inputs, use_new=use_new)
            feature_parts.append(features.detach().float().cpu())
            target_parts.append(targets.detach().long().cpu())
        self.train(was_training)
        features = torch.cat(feature_parts, dim=0)
        targets = torch.cat(target_parts, dim=0)
        updated = []
        for class_id in range(start, end):
            rows = targets == int(class_id)
            if not bool(rows.any()):
                continue
            values = features[rows]
            mean = values.mean(dim=0)
            variance = values.var(dim=0, unbiased=False)
            variance.clamp_min_(self.classifier_alignment_variance_floor)
            self.classifier_alignment_means[class_id].copy_(
                mean.to(self.classifier_alignment_means.device)
            )
            self.classifier_alignment_variances[class_id].copy_(
                variance.to(self.classifier_alignment_variances.device)
            )
            self.classifier_alignment_counts[class_id] = int(values.size(0))
            updated.append(int(class_id))
        return {
            "task_id": task_id,
            "updated_classes": updated,
            "samples": int(features.size(0)),
        }

    @torch.no_grad()
    def transport_classifier_alignment_statistics(
        self,
        old_features,
        new_features,
        historical_class_count,
    ):
        """Move historical Core moments through the observed current merge."""
        historical_class_count = int(historical_class_count)
        if not self.classifier_alignment_transport_enabled:
            return None
        if historical_class_count <= 0:
            return {
                "classes": 0,
                "transport_rank": 0,
                "mean_shift": 0.0,
            }
        counts = self.classifier_alignment_counts[:historical_class_count]
        if bool((counts <= 0).any()):
            raise RuntimeError("cannot transport unseen classifier alignment classes")
        fitted = fit_shared_low_rank_transport(
            old_features,
            new_features,
            rank=self.classifier_alignment_transport_rank,
            ridge=self.classifier_alignment_transport_ridge,
        )
        old_means = self.classifier_alignment_means[:historical_class_count].float()
        old_variances = self.classifier_alignment_variances[
            :historical_class_count
        ].float()
        new_means, new_variances = transport_diagonal_mixture(
            old_means,
            old_variances,
            fitted,
        )
        mean_shift = (new_means - old_means).norm(dim=1).mean()
        self.classifier_alignment_means[:historical_class_count].copy_(
            new_means.to(self.classifier_alignment_means)
        )
        self.classifier_alignment_variances[:historical_class_count].copy_(
            new_variances.to(self.classifier_alignment_variances)
        )
        return {
            "classes": historical_class_count,
            "samples": int(torch.as_tensor(old_features).size(0)),
            "transport_rank": int(fitted["rank"]),
            "ridge": float(self.classifier_alignment_transport_ridge),
            "drift_explained_fraction": float(fitted["explained_fraction"]),
            "mean_drift_norm": float(fitted["mean_drift_norm"]),
            "mean_shift": float(mean_shift.item()),
            "variance_transport": "exact_diagonal_of_low_rank_affine",
        }

    def fit_classifier_alignment(self, task_count=None, seed=0):
        """Fit the global head on balanced diagonal-Gaussian feature replay."""
        if not self.classifier_alignment_enabled:
            return None
        if task_count is None:
            task_count = int(self._cur_task) + 1
        task_count = int(task_count)
        class_count = self._task_class_range(task_count - 1)[1]
        counts = self.classifier_alignment_counts[:class_count]
        if bool((counts <= 0).any()):
            missing = torch.nonzero(counts <= 0, as_tuple=False).flatten().tolist()
            raise RuntimeError(
                "classifier alignment statistics missing classes {}".format(missing[:8])
            )
        device = self.classifier_alignment_head.weight.device
        means = self.classifier_alignment_means[:class_count].to(device).float()
        variances = self.classifier_alignment_variances[:class_count].to(device).float()
        shrinkage = float(self.classifier_alignment_shrinkage)
        if shrinkage > 0.0:
            pooled = variances.mean(dim=0, keepdim=True)
            variances = (1.0 - shrinkage) * variances + shrinkage * pooled
        head = self.classifier_alignment_head
        mode = str(
            getattr(self, "classifier_alignment_fit_mode", "sgd_gaussian")
        )
        if mode == "nearest_mean_cosine":
            with torch.no_grad():
                head.weight.zero_()
                head.bias.zero_()
                head.weight[:class_count].copy_(
                    torch.nn.functional.normalize(means, dim=1)
                )
            head.weight.requires_grad_(False)
            head.bias.requires_grad_(False)
            self.classifier_alignment_ready.fill_(1)
            return {
                "classes": int(class_count),
                "synthetic_samples": 0,
                "epochs": 0,
                "final_loss": None,
                "covariance": "unused",
                "fit_mode": mode,
            }
        if mode == "shared_diagonal_lda":
            pooled = variances.mean(dim=0).clamp_min(
                self.classifier_alignment_variance_floor
            )
            precision = pooled.reciprocal()
            with torch.no_grad():
                head.weight.zero_()
                head.bias.zero_()
                head.weight[:class_count].copy_(means * precision[None, :])
                head.bias[:class_count].copy_(
                    -0.5 * (means.square() * precision[None, :]).sum(dim=1)
                )
            head.weight.requires_grad_(False)
            head.bias.requires_grad_(False)
            self.classifier_alignment_ready.fill_(1)
            return {
                "classes": int(class_count),
                "synthetic_samples": 0,
                "epochs": 0,
                "final_loss": None,
                "covariance": "shared_diagonal",
                "fit_mode": mode,
            }
        generator = torch.Generator(device=device)
        generator.manual_seed(int(seed))
        samples_per_class = int(self.classifier_alignment_samples_per_class)
        noise = torch.randn(
            class_count,
            samples_per_class,
            self.feature_dim,
            device=device,
            generator=generator,
        )
        synthetic = means[:, None, :] + noise * variances.sqrt()[:, None, :]
        synthetic = synthetic.reshape(-1, self.feature_dim)
        labels = torch.arange(class_count, device=device)[:, None].expand(
            class_count, samples_per_class
        ).reshape(-1)

        class_task_ids = torch.empty(class_count, device=device, dtype=torch.long)
        for task_id in range(task_count):
            start, end = self._task_class_range(task_id)
            class_task_ids[start:end] = int(task_id)

        head_temperature = float(
            getattr(self, "classifier_alignment_head_temperature", 0.0)
        )
        angular_head = head_temperature > 0.0
        intrusion_weight = float(
            getattr(self, "classifier_alignment_intrusion_weight", 0.0)
        )
        intrusion_margin = float(
            getattr(self, "classifier_alignment_intrusion_margin", 0.0)
        )
        intrusion_temperature = float(
            getattr(self, "classifier_alignment_intrusion_temperature", 0.05)
        )
        if intrusion_weight > 0.0 and not angular_head:
            raise ValueError(
                "classifier alignment intrusion protection requires an angular head"
            )
        if angular_head:
            head.weight.data.zero_()
            head.weight.data[:class_count].copy_(
                torch.nn.functional.normalize(means, dim=1)
            )
        else:
            head.weight.data.zero_()
        head.bias.data.zero_()
        head.weight.requires_grad_(True)
        head.bias.requires_grad_(not angular_head)
        parameters = [head.weight]
        if not angular_head:
            parameters.append(head.bias)
        optimizer = torch.optim.SGD(
            parameters,
            lr=float(self.classifier_alignment_lr),
            momentum=0.9,
            weight_decay=float(self.classifier_alignment_weight_decay),
        )
        batch_size = int(self.classifier_alignment_batch_size)
        final_loss = 0.0
        final_class_loss = 0.0
        final_intrusion_loss = 0.0
        with torch.enable_grad():
            for _ in range(int(self.classifier_alignment_epochs)):
                order = torch.randperm(
                    int(labels.numel()), device=device, generator=generator
                )
                for offset in range(0, int(labels.numel()), batch_size):
                    rows = order[offset : offset + batch_size]
                    batch = synthetic.index_select(0, rows)
                    if angular_head:
                        cosine_logits = torch.nn.functional.linear(
                            torch.nn.functional.normalize(batch, dim=1),
                            torch.nn.functional.normalize(
                                head.weight[:class_count], dim=1
                            ),
                        )
                        logits = cosine_logits / head_temperature
                    else:
                        logits = head(batch)[:, :class_count]
                    batch_targets = labels.index_select(0, rows)
                    class_loss = torch.nn.functional.cross_entropy(
                        logits,
                        batch_targets,
                    )
                    if intrusion_weight > 0.0:
                        intrusion_loss = future_class_intrusion_loss(
                            cosine_logits,
                            batch_targets,
                            class_task_ids,
                            margin=intrusion_margin,
                            temperature=intrusion_temperature,
                        )
                    else:
                        intrusion_loss = class_loss.detach() * 0.0
                    loss = class_loss + intrusion_weight * intrusion_loss
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                    final_loss = float(loss.detach().item())
                    final_class_loss = float(class_loss.detach().item())
                    final_intrusion_loss = float(intrusion_loss.detach().item())
        head.weight.requires_grad_(False)
        head.bias.requires_grad_(False)
        self.classifier_alignment_ready.fill_(1)
        return {
            "classes": int(class_count),
            "synthetic_samples": int(labels.numel()),
            "epochs": int(self.classifier_alignment_epochs),
            "final_loss": final_loss,
            "final_class_loss": final_class_loss,
            "final_intrusion_loss": final_intrusion_loss,
            "covariance": "class_diagonal_with_shared_shrinkage",
            "fit_mode": mode,
            "intrusion_weight": intrusion_weight,
            "intrusion_margin": intrusion_margin,
            "intrusion_temperature": intrusion_temperature,
            "head_temperature": (
                head_temperature
                if angular_head
                else None
            ),
        }

    def _sparse_router_class_logits(self, features, prototypes, variances):
        """Cheap class evidence at a routing interface shared by all tasks."""
        class_count = self._task_class_range(int(self._cur_task))[1]
        means = prototypes[:class_count].float()
        if self.sparse_router_score_mode == "shared_diagonal_lda":
            counts = self.sparse_router_class_counts[:class_count]
            # Before the current task statistics have been collected, retain
            # the legacy selector instead of using partially initialized LDA.
            if bool(torch.all(counts > 0).item()):
                class_variances = variances[:class_count].float()
                weights_per_class = counts.float().unsqueeze(1)
                pooled = (class_variances * weights_per_class).sum(dim=0)
                pooled = pooled / weights_per_class.sum().clamp_min(1.0)
                shrinkage = float(self.sparse_router_variance_shrinkage)
                pooled = (
                    (1.0 - shrinkage) * pooled
                    + shrinkage * pooled.mean()
                ).clamp_min(self.sparse_router_variance_floor)
                weights = means / pooled.unsqueeze(0)
                bias = -0.5 * (means.square() / pooled.unsqueeze(0)).sum(dim=1)
                return torch.nn.functional.linear(
                    features.float(),
                    weights,
                    bias,
                )
        return torch.nn.functional.linear(
            torch.nn.functional.normalize(features.float(), dim=1),
            torch.nn.functional.normalize(means, dim=1),
        )

    def sparse_composition_task_evidence(self, class_logits):
        """Aggregate class evidence without favoring one accidental maximum."""
        evidence = []
        for task_id in range(int(self._cur_task) + 1):
            start, end = self._task_class_range(task_id)
            local = class_logits[:, start:end]
            if self.sparse_router_task_evidence == "logmeanexp":
                value = torch.logsumexp(local, dim=1) - math.log(end - start)
            else:
                value = local.max(dim=1).values
            evidence.append(value)
        return torch.stack(evidence, dim=1)

    def hierarchical_router_features(self, prefix_tokens, task_count=None):
        """Return one cheap task-conditioned routing view per seen policy.

        ``intrinsic_lora`` evaluates only the first residual block's Q/V LoRA
        on the CLS token.  No attention, FFN, or complete residual suffix is
        executed, preserving the point of routing-before-computation.
        """
        if not self.hierarchical_lora_router_enabled:
            raise RuntimeError("hierarchical LoRA router is disabled")
        if task_count is None:
            task_count = int(self._cur_task) + 1
        task_count = int(task_count)
        if not 1 <= task_count <= int(self._cur_task) + 1:
            raise ValueError("hierarchical routing task count is invalid")
        base = self.image_encoder.norm(prefix_tokens)[:, 0, :].float()
        if self.hierarchical_router_feature_mode == "prefix":
            return base[:, None, :].expand(-1, task_count, -1)

        lora_input = self.intrinsic_key_tokens(prefix_tokens, token_mode="cls").float()
        attention = self.specific_attn_modules[0]
        per_task = []
        for task_id in range(task_count):
            physical = int(self.active_adapter_id(task_id))
            block_weight = self.image_encoder._effective_block_weights(task_id)[0]
            delta = torch.zeros_like(base)
            terms = 0
            for projection, weight_index in (("q", 0), ("v", 2)):
                bank = getattr(attention, "lora_{}".format(projection), None)
                if bank is None:
                    continue
                update = bank[physical](lora_input) * block_weight[weight_index]
                delta = delta + torch.nn.functional.normalize(update.float(), dim=1)
                terms += 1
            if terms == 0:
                proxy = base
            else:
                proxy = torch.nn.functional.layer_norm(
                    base
                    + float(self.hierarchical_router_proxy_scale)
                    * delta
                    / float(terms),
                    (self.feature_dim,),
                )
            per_task.append(proxy)
        return torch.stack(per_task, dim=1)

    def hierarchical_lora_route(self, prefix_tokens, force_policy_id=None):
        """CaRE-style CP -> policy -> Residual selection before the suffix."""
        features = self.hierarchical_router_features(prefix_tokens)
        task_count = int(features.size(1))
        cp_logits = []
        level1_scores = []
        for task_id in range(task_count):
            logits = self.hierarchical_class_perceptrons[task_id](
                torch.nn.functional.normalize(
                    features[:, task_id].detach(), dim=1
                )
            )
            cp_logits.append(logits)
            probability = torch.softmax(logits.float(), dim=1)
            entropy = -(probability * torch.log(probability.clamp_min(1.0e-12))).sum(
                dim=1
            ) / math.log(max(2, int(logits.size(1))))
            level1_scores.append(-entropy)
        level1_scores = torch.stack(level1_scores, dim=1)
        policy_count = min(int(self.hierarchical_router_topm), task_count)
        if force_policy_id is None:
            selected_policies = torch.topk(
                level1_scores, k=policy_count, dim=1
            ).indices
        else:
            owner = int(force_policy_id)
            if not 0 <= owner < task_count:
                raise ValueError("forced policy is not visible")
            owner_column = torch.full(
                (features.size(0), 1), owner, device=features.device, dtype=torch.long
            )
            if policy_count == 1:
                selected_policies = owner_column
            else:
                historical_scores = level1_scores.clone()
                historical_scores[:, owner] = float("-inf")
                others = torch.topk(
                    historical_scores, k=policy_count - 1, dim=1
                ).indices
                selected_policies = torch.cat((owner_column, others), dim=1)

        residual_probability = features.new_zeros(features.size(0), task_count)
        rows = torch.arange(features.size(0), device=features.device)
        for column in range(int(selected_policies.size(1))):
            policy_ids = selected_policies[:, column]
            for policy_id in policy_ids.unique(sorted=True).detach().cpu().tolist():
                mask = policy_ids == int(policy_id)
                logits = self.hierarchical_policy_routers[int(policy_id)](
                    torch.nn.functional.normalize(
                        features[mask, int(policy_id)].detach(), dim=1
                    )
                ) / float(self.hierarchical_router_temperature)
                probability = torch.softmax(logits.float(), dim=1)
                target_rows = rows[mask]
                residual_probability[
                    target_rows[:, None],
                    torch.arange(int(policy_id) + 1, device=features.device)[None, :],
                ] += probability
        residual_probability = residual_probability / float(
            selected_policies.size(1)
        )
        topk = min(int(self.hierarchical_router_topk), task_count)
        if force_policy_id is None:
            selected_residuals = torch.topk(
                residual_probability, k=topk, dim=1
            ).indices
        else:
            owner = int(force_policy_id)
            owner_column = torch.full(
                (features.size(0), 1), owner, device=features.device, dtype=torch.long
            )
            if topk == 1:
                selected_residuals = owner_column
            else:
                support_probability = residual_probability.clone()
                support_probability[:, owner] = float("-inf")
                support = torch.topk(
                    support_probability, k=topk - 1, dim=1
                ).indices
                selected_residuals = torch.cat((owner_column, support), dim=1)
        coefficients = residual_probability.gather(1, selected_residuals)
        coefficients = coefficients / coefficients.sum(dim=1, keepdim=True).clamp_min(
            1.0e-8
        )
        if force_policy_id is not None and int(coefficients.size(1)) > 1:
            # A fresh current Residual should not be starved by frozen historical
            # policies at the start of a task.  Retain a differentiable policy
            # contribution above a configurable owner floor, while deployment
            # remains fully input-adaptive.
            floor = float(self.hierarchical_router_owner_floor)
            owner = floor + (1.0 - floor) * coefficients[:, :1]
            support = coefficients[:, 1:]
            support = support / support.sum(dim=1, keepdim=True).clamp_min(1.0e-8)
            coefficients = torch.cat((owner, (1.0 - owner) * support), dim=1)
        return selected_residuals, coefficients, {
            "policy_ids": selected_policies,
            "level1_scores": level1_scores,
            "cp_logits": cp_logits,
            "residual_probability": residual_probability,
        }

    def sparse_composition_core_logits(self, core_features):
        """Class logits used only by the cheap primary-task selector."""
        return self._sparse_router_class_logits(
            core_features,
            self.sparse_composition_core_prototypes,
            self.sparse_router_core_variances,
        )

    def sparse_composition_patch_logits(self, patch_features):
        """Class evidence for the pre-block full-depth Residual router."""
        return self._sparse_router_class_logits(
            patch_features,
            self.sparse_composition_patch_prototypes,
            self.sparse_router_patch_variances,
        )

    def apply_terminal_novelty(self, features, task_id):
        task_id = int(task_id)
        if int(getattr(self, "terminal_novelty_rank", 0)) <= 0:
            return features
        correction = self.terminal_novelty_B[task_id](
            self.terminal_novelty_A[task_id](features)
        )
        return features + float(self.terminal_novelty_scale) * correction

    def terminal_router_scores(self, core_features, task_count=None):
        if not bool(getattr(self, "terminal_router_enabled", False)):
            raise RuntimeError("terminal router keys are disabled")
        if task_count is None:
            task_count = int(self._cur_task) + 1
        task_count = int(task_count)
        if not 1 <= task_count <= len(self.terminal_router_keys):
            raise ValueError("task_count is outside the terminal router bank")
        keys = torch.stack(
            [self.terminal_router_keys[index] for index in range(task_count)],
            dim=0,
        )
        return (
            torch.nn.functional.normalize(core_features.float(), dim=1)
            @ torch.nn.functional.normalize(keys.float(), dim=1).transpose(0, 1)
        ) / float(self.terminal_router_temperature)

    def terminal_router_loss(self, core_features, task_id):
        """Fit only the new append-only key using current-task samples."""
        task_id = int(task_id)
        scores = self.terminal_router_scores(
            core_features.detach(),
            task_count=task_id + 1,
        )
        target = torch.full(
            (int(core_features.size(0)),),
            task_id,
            device=core_features.device,
            dtype=torch.long,
        )
        contrast = torch.nn.functional.cross_entropy(scores, target)
        key = torch.nn.functional.normalize(
            self.terminal_router_keys[task_id].float(), dim=0
        )
        feature = torch.nn.functional.normalize(
            core_features.detach().float(), dim=1
        )
        alignment = 1.0 - (feature @ key).mean()
        return contrast + alignment, {
            "contrast": contrast.detach(),
            "alignment": alignment.detach(),
            "top1": (scores.argmax(dim=1) == target).float().mean().detach(),
        }

    def terminal_interface_distillation_loss(
        self,
        current_core_features,
        previous_core_features,
        task_count,
    ):
        """Preserve only the historical terminal-residual input subspaces."""
        task_count = int(task_count)
        if task_count <= 0:
            return current_core_features.sum() * 0.0
        current_activations = torch.stack(
            [
                self.terminal_novelty_A[task_id](current_core_features)
                for task_id in range(task_count)
            ],
            dim=1,
        )
        with torch.no_grad():
            previous_activations = torch.stack(
                [
                    self.terminal_novelty_A[task_id](previous_core_features)
                    for task_id in range(task_count)
                ],
                dim=1,
            )
        cosine = torch.nn.functional.cosine_similarity(
            current_activations.float(),
            previous_activations.float(),
            dim=2,
            eps=1.0e-8,
        )
        return (1.0 - cosine).mean()

    def _task_class_range(self, task_id):
        task_id = int(task_id)
        if self.init_cls == self.increment:
            start = task_id * self.increment
            return start, start + self.increment
        if task_id == 0:
            return 0, self.init_cls
        start = self.init_cls + (task_id - 1) * self.increment
        return start, start + self.increment

    def _task_local_classifier_logits(self, features, task_id):
        """Apply one diagonal classifier block with unequal-first-task support.

        Equal-width protocols intentionally keep the legacy call signature so
        existing/custom classifier heads and their floating-point path remain
        unchanged.  Only Bx protocols pass the optional initial class width.
        """

        if self.online_affine_head_enabled:
            task_id = int(task_id)
            if not 0 <= task_id < len(self.online_affine_heads):
                raise RuntimeError("requested online affine head is unavailable")
            return self.online_affine_heads[task_id](features.float())

        if self.task_end_affine_head_enabled:
            task_id = int(task_id)
            if not 0 <= task_id < len(self.task_end_affine_heads):
                raise RuntimeError("requested task-end affine head is unavailable")
            return self.task_end_affine_heads[task_id](features.float())

        kwargs = {
            "inc": self.increment,
            "feature_dim": self.feature_dim,
        }
        if self.init_cls != self.increment:
            kwargs["init_cls"] = self.init_cls
        return self.fc.forward_all(features, int(task_id), **kwargs)

    def encode_task_features_with_path(
        self,
        image,
        path_task_id,
        adapter_id,
        use_new=True,
        prefix_tokens=None,
    ):
        if prefix_tokens is not None:
            features = self.image_encoder.forward_feature_from_prefix_tokens_with_adapter(
                prefix_tokens,
                int(path_task_id),
                int(adapter_id),
                use_new=use_new,
            )
        else:
            features = self.image_encoder.forward_features_with_adapter(
                image,
                int(path_task_id),
                int(adapter_id),
                use_new=use_new,
            )
        return features[:, 0, :]

    def encode_task_features(self, image, task_id, use_new=True, prefix_tokens=None):
        task_id = int(task_id)
        if self.terminal_residual_only:
            if prefix_tokens is not None:
                features = self.image_encoder.norm(prefix_tokens)[:, 0, :]
            else:
                features = self.forward_shared_features(image, use_new=use_new)
            return self.apply_terminal_novelty(features, task_id)
        route_id = self.active_adapter_id(task_id)
        tail_id = self.active_tail_adapter_id(task_id)
        if tail_id == route_id:
            features = self.encode_task_features_with_path(
                image,
                path_task_id=self.feature_path_task_id(task_id),
                adapter_id=route_id,
                use_new=use_new,
                prefix_tokens=prefix_tokens,
            )
        else:
            if prefix_tokens is None:
                prefix_tokens = self.image_encoder.forward_prefix_tokens(image, use_new=use_new)
            trunk_tokens = self.image_encoder.forward_residual_trunk_from_prefix_tokens_with_adapter(
                prefix_tokens,
                self.feature_path_task_id(task_id),
                route_id,
                use_new=use_new,
            )
            features = self.image_encoder.forward_residual_tail_from_tokens_with_adapter(
                trunk_tokens,
                task_id,
                tail_id,
                use_new=use_new,
            )[:, 0, :]
        return self.apply_terminal_novelty(features, task_id)

    @torch.no_grad()
    def interface_selected_tasks(
        self,
        image,
        selected_task_ids,
        use_new=True,
        return_info=False,
        return_features=False,
    ):
        """Evaluate exactly one externally selected residual per sample.

        This is the deployment primitive used by stable semantic residual
        indexing.  It is deliberately separate from :meth:`interface`, so the
        original entropy all-scan remains the default and old checkpoints need
        no additional state.  The returned tensor has the ordinary global
        class dimension; classes outside each sample's selected task are
        ``-inf`` and therefore cannot win the final argmax.

        Samples selecting the same logical task are dispatched together.  The
        shared prefix is evaluated once for the whole batch and only the
        selected six-block suffix is continued for each sample.
        """
        if (
            not bool(getattr(self, "terminal_residual_only", False))
            and not self.image_encoder.supports_prefix_suffix_routing()
        ):
            raise RuntimeError(
                "Selected-task inference requires a shared-prefix/specific-suffix layout."
            )
        selected = torch.as_tensor(
            selected_task_ids,
            device=image.device,
            dtype=torch.long,
        )
        if selected.ndim != 1 or int(selected.numel()) != int(image.size(0)):
            raise ValueError("selected_task_ids must contain one task id per sample")
        seen_tasks = int(self._cur_task) + 1
        if seen_tasks <= 0:
            raise RuntimeError("selected-task inference requires at least one seen task")
        if bool(((selected < 0) | (selected >= seen_tasks)).any()):
            raise ValueError("selected_task_ids contains an unseen task")

        prefix_tokens = self.image_encoder.forward_prefix_tokens(image, use_new=use_new)
        _, total_classes = self._task_class_range(seen_tasks - 1)
        global_logits = prefix_tokens.new_full(
            (int(image.size(0)), int(total_classes)),
            float("-inf"),
        )
        selected_features = prefix_tokens.new_empty(
            (int(image.size(0)), int(self.feature_dim))
        )
        logical_tasks = selected.unique(sorted=True).detach().cpu().tolist()
        physical_routes = set()
        for task_id in logical_tasks:
            task_id = int(task_id)
            row_index = torch.nonzero(
                selected == task_id,
                as_tuple=False,
            ).flatten()
            features = self.encode_task_features(
                image=None,
                task_id=task_id,
                use_new=use_new,
                prefix_tokens=prefix_tokens.index_select(0, row_index),
            )
            local_logits = self._task_local_classifier_logits(features, task_id)
            start, end = self._task_class_range(task_id)
            if int(local_logits.size(1)) != int(end - start):
                raise RuntimeError("task-local classifier width disagrees with its class range")
            global_logits[row_index, start:end] = local_logits
            selected_features.index_copy_(0, row_index, features)
            physical_routes.add(int(self.active_adapter_id(task_id)))

        if not return_info and not return_features:
            return global_logits
        info = {
            "mode": (
                "terminal_residual_selected_task_k1"
                if bool(getattr(self, "terminal_residual_only", False))
                else "externally_selected_task_k1"
            ),
            "num_seen_tasks": seen_tasks,
            "selected_residuals_per_sample": 1,
            "logical_tasks_in_batch": len(logical_tasks),
            "physical_residuals_in_batch": len(physical_routes),
            "prefix_cache_used": True,
        }
        if return_info and return_features:
            return global_logits, info, selected_features
        if return_info:
            return global_logits, info
        return global_logits, selected_features

    @torch.no_grad()
    def interface_terminal_routed(
        self,
        image,
        topk=1,
        use_new=True,
        score_mode="max_logit",
        return_info=False,
    ):
        """Route a full-core sample before applying terminal residuals.

        The full Transformer is evaluated exactly once.  Cheap task evidence
        is obtained by applying each frozen diagonal classifier block directly
        to the uncorrected core feature.  Only the selected terminal feature
        residuals and their local heads are then evaluated.  This is an
        intentionally small Level-1 baseline: it measures the retrieval
        bottleneck separately from the capacity of the terminal residual bank.
        """
        if not bool(getattr(self, "terminal_residual_only", False)):
            raise RuntimeError(
                "terminal routing requires terminal_residual_only=true"
            )
        seen_tasks = int(self._cur_task) + 1
        if seen_tasks <= 0:
            raise RuntimeError("terminal routing requires at least one seen task")
        topk = max(1, min(int(topk), seen_tasks))
        mode = str(score_mode).lower().replace("-", "_")
        if mode not in {"max_logit", "normalized_entropy", "learned_key"}:
            raise ValueError(
                "score_mode must be max_logit, normalized_entropy, or learned_key"
            )

        prefix_tokens = self.image_encoder.forward_prefix_tokens(
            image,
            use_new=use_new,
        )
        core_features = self.image_encoder.norm(prefix_tokens)[:, 0, :]
        if mode == "learned_key":
            evidence = self.terminal_router_scores(
                core_features,
                task_count=seen_tasks,
            )
        else:
            evidence = []
            for task_id in range(seen_tasks):
                local = self._task_local_classifier_logits(
                    core_features,
                    task_id,
                )
                if mode == "max_logit":
                    evidence.append(local.max(dim=1).values)
                else:
                    probability = torch.softmax(local, dim=1)
                    entropy = -(
                        probability * probability.clamp_min(1.0e-8).log()
                    ).sum(dim=1)
                    normalizer = math.log(max(2, int(local.size(1))))
                    evidence.append(-entropy / normalizer)
            evidence = torch.stack(evidence, dim=1)
        selected = evidence.topk(topk, dim=1, largest=True, sorted=True).indices

        _, total_classes = self._task_class_range(seen_tasks - 1)
        global_logits = core_features.new_full(
            (int(image.size(0)), int(total_classes)),
            float("-inf"),
        )
        for task_id in selected.unique(sorted=True).detach().cpu().tolist():
            task_id = int(task_id)
            rows = torch.nonzero(
                (selected == task_id).any(dim=1),
                as_tuple=False,
            ).flatten()
            features = self.apply_terminal_novelty(
                core_features.index_select(0, rows),
                task_id,
            )
            local = self._task_local_classifier_logits(features, task_id)
            start, end = self._task_class_range(task_id)
            global_logits[rows, start:end] = local

        if not return_info:
            return global_logits
        return global_logits, {
            "mode": "full_core_routed_terminal_residual",
            "score_mode": mode,
            "num_seen_tasks": seen_tasks,
            "transformer_trajectories": 1,
            "terminal_residuals_per_sample": topk,
            "selected_task_ids": selected,
            "task_evidence": evidence,
        }

    @torch.no_grad()
    def interface_terminal_composed(
        self,
        image,
        topk=2,
        use_new=True,
        score_mode="max_logit",
        router_temperature=1.0,
        residual_scale=1.0,
        return_info=False,
    ):
        """Compose small terminal Residuals after one full-depth Core pass.

        This is the deployable form of Functional ECR's first architecture:
        ``h = h_core + scale * sum_s alpha_s B_s A_s h_core``.  It differs
        from :meth:`interface_terminal_routed`, which merely keeps several
        independent task heads.  Here all selected corrections create one
        feature and one normalized all-class posterior space.  No Transformer
        block or terminal Residual outside Top-K is evaluated.
        """
        if not bool(getattr(self, "terminal_residual_only", False)):
            raise RuntimeError(
                "terminal composition requires terminal_residual_only=true"
            )
        seen_tasks = int(self._cur_task) + 1
        if seen_tasks <= 0:
            raise RuntimeError("terminal composition requires a seen task")
        topk = max(1, min(int(topk), seen_tasks))
        temperature = float(router_temperature)
        if temperature <= 0.0:
            raise ValueError("router_temperature must be positive")
        mode = str(score_mode).lower().replace("-", "_")
        if mode not in {"max_logit", "normalized_entropy", "learned_key"}:
            raise ValueError(
                "score_mode must be max_logit, normalized_entropy, or learned_key"
            )

        tokens = self.image_encoder.forward_prefix_tokens(image, use_new=use_new)
        core = self.image_encoder.norm(tokens)[:, 0, :]
        if mode == "learned_key":
            evidence = self.terminal_router_scores(core, task_count=seen_tasks)
        else:
            per_task = []
            for task_id in range(seen_tasks):
                local = self._task_local_classifier_logits(core, task_id)
                if mode == "max_logit":
                    per_task.append(local.max(dim=1).values)
                else:
                    probability = torch.softmax(local, dim=1)
                    entropy = -(
                        probability * probability.clamp_min(1.0e-8).log()
                    ).sum(dim=1)
                    per_task.append(
                        -entropy / math.log(max(2, int(local.size(1))))
                    )
            evidence = torch.stack(per_task, dim=1)

        selected_value, selected = evidence.topk(
            topk, dim=1, largest=True, sorted=True
        )
        coefficients = torch.softmax(selected_value / temperature, dim=1)
        correction = torch.zeros_like(core)
        for task_id in selected.unique(sorted=True).detach().cpu().tolist():
            task_id = int(task_id)
            rows, slots = torch.nonzero(
                selected == task_id,
                as_tuple=True,
            )
            row_core = core.index_select(0, rows)
            delta = self.terminal_novelty_B[task_id](
                self.terminal_novelty_A[task_id](row_core)
            )
            weighted = delta * coefficients[rows, slots, None].to(delta.dtype)
            correction.index_add_(0, rows, weighted)
        mixed = core + (
            float(residual_scale)
            * float(self.terminal_novelty_scale)
            * correction
        )
        logits = self.diagonal_classifier_logits(mixed)
        if not return_info:
            return logits
        return logits, {
            "mode": "full_core_composed_terminal_residual",
            "score_mode": mode,
            "num_seen_tasks": seen_tasks,
            "transformer_trajectories": 1,
            "transformer_blocks_per_sample": 12,
            "terminal_residuals_per_sample": topk,
            "selected_task_ids": selected,
            "coefficients": coefficients,
            "task_evidence": evidence,
            "router_temperature": temperature,
            "residual_scale": float(residual_scale),
            "features": mixed,
        }

    def forward_shared_features(self, image, use_new=True):
        return self.image_encoder(image, shared=True, use_new=use_new)[:, 0, :]

    def _drop_specific_backups(self):
        backups = []
        if not hasattr(self.image_encoder, "block_weights"):
            return backups
        raw_value = -20.0 if self.image_encoder.uses_bounded_residual() else 0.0
        upto = min(self._cur_task + 1, len(self.image_encoder.block_weights))
        for task_id in range(upto):
            weight = self.image_encoder.block_weights[task_id]
            backups.append((weight, weight.detach().clone()))
            weight.data.fill_(raw_value)
        return backups

    @staticmethod
    def _restore_backups(backups):
        for param, value in backups:
            param.data.copy_(value)

    def forward_core_features(self, image=None, use_new=True, prefix_tokens=None):
        if bool(getattr(self, "terminal_residual_only", False)):
            if prefix_tokens is not None:
                return self.image_encoder.norm(prefix_tokens)[:, 0, :]
            return self.forward_shared_features(image, use_new=use_new)
        backups = self._drop_specific_backups()
        try:
            task_id = max(0, int(self._cur_task))
            return self.encode_task_features_with_path(
                image,
                path_task_id=self.feature_path_task_id(task_id),
                adapter_id=self.active_adapter_id(task_id),
                use_new=use_new,
                prefix_tokens=prefix_tokens,
            )
        finally:
            self._restore_backups(backups)

    @torch.no_grad()
    def forward_residual_free_lookahead_features(
        self,
        image=None,
        prefix_tokens=None,
        use_new=True,
    ):
        """Return block-12 CLS after a suffix with every Residual disabled."""
        if prefix_tokens is None:
            if image is None:
                raise ValueError("image or prefix_tokens is required")
            prefix_tokens = self.image_encoder.forward_prefix_tokens(
                image, use_new=use_new
            )
        return self.forward_core_features(
            image=None,
            use_new=use_new,
            prefix_tokens=prefix_tokens,
        )

    @torch.no_grad()
    def _refresh_lookahead_oas_discriminant(self, class_count):
        class_count = int(class_count)
        if not self.lookahead_oas_enabled:
            raise RuntimeError("lookahead OAS is disabled")
        if not 1 <= class_count <= int(self.lookahead_oas_counts.numel()):
            raise ValueError("lookahead OAS class count is invalid")
        if bool((self.lookahead_oas_counts[:class_count] <= 0).any()):
            raise RuntimeError("lookahead OAS contains an unseen class")
        sample_count = int(self.lookahead_oas_sample_count.item())
        empirical = self.lookahead_oas_within_scatter.float() / float(
            max(1, sample_count)
        )
        dimension = int(empirical.size(0))
        mu = empirical.trace() / float(dimension)
        alpha = empirical.square().mean()
        numerator = alpha + mu.square()
        denominator = (float(sample_count) + 1.0) * (
            alpha - mu.square() / float(dimension)
        )
        shrinkage = torch.where(
            denominator > 0,
            (numerator / denominator).clamp(0.0, 1.0),
            empirical.new_ones(()),
        )
        covariance = empirical * (1.0 - shrinkage)
        covariance.diagonal().add_(shrinkage * mu)
        covariance.diagonal().clamp_min_(torch.finfo(covariance.dtype).eps)
        means = self.lookahead_oas_means[:class_count].float()
        precision_means = torch.linalg.solve(covariance, means.t()).t()
        self.lookahead_oas_precision_means[:class_count].copy_(
            precision_means.to(self.lookahead_oas_precision_means)
        )
        self.lookahead_oas_intercept[:class_count].copy_(
            (-0.5 * (means * precision_means).sum(dim=1)).to(
                self.lookahead_oas_intercept
            )
        )
        self.lookahead_oas_ready_classes.fill_(class_count)
        self.lookahead_oas_shrinkage.copy_(
            shrinkage.to(self.lookahead_oas_shrinkage)
        )
        return {
            "classes": class_count,
            "samples": sample_count,
            "shrinkage": float(shrinkage.item()),
        }

    @torch.no_grad()
    def _transport_lookahead_oas_means(
        self,
        old_features,
        new_features,
        historical_class_count,
    ):
        """Move historical descriptors using current-task paired core drift.

        Only the arriving task is observed.  Its pre/post-merge feature
        displacement supplies a local vector field; every historical class
        mean receives the similarity-weighted displacement around that mean.
        The old concentration (mean-vector norm) is retained, while its
        direction is transported into the new core coordinate system.
        """
        historical_class_count = int(historical_class_count)
        if historical_class_count <= 0:
            return {"classes": 0, "mean_shift": 0.0, "max_shift": 0.0}
        old_features = torch.nn.functional.normalize(old_features.float(), dim=1)
        new_features = torch.nn.functional.normalize(new_features.float(), dim=1)
        if old_features.shape != new_features.shape or old_features.ndim != 2:
            raise ValueError("paired look-ahead features must have equal matrix shapes")
        means = self.lookahead_oas_means[:historical_class_count].float()
        if bool((self.lookahead_oas_counts[:historical_class_count] <= 0).any()):
            raise RuntimeError("cannot transport an unseen historical class")
        concentration = means.norm(dim=1, keepdim=True).clamp_min(1.0e-8)
        normalized_means = means / concentration
        similarity = normalized_means.matmul(old_features.transpose(0, 1))
        weights = torch.softmax(
            similarity / float(self.lookahead_oas_transport_temperature),
            dim=1,
        )
        paired_displacement = new_features - old_features
        displacement = weights.matmul(paired_displacement)
        reliability = weights.new_ones(historical_class_count)
        transport_metadata = {}
        if self.lookahead_oas_transport_mode == "entropy_shrunk_local":
            # A local drift estimate is unreliable when an old class mean has
            # no clear neighbour in the arriving task.  Shrink that estimate
            # continuously toward the task-global Core displacement instead
            # of forcing an arbitrary current sample to transport every old
            # class.  The normalized entropy supplies a threshold-free gate.
            if int(weights.size(1)) > 1:
                normalized_entropy = -(
                    weights * weights.clamp_min(1.0e-12).log()
                ).sum(dim=1) / math.log(float(weights.size(1)))
                reliability = (1.0 - normalized_entropy).clamp(0.0, 1.0)
            global_displacement = paired_displacement.mean(
                dim=0, keepdim=True
            )
            displacement = global_displacement + reliability[:, None] * (
                displacement - global_displacement
            )
        elif self.lookahead_oas_transport_mode in {
            "low_rank_affine",
            "low_rank_affine_moments",
        }:
            # Estimate a near-identity affine transport from the arriving
            # task's paired pre/post-merge descriptors.  Only directions that
            # are actually supported by the current-task feature matrix are
            # allowed to deviate from the task-global drift.  This avoids a
            # dense 768x768 learned router/calibrator and retains no samples.
            global_displacement = paired_displacement.mean(
                dim=0, keepdim=True
            )
            old_center = old_features.mean(dim=0, keepdim=True)
            centered_old = old_features - old_center
            centered_drift = paired_displacement - global_displacement
            _, singular_values, vh = torch.linalg.svd(
                centered_old,
                full_matrices=False,
            )
            numerical_rank = int(
                (singular_values > torch.finfo(singular_values.dtype).eps).sum().item()
            )
            rank = min(
                int(self.lookahead_oas_transport_rank),
                numerical_rank,
                int(vh.size(0)),
            )
            if rank > 0:
                basis = vh[:rank].transpose(0, 1)
                coordinates = centered_old.matmul(basis)
                gram = coordinates.transpose(0, 1).matmul(coordinates)
                gram.diagonal().add_(float(self.lookahead_oas_transport_ridge))
                coefficients = torch.linalg.solve(
                    gram,
                    coordinates.transpose(0, 1).matmul(centered_drift),
                )
                centered_means = normalized_means - old_center
                projected = centered_means.matmul(basis)
                predicted_local = projected.matmul(coefficients)
                support = projected.square().sum(dim=1) / centered_means.square().sum(
                    dim=1
                ).clamp_min(1.0e-8)
                reliability = support.clamp(0.0, 1.0)
                displacement = global_displacement + reliability[:, None] * predicted_local
                fitted = coordinates.matmul(coefficients)
                residual_energy = (centered_drift - fitted).square().sum()
                total_energy = centered_drift.square().sum().clamp_min(1.0e-12)
                explained = (1.0 - residual_energy / total_energy).clamp(
                    min=-1.0,
                    max=1.0,
                )
                scatter_metadata = {
                    "scatter_transport_applied": False,
                    "scatter_trace_ratio": 1.0,
                    "scatter_relative_shift": 0.0,
                }
                if self.lookahead_oas_transport_mode == "low_rank_affine_moments":
                    # Historical means are already moved after every Core
                    # merge, but the pooled within-class scatter would
                    # otherwise remain a mixture of old Core coordinates.
                    # For the fitted row-vector map
                    #   x_new = x_old @ (I + basis @ coefficients),
                    # expand M^T S M in low-rank form.  This transports the
                    # sufficient statistic without replay or a dense learned
                    # calibrator and costs O(d^2 r) per session.
                    scatter = self.lookahead_oas_within_scatter.float()
                    scatter_before = scatter.clone()
                    scatter_basis = scatter.matmul(basis)
                    first_order = scatter_basis.matmul(coefficients)
                    basis_gram = basis.transpose(0, 1).matmul(scatter_basis)
                    second_order = coefficients.transpose(0, 1).matmul(
                        basis_gram
                    ).matmul(coefficients)
                    transported_scatter = (
                        scatter
                        + first_order
                        + first_order.transpose(0, 1)
                        + second_order
                    )
                    transported_scatter = 0.5 * (
                        transported_scatter
                        + transported_scatter.transpose(0, 1)
                    )
                    self.lookahead_oas_within_scatter.copy_(
                        transported_scatter.to(
                            self.lookahead_oas_within_scatter
                        )
                    )
                    before_trace = scatter_before.trace().clamp_min(1.0e-12)
                    before_norm = scatter_before.norm().clamp_min(1.0e-12)
                    scatter_metadata = {
                        "scatter_transport_applied": True,
                        "scatter_trace_ratio": float(
                            (transported_scatter.trace() / before_trace).item()
                        ),
                        "scatter_relative_shift": float(
                            (
                                (transported_scatter - scatter_before).norm()
                                / before_norm
                            ).item()
                        ),
                    }
            else:
                reliability = weights.new_zeros(historical_class_count)
                displacement = global_displacement.expand_as(displacement)
                explained = weights.new_zeros(())
                scatter_metadata = {
                    "scatter_transport_applied": False,
                    "scatter_trace_ratio": 1.0,
                    "scatter_relative_shift": 0.0,
                }
            transport_metadata = {
                "transport_rank": int(rank),
                "drift_explained_fraction": float(explained.item()),
                "ridge": float(self.lookahead_oas_transport_ridge),
                **scatter_metadata,
            }
        transported = torch.nn.functional.normalize(
            means + displacement,
            dim=1,
        ) * concentration
        shift = (transported - means).norm(dim=1)
        self.lookahead_oas_means[:historical_class_count].copy_(
            transported.to(self.lookahead_oas_means)
        )
        return {
            "classes": historical_class_count,
            "mean_shift": float(shift.mean().item()),
            "max_shift": float(shift.max().item()),
            "temperature": float(self.lookahead_oas_transport_temperature),
            "mode": str(self.lookahead_oas_transport_mode),
            "mean_local_reliability": float(reliability.mean().item()),
            "min_local_reliability": float(reliability.min().item()),
            "max_local_reliability": float(reliability.max().item()),
            **transport_metadata,
        }

    @torch.no_grad()
    def _update_mstc_drift_basis(self, old_features, new_features, task_id):
        """Update a streaming rank-r basis from paired Core descriptor drift.

        The preceding basis is represented by ``diag(s) @ U.T`` and stacked
        with the current paired drift before truncation.  Consequently the
        checkpoint stores O(D*r) state rather than historical descriptors.
        """
        if not self.mstc_drift_basis_enabled:
            return None
        old_features = torch.nn.functional.normalize(old_features.float(), dim=1)
        new_features = torch.nn.functional.normalize(new_features.float(), dim=1)
        if old_features.shape != new_features.shape or old_features.ndim != 2:
            raise ValueError("MSTC requires paired descriptor matrices")
        drift = new_features - old_features
        ready = int(self.mstc_drift_ready_rank.item())
        rows = []
        if ready > 0:
            rows.append(
                self.mstc_drift_singular_values[:ready, None].float()
                * self.mstc_drift_basis[:, :ready].float().transpose(0, 1)
            )
        rows.append(drift)
        matrix = torch.cat(rows, dim=0)
        _, singular_values, vh = torch.linalg.svd(matrix, full_matrices=False)
        rank = min(
            int(self.mstc_drift_rank),
            int(singular_values.numel()),
            int(vh.size(0)),
        )
        self.mstc_drift_basis.zero_()
        self.mstc_drift_singular_values.zero_()
        # CUDA's float32 SVD vectors can have a few 1e-4 orthogonality error.
        # Re-orthogonalize the tiny retained basis so later coefficient norms
        # remain geometrically meaningful and checkpoint validation is strict.
        retained_basis = torch.linalg.qr(
            vh[:rank].transpose(0, 1), mode="reduced"
        ).Q
        self.mstc_drift_basis[:, :rank].copy_(
            retained_basis.to(self.mstc_drift_basis)
        )
        self.mstc_drift_singular_values[:rank].copy_(
            singular_values[:rank].to(self.mstc_drift_singular_values)
        )
        self.mstc_drift_ready_rank.fill_(rank)
        self.mstc_drift_last_task.fill_(int(task_id))
        self.mstc_drift_updates.add_(1)
        energy = singular_values.square()
        explained = energy[:rank].sum() / energy.sum().clamp_min(1.0e-12)
        return {
            "rank": int(rank),
            "updates": int(self.mstc_drift_updates.item()),
            "samples": int(drift.size(0)),
            "mean_drift_norm": float(drift.norm(dim=1).mean().item()),
            "explained_drift_energy": float(explained.item()),
        }

    @torch.no_grad()
    def _transport_forward_mixture(
        self,
        old_features,
        new_features,
        historical_class_count,
    ):
        """Move every retained historical component after one Core merge."""
        historical_class_count = int(historical_class_count)
        if not self.forward_mixture_enabled or historical_class_count <= 0:
            return {
                "classes": 0,
                "components": 0,
                "mean_shift": 0.0,
                "transport_rank": 0,
            }
        if not bool(self.forward_mixture_ready[:historical_class_count].all()):
            raise RuntimeError("forward mixture contains an unseen historical class")
        fitted = fit_shared_low_rank_transport(
            old_features,
            new_features,
            rank=self.forward_mixture_transport_rank,
            ridge=self.forward_mixture_transport_ridge,
        )
        old_means = self.forward_mixture_means[:historical_class_count].float()
        old_variances = self.forward_mixture_variances[
            :historical_class_count
        ].float()
        new_means, new_variances = transport_diagonal_mixture(
            old_means,
            old_variances,
            fitted,
        )
        mean_shift = (new_means - old_means).norm(dim=2).mean()
        self.forward_mixture_means[:historical_class_count].copy_(
            new_means.to(self.forward_mixture_means)
        )
        self.forward_mixture_variances[:historical_class_count].copy_(
            new_variances.to(self.forward_mixture_variances)
        )
        self.forward_mixture_transport_updates.add_(1)
        self.forward_mixture_last_explained.fill_(
            float(fitted["explained_fraction"])
        )
        self.forward_mixture_last_mean_shift.copy_(
            mean_shift.to(self.forward_mixture_last_mean_shift)
        )
        return {
            "classes": historical_class_count,
            "components": int(
                historical_class_count * self.forward_mixture_components
            ),
            "mean_shift": float(mean_shift.item()),
            "transport_rank": int(fitted["rank"]),
            "drift_explained_fraction": float(fitted["explained_fraction"]),
            "mean_drift_norm": float(fitted["mean_drift_norm"]),
            "variance_transport": "exact_diagonal_of_low_rank_affine",
            "updates": int(self.forward_mixture_transport_updates.item()),
        }

    @torch.no_grad()
    def _add_forward_mixture_class(self, class_id, features):
        """Summarize one arriving class without retaining its descriptors."""
        class_id = int(class_id)
        if bool(self.forward_mixture_ready[class_id]):
            raise RuntimeError("forward mixture class was already added")
        summary = balanced_sinkhorn_mixture(
            features,
            self.forward_mixture_components,
            epsilon=self.forward_mixture_ot_epsilon,
            outer_iterations=self.forward_mixture_ot_outer_iterations,
            sinkhorn_iterations=self.forward_mixture_ot_sinkhorn_iterations,
        )
        count = int(summary["means"].size(0))
        self.forward_mixture_means[class_id].zero_()
        self.forward_mixture_variances[class_id].fill_(1.0e-8)
        self.forward_mixture_weights[class_id].zero_()
        self.forward_mixture_means[class_id, :count].copy_(
            summary["means"].to(self.forward_mixture_means)
        )
        self.forward_mixture_variances[class_id, :count].copy_(
            summary["variances"].to(self.forward_mixture_variances)
        )
        self.forward_mixture_weights[class_id, :count].copy_(
            summary["weights"].to(self.forward_mixture_weights)
        )
        self.forward_mixture_initial_means[class_id].copy_(
            self.forward_mixture_means[class_id]
        )
        self.forward_mixture_initial_variances[class_id].copy_(
            self.forward_mixture_variances[class_id]
        )
        self.forward_mixture_ready[class_id] = True
        return {
            "class_id": class_id,
            "samples": int(features.size(0)),
            "components": count,
            "min_weight": float(summary["weights"].min().item()),
            "max_weight": float(summary["weights"].max().item()),
        }

    @torch.no_grad()
    def update_lookahead_oas_statistics(self, train_loader, task_id):
        """Causally add the arriving task in its post-merge look-ahead space."""
        if not self.lookahead_oas_enabled:
            return None
        task_id = int(task_id)
        start, end = self._task_class_range(task_id)
        if bool((self.lookahead_oas_counts[start:end] != 0).any()):
            raise RuntimeError("lookahead OAS task statistics were already added")
        was_training = bool(self.training)
        self.eval()
        feature_parts = []
        old_feature_parts = []
        target_parts = []
        try:
            for _, inputs, targets in train_loader:
                inputs = inputs.to(self._device, non_blocking=True)
                if (
                    self.lookahead_oas_transport_enabled
                    or self.mstc_drift_basis_enabled
                    or self.forward_mixture_enabled
                ) and task_id > 0:
                    old_feature_parts.append(
                        torch.nn.functional.normalize(
                            self.forward_residual_free_lookahead_features(
                                image=inputs,
                                use_new=False,
                            ).float(),
                            dim=1,
                        )
                    )
                features = self.forward_residual_free_lookahead_features(
                    image=inputs,
                    use_new=True,
                )
                feature_parts.append(
                    torch.nn.functional.normalize(features.float(), dim=1)
                )
                target_parts.append(targets.to(self._device).long())
        finally:
            self.train(was_training)
        features = torch.cat(feature_parts)
        targets = torch.cat(target_parts)
        transport = None
        mstc_drift = None
        forward_mixture_transport = None
        if old_feature_parts:
            old_features = torch.cat(old_feature_parts)
            if self.lookahead_oas_transport_enabled:
                transport = self._transport_lookahead_oas_means(
                    old_features,
                    features,
                    historical_class_count=start,
                )
            if self.mstc_drift_basis_enabled:
                mstc_drift = self._update_mstc_drift_basis(
                    old_features,
                    features,
                    task_id=task_id,
                )
            if self.forward_mixture_enabled:
                forward_mixture_transport = self._transport_forward_mixture(
                    old_features,
                    features,
                    historical_class_count=start,
                )
        forward_mixture_classes = []
        for class_id in range(start, end):
            rows = features[targets == int(class_id)]
            if int(rows.size(0)) <= 0:
                raise RuntimeError("lookahead OAS class has no observations")
            mean = rows.mean(dim=0)
            centered = rows - mean
            self.lookahead_oas_counts[class_id] = int(rows.size(0))
            self.lookahead_oas_means[class_id].copy_(
                mean.to(self.lookahead_oas_means)
            )
            self.lookahead_oas_within_scatter.add_(
                centered.t().matmul(centered).to(
                    self.lookahead_oas_within_scatter
                )
            )
            self.lookahead_oas_sample_count.add_(int(rows.size(0)))
            if self.forward_mixture_enabled:
                forward_mixture_classes.append(
                    self._add_forward_mixture_class(class_id, rows)
                )
        metadata = self._refresh_lookahead_oas_discriminant(end)
        metadata["transport"] = transport
        metadata["mstc_drift"] = mstc_drift
        metadata["forward_mixture"] = {
            "enabled": bool(self.forward_mixture_enabled),
            "new_classes": forward_mixture_classes,
            "transport": forward_mixture_transport,
            "historical_images_retained": False,
            "raw_descriptors_retained": False,
        }
        return metadata

    def lookahead_oas_class_logits(self, features, task_count=None):
        if not self.lookahead_oas_enabled:
            raise RuntimeError("lookahead OAS is disabled")
        if task_count is None:
            task_count = int(self._cur_task) + 1
        _, class_count = self._task_class_range(int(task_count) - 1)
        if int(self.lookahead_oas_ready_classes.item()) < class_count:
            raise RuntimeError("lookahead OAS discriminant is not ready")
        normalized = torch.nn.functional.normalize(features.float(), dim=1)
        return (
            normalized
            @ self.lookahead_oas_precision_means[:class_count]
            .float()
            .transpose(0, 1)
            + self.lookahead_oas_intercept[:class_count].float()
        )

    def encode_additive_memory_features(
        self,
        image=None,
        task_count=None,
        normalization="sqrt",
        use_new=True,
        prefix_tokens=None,
    ):
        """Encode one suffix containing the exact sum of all seen LoRAs.

        This primitive intentionally supports gradients: when
        ``additive_residual_training`` is enabled, the current residual learns
        in the same cumulative nonlinear path used at deployment while old
        residuals remain frozen by the continual learner.
        """
        if task_count is None:
            task_count = int(self._cur_task) + 1
        task_count = int(task_count)
        if not 1 <= task_count <= int(self._cur_task) + 1:
            raise ValueError("task_count must refer to at least one seen task")
        if prefix_tokens is None:
            if image is None:
                raise ValueError("image or prefix_tokens is required")
            prefix_tokens = self.image_encoder.forward_prefix_tokens(
                image,
                use_new=use_new,
            )
        logical_task_ids = list(range(task_count))
        adapter_ids = [self.active_adapter_id(task_id) for task_id in logical_task_ids]
        tokens = self.image_encoder.forward_feature_from_prefix_tokens_additive(
            prefix_tokens,
            adapter_ids=adapter_ids,
            task_ids=logical_task_ids,
            normalization=normalization,
            use_new=use_new,
        )
        return tokens[:, 0, :]

    @torch.no_grad()
    def forward_additive_memory_features(
        self,
        image=None,
        task_count=None,
        normalization="sqrt",
        use_new=True,
        prefix_tokens=None,
    ):
        """Inference wrapper for one additive residual-memory suffix."""
        return self.encode_additive_memory_features(
            image=image,
            task_count=task_count,
            normalization=normalization,
            use_new=use_new,
            prefix_tokens=prefix_tokens,
        )

    @torch.no_grad()
    def interface_additive_memory(
        self,
        image,
        task_count=None,
        normalization="sqrt",
        use_new=True,
        return_info=False,
        return_features=False,
    ):
        """Project one additive-memory feature through all task-local heads."""
        if task_count is None:
            task_count = int(self._cur_task) + 1
        task_count = int(task_count)
        prefix_tokens = self.image_encoder.forward_prefix_tokens(
            image,
            use_new=use_new,
        )
        features = self.forward_additive_memory_features(
            image=None,
            task_count=task_count,
            normalization=normalization,
            use_new=use_new,
            prefix_tokens=prefix_tokens,
        )
        logits = []
        for task_id in range(task_count):
            logits.append(
                self._task_local_classifier_logits(features, task_id)
            )
        output = torch.cat(logits, dim=1)
        all_features = [features for _ in range(task_count)]
        if not return_info and not return_features:
            return output
        info = {
            "mode": "additive_onepath_residual_memory",
            "normalization": str(normalization),
            "num_seen_tasks": task_count,
            "nonlinear_residual_suffixes": 1,
            "adapter_ids": [
                int(self.active_adapter_id(task_id))
                for task_id in range(task_count)
            ],
        }
        if return_info and return_features:
            return output, info, all_features
        if return_info:
            return output, info
        return output, all_features

    def intrinsic_key_bank(self, task_count, key_rank=2, projections=("q", "v")):
        """Stack functional LoRA-A rows or decoupled silent key rows.

        The returned tensor has shape ``[task, projection, key_rank, dim]``.
        It is deliberately not detached: historical rows are already frozen by
        the learner, while the current task rows receive the routing loss.
        """
        task_count = int(task_count)
        key_rank = int(key_rank)
        if task_count <= 0 or task_count > self._cur_task + 1:
            raise ValueError("task_count must describe currently visible tasks")
        if not self.specific_attn_modules:
            raise RuntimeError("intrinsic keys require a task-specific attention block")
        projection_names = tuple(str(item) for item in projections)
        if not projection_names:
            raise ValueError("at least one intrinsic-key projection is required")
        if self.intrinsic_key_storage == "shadow":
            try:
                projection_indices = [
                    self.intrinsic_key_projection_names.index(name)
                    for name in projection_names
                ]
            except ValueError as error:
                raise ValueError(
                    "requested projection is absent from the shadow key bank"
                ) from error
            if not 0 < key_rank <= self.intrinsic_key_rank:
                raise ValueError(
                    "intrinsic key rank {} exceeds shadow rank {}".format(
                        key_rank, self.intrinsic_key_rank
                    )
                )
            return torch.stack(
                [
                    self.intrinsic_shadow_keys[task_id][
                        projection_indices, :key_rank
                    ]
                    for task_id in range(task_count)
                ],
                dim=0,
            )
        per_task = []
        attention = self.specific_attn_modules[0]
        for task_id in range(task_count):
            per_projection = []
            for projection in projection_names:
                bank = getattr(attention, "lora_{}".format(projection), None)
                if bank is None:
                    raise ValueError(
                        "projection {} has no task-specific LoRA".format(projection)
                    )
                matrix = bank[task_id].lora_A.weight
                if not 0 < key_rank <= matrix.size(0):
                    raise ValueError(
                        "intrinsic key rank {} exceeds LoRA rank {}".format(
                            key_rank, matrix.size(0)
                        )
                    )
                per_projection.append(matrix[:key_rank])
            per_task.append(torch.stack(per_projection, dim=0))
        return torch.stack(per_task, dim=0)

    def _functional_key_rows(self, task_id):
        """Copy-compatible q/v LoRA-A rows used to initialize silent keys."""
        if not self.specific_attn_modules:
            raise RuntimeError("intrinsic keys require a task-specific attention block")
        attention = self.specific_attn_modules[0]
        rows = []
        for projection in self.intrinsic_key_projection_names:
            bank = getattr(attention, "lora_{}".format(projection), None)
            if bank is None:
                raise ValueError(
                    "projection {} has no task-specific LoRA".format(projection)
                )
            matrix = bank[int(task_id)].lora_A.weight
            if not 0 < self.intrinsic_key_rank <= matrix.size(0):
                raise ValueError(
                    "shadow key rank {} exceeds LoRA rank {}".format(
                        self.intrinsic_key_rank, matrix.size(0)
                    )
                )
            rows.append(matrix[: self.intrinsic_key_rank])
        return torch.stack(rows, dim=0)

    @torch.no_grad()
    def initialize_intrinsic_shadow_key(self, task_id):
        if self.intrinsic_key_storage != "shadow":
            return False
        task_id = int(task_id)
        if not 0 <= task_id < len(self.intrinsic_shadow_keys):
            raise ValueError("shadow key task is outside the configured range")
        self.intrinsic_shadow_keys[task_id].copy_(
            self._functional_key_rows(task_id)
        )
        return True

    @torch.no_grad()
    def store_intrinsic_activation_basis(self, task_id, rows):
        """Persist one task's compact normalized-token activation directions."""
        if not hasattr(self, "intrinsic_activation_basis_state"):
            return False
        task_id = int(task_id)
        rows = torch.as_tensor(rows)
        state = self.intrinsic_activation_basis_state
        if not 0 <= task_id < state.size(0):
            raise ValueError("activation-basis task is outside the configured range")
        if rows.ndim != 2 or rows.size(1) != state.size(2):
            raise ValueError("activation basis must have shape [rank, feature_dim]")
        if rows.size(0) <= 0 or rows.size(0) > state.size(1):
            raise ValueError("activation basis rank exceeds configured storage")
        state[task_id].zero_()
        state[task_id, : rows.size(0)].copy_(
            rows.to(device=state.device, dtype=state.dtype)
        )
        self.intrinsic_activation_basis_rank_state[task_id] = int(rows.size(0))
        return True

    def current_carm_residual_a_branches(self, task_id):
        """Return q/k/v LoRA-A parameters for one logical residual task."""
        adapter_id = self.active_adapter_id(int(task_id))
        per_block = []
        for attention in self.specific_attn_modules:
            branches = {}
            for name in ("q", "k", "v"):
                bank = getattr(attention, "lora_{}".format(name), None)
                if bank is not None:
                    branches[name] = bank[adapter_id].lora_A.weight
            per_block.append(branches)
        return per_block

    def carm_historical_activation_basis(self, block_index):
        if not (self.carm_activation_protection or self.sier_enabled):
            return self.fc.weight.new_empty((0, self.feature_dim))
        block_index = int(block_index)
        rank = int(self.carm_activation_rank_state[block_index].item())
        return self.carm_activation_basis_state[block_index, :rank]

    def carm_historical_activation_energy(self, block_index):
        if not (self.carm_activation_protection or self.sier_enabled):
            return self.fc.weight.new_empty((0,))
        block_index = int(block_index)
        rank = int(self.carm_activation_rank_state[block_index].item())
        return self.carm_activation_energy_state[block_index, :rank]

    @torch.no_grad()
    def update_carm_activation_sketch(self, observations, task_id):
        """Merge per-block current activations into fixed-rank history."""
        if not (self.carm_activation_protection or self.sier_enabled):
            return []
        if len(observations) != len(self.specific_attn_modules):
            raise ValueError("one activation matrix is required per residual block")
        records = []
        for block_index, values in enumerate(observations):
            rank = int(self.carm_activation_rank_state[block_index].item())
            old_basis = self.carm_activation_basis_state[block_index, :rank]
            old_energy = self.carm_activation_energy_state[block_index, :rank]
            basis, energy = update_fixed_rank_activation_sketch(
                old_basis,
                old_energy,
                values.to(
                    device=self.carm_activation_basis_state.device,
                    dtype=torch.float32,
                ),
                rank=self.carm_activation_rank,
                seed=9137 + 101 * int(task_id) + block_index,
            )
            active = int(basis.size(0))
            self.carm_activation_basis_state[block_index].zero_()
            self.carm_activation_energy_state[block_index].zero_()
            self.carm_activation_basis_state[block_index, :active].copy_(
                basis.to(dtype=self.carm_activation_basis_state.dtype)
            )
            self.carm_activation_energy_state[block_index, :active].copy_(
                energy.to(dtype=self.carm_activation_energy_state.dtype)
            )
            self.carm_activation_rank_state[block_index] = active
            total_energy = float(energy.sum().item())
            records.append(
                {
                    "block": int(block_index),
                    "rank": active,
                    "energy": total_energy,
                    "samples": int(values.size(0)),
                }
            )
        return records

    def historical_intrinsic_activation_rows(self, task_count):
        """Concatenate valid stored rows for tasks strictly before current."""
        if not hasattr(self, "intrinsic_activation_basis_state"):
            raise RuntimeError("activation-basis storage is disabled")
        task_count = int(task_count)
        if not 0 <= task_count <= self._cur_task + 1:
            raise ValueError("task_count is outside the visible task range")
        rows = []
        for task_id in range(task_count):
            rank = int(self.intrinsic_activation_basis_rank_state[task_id].item())
            if rank > 0:
                rows.append(self.intrinsic_activation_basis_state[task_id, :rank])
        if not rows:
            return self.intrinsic_activation_basis_state.new_empty(
                (0, self.feature_dim)
            )
        return torch.cat(rows, dim=0)

    def intrinsic_lifetime_anchor_bank(self, task_count):
        """Return stored historical split descriptors and their owner ids.

        Each task contributes a fixed-rank set of principal activation rows.
        The state is checkpoint-persistent but contains no image and does not
        participate in the Transformer forward.
        """
        if not hasattr(self, "intrinsic_activation_basis_state"):
            raise RuntimeError("intrinsic lifetime anchor storage is disabled")
        task_count = int(task_count)
        if not 0 <= task_count <= self._cur_task + 1:
            raise ValueError("task_count is outside the visible task range")
        anchors, owners = [], []
        for task_id in range(task_count):
            rank = int(self.intrinsic_activation_basis_rank_state[task_id].item())
            if rank <= 0:
                continue
            anchors.append(self.intrinsic_activation_basis_state[task_id, :rank])
            owners.append(
                torch.full(
                    (rank,),
                    int(task_id),
                    device=self.intrinsic_activation_basis_state.device,
                    dtype=torch.long,
                )
            )
        if not anchors:
            return (
                self.intrinsic_activation_basis_state.new_empty(
                    (0, self.feature_dim)
                ),
                torch.empty(
                    0,
                    device=self.intrinsic_activation_basis_state.device,
                    dtype=torch.long,
                ),
            )
        return torch.cat(anchors, dim=0), torch.cat(owners, dim=0)

    def intrinsic_operator_bank(
        self, task_count, key_rank=2, projections=("q", "v")
    ):
        """Stack matching rank slices from both factors of first-block LoRA.

        Returns ``(A, B)`` with shapes ``[T,P,Rk,Din]`` and
        ``[T,P,Dout,Rk]``.  No tensors are detached so the current task's
        factors can be trained by an optional self-indexing operator loss;
        historical factors are already frozen by the continual learner.
        """
        task_count = int(task_count)
        key_rank = int(key_rank)
        if self.intrinsic_key_storage == "shadow":
            raise ValueError("BA operator response is undefined for silent shadow keys")
        if task_count <= 0 or task_count > self._cur_task + 1:
            raise ValueError("task_count must describe currently visible tasks")
        if not self.specific_attn_modules:
            raise RuntimeError("intrinsic operators require a task-specific block")
        projection_names = tuple(str(item) for item in projections)
        if not projection_names:
            raise ValueError("at least one intrinsic projection is required")
        per_task_a, per_task_b = [], []
        attention = self.specific_attn_modules[0]
        for task_id in range(task_count):
            per_projection_a, per_projection_b = [], []
            for projection in projection_names:
                bank = getattr(attention, "lora_{}".format(projection), None)
                if bank is None:
                    raise ValueError(
                        "projection {} has no task-specific LoRA".format(projection)
                    )
                matrix_a = bank[task_id].lora_A.weight
                matrix_b = bank[task_id].lora_B.weight
                if not 0 < key_rank <= matrix_a.size(0):
                    raise ValueError(
                        "intrinsic key rank {} exceeds LoRA rank {}".format(
                            key_rank, matrix_a.size(0)
                        )
                    )
                if matrix_b.size(1) != matrix_a.size(0):
                    raise RuntimeError("LoRA A/B rank dimensions differ")
                per_projection_a.append(matrix_a[:key_rank])
                per_projection_b.append(matrix_b[:, :key_rank])
            per_task_a.append(torch.stack(per_projection_a, dim=0))
            per_task_b.append(torch.stack(per_projection_b, dim=0))
        return torch.stack(per_task_a, dim=0), torch.stack(per_task_b, dim=0)

    def intrinsic_key_tokens(self, prefix_tokens, token_mode="all"):
        """Return the actual normalized input seen by the first residual LoRA."""
        if not self.specific_attn_modules:
            raise RuntimeError("intrinsic keys require a task-specific attention block")
        split = self.image_encoder.routing_split_index()
        positions = list(getattr(self.image_encoder, "specific_pos", []))
        if split is None or not positions or int(split) != int(min(positions)):
            raise RuntimeError("intrinsic keys require a clean shared/residual split")
        block = self.image_encoder.blocks[int(split)]
        tokens = block.norm1(prefix_tokens)
        mode = str(token_mode).lower().replace("-", "_")
        if mode in {"cls", "cls_only"}:
            return tokens[:, 0, :]
        if mode not in {"all", "all_tokens", "tokens"}:
            raise ValueError("unknown intrinsic key token mode {}".format(token_mode))
        return tokens

    def forward(self, image, task_id, return_prefix_tokens=False):
        if bool(getattr(self, "terminal_residual_only", False)):
            prefix_tokens = self.image_encoder.forward_prefix_tokens(
                image,
                use_new=True,
            )
            core_features = self.image_encoder.norm(prefix_tokens)[:, 0, :]
            features = self.apply_terminal_novelty(core_features, int(task_id))
            output = {
                "logits": self.proxy_fc(features),
                "features": features,
                "core_features": core_features,
            }
            if return_prefix_tokens:
                output["prefix_tokens"] = prefix_tokens
            return output
        if bool(getattr(self, "sparse_composition_training", False)):
            if self.full_depth_sparse_composition:
                prefix_tokens, _ = self.image_encoder.prepare_tokens_with_router_feature(
                    image
                )
            else:
                prefix_tokens = self.image_encoder.forward_prefix_tokens(
                    image,
                    use_new=True,
                )
            if self.hierarchical_lora_router_enabled:
                selected, coefficients, router_info = self.hierarchical_lora_route(
                    prefix_tokens,
                    force_policy_id=int(task_id),
                )
                features, selected, coefficients = (
                    self.encode_sparse_selected_features(
                        prefix_tokens,
                        selected,
                        coefficients,
                        use_new=True,
                    )
                )
                output = {
                    "logits": self.proxy_fc(features),
                    "features": features,
                    "sparse_selected_tasks": selected,
                    "sparse_coefficients": coefficients,
                    "hierarchical_cp_logits": router_info["cp_logits"][int(task_id)],
                    "hierarchical_policy_ids": router_info["policy_ids"],
                    "hierarchical_level1_scores": router_info["level1_scores"],
                    "hierarchical_residual_probability": router_info[
                        "residual_probability"
                    ],
                }
                if return_prefix_tokens:
                    output["prefix_tokens"] = prefix_tokens
                return output
            primary = torch.full(
                (int(image.size(0)),),
                int(task_id),
                device=image.device,
                dtype=torch.long,
            )
            support = None
            if (
                self.sparse_composition_random_support_training
                and int(task_id) > 0
            ):
                if int(task_id) == 1:
                    # A degenerate categorical draw would always be zero but
                    # would still perturb the global RNG and spoil the exact
                    # fixed-pair control through Task 1.
                    support = torch.zeros_like(primary)
                else:
                    support = torch.randint(
                        low=0,
                        high=int(task_id),
                        size=primary.shape,
                        device=image.device,
                    )
            features, selected, coefficients = (
                self.encode_sparse_composition_features(
                    prefix_tokens,
                    primary,
                    use_new=True,
                    support_task_ids=support,
                )
            )
            output = {
                "logits": self.proxy_fc(features),
                "features": features,
                "sparse_selected_tasks": selected,
                "sparse_coefficients": coefficients,
            }
            if return_prefix_tokens:
                output["prefix_tokens"] = prefix_tokens
            return output
        if bool(getattr(self, "additive_residual_training", False)):
            prefix_tokens = self.image_encoder.forward_prefix_tokens(
                image,
                use_new=True,
            )
            features = self.encode_additive_memory_features(
                image=None,
                task_count=int(task_id) + 1,
                normalization="raw",
                use_new=True,
                prefix_tokens=prefix_tokens,
            )
            output = {
                "logits": self.proxy_fc(features),
                "features": features,
            }
            if return_prefix_tokens:
                output["prefix_tokens"] = prefix_tokens
            return output
        if return_prefix_tokens:
            prefix_tokens = self.image_encoder.forward_prefix_tokens(image, use_new=True)
            features = self.encode_task_features(
                image=None,
                task_id=task_id,
                use_new=True,
                prefix_tokens=prefix_tokens,
            )
            return {
                "logits": self.proxy_fc(features),
                "features": features,
                "prefix_tokens": prefix_tokens,
            }
        features = self.encode_task_features(image, task_id, use_new=True)
        return {"logits": self.proxy_fc(features), "features": features}

    @torch.no_grad()
    def interface(
        self,
        image,
        use_new=True,
        return_info=False,
        return_features=False,
        apply_classifier_alignment=True,
    ):
        if bool(getattr(self, "terminal_residual_only", False)):
            if (
                apply_classifier_alignment
                and bool(getattr(self, "classifier_alignment_enabled", False))
            ):
                base_logits, info = self.interface_terminal_composed(
                    image,
                    topk=self.classifier_alignment_topk,
                    use_new=use_new,
                    score_mode=self.classifier_alignment_score_mode,
                    router_temperature=self.classifier_alignment_router_temperature,
                    residual_scale=self.classifier_alignment_residual_scale,
                    return_info=True,
                )
                features = info["features"]
                logits = (
                    self.classifier_alignment_logits(features)
                    if bool(self.classifier_alignment_ready.item())
                    else base_logits
                )
                info["classifier_alignment"] = bool(
                    self.classifier_alignment_ready.item()
                )
                all_features = [
                    features for _ in range(int(self._cur_task) + 1)
                ]
                if return_info and return_features:
                    return logits, info, all_features
                if return_info:
                    return logits, info
                if return_features:
                    return logits, all_features
                return logits
            prefix_tokens = self.image_encoder.forward_prefix_tokens(
                image,
                use_new=use_new,
            )
            core_features = self.image_encoder.norm(prefix_tokens)[:, 0, :]
            logits = []
            all_features = []
            for task_id in range(self._cur_task + 1):
                features = self.apply_terminal_novelty(core_features, task_id)
                all_features.append(features)
                logits.append(
                    self._task_local_classifier_logits(features, task_id)
                )
            logits = torch.cat(logits, dim=1)
            info = {
                "mode": "full_core_terminal_residual_allscan",
                "num_seen_tasks": int(self._cur_task + 1),
                "transformer_trajectories": 1,
                "terminal_residuals_per_sample": int(self._cur_task + 1),
                "prefix_cache_used": True,
            }
            if return_info and return_features:
                return logits, info, all_features
            if return_info:
                return logits, info
            if return_features:
                return logits, all_features
            return logits
        if bool(getattr(self, "sparse_composition_training", False)):
            if self.hierarchical_lora_router_enabled:
                prefix_tokens = self.image_encoder.forward_prefix_tokens(
                    image,
                    use_new=use_new,
                )
                selected, coefficients, router_info = self.hierarchical_lora_route(
                    prefix_tokens,
                    force_policy_id=None,
                )
                features, selected, coefficients = (
                    self.encode_sparse_selected_features(
                        prefix_tokens,
                        selected,
                        coefficients,
                        use_new=use_new,
                    )
                )
                logits = self.diagonal_classifier_logits(features)
                if (
                    apply_classifier_alignment
                    and
                    bool(getattr(self, "classifier_alignment_enabled", False))
                    and bool(self.classifier_alignment_ready.item())
                ):
                    logits = self.classifier_alignment_logits(features)
                all_features = [features for _ in range(int(self._cur_task) + 1)]
                info = {
                    "mode": "hierarchical_bilevel_sparse_lora_composition",
                    "num_seen_tasks": int(self._cur_task) + 1,
                    "transformer_trajectories": 1,
                    "transformer_blocks_per_sample": 12,
                    "primary_task_ids": selected[:, 0],
                    "selected_task_ids": selected,
                    "coefficients": coefficients,
                    "selected_policy_ids": router_info["policy_ids"],
                    "task_evidence": router_info["level1_scores"],
                    "residual_probability": router_info["residual_probability"],
                    "classifier_alignment": bool(
                        bool(getattr(self, "classifier_alignment_enabled", False))
                        and bool(self.classifier_alignment_ready.item())
                    ),
                }
                if return_info and return_features:
                    return logits, info, all_features
                if return_info:
                    return logits, info
                if return_features:
                    return logits, all_features
                return logits
            if self.full_depth_sparse_composition:
                prefix_tokens, route_features = (
                    self.image_encoder.prepare_tokens_with_router_feature(image)
                )
                core_logits = self.sparse_composition_patch_logits(route_features)
            else:
                prefix_tokens = self.image_encoder.forward_prefix_tokens(
                    image,
                    use_new=use_new,
                )
                if self.single_path_sparse_suffix_composition:
                    core_features = self.image_encoder.norm(prefix_tokens)[:, 0, :]
                else:
                    core_features = self.forward_core_features(
                        image=None,
                        use_new=use_new,
                        prefix_tokens=prefix_tokens,
                    )
                if bool(self.sparse_composition_use_lookahead_oas_router):
                    core_logits = self.lookahead_oas_class_logits(
                        core_features,
                        task_count=int(self._cur_task) + 1,
                    )
                else:
                    core_logits = self.sparse_composition_core_logits(core_features)
            task_evidence = self.sparse_composition_task_evidence(core_logits)
            primary = task_evidence.argmax(dim=1)
            support = None
            if self.sparse_composition_dynamic_causal_support:
                if self.sparse_composition_noncausal_inference:
                    support = self.select_dynamic_noncausal_support(
                        task_evidence,
                        primary,
                    )
                else:
                    support = self.select_dynamic_causal_support(
                        task_evidence,
                        primary,
                    )
            features, selected, coefficients = (
                self.encode_sparse_composition_features(
                    prefix_tokens,
                    primary,
                    use_new=use_new,
                    support_task_ids=support,
                    routing_task_evidence=task_evidence,
                )
            )
            logits = self.diagonal_classifier_logits(features)
            if (
                apply_classifier_alignment
                and
                bool(getattr(self, "classifier_alignment_enabled", False))
                and bool(self.classifier_alignment_ready.item())
            ):
                logits = self.classifier_alignment_logits(features)
            all_features = [features for _ in range(int(self._cur_task) + 1)]
            info = {
                "mode": (
                    "full_depth_sparse_pre_attention_composition"
                    if self.full_depth_sparse_composition
                    else (
                        "single_path_sparse_suffix_composition"
                        if self.single_path_sparse_suffix_composition
                        else "sparse_pre_attention_composition"
                    )
                ),
                "num_seen_tasks": int(self._cur_task) + 1,
                "transformer_trajectories": 1,
                "transformer_blocks_per_sample": (
                    12
                    if (
                        self.full_depth_sparse_composition
                        or self.single_path_sparse_suffix_composition
                    )
                    else 18
                ),
                "primary_task_ids": primary,
                "selected_task_ids": selected,
                "coefficients": coefficients,
                "task_evidence": task_evidence,
                "dynamic_causal_support": bool(
                    self.sparse_composition_dynamic_causal_support
                ),
                "noncausal_support_inference": bool(
                    self.sparse_composition_noncausal_inference
                ),
                "classifier_alignment": bool(
                    bool(getattr(self, "classifier_alignment_enabled", False))
                    and bool(self.classifier_alignment_ready.item())
                ),
            }
            if return_info and return_features:
                return logits, info, all_features
            if return_info:
                return logits, info
            if return_features:
                return logits, all_features
            return logits
        if bool(getattr(self, "additive_residual_training", False)):
            return self.interface_additive_memory(
                image,
                task_count=int(self._cur_task) + 1,
                normalization="raw",
                use_new=use_new,
                return_info=return_info,
                return_features=return_features,
            )
        logits = []
        all_features = []
        feature_cache = {}
        uses_task_tails = any(
            self.active_tail_adapter_id(task_id) != self.active_adapter_id(task_id)
            for task_id in range(self._cur_task + 1)
        )
        prefix_tokens = None
        prefix_cache_used = bool(
            (getattr(self, "exact_prefix_cache_enabled", False) or uses_task_tails)
            and self.image_encoder.supports_prefix_suffix_routing()
        )
        if prefix_cache_used:
            prefix_tokens = self.image_encoder.forward_prefix_tokens(image, use_new=use_new)
        trunk_cache = {}
        if uses_task_tails:
            for task_id in range(self._cur_task + 1):
                route_id = self.active_adapter_id(task_id)
                if route_id not in trunk_cache:
                    trunk_cache[route_id] = (
                        self.image_encoder.forward_residual_trunk_from_prefix_tokens_with_adapter(
                            prefix_tokens,
                            self.feature_path_task_id(task_id),
                            route_id,
                            use_new=use_new,
                        )
                    )

        tail_batch_size = (
            min(
                int(getattr(self, "residual_tail_batch_size", 1)),
                int(self._cur_task) + 1,
            )
            if uses_task_tails
            else 1
        )
        if uses_task_tails and tail_batch_size > 1:
            sample_count = int(image.size(0))
            all_task_ids = list(range(int(self._cur_task) + 1))
            for start in range(0, len(all_task_ids), tail_batch_size):
                chunk_task_ids = all_task_ids[start : start + tail_batch_size]
                chunk_tokens = torch.cat(
                    [trunk_cache[self.active_adapter_id(task_id)] for task_id in chunk_task_ids],
                    dim=0,
                )
                path_task_ids = torch.tensor(
                    [
                        task_id
                        if self.active_tail_adapter_id(task_id) != self.active_adapter_id(task_id)
                        else self.feature_path_task_id(task_id)
                        for task_id in chunk_task_ids
                    ],
                    device=image.device,
                    dtype=torch.long,
                ).repeat_interleave(sample_count)
                tail_adapter_ids = torch.tensor(
                    [self.active_tail_adapter_id(task_id) for task_id in chunk_task_ids],
                    device=image.device,
                    dtype=torch.long,
                ).repeat_interleave(sample_count)
                chunk_features = self.image_encoder.forward_residual_tail_from_tokens_with_adapter(
                    chunk_tokens,
                    path_task_ids,
                    tail_adapter_ids,
                    use_new=use_new,
                )[:, 0, :]
                for task_id, features in zip(
                    chunk_task_ids,
                    chunk_features.split(sample_count, dim=0),
                ):
                    features = self.apply_terminal_novelty(features, task_id)
                    all_features.append(features)
                    logits.append(
                        self._task_local_classifier_logits(features, task_id)
                    )
        else:
            for task_id in range(self._cur_task + 1):
                route_id = self.active_adapter_id(task_id)
                tail_id = self.active_tail_adapter_id(task_id)
                if uses_task_tails:
                    features = self.image_encoder.forward_residual_tail_from_tokens_with_adapter(
                        trunk_cache[route_id],
                        task_id if tail_id != route_id else self.feature_path_task_id(task_id),
                        tail_id,
                        use_new=use_new,
                    )[:, 0, :]
                else:
                    if route_id not in feature_cache:
                        feature_cache[route_id] = self.encode_task_features_with_path(
                            image,
                            path_task_id=self.feature_path_task_id(task_id),
                            adapter_id=route_id,
                            use_new=use_new,
                            prefix_tokens=prefix_tokens,
                        )
                    features = feature_cache[route_id]
                features = self.apply_terminal_novelty(features, task_id)
                all_features.append(features)
                task_logits = self._task_local_classifier_logits(
                    features,
                    task_id,
                )
                logits.append(task_logits)
        logits = torch.cat(logits, dim=1)
        alignment_applied = bool(
            apply_classifier_alignment
            and bool(getattr(self, "classifier_alignment_enabled", False))
            and self.classifier_alignment_output_mode == "core_task_prior"
            and bool(self.classifier_alignment_ready.item())
        )
        if alignment_applied:
            core_features = self.forward_core_features(image, use_new=use_new)
            logits = self.core_classifier_alignment_prior_logits(
                logits,
                core_features,
            )
        info = {
                "mode": (
                    "shared_trunk_task_tail"
                    if uses_task_tails
                    else ("shared_route_allscan" if len(feature_cache) < self._cur_task + 1 else "allscan")
                ),
                "num_seen_tasks": int(self._cur_task + 1),
                "num_effective_residuals": int(
                    len(trunk_cache) if uses_task_tails else len(feature_cache)
                ),
                "prefix_cache_used": prefix_cache_used,
                "tail_batch_size": int(tail_batch_size),
                "task_route_ids": [
                    int(self.active_adapter_id(task_id))
                    for task_id in range(self._cur_task + 1)
                ],
            "task_tail_ids": [
                    int(self.active_tail_adapter_id(task_id))
                for task_id in range(self._cur_task + 1)
            ],
            "classifier_alignment": alignment_applied,
        }
        if return_info and return_features:
            return logits, info, all_features
        if return_info:
            return logits, info
        if return_features:
            return logits, all_features
        return logits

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

    def compute_sar_loss(self):
        losses = [module.sar_loss().to(self._device) for module in self.shared_attn_modules]
        if not losses:
            return torch.tensor(0.0, device=self._device)
        return torch.stack(losses).mean()

    def prepare_sar_basis(self):
        for module in self.shared_attn_modules:
            module.prepare_sar_basis()

    def invalidate_sar_basis(self):
        for module in self.shared_attn_modules:
            module.invalidate_sar_basis()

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
    def begin_task_activation_energy(self):
        for module in self.shared_attn_modules:
            module.begin_task_activation_energy()

    @torch.no_grad()
    def finalize_task_activation_energy(self):
        counts = []
        for module in self.shared_attn_modules:
            counts.extend(module.finalize_task_activation_energy())
        return counts

    @torch.no_grad()
    def merge_shared_new_into_core(
        self,
        damping=1e-3,
        rho=0.9,
        update_precision=True,
        reset_new=True,
        sparse_parameter_budget=False,
        sparse_selection="magnitude",
        merge_mode="svd_scalar",
        merge_energy_gamma=1.0,
    ):
        return [
            module.merge_shared_new_into_core(
                damping=damping,
                rho=rho,
                update_precision=update_precision,
                reset_new=reset_new,
                sparse_parameter_budget=sparse_parameter_budget,
                sparse_selection=sparse_selection,
                merge_mode=merge_mode,
                merge_energy_gamma=merge_energy_gamma,
            )
            for module in self.shared_attn_modules
        ]

    @torch.no_grad()
    def backup_shared_state(self):
        return [copy.deepcopy(module.state_dict()) for module in self.shared_attn_modules]

    @torch.no_grad()
    def restore_shared_state(self, states):
        for module, state in zip(self.shared_attn_modules, states):
            module.load_state_dict(state)
