import math
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.vit_lora import (
    DropPath,
    LayerScale,
    LoRA,
    Mlp,
    PatchEmbed,
    VisionTransformer as BaseVisionTransformer,
    build_model_with_cfg,
    checkpoint_filter_fn,
    resolve_pretrained_cfg,
)


@torch.no_grad()
def _normalize(values, eps=1e-12):
    values = torch.clamp(values, min=0.0)
    if not values.numel():
        return values
    return torch.clamp(values / torch.clamp(values.max(), min=eps), 0.0, 1.0)


@torch.no_grad()
def _svd_to_lora(target, rank, fallback_rows=None):
    d_out, d_in = target.shape
    B = torch.zeros(d_out, rank, device=target.device, dtype=target.dtype)
    A = torch.zeros(rank, d_in, device=target.device, dtype=target.dtype)
    active = 0

    if target.norm().item() > 1e-12:
        U, S, Vt = torch.linalg.svd(target, full_matrices=False)
        active = min(rank, S.shape[0])
        for idx in range(active):
            sigma_sqrt = torch.sqrt(torch.clamp(S[idx], min=0.0))
            B[:, idx] = U[:, idx] * sigma_sqrt
            A[idx, :] = Vt[idx, :] * sigma_sqrt

    if fallback_rows is not None and active < rank:
        A[active:, :] = fallback_rows[active:, :].to(device=target.device, dtype=target.dtype)

    return B, A, active


@torch.no_grad()
def _sparsify_lora_update_by_parameter_budget(update, rank, importance=None):
    """Keep as many dense coordinates as the source LoRA has parameters.

    For a ``d_out x d_in`` rank-r LoRA the trainable factor budget is
    ``r * (d_out + d_in)``.  The rule has no tuned sparsity ratio and is used
    only at an optional consolidation boundary; ordinary low-rank forwards
    and task residuals remain unchanged.
    """
    if update.ndim != 2:
        raise ValueError("a consolidation update must be a matrix")
    rank = int(rank)
    if rank <= 0:
        raise ValueError("sparse consolidation rank must be positive")
    d_out, d_in = (int(value) for value in update.shape)
    keep = min(int(update.numel()), rank * (d_out + d_in))
    flat = update.flatten()
    if importance is not None:
        if importance.shape != update.shape:
            raise ValueError("coordinate importance must match the update shape")
        score = importance.to(device=update.device, dtype=torch.float32).flatten()
        if not torch.isfinite(score).all() or bool((score < 0).any()):
            raise ValueError("coordinate importance must be finite and non-negative")
    else:
        score = flat.abs().float()
    if keep >= int(flat.numel()):
        sparse = update.clone()
        selected = torch.ones_like(flat, dtype=torch.bool)
    else:
        indices = score.topk(keep, sorted=False).indices
        sparse_flat = torch.zeros_like(flat)
        sparse_flat[indices] = flat[indices]
        sparse = sparse_flat.view_as(update)
        selected = torch.zeros_like(flat, dtype=torch.bool)
        selected[indices] = True
    total_energy = update.float().square().sum()
    kept_energy = sparse.float().square().sum()
    total_importance = score.sum()
    kept_importance = score[selected].sum()
    return sparse, {
        "retained_coordinates": int(keep),
        "total_coordinates": int(update.numel()),
        "coordinate_density": float(keep / max(1, int(update.numel()))),
        "retained_update_energy": float(
            (kept_energy / total_energy.clamp_min(1e-12)).item()
        ),
        "retained_importance_energy": float(
            (kept_importance / total_importance.clamp_min(1e-12)).item()
        ),
    }


@torch.no_grad()
def _rank_fisher_coordinate_importance(lora_B, lora_A, rank_precision):
    """Lift rank-wise Fisher precision to a dense coordinate importance map.

    ``rank_precision[j]`` estimates the sensitivity of LoRA rank component ``j``.
    Under a diagonal component approximation, coordinate ``(o, i)`` therefore
    receives ``sum_j p_j * (B[o,j] * A[j,i])**2`` importance.  The map is used
    only to choose a task-boundary sparse mask; retained coordinates keep their
    original signed update values.
    """
    if lora_B.ndim != 2 or lora_A.ndim != 2:
        raise ValueError("LoRA factors must be matrices")
    if lora_B.shape[1] != lora_A.shape[0]:
        raise ValueError("LoRA factor ranks must agree")
    precision = rank_precision.flatten().to(device=lora_B.device, dtype=torch.float32)
    if precision.numel() != lora_B.shape[1]:
        raise ValueError("rank precision must contain one value per LoRA rank")
    precision = torch.clamp(precision, min=0.0)
    if float(precision.max().item()) <= 0.0:
        precision = torch.ones_like(precision)
    components = lora_B.float().unsqueeze(2) * lora_A.float().unsqueeze(0)
    return (components.square() * precision.view(1, -1, 1)).sum(dim=1)


@torch.no_grad()
def _weighted_lora_sum_to_lora(lora_modules, weights, rank, scale=1.0, fallback_rows=None):
    """Compile a weighted sum of LoRA matrices back to a rank-limited LoRA.

    The expensive ``d x d`` matrix is never materialized.  If
    ``Delta_i = B_i A_i``, concatenating the factors yields a rank at most
    ``len(lora_modules) * rank`` matrix.  Two thin QR decompositions followed by
    a small SVD therefore produce the exact truncated SVD of the weighted sum.
    """
    if len(lora_modules) != len(weights):
        raise ValueError("lora_modules and weights must have equal length")
    if not lora_modules:
        raise ValueError("at least one historical LoRA is required")

    reference = lora_modules[0].lora_B.weight
    dtype = reference.dtype
    device = reference.device
    scalar_weights = torch.as_tensor(weights, device=device, dtype=torch.float32)
    scalar_weights = scalar_weights * float(scale)

    left_factors = []
    right_factors = []
    for module, weight in zip(lora_modules, scalar_weights):
        magnitude = torch.sqrt(torch.abs(weight))
        sign = torch.sign(weight)
        left_factors.append(module.lora_B.weight.detach().float() * magnitude)
        right_factors.append(module.lora_A.weight.detach().float() * (sign * magnitude))

    left = torch.cat(left_factors, dim=1)
    right = torch.cat(right_factors, dim=0)
    q_left, r_left = torch.linalg.qr(left, mode="reduced")
    q_right, r_right = torch.linalg.qr(right.transpose(0, 1), mode="reduced")
    middle = r_left @ r_right.transpose(0, 1)
    u_small, singular, vh_small = torch.linalg.svd(middle, full_matrices=False)

    active = min(int(rank), int(singular.numel()))
    d_out = int(reference.shape[0])
    d_in = int(lora_modules[0].lora_A.weight.shape[1])
    compiled_B = torch.zeros(d_out, rank, device=device, dtype=torch.float32)
    compiled_A = torch.zeros(rank, d_in, device=device, dtype=torch.float32)
    if active > 0:
        singular_sqrt = torch.sqrt(torch.clamp(singular[:active], min=0.0))
        compiled_B[:, :active] = (q_left @ u_small[:, :active]) * singular_sqrt.view(1, -1)
        compiled_A[:active, :] = singular_sqrt.view(-1, 1) * (
            vh_small[:active, :] @ q_right.transpose(0, 1)
        )
    if fallback_rows is not None and active < rank:
        compiled_A[active:, :] = fallback_rows[active:, :].detach().float()

    total_energy = singular.square().sum()
    kept_energy = singular[:active].square().sum()
    retained = kept_energy / total_energy.clamp_min(1e-12)
    return compiled_B.to(dtype=dtype), compiled_A.to(dtype=dtype), active, float(retained.item())


class SharedBranchLoRA(nn.Module):
    def __init__(self, dim, r, seed_A_from_core=True):
        super().__init__()
        self.dim = dim
        self.rank = r
        self.seed_A_from_core = seed_A_from_core

        self.core = LoRA(dim, r, "shared")
        self.old = LoRA(dim, r, "zero")
        self.new = LoRA(dim, r, "specific")

        self.register_buffer("precision", torch.zeros(r))
        self.register_buffer("task_precision", torch.zeros(r))
        # Optional projection-energy statistics used only by the explicit
        # ``basis_energy`` consolidation mode.  ``activation_energy`` is the
        # sum of per-task mean squared activations along the fixed LoRA-A rows;
        # keeping it in rank space is equivalent to retaining only the
        # diagonal of A S A^T and costs O(r), rather than a dense d x d matrix.
        self.register_buffer("activation_energy", torch.zeros(r))
        self.register_buffer("task_activation_energy", torch.zeros(r))
        self.register_buffer(
            "task_activation_count", torch.zeros((), dtype=torch.long)
        )
        self._collect_activation_energy = False

        self._sar_core_basis = None

    @torch.no_grad()
    def enable_functional_trust(self):
        """Materialize opt-in, checkpoint-persistent rank-space statistics."""
        if hasattr(self, "functional_metric_sum"):
            return
        reference = self.core.lora_A.weight
        self.register_buffer(
            "functional_metric_sum",
            torch.zeros(
                self.rank,
                self.rank,
                device=reference.device,
                dtype=torch.float32,
            ),
        )
        self.register_buffer(
            "functional_class_count",
            torch.zeros((), device=reference.device, dtype=torch.long),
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
        # Enabling CoreTrust on a legacy ECR checkpoint starts with an empty
        # historical contract.  CoreTrust checkpoints still restore the
        # persistent metric normally.
        if hasattr(self, "functional_metric_sum"):
            defaults = {
                prefix + "functional_metric_sum": self.functional_metric_sum,
                prefix + "functional_class_count": self.functional_class_count,
            }
            for key, value in defaults.items():
                if key not in state_dict:
                    state_dict[key] = value.detach().clone()
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def functional_history_metric(self):
        if not hasattr(self, "functional_metric_sum"):
            return self.core.lora_A.weight.new_zeros((self.rank, self.rank)).float()
        count = int(self.functional_class_count.item())
        if count <= 0:
            return torch.zeros_like(self.functional_metric_sum)
        metric = self.functional_metric_sum / float(count)
        return 0.5 * (metric + metric.transpose(0, 1))

    @torch.no_grad()
    def consolidate_functional_metric(self, class_metric_sum, class_count):
        if not hasattr(self, "functional_metric_sum"):
            raise RuntimeError("functional trust state was not enabled")
        class_metric_sum = torch.as_tensor(
            class_metric_sum,
            device=self.functional_metric_sum.device,
            dtype=self.functional_metric_sum.dtype,
        )
        if class_metric_sum.shape != self.functional_metric_sum.shape:
            raise ValueError("functional metric has the wrong rank dimensions")
        if int(class_count) <= 0:
            raise ValueError("functional metric needs at least one class")
        self.functional_metric_sum.add_(class_metric_sum)
        self.functional_class_count.add_(int(class_count))

    def init_parameters(self):
        self.core.init_parameters()
        self.old.init_parameters()
        self.new.init_parameters()
        self.reinit_new_from_core()

    @torch.no_grad()
    def reinit_new_from_core(self):
        if self.seed_A_from_core:
            self.new.lora_A.weight.copy_(self.core.lora_A.weight)
            self.new.lora_B.weight.zero_()
        else:
            self.new.init_parameters()

    @torch.no_grad()
    def save_old(self):
        self.old.load_state_dict(self.core.state_dict())

    @torch.no_grad()
    def save_new_as_old(self):
        self.old.load_state_dict(self.new.state_dict())

    def forward(self, x, use_new):
        if self._collect_activation_energy:
            self.accumulate_task_activation_energy(x)
        if use_new:
            return self.core(x) + self.new(x)
        return self.old(x)

    @torch.no_grad()
    def reset_task_activation_energy(self):
        self.task_activation_energy.zero_()
        self.task_activation_count.zero_()

    @torch.no_grad()
    def begin_task_activation_energy(self):
        self.reset_task_activation_energy()
        self._collect_activation_energy = True

    @torch.no_grad()
    def accumulate_task_activation_energy(self, x):
        if x.ndim < 2:
            raise ValueError("LoRA activation input must have a feature dimension")
        flattened = x.detach().reshape(-1, int(x.shape[-1])).float()
        projected = F.linear(flattened, self.new.lora_A.weight.detach().float())
        self.task_activation_energy.add_(
            projected.square().sum(dim=0).to(self.task_activation_energy.dtype)
        )
        self.task_activation_count.add_(int(flattened.shape[0]))

    @torch.no_grad()
    def finalize_task_activation_energy(self):
        self._collect_activation_energy = False
        count = int(self.task_activation_count.item())
        if count > 0:
            self.task_activation_energy.div_(float(count))
        return count

    @torch.no_grad()
    def prepare_sar_basis(self):
        """Cache the left singular subspace of the consolidated core."""
        delta_core = self.core.lora_B.weight.data @ self.core.lora_A.weight.data
        if delta_core.norm().item() < 1e-8:
            self._sar_core_basis = None
            return
        U_c, _, _ = torch.linalg.svd(delta_core, full_matrices=False)
        r_c = min(self.rank, U_c.shape[1])
        self._sar_core_basis = U_c[:, :r_c].contiguous()

    def invalidate_sar_basis(self):
        self._sar_core_basis = None

    def sar_loss(self):
        """Penalize candidate energy outside the consolidated core subspace."""
        if self._sar_core_basis is None:
            with torch.no_grad():
                delta_core = self.core.lora_B.weight.data @ self.core.lora_A.weight.data
                if delta_core.norm().item() < 1e-8:
                    return torch.tensor(0.0, device=delta_core.device, dtype=delta_core.dtype)
                U_c, _, _ = torch.linalg.svd(delta_core, full_matrices=False)
                r_c = min(self.rank, U_c.shape[1])
                U_c = U_c[:, :r_c]
        else:
            U_c = self._sar_core_basis

        delta_new = self.new.lora_B.weight @ self.new.lora_A.weight
        proj = U_c @ (U_c.T @ delta_new)
        residual = delta_new - proj
        return (residual ** 2).sum()

    @torch.no_grad()
    def reset_task_precision(self):
        self.task_precision.zero_()

    @torch.no_grad()
    def accumulate_task_precision(self):
        grad = self.new.lora_B.weight.grad
        if grad is not None:
            self.task_precision += grad.detach().pow(2).mean(dim=0)

    @torch.no_grad()
    def fallback_task_precision(self):
        return _normalize(self.new.lora_B.weight.data.pow(2).mean(dim=0))

    @torch.no_grad()
    def finalize_task_precision(self, seen_batches):
        if seen_batches > 0:
            self.task_precision.copy_(_normalize(self.task_precision / float(seen_batches)))
        else:
            self.task_precision.copy_(self.fallback_task_precision())

    @torch.no_grad()
    def merge_into_core(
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
        """Apply Fisher-guided consolidation and restore the fixed rank."""
        old_A_for_metric = (
            self.core.lora_A.weight.data.detach().float().clone()
            if hasattr(self, "functional_metric_sum")
            else None
        )
        old_memory = self.core.lora_B.weight.data @ self.core.lora_A.weight.data
        delta_new = self.new.lora_B.weight.data @ self.new.lora_A.weight.data
        sparse_selection = str(sparse_selection).lower().replace("-", "_")
        if sparse_selection not in {"magnitude", "rank_fisher"}:
            raise ValueError("sparse_selection must be magnitude or rank_fisher")
        merge_mode = str(merge_mode).lower().replace("-", "_")
        if merge_mode not in {
            "svd_scalar",
            "basis_scalar",
            "basis_rank_fisher",
            "basis_energy",
        }:
            raise ValueError(
                "merge_mode must be svd_scalar, basis_scalar, basis_rank_fisher, "
                "or basis_energy"
            )
        if merge_mode.startswith("basis_") and bool(sparse_parameter_budget):
            raise ValueError("basis-preserving merge cannot use coordinate sparsity")
        sparse_stats = {
            "retained_coordinates": int(delta_new.numel()),
            "total_coordinates": int(delta_new.numel()),
            "coordinate_density": 1.0,
            "retained_update_energy": 1.0,
            "retained_importance_energy": 1.0,
        }
        old_precision = self.precision.to(device=delta_new.device, dtype=delta_new.dtype)
        task_precision = self.task_precision.to(device=delta_new.device, dtype=delta_new.dtype)
        old_activation_energy = torch.clamp(
            self.activation_energy.to(device=delta_new.device, dtype=delta_new.dtype),
            min=0.0,
        )
        new_activation_energy = torch.clamp(
            self.task_activation_energy.to(
                device=delta_new.device, dtype=delta_new.dtype
            ),
            min=0.0,
        )
        if task_precision.numel() != self.rank or float(task_precision.max().item()) <= 0.0:
            task_precision = self.fallback_task_precision().to(device=delta_new.device, dtype=delta_new.dtype)
        if bool(sparse_parameter_budget):
            importance = None
            if sparse_selection == "rank_fisher":
                importance = _rank_fisher_coordinate_importance(
                    self.new.lora_B.weight.data,
                    self.new.lora_A.weight.data,
                    task_precision,
                )
            delta_new, sparse_stats = _sparsify_lora_update_by_parameter_budget(
                delta_new, self.rank, importance=importance
            )

        if old_memory.norm().item() < 1e-8:
            gamma = 1.0
            gamma_vec = torch.ones(self.rank, device=delta_new.device, dtype=delta_new.dtype)
            target = delta_new
        else:
            old_mean = float(torch.clamp(old_precision.mean(), min=0.0).item()) if old_precision.numel() else 0.0
            new_mean = float(torch.clamp(task_precision.mean(), min=0.0).item()) if task_precision.numel() else 0.0
            gamma = new_mean / max(old_mean + new_mean + damping, 1e-12)
            if merge_mode == "basis_rank_fisher":
                gamma_vec = task_precision / torch.clamp(
                    old_precision + task_precision + float(damping), min=1e-12
                )
                gamma = float(gamma_vec.mean().item())
            elif merge_mode == "basis_energy":
                energy_scale = max(0.0, float(merge_energy_gamma))
                scaled_new_energy = energy_scale * new_activation_energy
                gamma_vec = scaled_new_energy / torch.clamp(
                    old_activation_energy + scaled_new_energy + float(damping),
                    min=1e-12,
                )
                gamma = float(gamma_vec.mean().item())
            else:
                gamma_vec = torch.full((self.rank,), gamma, device=delta_new.device, dtype=delta_new.dtype)
            target = old_memory + gamma * delta_new

        if merge_mode.startswith("basis_"):
            core_A = self.core.lora_A.weight.data
            new_A = self.new.lora_A.weight.data
            if not torch.allclose(core_A, new_A, rtol=1e-5, atol=1e-6):
                raise ValueError(
                    "basis-preserving merge requires frozen new LoRA-A "
                    "initialized from core"
                )
            B_next = self.core.lora_B.weight.data + (
                self.new.lora_B.weight.data * gamma_vec.view(1, -1)
            )
            A_next = core_A.clone()
            # Deliberately do not rebalance B/A: rescaling an unchanged rank-1
            # product would change the coordinate system in which the stored
            # Fisher precision was measured.  Keeping A bitwise fixed makes
            # rank/component precision comparable at the next task.
            target = B_next @ A_next
        else:
            B_next, A_next, _ = _svd_to_lora(
                target, self.rank, fallback_rows=self.core.lora_A.weight.data
            )
        self.core.lora_B.weight.copy_(B_next)
        self.core.lora_A.weight.copy_(A_next)

        functional_transport_error = 0.0
        if old_A_for_metric is not None:
            # The matrices are only rank x dim (10 x 768 in the matched
            # setting), so solve the basis change in fp64.  This keeps the
            # persistent response contract effectively exact despite the
            # fp32 SVD factorization used by the deployed LoRA.
            next_A = A_next.detach().double()
            old_A_for_metric = old_A_for_metric.double()
            old_gram = old_A_for_metric @ old_A_for_metric.transpose(0, 1)
            transform = (
                next_A
                @ old_A_for_metric.transpose(0, 1)
                @ torch.linalg.pinv(old_gram)
            )
            reconstructed = transform @ old_A_for_metric
            functional_transport_error = float(
                (reconstructed - next_A).norm()
                / next_A.norm().clamp_min(1.0e-12)
            )
            metric_sum = self.functional_metric_sum.double()
            transported = transform @ metric_sum @ transform.transpose(0, 1)
            self.functional_metric_sum.copy_(
                (0.5 * (transported + transported.transpose(0, 1))).to(
                    self.functional_metric_sum
                )
            )

        if update_precision:
            self.precision.copy_(rho * old_precision + (1.0 - rho) * task_precision)
            if merge_mode == "basis_energy":
                self.activation_energy.add_(
                    torch.clamp(self.task_activation_energy, min=0.0)
                )

        if reset_new:
            self.reinit_new_from_core()

        return {
            "gamma": gamma,
            "old_precision": float(torch.clamp(old_precision.mean(), min=0.0).item()) if old_precision.numel() else 0.0,
            "new_precision": float(torch.clamp(task_precision.mean(), min=0.0).item()) if task_precision.numel() else 0.0,
            "old_norm": float(old_memory.norm().item()),
            "new_norm": float(delta_new.norm().item()),
            "sparse_parameter_budget": bool(sparse_parameter_budget),
            "sparse_selection": sparse_selection,
            "merge_mode": merge_mode,
            "gamma_min": float(gamma_vec.min().item()),
            "gamma_max": float(gamma_vec.max().item()),
            "old_activation_energy": float(
                old_activation_energy.mean().item()
            ),
            "new_activation_energy": float(
                new_activation_energy.mean().item()
            ),
            "functional_transport_error": functional_transport_error,
            **sparse_stats,
        }


class Attention_LoRA(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=False,
        scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        r=64,
        specific_rank=None,
        n_tasks=10,
        is_shared=False,
        is_specific=False,
        msa=None,
        seed_A_from_core=True,
        absorption_enabled=False,
        absorption_rank=None,
        absorption_scale=1.0,
        layer_gate_enabled=False,
        layer_gate_init=0.5,
        layer_gate_core_init=None,
        layer_gate_residual_init=None,
        layer_gate_temperature=1.0,
        layer_gate_mode="free",
        layer_gate_core_cut_init=None,
        layer_gate_residual_cut_init=None,
    ):
        super().__init__()

        self.msa = msa or [0, 0, 0]
        self.is_shared = is_shared
        self.is_specific = is_specific
        self.dim = dim
        self.rank = r
        self.specific_rank = int(r if specific_rank is None else specific_rank)
        if self.specific_rank <= 0:
            raise ValueError("specific_rank must be positive")
        self.absorption_enabled = bool(absorption_enabled)
        self.absorption_rank = int(absorption_rank) if absorption_rank is not None else int(r)
        self.absorption_scale = float(absorption_scale)
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self._collect_carm_activations = False
        self._carm_activation_token_mode = "cls_mean"
        self._carm_activation_chunks = []

        if is_shared:
            self.shared_q = SharedBranchLoRA(dim, r, seed_A_from_core=seed_A_from_core) if self.msa[0] else None
            self.shared_k = SharedBranchLoRA(dim, r, seed_A_from_core=seed_A_from_core) if self.msa[1] else None
            self.shared_v = SharedBranchLoRA(dim, r, seed_A_from_core=seed_A_from_core) if self.msa[2] else None
        else:
            self.shared_q = None
            self.shared_k = None
            self.shared_v = None

        if is_specific:
            self.lora_q = nn.ModuleList([LoRA(dim, self.specific_rank, "specific") for _ in range(n_tasks)]) if self.msa[0] else None
            self.lora_k = nn.ModuleList([LoRA(dim, self.specific_rank, "specific") for _ in range(n_tasks)]) if self.msa[1] else None
            self.lora_v = nn.ModuleList([LoRA(dim, self.specific_rank, "specific") for _ in range(n_tasks)]) if self.msa[2] else None
            if self.absorption_enabled:
                self.absorbed_q = LoRA(dim, self.absorption_rank, "zero") if self.msa[0] else None
                self.absorbed_k = LoRA(dim, self.absorption_rank, "zero") if self.msa[1] else None
                self.absorbed_v = LoRA(dim, self.absorption_rank, "zero") if self.msa[2] else None
            else:
                self.absorbed_q = None
                self.absorbed_k = None
                self.absorbed_v = None
        else:
            self.lora_q = None
            self.lora_k = None
            self.lora_v = None
            self.absorbed_q = None
            self.absorbed_k = None
            self.absorbed_v = None

    def init_param(self):
        if self.is_shared:
            for branch in self.iter_shared_branches():
                branch.init_parameters()
        if self.is_specific:
            for modules in [self.lora_q, self.lora_k, self.lora_v]:
                if modules is None:
                    continue
                for module in modules:
                    module.init_parameters()
            for module in [self.absorbed_q, self.absorbed_k, self.absorbed_v]:
                if module is None:
                    continue
                module.init_parameters()
                for param in module.parameters():
                    param.requires_grad_(False)

    def iter_shared_branches(self):
        for branch in [self.shared_q, self.shared_k, self.shared_v]:
            if branch is not None:
                yield branch

    def iter_named_shared_branches(self):
        for proj, branch in [("q", self.shared_q), ("k", self.shared_k), ("v", self.shared_v)]:
            if branch is not None:
                yield proj, branch

    @torch.no_grad()
    def begin_carm_activation_collection(self, token_mode="cls_mean"):
        token_mode = str(token_mode).lower().replace("-", "_")
        if token_mode not in {"cls", "cls_mean", "all"}:
            raise ValueError("CARM activation token mode is invalid")
        self._carm_activation_token_mode = token_mode
        self._carm_activation_chunks = []
        self._collect_carm_activations = True

    @torch.no_grad()
    def _record_carm_activations(self, x):
        if not self._collect_carm_activations:
            return
        tokens = x.detach().float()
        if self._carm_activation_token_mode == "cls":
            summary = tokens[:, 0, :]
        elif self._carm_activation_token_mode == "cls_mean":
            patch_mean = (
                tokens[:, 1:, :].mean(dim=1)
                if tokens.size(1) > 1
                else tokens[:, 0, :]
            )
            summary = torch.cat((tokens[:, 0, :], patch_mean), dim=0)
        else:
            summary = tokens.reshape(-1, tokens.size(-1))
        self._carm_activation_chunks.append(summary.cpu())

    @torch.no_grad()
    def end_carm_activation_collection(self):
        self._collect_carm_activations = False
        chunks = self._carm_activation_chunks
        self._carm_activation_chunks = []
        if not chunks:
            return torch.empty(0, self.dim)
        return torch.cat(chunks, dim=0)

    @torch.no_grad()
    def save_old_shared_lora(self):
        for branch in self.iter_shared_branches():
            branch.save_old()

    @torch.no_grad()
    def reinit_new_shared_lora(self):
        for branch in self.iter_shared_branches():
            branch.reinit_new_from_core()

    def sar_loss(self):
        total = None
        count = 0
        for branch in self.iter_shared_branches():
            loss = branch.sar_loss()
            total = loss if total is None else total + loss
            count += 1
        if total is None:
            return torch.tensor(0.0)
        return total / max(1, count)

    def prepare_sar_basis(self):
        for branch in self.iter_shared_branches():
            branch.prepare_sar_basis()

    def invalidate_sar_basis(self):
        for branch in self.iter_shared_branches():
            branch.invalidate_sar_basis()

    @torch.no_grad()
    def reset_task_precision(self):
        for branch in self.iter_shared_branches():
            branch.reset_task_precision()

    @torch.no_grad()
    def accumulate_task_precision(self):
        for branch in self.iter_shared_branches():
            branch.accumulate_task_precision()

    @torch.no_grad()
    def finalize_task_precision(self, seen_batches):
        for branch in self.iter_shared_branches():
            branch.finalize_task_precision(seen_batches)

    @torch.no_grad()
    def begin_task_activation_energy(self):
        for branch in self.iter_shared_branches():
            branch.begin_task_activation_energy()

    @torch.no_grad()
    def finalize_task_activation_energy(self):
        return [
            branch.finalize_task_activation_energy()
            for branch in self.iter_shared_branches()
        ]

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
        stats = {}
        for proj, branch in self.iter_named_shared_branches():
            stats[proj] = branch.merge_into_core(
                damping=damping,
                rho=rho,
                update_precision=update_precision,
                reset_new=reset_new,
                sparse_parameter_budget=sparse_parameter_budget,
                sparse_selection=sparse_selection,
                merge_mode=merge_mode,
                merge_energy_gamma=merge_energy_gamma,
            )
        return stats

    @torch.no_grad()
    def save_new_as_old_shared_lora(self):
        if not self.is_shared:
            return
        for branch in self.iter_shared_branches():
            branch.save_new_as_old()

    @staticmethod
    def _gate_view(gate, x):
        if gate is None:
            return None
        if not torch.is_tensor(gate):
            gate = x.new_tensor(float(gate))
        else:
            gate = gate.to(device=x.device, dtype=x.dtype)
        if gate.dim() == 0:
            return gate.view(1, 1, 1)
        return gate.view(-1, 1, 1)

    def _apply_specific_lora(self, base, x, modules, task_id, blk_weight, weight_idx, specific_gate=None):
        if modules is None:
            return base
        specific_scale = self._gate_view(specific_gate, x)

        if torch.is_tensor(task_id) and task_id.dim() > 0:
            task_ids = task_id.to(device=x.device, dtype=torch.long).view(-1)
            if blk_weight is None:
                blk_weight = torch.ones(x.size(0), 3, device=x.device, dtype=x.dtype)
            else:
                blk_weight = blk_weight.to(device=x.device, dtype=x.dtype)
                if blk_weight.dim() == 1:
                    blk_weight = blk_weight.view(1, -1).expand(x.size(0), -1)

            delta = torch.zeros_like(base)
            for current_task in task_ids.unique(sorted=True).tolist():
                sample_mask = task_ids == int(current_task)
                if not sample_mask.any().item():
                    continue
                weight = blk_weight[sample_mask, weight_idx].view(-1, 1, 1)
                update = modules[int(current_task)](x[sample_mask]) * weight
                if specific_scale is not None:
                    scale = specific_scale
                    if specific_scale.size(0) > 1:
                        scale = specific_scale[sample_mask]
                    update = update * scale
                delta[sample_mask] = update
            return base + delta

        current_task = int(task_id)
        if blk_weight is None:
            blk_weight = torch.ones(3, device=x.device, dtype=x.dtype)
        else:
            blk_weight = blk_weight.to(device=x.device, dtype=x.dtype)
        update = modules[current_task](x) * blk_weight[weight_idx]
        if specific_scale is not None:
            update = update * specific_scale
        return base + update

    def _apply_additive_specific_lora(
        self,
        base,
        x,
        modules,
        adapter_ids,
        block_weights,
        weight_idx,
        coefficients,
        specific_gate=None,
    ):
        """Apply several frozen task LoRAs as one exact low-rank bank.

        This is an opt-in inference primitive.  It does not average features or
        execute several Transformer suffixes: all selected ``B_t A_t`` updates
        are concatenated into one down projection and one up projection before
        the attention softmax.  Consequently its expensive nonlinear suffix is
        evaluated once, while the additional arithmetic remains ``O(T d r)``.
        """
        if modules is None:
            return base
        adapter_ids = [int(value) for value in adapter_ids]
        if not adapter_ids:
            return base
        if block_weights.ndim != 2 or int(block_weights.size(0)) != len(adapter_ids):
            raise ValueError("block_weights must have shape [adapters, projections]")
        if int(block_weights.size(1)) <= int(weight_idx):
            raise ValueError("block_weights does not contain the requested projection")

        coefficients = torch.as_tensor(
            coefficients,
            device=x.device,
            dtype=x.dtype,
        ).flatten()
        if int(coefficients.numel()) != len(adapter_ids):
            raise ValueError("one additive coefficient is required per adapter")
        block_weights = block_weights.to(device=x.device, dtype=x.dtype)

        # Concatenation is algebraically exact:
        # [w1 B1, ..., wT BT] [A1; ...; AT] x = sum_t wt Bt At x.
        down_weight = torch.cat(
            [modules[adapter_id].lora_A.weight for adapter_id in adapter_ids],
            dim=0,
        )
        scales = block_weights[:, int(weight_idx)] * coefficients
        up_weight = torch.cat(
            [
                modules[adapter_id].lora_B.weight
                * scales[index].to(
                    device=modules[adapter_id].lora_B.weight.device,
                    dtype=modules[adapter_id].lora_B.weight.dtype,
                )
                for index, adapter_id in enumerate(adapter_ids)
            ],
            dim=1,
        )
        update = F.linear(F.linear(x, down_weight), up_weight)
        specific_scale = self._gate_view(specific_gate, x)
        if specific_scale is not None:
            update = update * specific_scale
        return base + update

    def _apply_routed_specific_lora(
        self,
        base,
        x,
        modules,
        adapter_ids,
        block_weights,
        weight_idx,
        coefficients,
        specific_gate=None,
    ):
        """Apply a different sparse LoRA mixture to every sample.

        Routing must happen before this function is called.  The selected
        low-rank activations are summed in Q/K/V space and the caller then
        evaluates exactly one attention softmax.  This is distinct from
        evaluating K Transformer paths and averaging their features.
        """
        if modules is None:
            return base
        adapter_ids = torch.as_tensor(
            adapter_ids,
            device=x.device,
            dtype=torch.long,
        )
        coefficients = torch.as_tensor(
            coefficients,
            device=x.device,
            dtype=x.dtype,
        )
        block_weights = torch.as_tensor(
            block_weights,
            device=x.device,
            dtype=x.dtype,
        )
        if adapter_ids.ndim != 2:
            raise ValueError("adapter_ids must have shape [batch, topk]")
        if tuple(coefficients.shape) != tuple(adapter_ids.shape):
            raise ValueError("coefficients must match adapter_ids")
        if block_weights.ndim != 3:
            raise ValueError(
                "block_weights must have shape [batch, topk, projections]"
            )
        if tuple(block_weights.shape[:2]) != tuple(adapter_ids.shape):
            raise ValueError("block_weights must match adapter_ids")
        if int(block_weights.size(2)) <= int(weight_idx):
            raise ValueError("block_weights lacks the requested projection")
        if int(adapter_ids.size(0)) != int(x.size(0)):
            raise ValueError("one routed adapter set is required per sample")
        if bool(((adapter_ids < 0) | (adapter_ids >= len(modules))).any()):
            raise ValueError("adapter_ids contains an unavailable LoRA")

        batch_size, topk = adapter_ids.shape
        rank = int(modules[0].lora_A.weight.size(0))
        all_down = torch.stack(
            [module.lora_A.weight for module in modules],
            dim=0,
        )
        all_up = torch.stack(
            [module.lora_B.weight for module in modules],
            dim=0,
        )
        flat_ids = adapter_ids.reshape(-1)
        selected_down = all_down.index_select(0, flat_ids).reshape(
            batch_size,
            topk,
            rank,
            self.dim,
        )
        selected_up = all_up.index_select(0, flat_ids).reshape(
            batch_size,
            topk,
            self.dim,
            rank,
        )
        low_rank = torch.einsum("bnd,bkrd->bknr", x, selected_down)
        updates = torch.einsum("bknr,bkdr->bknd", low_rank, selected_up)
        scales = coefficients * block_weights[:, :, int(weight_idx)]
        update = (updates * scales[:, :, None, None]).sum(dim=1)
        specific_scale = self._gate_view(specific_gate, x)
        if specific_scale is not None:
            update = update * specific_scale
        return base + update

    def _apply_absorbed_lora(self, base, x, module):
        scale = float(getattr(self, "absorption_scale", 1.0))
        if module is None or scale == 0.0:
            return base
        return base + scale * module(x)

    def _attention_output(self, q, k, v, batch_size, seq_len, channels):
        q = q.reshape(batch_size, seq_len, self.num_heads, -1).transpose(1, 2)
        k = k.reshape(batch_size, seq_len, self.num_heads, -1).transpose(1, 2)
        v = v.reshape(batch_size, seq_len, self.num_heads, -1).transpose(1, 2)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        out = (attn @ v).transpose(1, 2).reshape(batch_size, seq_len, channels)
        out = self.proj(out)
        out = self.proj_drop(out)
        return out

    def _base_qkv(self, x, use_new=False, shared_gate=None):
        B, N, C = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        shared_scale = self._gate_view(shared_gate, x)

        if self.is_shared:
            if self.shared_q is not None:
                delta = self.shared_q(x, use_new=use_new)
                q = q + (delta * shared_scale if shared_scale is not None else delta)
            if self.shared_k is not None:
                delta = self.shared_k(x, use_new=use_new)
                k = k + (delta * shared_scale if shared_scale is not None else delta)
            if self.shared_v is not None:
                delta = self.shared_v(x, use_new=use_new)
                v = v + (delta * shared_scale if shared_scale is not None else delta)

        if self.is_specific and self.absorption_enabled:
            q = self._apply_absorbed_lora(q, x, self.absorbed_q)
            k = self._apply_absorbed_lora(k, x, self.absorbed_k)
            v = self._apply_absorbed_lora(v, x, self.absorbed_v)

        return q, k, v, B, N, C

    def forward(self, x, task_id, blk_weight=None, use_new=False, shared_gate=None, specific_gate=None):
        self._record_carm_activations(x)
        q, k, v, B, N, C = self._base_qkv(x, use_new=use_new, shared_gate=shared_gate)

        # ``task_id=None`` denotes a core-only pass.  This matters when shared
        # and specific LoRAs coexist in the same full-depth block: the Core can
        # still be evaluated without accidentally indexing the residual bank.
        if self.is_specific and task_id is not None:
            q = self._apply_specific_lora(q, x, self.lora_q, task_id, blk_weight, 0, specific_gate)
            k = self._apply_specific_lora(k, x, self.lora_k, task_id, blk_weight, 1, specific_gate)
            v = self._apply_specific_lora(v, x, self.lora_v, task_id, blk_weight, 2, specific_gate)

        return self._attention_output(q, k, v, B, N, C)

    def forward_additive_specific(
        self,
        x,
        adapter_ids,
        block_weights,
        coefficients,
        use_new=False,
        shared_gate=None,
        specific_gate=None,
    ):
        """One attention forward with an additive bank of task LoRAs."""
        self._record_carm_activations(x)
        q, k, v, B, N, C = self._base_qkv(
            x,
            use_new=use_new,
            shared_gate=shared_gate,
        )
        if self.is_specific:
            q = self._apply_additive_specific_lora(
                q,
                x,
                self.lora_q,
                adapter_ids,
                block_weights,
                0,
                coefficients,
                specific_gate,
            )
            k = self._apply_additive_specific_lora(
                k,
                x,
                self.lora_k,
                adapter_ids,
                block_weights,
                1,
                coefficients,
                specific_gate,
            )
            v = self._apply_additive_specific_lora(
                v,
                x,
                self.lora_v,
                adapter_ids,
                block_weights,
                2,
                coefficients,
                specific_gate,
            )
        return self._attention_output(q, k, v, B, N, C)

    def forward_routed_specific(
        self,
        x,
        adapter_ids,
        block_weights,
        coefficients,
        use_new=False,
        shared_gate=None,
        specific_gate=None,
    ):
        """One attention forward with per-sample sparse residual mixtures."""
        q, k, v, B, N, C = self._base_qkv(
            x,
            use_new=use_new,
            shared_gate=shared_gate,
        )
        if self.is_specific:
            q = self._apply_routed_specific_lora(
                q,
                x,
                self.lora_q,
                adapter_ids,
                block_weights,
                0,
                coefficients,
                specific_gate,
            )
            k = self._apply_routed_specific_lora(
                k,
                x,
                self.lora_k,
                adapter_ids,
                block_weights,
                1,
                coefficients,
                specific_gate,
            )
            v = self._apply_routed_specific_lora(
                v,
                x,
                self.lora_v,
                adapter_ids,
                block_weights,
                2,
                coefficients,
                specific_gate,
            )
        return self._attention_output(q, k, v, B, N, C)

    def forward_bounded_residual(
        self,
        x,
        task_id,
        blk_weight=None,
        beta=None,
        use_new=False,
        residual_norm_target=0.0,
        residual_norm_eps=1e-6,
        shared_gate=None,
        specific_gate=None,
    ):
        self._record_carm_activations(x)
        q_base, k_base, v_base, B, N, C = self._base_qkv(x, use_new=use_new, shared_gate=shared_gate)
        base_out = self._attention_output(q_base, k_base, v_base, B, N, C)

        q_spec = self._apply_specific_lora(q_base, x, self.lora_q, task_id, blk_weight, 0, specific_gate)
        k_spec = self._apply_specific_lora(k_base, x, self.lora_k, task_id, blk_weight, 1, specific_gate)
        v_spec = self._apply_specific_lora(v_base, x, self.lora_v, task_id, blk_weight, 2, specific_gate)
        spec_out = self._attention_output(q_spec, k_spec, v_spec, B, N, C)

        if beta is None:
            beta = torch.ones((), device=x.device, dtype=x.dtype)
        beta = beta.to(device=x.device, dtype=x.dtype)
        if beta.dim() == 0:
            beta_view = beta.view(1, 1, 1)
        else:
            beta_view = beta.view(-1, 1, 1)
        residual = spec_out - base_out
        mixed_out = base_out + beta_view * residual

        base_cls = F.normalize(base_out[:, 0, :].float(), dim=-1)
        spec_cls = F.normalize(spec_out[:, 0, :].float(), dim=-1)
        anchor_loss = 1.0 - (base_cls * spec_cls).sum(dim=-1).mean()

        eps = float(residual_norm_eps)
        residual_cls = residual[:, 0, :].float()
        residual_norm = torch.clamp(residual_cls.norm(dim=-1), min=eps)
        residual_dir = residual_cls / residual_norm.unsqueeze(-1)
        orthogonal_loss = (residual_dir * base_cls.detach()).sum(dim=-1).pow(2).mean()

        base_norm = torch.clamp(base_out[:, 0, :].float().norm(dim=-1).detach(), min=eps)
        norm_ratio = residual_norm / base_norm
        target = float(residual_norm_target)
        if target > 0.0:
            target_tensor = residual_norm.new_tensor(max(target, eps))
            norm_loss = (torch.log(torch.clamp(norm_ratio, min=eps)) - torch.log(target_tensor)).pow(2).mean()
        else:
            norm_loss = residual_norm.new_zeros(())

        stats = {
            "anchor_loss": anchor_loss,
            "orthogonal_loss": orthogonal_loss,
            "norm_loss": norm_loss,
            "norm_ratio": norm_ratio.detach().mean(),
        }
        return mixed_out, stats


class Block(nn.Module):
    def __init__(
        self,
        blk_id,
        dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=False,
        drop=0.0,
        attn_drop=0.0,
        init_values=None,
        drop_path=0.0,
        norm_layer=nn.LayerNorm,
        act_layer=nn.GELU,
        n_tasks=10,
        rank=64,
        specific_rank=None,
        shared_pos=None,
        specific_pos=None,
        msa=None,
        seed_A_from_core=True,
        absorption_enabled=False,
        absorption_rank=None,
        absorption_scale=1.0,
    ):
        super().__init__()
        self.is_shared = blk_id in shared_pos
        self.is_specific = blk_id in specific_pos

        self.norm1 = norm_layer(dim)
        self.attn = Attention_LoRA(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
            r=rank,
            specific_rank=specific_rank,
            n_tasks=n_tasks,
            is_shared=self.is_shared,
            is_specific=self.is_specific,
            msa=msa,
            seed_A_from_core=seed_A_from_core,
            absorption_enabled=absorption_enabled,
            absorption_rank=absorption_rank,
            absorption_scale=absorption_scale,
        )
        self.ls1 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop_path1 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        self.ls2 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop_path2 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(
        self,
        x,
        task_id=None,
        blk_weight=None,
        use_new=False,
        shared_gate=None,
        specific_gate=None,
    ):
        x = x + self.drop_path1(
            self.ls1(
                self.attn(
                    self.norm1(x),
                    task_id,
                    blk_weight,
                    use_new,
                    shared_gate=shared_gate,
                    specific_gate=specific_gate,
                )
            )
        )
        x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        return x

    def forward_bounded_residual(
        self,
        x,
        task_id=None,
        blk_weight=None,
        beta=None,
        use_new=False,
        residual_norm_target=0.0,
        residual_norm_eps=1e-6,
        shared_gate=None,
        specific_gate=None,
    ):
        attn_out, stats = self.attn.forward_bounded_residual(
            self.norm1(x),
            task_id,
            blk_weight=blk_weight,
            beta=beta,
            use_new=use_new,
            residual_norm_target=residual_norm_target,
            residual_norm_eps=residual_norm_eps,
            shared_gate=shared_gate,
            specific_gate=specific_gate,
        )
        x = x + self.drop_path1(self.ls1(attn_out))
        x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        return x, stats

    def forward_additive_specific(
        self,
        x,
        adapter_ids,
        block_weights,
        coefficients,
        use_new=False,
        shared_gate=None,
        specific_gate=None,
    ):
        """Run the block once after summing its selected LoRA updates."""
        attn_out = self.attn.forward_additive_specific(
            self.norm1(x),
            adapter_ids=adapter_ids,
            block_weights=block_weights,
            coefficients=coefficients,
            use_new=use_new,
            shared_gate=shared_gate,
            specific_gate=specific_gate,
        )
        x = x + self.drop_path1(self.ls1(attn_out))
        x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        return x

    def forward_routed_specific(
        self,
        x,
        adapter_ids,
        block_weights,
        coefficients,
        use_new=False,
        shared_gate=None,
        specific_gate=None,
    ):
        """Run one block for per-sample sparse pre-attention LoRA mixtures."""
        attn_out = self.attn.forward_routed_specific(
            self.norm1(x),
            adapter_ids=adapter_ids,
            block_weights=block_weights,
            coefficients=coefficients,
            use_new=use_new,
            shared_gate=shared_gate,
            specific_gate=specific_gate,
        )
        x = x + self.drop_path1(self.ls1(attn_out))
        x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        return x


class VisionTransformer(BaseVisionTransformer):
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
        block_fn=Block,
        n_tasks=10,
        rank=64,
        specific_rank=None,
        msa=None,
        shared_pos=None,
        specific_pos=None,
        seed_A_from_core=True,
        bounded_residual_enabled=False,
        bounded_residual_beta_init=0.2,
        bounded_residual_beta_raw_init=None,
        bounded_residual_clamp_upper=0.5,
        bounded_residual_block_weight_softmax=True,
        bounded_residual_unified_gamma=False,
        bounded_residual_gamma_upper=1.5,
        bounded_residual_gamma_init=1.0,
        bounded_residual_gamma_raw_init=None,
        bounded_residual_norm_target=0.0,
        bounded_residual_norm_eps=1e-6,
        absorption_enabled=False,
        absorption_rank=None,
        absorption_scale=1.0,
        layer_gate_enabled=False,
        layer_gate_init=0.5,
        layer_gate_core_init=None,
        layer_gate_residual_init=None,
        layer_gate_temperature=1.0,
        layer_gate_mode="free",
        layer_gate_core_cut_init=None,
        layer_gate_residual_cut_init=None,
        residual_task_tail_depth=1,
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
        )

        norm_layer = norm_layer or partial(nn.LayerNorm, eps=1e-6)
        act_layer = act_layer or nn.GELU
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.bounded_residual_enabled = bool(bounded_residual_enabled)
        self.bounded_residual_clamp_upper = float(bounded_residual_clamp_upper)
        self.bounded_residual_block_weight_softmax = bool(bounded_residual_block_weight_softmax)
        self.bounded_residual_unified_gamma = bool(bounded_residual_unified_gamma)
        self.bounded_residual_gamma_upper = float(bounded_residual_gamma_upper)
        self.bounded_residual_gamma_init = float(bounded_residual_gamma_init)
        self.bounded_residual_gamma_raw_init = bounded_residual_gamma_raw_init
        self.bounded_residual_norm_target = float(bounded_residual_norm_target)
        self.bounded_residual_norm_eps = float(bounded_residual_norm_eps)
        self.residual_task_tail_depth = max(1, int(residual_task_tail_depth))
        self.layer_gate_enabled = bool(layer_gate_enabled)
        self.layer_gate_temperature = max(1e-6, float(layer_gate_temperature))
        self.layer_gate_mode = str(layer_gate_mode or "free").lower()
        self.layer_gate_core_override = None
        self.layer_gate_residual_override = None
        if self.layer_gate_enabled:
            def gate_raw(init_value):
                value = max(1e-4, min(1.0 - 1e-4, float(init_value)))
                return math.log(value / (1.0 - value))

            def cut_raw(init_value):
                if init_value is None:
                    cut_value = (float(depth) - 1.0) * 0.5
                else:
                    cut_value = float(init_value)
                    if 0.0 <= cut_value <= 1.0 and depth > 1:
                        cut_value = cut_value * (float(depth) - 1.0)
                scale = max(1.0, float(depth) - 1.0)
                cut_value = max(1e-4, min(scale - 1e-4, cut_value))
                frac = max(1e-4, min(1.0 - 1e-4, cut_value / scale))
                return math.log(frac / (1.0 - frac))

            if self.layer_gate_mode in {"cutpoint", "learned_cutpoint", "monotonic"}:
                self.register_parameter("core_gate_raw", None)
                self.register_parameter("residual_gate_raw", None)
                self.core_gate_cut_raw = nn.Parameter(torch.tensor(cut_raw(layer_gate_core_cut_init)))
                self.residual_gate_cut_raw = nn.Parameter(torch.tensor(cut_raw(layer_gate_residual_cut_init)))
            else:
                core_init = layer_gate_init if layer_gate_core_init is None else layer_gate_core_init
                residual_init = layer_gate_init if layer_gate_residual_init is None else layer_gate_residual_init
                self.core_gate_raw = nn.Parameter(torch.full((depth,), gate_raw(core_init)))
                self.residual_gate_raw = nn.Parameter(torch.full((depth,), gate_raw(residual_init)))
                self.register_parameter("core_gate_cut_raw", None)
                self.register_parameter("residual_gate_cut_raw", None)
        else:
            self.register_parameter("core_gate_raw", None)
            self.register_parameter("residual_gate_raw", None)
            self.register_parameter("core_gate_cut_raw", None)
            self.register_parameter("residual_gate_cut_raw", None)
        if self.bounded_residual_unified_gamma:
            self._init_unified_gamma_block_weights()
        if bounded_residual_beta_raw_init is not None:
            raw_init = float(bounded_residual_beta_raw_init)
        elif self.bounded_residual_clamp_upper > 0:
            init = max(1e-4, min(float(bounded_residual_beta_init), self.bounded_residual_clamp_upper - 1e-4))
            init_frac = max(1e-4, min(1.0 - 1e-4, init / self.bounded_residual_clamp_upper))
            raw_init = math.log(init_frac / (1.0 - init_frac))
        else:
            raw_init = -20.0
        self.bounded_residual_beta_raw = nn.Parameter(torch.full((n_tasks,), float(raw_init)))
        self._last_bounded_residual_anchor_loss = None
        self._last_bounded_residual_orthogonal_loss = None
        self._last_bounded_residual_norm_loss = None
        self._last_bounded_residual_norm_ratio = None
        self._last_bounded_residual_beta = None
        self.blocks = nn.Sequential(
            *[
                Block(
                    blk_id=i,
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    init_values=init_values,
                    drop_path=dpr[i],
                    norm_layer=norm_layer,
                    act_layer=act_layer,
                    n_tasks=n_tasks,
                    rank=rank,
                    specific_rank=specific_rank,
                    shared_pos=self.shared_pos,
                    specific_pos=self.specific_pos,
                    msa=self.msa,
                    seed_A_from_core=seed_A_from_core,
                    absorption_enabled=absorption_enabled,
                    absorption_rank=absorption_rank,
                    absorption_scale=absorption_scale,
                )
                for i in range(depth)
            ]
        )

    def _unified_gamma_raw_init(self):
        if self.bounded_residual_gamma_raw_init is not None:
            return float(self.bounded_residual_gamma_raw_init)
        upper = float(self.bounded_residual_gamma_upper)
        if upper <= 0.0:
            return -20.0
        init = max(1e-4, min(float(self.bounded_residual_gamma_init), upper - 1e-4))
        init_frac = max(1e-4, min(1.0 - 1e-4, init / upper))
        return math.log(init_frac / (1.0 - init_frac))

    @torch.no_grad()
    def _init_unified_gamma_block_weights(self):
        raw_init = self._unified_gamma_raw_init()
        for block_weight in self.block_weights:
            block_weight.fill_(raw_init)

    def uses_bounded_residual(self):
        if not bool(self.bounded_residual_enabled):
            return False
        if self.uses_bounded_residual_unified_gamma():
            return float(self.bounded_residual_gamma_upper) > 0.0
        return float(self.bounded_residual_clamp_upper) > 0.0

    def uses_bounded_residual_unified_gamma(self):
        return bool(self.bounded_residual_unified_gamma)

    def bounded_residual_beta(self, task_id):
        if torch.is_tensor(task_id) and task_id.dim() > 0:
            task_ids = task_id.to(
                device=self.bounded_residual_beta_raw.device,
                dtype=torch.long,
            )
            if self.uses_bounded_residual_unified_gamma():
                return torch.ones(
                    task_ids.shape,
                    device=self.bounded_residual_beta_raw.device,
                    dtype=self.bounded_residual_beta_raw.dtype,
                )
            raw = self.bounded_residual_beta_raw[task_ids]
            return torch.sigmoid(raw) * float(self.bounded_residual_clamp_upper)
        if self.uses_bounded_residual_unified_gamma():
            raw = self.bounded_residual_beta_raw[task_id]
            return raw.detach().new_tensor(1.0)
        raw = self.bounded_residual_beta_raw[task_id]
        return torch.sigmoid(raw) * float(self.bounded_residual_clamp_upper)

    def bounded_residual_beta_values(self, max_task=None):
        if max_task is None:
            raw = self.bounded_residual_beta_raw
        else:
            raw = self.bounded_residual_beta_raw[: int(max_task) + 1]
        if self.uses_bounded_residual_unified_gamma():
            return torch.ones_like(raw.detach())
        return torch.sigmoid(raw.detach()) * float(self.bounded_residual_clamp_upper)

    def bounded_residual_gamma_values(self, max_task=None):
        if not self.uses_bounded_residual_unified_gamma():
            return None
        if max_task is None:
            count = len(self.block_weights)
        else:
            count = int(max_task) + 1
        raw = torch.stack([self.block_weights[idx].detach() for idx in range(count)], dim=0)
        return torch.sigmoid(raw) * float(self.bounded_residual_gamma_upper)

    def _effective_block_weights(self, task_id):
        if torch.is_tensor(task_id) and task_id.dim() > 0:
            task_ids = task_id.detach().cpu().tolist()
            block_weight = torch.stack(
                [self.block_weights[int(value)] for value in task_ids],
                dim=0,
            )
        else:
            block_weight = self.block_weights[task_id]
        if self.uses_bounded_residual() and self.uses_bounded_residual_unified_gamma():
            return torch.sigmoid(block_weight) * float(self.bounded_residual_gamma_upper)
        if self.uses_bounded_residual() and self.bounded_residual_block_weight_softmax:
            if block_weight.dim() == 3:
                return torch.softmax(block_weight, dim=1) * max(1, len(self.specific_pos))
            if block_weight.dim() >= 2:
                return torch.softmax(block_weight, dim=0) * max(1, len(self.specific_pos))
            return torch.softmax(block_weight, dim=0) * max(1, int(block_weight.numel()))
        return block_weight

    def uses_layer_gates(self):
        return bool(self.layer_gate_enabled)

    def set_layer_gate_overrides(self, core_mask=None, residual_mask=None):
        self.layer_gate_core_override = None if core_mask is None else core_mask.detach().float()
        self.layer_gate_residual_override = None if residual_mask is None else residual_mask.detach().float()

    def layer_gate_values(self, detach=False):
        if not self.uses_layer_gates():
            return None, None
        temperature = float(self.layer_gate_temperature)
        if self.layer_gate_mode in {"cutpoint", "learned_cutpoint", "monotonic"}:
            depth = int(len(self.blocks))
            scale = max(1.0, float(depth) - 1.0)
            layer_ids = torch.arange(
                depth,
                device=self.core_gate_cut_raw.device,
                dtype=self.core_gate_cut_raw.dtype,
            )
            core_cut = torch.sigmoid(self.core_gate_cut_raw) * scale
            residual_cut = torch.sigmoid(self.residual_gate_cut_raw) * scale
            core = torch.sigmoid((core_cut - layer_ids) / temperature)
            residual = torch.sigmoid((layer_ids - residual_cut) / temperature)
        else:
            core = torch.sigmoid(self.core_gate_raw / temperature)
            residual = torch.sigmoid(self.residual_gate_raw / temperature)
        if self.layer_gate_core_override is not None:
            core = core * self.layer_gate_core_override.to(device=core.device, dtype=core.dtype)
        if self.layer_gate_residual_override is not None:
            residual = residual * self.layer_gate_residual_override.to(device=residual.device, dtype=residual.dtype)
        if detach:
            core = core.detach()
            residual = residual.detach()
        return core, residual

    def _layer_gates(self, layer_idx):
        core, residual = self.layer_gate_values(detach=False)
        if core is None or residual is None:
            return None, None
        return core[int(layer_idx)], residual[int(layer_idx)]

    def _reset_bounded_residual_stats(self):
        self._last_bounded_residual_anchor_loss = None
        self._last_bounded_residual_orthogonal_loss = None
        self._last_bounded_residual_norm_loss = None
        self._last_bounded_residual_norm_ratio = None
        self._last_bounded_residual_beta = None

    def _finish_bounded_residual_stats(self, stat_list, beta):
        if stat_list:
            self._last_bounded_residual_anchor_loss = torch.stack(
                [stats["anchor_loss"] for stats in stat_list]
            ).mean()
            self._last_bounded_residual_orthogonal_loss = torch.stack(
                [stats["orthogonal_loss"] for stats in stat_list]
            ).mean()
            self._last_bounded_residual_norm_loss = torch.stack(
                [stats["norm_loss"] for stats in stat_list]
            ).mean()
            self._last_bounded_residual_norm_ratio = torch.stack(
                [stats["norm_ratio"] for stats in stat_list]
            ).mean()
            self._last_bounded_residual_beta = None if beta is None else beta.detach()

    def forward_shared(self, x, use_new=False):
        for pos in self.shared_pos:
            shared_gate, _ = self._layer_gates(pos)
            x = self.blocks[pos](x, use_new=use_new, shared_gate=shared_gate)
        return x

    def prepare_tokens(self, x):
        x = self.patch_embed(x)
        x = torch.cat((self.cls_token.expand(x.shape[0], -1, -1), x), dim=1)
        x = self.pos_drop(x + self.pos_embed)
        return x

    def prepare_tokens_with_router_feature(self, x):
        """Prepare the ViT input and a cheap, stable pre-block route feature.

        The patch projection is already required by the ordinary ViT forward.
        Reusing the mean positional patch token therefore lets a router make a
        decision before block 0 without evaluating another backbone (or any
        residual LoRA).  This is the only point at which a full-depth routed
        residual can be selected while retaining one Transformer trajectory.
        """
        tokens = self.prepare_tokens(x)
        if int(tokens.size(1)) <= 1:
            route_feature = tokens[:, 0, :]
        else:
            route_feature = tokens[:, 1:, :].mean(dim=1)
        return tokens, route_feature

    def routing_split_index(self):
        if not self.specific_pos:
            return len(self.blocks)
        split = min(self.specific_pos)
        # A routed residual suffix may overlap a full-depth shared Core.  The
        # only structural requirement for single-trajectory routing is that no
        # specific LoRA is needed before ``split``; shared LoRAs are legal on
        # either side.  The old 6/6 layout remains the special case in which
        # the shared and specific position sets are disjoint.
        return split

    def supports_prefix_suffix_routing(self):
        return self.routing_split_index() is not None

    def residual_tail_start_index(self):
        if not self.specific_pos:
            return len(self.blocks)
        ordered = sorted(int(pos) for pos in self.specific_pos)
        depth = min(int(self.residual_task_tail_depth), len(ordered))
        return ordered[-depth]

    def supports_last_block_tail_routing(self):
        split = self.routing_split_index()
        tail = self.residual_tail_start_index()
        return split is not None and split < tail < len(self.blocks)

    def forward_prefix_tokens(self, x, use_new=False):
        split = self.routing_split_index()
        if split is None:
            raise RuntimeError("Prefix/suffix routing is unsupported for the current shared/specific layout.")

        x = self.prepare_tokens(x)
        for i in range(split):
            blk = self.blocks[i]
            if i not in self.adapt_pos:
                x = blk(x)
            elif i in self.shared_pos:
                shared_gate, _ = self._layer_gates(i)
                x = blk(x, use_new=use_new, shared_gate=shared_gate)
            else:
                raise RuntimeError("Specific adapters appear inside the shared routing prefix.")
        return x

    def forward_feature_from_prefix_tokens(self, x, task_id, use_new=False):
        self._reset_bounded_residual_stats()
        split = self.routing_split_index()
        if split is None:
            raise RuntimeError("Prefix/suffix routing is unsupported for the current shared/specific layout.")

        block_weight = self._effective_block_weights(task_id)
        use_bounded = self.uses_bounded_residual()
        beta = self.bounded_residual_beta(task_id) if use_bounded else None
        stat_list = []
        for i in range(split, len(self.blocks)):
            blk = self.blocks[i]
            if i not in self.adapt_pos:
                x = blk(x)
            else:
                shared_gate, specific_gate = self._layer_gates(i)
                has_specific = i in self.specific_pos
                blk_weight = block_weight[self.specific_pos.index(i)] if has_specific else None
                if has_specific and use_bounded:
                    x, stats = blk.forward_bounded_residual(
                        x,
                        task_id,
                        blk_weight,
                        beta,
                        use_new,
                        self.bounded_residual_norm_target,
                        self.bounded_residual_norm_eps,
                        shared_gate=shared_gate,
                        specific_gate=specific_gate,
                    )
                    stat_list.append(stats)
                else:
                    x = blk(
                        x,
                        task_id if has_specific else None,
                        blk_weight,
                        use_new,
                        shared_gate=shared_gate,
                        specific_gate=specific_gate if has_specific else None,
                    )

        self._finish_bounded_residual_stats(stat_list, beta)
        x = self.norm(x)
        return x

    def forward_feature_from_prefix_tokens_additive(
        self,
        x,
        adapter_ids,
        task_ids=None,
        normalization="sqrt",
        use_new=False,
    ):
        """Evaluate one suffix containing an additive task-LoRA memory.

        ``adapter_ids`` choose the physical LoRA matrices; ``task_ids`` choose
        the learned per-task block weights.  They are separate so the primitive
        remains well-defined for future route-sharing checkpoints.  No existing
        forward calls this method, so the ordinary ECR-LoRA path is unchanged.
        """
        split = self.routing_split_index()
        if split is None:
            raise RuntimeError(
                "Additive suffix inference requires a shared-prefix/specific-suffix layout."
            )
        adapter_ids = [int(value) for value in adapter_ids]
        if not adapter_ids:
            raise ValueError("at least one residual adapter is required")
        if task_ids is None:
            task_ids = list(adapter_ids)
        task_ids = [int(value) for value in task_ids]
        if len(task_ids) != len(adapter_ids):
            raise ValueError("task_ids and adapter_ids must have equal length")

        normalization = str(normalization).lower().replace("-", "_")
        count = len(adapter_ids)
        if normalization in {"raw", "sum", "none"}:
            coefficient = 1.0
        elif normalization in {"sqrt", "sqrt_mean", "inverse_sqrt"}:
            coefficient = 1.0 / math.sqrt(float(count))
        elif normalization in {"mean", "average"}:
            coefficient = 1.0 / float(count)
        else:
            raise ValueError("normalization must be raw, sqrt, or mean")
        coefficients = x.new_full((count,), float(coefficient))
        task_tensor = torch.tensor(
            task_ids,
            device=self.block_weights[0].device,
            dtype=torch.long,
        )
        all_block_weights = self._effective_block_weights(task_tensor)

        for i in range(split, len(self.blocks)):
            blk = self.blocks[i]
            if i not in self.adapt_pos:
                x = blk(x)
                continue
            shared_gate, specific_gate = self._layer_gates(i)
            if i in self.specific_pos:
                specific_index = self.specific_pos.index(i)
                x = blk.forward_additive_specific(
                    x,
                    adapter_ids=adapter_ids,
                    block_weights=all_block_weights[:, specific_index, :],
                    coefficients=coefficients,
                    use_new=use_new,
                    shared_gate=shared_gate,
                    specific_gate=specific_gate,
                )
            else:
                x = blk(
                    x,
                    use_new=use_new,
                    shared_gate=shared_gate,
                )
        return self.norm(x)

    def forward_feature_from_prefix_tokens_routed(
        self,
        x,
        adapter_ids,
        task_ids=None,
        coefficients=None,
        use_new=False,
    ):
        """Evaluate one suffix with a per-sample sparse LoRA mixture.

        ``adapter_ids`` and ``task_ids`` have shape ``[batch, topk]``.  The
        former select physical LoRA matrices and the latter select their
        learned projection/block scales.  Selection is shared by all suffix
        layers, but every sample may select different residual IDs.
        """
        split = self.routing_split_index()
        if split is None:
            raise RuntimeError(
                "Routed suffix inference requires a shared-prefix/specific-suffix layout."
            )
        adapter_ids = torch.as_tensor(
            adapter_ids,
            device=x.device,
            dtype=torch.long,
        )
        if adapter_ids.ndim != 2 or int(adapter_ids.size(0)) != int(x.size(0)):
            raise ValueError("adapter_ids must have shape [batch, topk]")
        if int(adapter_ids.size(1)) <= 0:
            raise ValueError("topk must be positive")
        if task_ids is None:
            task_ids = adapter_ids
        task_ids = torch.as_tensor(
            task_ids,
            device=x.device,
            dtype=torch.long,
        )
        if tuple(task_ids.shape) != tuple(adapter_ids.shape):
            raise ValueError("task_ids must match adapter_ids")
        if coefficients is None:
            coefficients = torch.full_like(
                adapter_ids,
                1.0 / float(adapter_ids.size(1)),
                dtype=x.dtype,
            )
        coefficients = torch.as_tensor(
            coefficients,
            device=x.device,
            dtype=x.dtype,
        )
        if tuple(coefficients.shape) != tuple(adapter_ids.shape):
            raise ValueError("coefficients must match adapter_ids")
        flat_task_ids = task_ids.reshape(-1)
        all_block_weights = self._effective_block_weights(flat_task_ids).reshape(
            int(task_ids.size(0)),
            int(task_ids.size(1)),
            len(self.specific_pos),
            3,
        )

        for i in range(split, len(self.blocks)):
            blk = self.blocks[i]
            if i not in self.adapt_pos:
                x = blk(x)
                continue
            shared_gate, specific_gate = self._layer_gates(i)
            if i in self.specific_pos:
                specific_index = self.specific_pos.index(i)
                x = blk.forward_routed_specific(
                    x,
                    adapter_ids=adapter_ids,
                    block_weights=all_block_weights[:, :, specific_index, :],
                    coefficients=coefficients,
                    use_new=use_new,
                    shared_gate=shared_gate,
                    specific_gate=specific_gate,
                )
            else:
                x = blk(
                    x,
                    use_new=use_new,
                    shared_gate=shared_gate,
                )
        return self.norm(x)

    def forward_feature_from_tokens_routed(
        self,
        x,
        adapter_ids,
        task_ids=None,
        coefficients=None,
        use_new=False,
    ):
        """Run a full-depth sparse LoRA mixture in one Transformer path.

        Unlike :meth:`forward_feature_from_prefix_tokens_routed`, ``x`` is the
        prepared input to block 0 and the shared/specific positions may
        overlap.  At every adapted block the selected low-rank Q/K/V updates
        are summed before the attention softmax, so Top-K changes only the
        cheap LoRA arithmetic; MHSA and FFN are each evaluated once per layer.
        """
        adapter_ids = torch.as_tensor(
            adapter_ids,
            device=x.device,
            dtype=torch.long,
        )
        if adapter_ids.ndim != 2 or int(adapter_ids.size(0)) != int(x.size(0)):
            raise ValueError("adapter_ids must have shape [batch, topk]")
        if int(adapter_ids.size(1)) <= 0:
            raise ValueError("topk must be positive")
        if task_ids is None:
            task_ids = adapter_ids
        task_ids = torch.as_tensor(
            task_ids,
            device=x.device,
            dtype=torch.long,
        )
        if tuple(task_ids.shape) != tuple(adapter_ids.shape):
            raise ValueError("task_ids must match adapter_ids")
        if coefficients is None:
            coefficients = torch.full_like(
                adapter_ids,
                1.0 / float(adapter_ids.size(1)),
                dtype=x.dtype,
            )
        coefficients = torch.as_tensor(
            coefficients,
            device=x.device,
            dtype=x.dtype,
        )
        if tuple(coefficients.shape) != tuple(adapter_ids.shape):
            raise ValueError("coefficients must match adapter_ids")

        flat_task_ids = task_ids.reshape(-1)
        all_block_weights = self._effective_block_weights(flat_task_ids).reshape(
            int(task_ids.size(0)),
            int(task_ids.size(1)),
            len(self.specific_pos),
            3,
        )
        for i, blk in enumerate(self.blocks):
            if i not in self.adapt_pos:
                x = blk(x)
                continue
            shared_gate, specific_gate = self._layer_gates(i)
            if i in self.specific_pos:
                specific_index = self.specific_pos.index(i)
                x = blk.forward_routed_specific(
                    x,
                    adapter_ids=adapter_ids,
                    block_weights=all_block_weights[:, :, specific_index, :],
                    coefficients=coefficients,
                    use_new=use_new,
                    shared_gate=shared_gate,
                    specific_gate=specific_gate,
                )
            else:
                x = blk(
                    x,
                    use_new=use_new,
                    shared_gate=shared_gate,
                )
        return self.norm(x)

    def forward_feature_from_prefix_tokens_with_adapter(self, x, task_id, adapter_id, use_new=False):
        self._reset_bounded_residual_stats()
        split = self.routing_split_index()
        if split is None:
            raise RuntimeError("Prefix/suffix routing is unsupported for the current shared/specific layout.")

        block_weight = self._effective_block_weights(task_id)
        use_bounded = self.uses_bounded_residual()
        beta = self.bounded_residual_beta(task_id) if use_bounded else None
        stat_list = []
        for i in range(split, len(self.blocks)):
            blk = self.blocks[i]
            if i not in self.adapt_pos:
                x = blk(x)
            else:
                shared_gate, specific_gate = self._layer_gates(i)
                has_specific = i in self.specific_pos
                blk_weight = block_weight[self.specific_pos.index(i)] if has_specific else None
                if has_specific and use_bounded:
                    x, stats = blk.forward_bounded_residual(
                        x,
                        adapter_id,
                        blk_weight,
                        beta,
                        use_new,
                        self.bounded_residual_norm_target,
                        self.bounded_residual_norm_eps,
                        shared_gate=shared_gate,
                        specific_gate=specific_gate,
                    )
                    stat_list.append(stats)
                else:
                    x = blk(
                        x,
                        adapter_id if has_specific else None,
                        blk_weight,
                        use_new,
                        shared_gate=shared_gate,
                        specific_gate=specific_gate if has_specific else None,
                    )

        self._finish_bounded_residual_stats(stat_list, beta)
        x = self.norm(x)
        return x

    def _forward_residual_range_with_adapter(
        self,
        x,
        start,
        end,
        task_id,
        adapter_id,
        use_new=False,
        normalize=False,
    ):
        self._reset_bounded_residual_stats()
        block_weight = self._effective_block_weights(task_id)
        use_bounded = self.uses_bounded_residual()
        beta = self.bounded_residual_beta(task_id) if use_bounded else None
        stat_list = []
        for i in range(int(start), int(end)):
            blk = self.blocks[i]
            if i not in self.adapt_pos:
                x = blk(x)
                continue
            shared_gate, specific_gate = self._layer_gates(i)
            has_specific = i in self.specific_pos
            if has_specific:
                specific_index = self.specific_pos.index(i)
                blk_weight = (
                    block_weight[:, specific_index, :]
                    if block_weight.dim() == 3
                    else block_weight[specific_index]
                )
            else:
                blk_weight = None
            if has_specific and use_bounded:
                x, stats = blk.forward_bounded_residual(
                    x,
                    adapter_id,
                    blk_weight,
                    beta,
                    use_new,
                    self.bounded_residual_norm_target,
                    self.bounded_residual_norm_eps,
                    shared_gate=shared_gate,
                    specific_gate=specific_gate,
                )
                stat_list.append(stats)
            else:
                x = blk(
                    x,
                    adapter_id if has_specific else None,
                    blk_weight,
                    use_new,
                    shared_gate=shared_gate,
                    specific_gate=specific_gate if has_specific else None,
                )
        self._finish_bounded_residual_stats(stat_list, beta)
        return self.norm(x) if normalize else x

    def forward_residual_trunk_from_prefix_tokens_with_adapter(
        self,
        x,
        task_id,
        adapter_id,
        use_new=False,
    ):
        if not self.supports_last_block_tail_routing():
            raise RuntimeError("Last-block tail routing is unsupported for this layout.")
        return self._forward_residual_range_with_adapter(
            x,
            self.routing_split_index(),
            self.residual_tail_start_index(),
            task_id,
            adapter_id,
            use_new=use_new,
            normalize=False,
        )

    def forward_residual_tail_from_tokens_with_adapter(
        self,
        x,
        task_id,
        adapter_id,
        use_new=False,
    ):
        if not self.supports_last_block_tail_routing():
            raise RuntimeError("Last-block tail routing is unsupported for this layout.")
        return self._forward_residual_range_with_adapter(
            x,
            self.residual_tail_start_index(),
            len(self.blocks),
            task_id,
            adapter_id,
            use_new=use_new,
            normalize=True,
        )

    def forward_feature(self, x, task_id, use_new=False):
        block_weight = self._effective_block_weights(task_id)
        use_bounded = self.uses_bounded_residual()
        beta = self.bounded_residual_beta(task_id) if use_bounded else None
        stat_list = []
        for i, blk in enumerate(self.blocks):
            if i not in self.adapt_pos:
                x = blk(x)
            else:
                shared_gate, specific_gate = self._layer_gates(i)
                has_specific = i in self.specific_pos
                blk_weight = block_weight[self.specific_pos.index(i)] if has_specific else None
                if has_specific and use_bounded:
                    x, stats = blk.forward_bounded_residual(
                        x,
                        task_id,
                        blk_weight,
                        beta,
                        use_new,
                        self.bounded_residual_norm_target,
                        self.bounded_residual_norm_eps,
                        shared_gate=shared_gate,
                        specific_gate=specific_gate,
                    )
                    stat_list.append(stats)
                else:
                    x = blk(
                        x,
                        task_id if has_specific else None,
                        blk_weight,
                        use_new,
                        shared_gate=shared_gate,
                        specific_gate=specific_gate if has_specific else None,
                    )
        self._finish_bounded_residual_stats(stat_list, beta)
        return x

    def forward_feature_with_adapter(self, x, task_id, adapter_id, use_new=False):
        block_weight = self._effective_block_weights(task_id)
        use_bounded = self.uses_bounded_residual()
        beta = self.bounded_residual_beta(task_id) if use_bounded else None
        stat_list = []
        for i, blk in enumerate(self.blocks):
            if i not in self.adapt_pos:
                x = blk(x)
            else:
                shared_gate, specific_gate = self._layer_gates(i)
                has_specific = i in self.specific_pos
                blk_weight = block_weight[self.specific_pos.index(i)] if has_specific else None
                if has_specific and use_bounded:
                    x, stats = blk.forward_bounded_residual(
                        x,
                        adapter_id,
                        blk_weight,
                        beta,
                        use_new,
                        self.bounded_residual_norm_target,
                        self.bounded_residual_norm_eps,
                        shared_gate=shared_gate,
                        specific_gate=specific_gate,
                    )
                    stat_list.append(stats)
                else:
                    x = blk(
                        x,
                        adapter_id if has_specific else None,
                        blk_weight,
                        use_new,
                        shared_gate=shared_gate,
                        specific_gate=specific_gate if has_specific else None,
                    )
        self._finish_bounded_residual_stats(stat_list, beta)
        return x

    def forward_features(self, x, task_id=None, shared=False, use_new=False):
        self._reset_bounded_residual_stats()
        x = self.prepare_tokens(x)

        if shared:
            x = self.forward_shared(x, use_new=use_new)
        else:
            x = self.forward_feature(x, task_id, use_new=use_new)

        x = self.norm(x)
        return x

    def forward_features_with_adapter(self, x, task_id, adapter_id, use_new=False):
        self._reset_bounded_residual_stats()
        x = self.prepare_tokens(x)
        x = self.forward_feature_with_adapter(x, task_id=task_id, adapter_id=adapter_id, use_new=use_new)
        x = self.norm(x)
        return x

    def forward(self, x, task_id=None, shared=False, use_new=False):
        x = self.forward_features(x, task_id=task_id, shared=shared, use_new=use_new)
        return x


def _create_vision_transformer(variant, pretrained=False, **kwargs):
    if kwargs.get("features_only", None):
        raise RuntimeError("features_only not implemented for Vision Transformer models.")

    pretrained_cfg = resolve_pretrained_cfg(variant)
    default_num_classes = pretrained_cfg["num_classes"]
    num_classes = kwargs.get("num_classes", default_num_classes)
    repr_size = kwargs.pop("representation_size", None)
    if repr_size is not None and num_classes != default_num_classes:
        repr_size = None

    model = build_model_with_cfg(
        VisionTransformer,
        variant,
        pretrained,
        pretrained_cfg=pretrained_cfg,
        pretrained_strict=False,
        representation_size=repr_size,
        pretrained_filter_fn=checkpoint_filter_fn,
        pretrained_custom_load="npz" in pretrained_cfg["url"],
        **kwargs,
    )
    return model
