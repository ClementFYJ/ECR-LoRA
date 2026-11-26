"""Analytic spectral utilities for the opt-in unified GE-SIER host.

This module has no dependency on ECR's Core/Residual implementation.  It
contains only the low-rank update primitive and the closed-form row-space
initializers needed by the unified additive-adapter feasibility study.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.carm_activation_protection import (
    energy_separated_activation_rows,
    update_fixed_rank_activation_sketch,
)
from models.restricted_ge_sier import (
    current_pca_candidates,
    principal_angles_degrees,
    restricted_ge_sier_rows,
)


def _orthonormal_rows(rows, rank, eps=1.0e-8):
    if rows.ndim != 2:
        raise ValueError("rows must be a matrix")
    rank = int(rank)
    if rank <= 0 or rank > min(rows.shape):
        raise ValueError("rank is incompatible with the row matrix")
    basis, diagonal = torch.linalg.qr(rows.transpose(0, 1), mode="reduced")
    if int((diagonal.diagonal().abs() > float(eps)).sum().item()) < rank:
        raise ValueError("rows do not span the requested rank")
    return basis[:, :rank].transpose(0, 1).contiguous()


@torch.no_grad()
def deterministic_random_rows(dim, rank, seed, device=None):
    """Return RNG-isolated orthonormal rows for matched random controls."""
    dim, rank = int(dim), int(rank)
    if not 0 < rank <= dim:
        raise ValueError("random row rank must lie in [1, dim]")
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    rows = torch.randn(rank, dim, generator=generator, dtype=torch.float32)
    rows = _orthonormal_rows(rows, rank)
    return rows if device is None else rows.to(device)


@torch.no_grad()
def hard_orthogonal_rows(
    observations,
    historical_basis,
    rank,
    candidate_rank=40,
    seed=0,
):
    """Current-active rows projected strictly outside historical occupancy.

    This is the matched GPM/InfLoRA-style control.  Unlike GE-SIER, active
    historical directions are removed rather than softly down-weighted.
    """
    rank = int(rank)
    candidates, _ = current_pca_candidates(
        observations,
        candidate_rank=max(rank, int(candidate_rank)),
        seed=int(seed),
    )
    basis = historical_basis.to(candidates).float()
    if basis.numel() > 0:
        candidates = candidates - (candidates @ basis.transpose(0, 1)) @ basis
    try:
        return _orthonormal_rows(candidates, rank)
    except ValueError:
        # A deterministic completion keeps the control executable after the
        # historical sketch approaches full rank.  The completion is also
        # projected, so it never silently reuses protected directions.
        random_rows = deterministic_random_rows(
            observations.size(1),
            min(observations.size(1), rank + max(rank, 8)),
            seed=int(seed) + 7919,
            device=observations.device,
        )
        if basis.numel() > 0:
            random_rows = random_rows - (
                random_rows @ basis.transpose(0, 1)
            ) @ basis
        return _orthonormal_rows(torch.cat((candidates, random_rows), dim=0), rank)


@torch.no_grad()
def initialize_spectral_rows(
    mode,
    observations,
    historical_basis,
    historical_energy,
    rank,
    candidate_rank=40,
    ridge=0.05,
    seed=0,
    row_norm=1.0,
):
    """Create a matched LoRA-A row space for one unified-adapter layer."""
    mode = str(mode).lower().replace("-", "_")
    rank = int(rank)
    if observations.ndim != 2 or int(observations.size(0)) == 0:
        raise ValueError("spectral initialization needs non-empty observations")
    if mode in {"naive", "random", "random_freezea", "freezea"}:
        rows = deterministic_random_rows(
            observations.size(1), rank, seed=seed, device=observations.device
        )
        stats = {"mode": mode, "selected_rank": rank}
    elif mode in {"current_pca", "pca"}:
        rows, energy = current_pca_candidates(
            observations, candidate_rank=rank, seed=seed
        )
        stats = {
            "mode": mode,
            "selected_rank": int(rows.size(0)),
            "current_energy": energy.detach().cpu(),
        }
    elif mode in {"hardorth", "hard_orthogonal"}:
        rows = hard_orthogonal_rows(
            observations,
            historical_basis,
            rank=rank,
            candidate_rank=candidate_rank,
            seed=seed,
        )
        stats = {"mode": mode, "selected_rank": int(rows.size(0))}
    elif mode in {"current_sier", "sier"}:
        rows, stats = energy_separated_activation_rows(
            observations,
            historical_basis,
            historical_energy,
            rank=rank,
            candidate_rank=max(rank, int(candidate_rank)),
            ridge=float(ridge),
            seed=int(seed),
        )
        stats["mode"] = mode
    elif mode in {
        "restricted_ge",
        "ge_sier",
        "restricted_ge_sier",
        "activation_ge",
        "functional_risk_ge",
        "functional_utility_risk_ge",
    }:
        rows, stats = restricted_ge_sier_rows(
            observations,
            historical_basis,
            historical_energy,
            rank=rank,
            candidate_rank=max(rank, int(candidate_rank)),
            ridge=float(ridge),
            seed=int(seed),
        )
        stats["mode"] = mode
    else:
        raise ValueError("unsupported unified GE-SIER initialization mode: {}".format(mode))
    rows = _orthonormal_rows(rows.float(), rank) * float(row_norm)
    return rows, stats


def historical_response_proxy(lora_B, lora_A, basis, energy):
    """Evaluate Tr(B A Sigma_H A^T B^T) from a covariance eigensketch."""
    if lora_B.ndim != 2 or lora_A.ndim != 2:
        raise ValueError("LoRA factors must be matrices")
    if lora_B.size(1) != lora_A.size(0):
        raise ValueError("LoRA factor ranks do not agree")
    if basis.ndim != 2 or energy.ndim != 1:
        raise ValueError("historical sketch has invalid shape")
    if basis.size(0) != energy.numel() or basis.size(1) != lora_A.size(1):
        raise ValueError("historical sketch is incompatible with LoRA-A")
    if basis.size(0) == 0:
        return lora_B.new_zeros(())
    projected = lora_A.float() @ basis.to(lora_A).float().transpose(0, 1)
    response = lora_B.float() @ projected
    weights = energy.to(response).float().clamp_min(0.0)
    return (response.square() * weights.view(1, -1)).sum()


def generalized_risk_objective(
    rows,
    current_observations,
    historical_basis,
    historical_energy,
    ridge=0.05,
):
    """Restricted-GE trace objective used by the Core-only fidelity audit."""
    if rows.ndim != 2 or current_observations.ndim != 2:
        raise ValueError("rows and current observations must be matrices")
    rows = _orthonormal_rows(rows.float(), int(rows.size(0)))
    current = F.normalize(current_observations.float(), p=2, dim=1)
    numerator = (current @ rows.transpose(0, 1)).square().sum()
    if historical_basis.size(0) == 0:
        historical = numerator.new_zeros(())
    else:
        energy = historical_energy.float().clamp_min(0.0)
        energy = energy / energy.max().clamp_min(1.0e-12)
        overlap = rows @ historical_basis.float().transpose(0, 1)
        historical = (overlap.square() * energy.unsqueeze(0)).sum()
    denominator = historical + float(ridge) * rows.square().sum()
    return numerator / denominator.clamp_min(1.0e-12)


def core_only_objective_audit(
    core_rows,
    layerwise_rows,
    current_observations,
    historical_bases,
    historical_energies,
    ridge=0.05,
):
    """Compare one shared-interface basis with layerwise GE optima."""
    if not (
        len(layerwise_rows)
        == len(current_observations)
        == len(historical_bases)
        == len(historical_energies)
    ):
        raise ValueError("Core-only audit inputs must align by suffix layer")
    records = []
    for layer, (optimal, current, basis, energy) in enumerate(
        zip(layerwise_rows, current_observations, historical_bases, historical_energies)
    ):
        core_value = generalized_risk_objective(
            core_rows, current, basis, energy, ridge=ridge
        )
        optimal_value = generalized_risk_objective(
            optimal, current, basis, energy, ridge=ridge
        )
        angles = principal_angles_degrees(core_rows, optimal)
        records.append(
            {
                "layer": int(layer),
                "retention": float((core_value / optimal_value.clamp_min(1.0e-12)).item()),
                "mean_angle_degrees": float(angles.mean().item()),
                "max_angle_degrees": float(angles.max().item()),
            }
        )
    return records


@torch.no_grad()
def update_fixed_rank_moment_sketch(
    old_basis,
    old_energy,
    observations,
    rank,
    seed,
    oversample=8,
):
    """Merge arbitrary weighted rows into a fixed-rank second-moment sketch.

    Unlike the activation sketch used by SIER, this routine deliberately does
    not normalize individual rows.  Functional-risk rows already contain the
    factor ``sqrt(loss_sensitivity)``; row normalization would erase the new
    metric and silently reduce it back to raw activation occupancy.
    """
    if old_basis.ndim != 2 or old_energy.ndim != 1 or observations.ndim != 2:
        raise ValueError("moment sketch inputs have invalid ranks")
    if old_basis.size(0) != old_energy.numel():
        raise ValueError("moment sketch basis and energy must align")
    if old_basis.size(1) != observations.size(1):
        raise ValueError("moment sketch dimensions differ")
    rank = int(rank)
    if rank <= 0:
        raise ValueError("moment sketch rank must be positive")
    parts = []
    if old_basis.size(0) > 0:
        parts.append(old_basis.float() * old_energy.float().clamp_min(0.0).sqrt().unsqueeze(1))
    if observations.size(0) > 0:
        parts.append(observations.float())
    if not parts:
        return old_basis.new_empty((0, old_basis.size(1))), old_energy.new_empty(0)
    matrix = torch.cat(parts, dim=0)
    active = min(rank, int(matrix.size(0)), int(matrix.size(1)))
    q = min(active + max(0, int(oversample)), int(matrix.size(0)), int(matrix.size(1)))
    cpu_state = torch.random.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if matrix.is_cuda else None
    try:
        torch.manual_seed(int(seed))
        if matrix.is_cuda:
            torch.cuda.manual_seed_all(int(seed))
        _, singular, vectors = torch.pca_lowrank(
            matrix,
            q=q,
            center=False,
            niter=2,
        )
    finally:
        torch.random.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)
    return (
        vectors[:, :active].transpose(0, 1).contiguous(),
        singular[:active].square().contiguous(),
    )


def functional_risk_rows(tokens, gradients, mode="cls_mean", eps=1.0e-12):
    """Encode E[||g||^2 h h^T] as ordinary second-moment rows.

    Every output row is ``sqrt(sensitivity) * h``.  Consequently the sum of
    outer products of the returned rows is exactly the selected token-level
    approximation to the functional-risk metric.
    """
    if tokens.ndim != 3 or gradients.ndim != 3 or tokens.shape != gradients.shape:
        raise ValueError("tokens and gradients must have equal [B,N,D] shape")
    mode = str(mode).lower().replace("-", "_")
    tokens, gradients = tokens.float(), gradients.float()
    if mode == "cls":
        sensitivity = gradients[:, 0, :].square().sum(dim=-1).clamp_min(float(eps))
        return tokens[:, 0, :] * sensitivity.sqrt().unsqueeze(1)
    if mode == "cls_mean":
        cls_sensitivity = gradients[:, 0, :].square().sum(dim=-1).clamp_min(float(eps))
        cls_rows = tokens[:, 0, :] * cls_sensitivity.sqrt().unsqueeze(1)
        if tokens.size(1) <= 1:
            return cls_rows
        patch_mean = tokens[:, 1:, :].mean(dim=1)
        # The patch summary is one interface vector.  Its sensitivity uses the
        # complete patch-gradient energy rather than an unweighted mean.
        patch_sensitivity = gradients[:, 1:, :].square().sum(dim=(1, 2)).clamp_min(float(eps))
        patch_rows = patch_mean * patch_sensitivity.sqrt().unsqueeze(1)
        return torch.cat((cls_rows, patch_rows), dim=0)
    if mode == "all":
        sensitivity = gradients.square().sum(dim=-1).clamp_min(float(eps))
        return (tokens * sensitivity.sqrt().unsqueeze(-1)).reshape(-1, tokens.size(-1))
    raise ValueError("functional-risk token mode must be cls, cls_mean, or all")


def activation_metric_rows(tokens, mode="cls_mean"):
    """Return the unweighted activation rows used by the matched baseline."""
    if tokens.ndim != 3:
        raise ValueError("tokens must have [B,N,D] shape")
    mode = str(mode).lower().replace("-", "_")
    tokens = tokens.float()
    if mode == "cls":
        return tokens[:, 0, :]
    if mode == "cls_mean":
        patch_mean = (
            tokens[:, 1:, :].mean(dim=1)
            if tokens.size(1) > 1
            else tokens[:, 0, :]
        )
        return torch.cat((tokens[:, 0, :], patch_mean), dim=0)
    if mode == "all":
        return tokens.reshape(-1, tokens.size(-1))
    raise ValueError("activation metric token mode must be cls, cls_mean, or all")


def gradient_metric_rows(gradients, mode="cls_mean"):
    """Return raw gradient rows for the matched hard-isolation control."""
    if gradients.ndim != 3:
        raise ValueError("gradients must have [B,N,D] shape")
    mode = str(mode).lower().replace("-", "_")
    gradients = gradients.float()
    if mode == "cls":
        return gradients[:, 0, :]
    if mode == "cls_mean":
        patch_mean = (
            gradients[:, 1:, :].mean(dim=1)
            if gradients.size(1) > 1
            else gradients[:, 0, :]
        )
        return torch.cat((gradients[:, 0, :], patch_mean), dim=0)
    if mode == "all":
        return gradients.reshape(-1, gradients.size(-1))
    raise ValueError("gradient metric token mode must be cls, cls_mean, or all")


class UnifiedAdditiveLoRA(nn.Module):
    """One temporary low-rank delta merged into one persistent dense function.

    ``cumulative_weight`` is the only deployed adaptation state.  ``current_A``
    and ``current_B`` are a temporary training factorization and are zeroed
    after an exact task-boundary merge.  Existing ECR modules are untouched.
    """

    def __init__(self, dim=768, rank=10, scale=1.0, keep_cumulative=True):
        super().__init__()
        self.dim, self.rank = int(dim), int(rank)
        self.scale = float(scale)
        if self.dim <= 0 or not 0 < self.rank <= self.dim:
            raise ValueError("invalid unified LoRA dimensions")
        self.current_A = nn.Parameter(torch.empty(self.rank, self.dim))
        self.current_B = nn.Parameter(torch.zeros(self.dim, self.rank))
        self.register_buffer(
            "cumulative_weight",
            torch.zeros(self.dim, self.dim) if bool(keep_cumulative) else None,
        )
        self.register_buffer("current_active", torch.zeros((), dtype=torch.uint8))
        self.register_buffer("current_train_A", torch.zeros((), dtype=torch.uint8))
        rows = deterministic_random_rows(self.dim, self.rank, seed=0)
        self.current_A.data.copy_(rows)
        self.current_A.requires_grad_(False)
        self.current_B.requires_grad_(False)

    @torch.no_grad()
    def begin_task(self, rows, train_A=False):
        rows = torch.as_tensor(rows, device=self.current_A.device, dtype=self.current_A.dtype)
        if tuple(rows.shape) != tuple(self.current_A.shape):
            raise ValueError("unified LoRA-A initialization shape mismatch")
        self.current_A.copy_(rows)
        self.current_B.zero_()
        self.current_active.fill_(1)
        self.current_train_A.fill_(int(bool(train_A)))
        self.current_A.requires_grad_(bool(train_A))
        self.current_B.requires_grad_(True)

    def delta(self, inputs, include_current=True):
        update = torch.zeros_like(inputs)
        if self.cumulative_weight is not None:
            update = F.linear(inputs, self.cumulative_weight) * self.scale
        if include_current and bool(self.current_active.item()):
            update = update + F.linear(
                F.linear(inputs, self.current_A), self.current_B
            ) * self.scale
        return update

    def forward(self, inputs):
        return self.delta(inputs, include_current=True)

    @torch.no_grad()
    def current_dense_delta(self):
        if not bool(self.current_active.item()):
            return self.current_A.new_zeros((self.dim, self.dim)).float()
        return self.current_B.float() @ self.current_A.float()

    @torch.no_grad()
    def commit_current(self):
        if self.cumulative_weight is None:
            raise RuntimeError("this adapter is configured for direct base-weight merge")
        delta = self.current_dense_delta().to(self.cumulative_weight)
        norm = float(delta.float().norm().item())
        self.cumulative_weight.add_(delta)
        self.current_B.zero_()
        self.current_active.zero_()
        self.current_train_A.zero_()
        self.current_A.requires_grad_(False)
        self.current_B.requires_grad_(False)
        return {"delta_norm": norm, "cumulative_norm": float(self.cumulative_weight.float().norm().item())}

    @torch.no_grad()
    def commit_into_(self, target_weight):
        """Merge the active delta exactly into a dense base projection."""
        if target_weight.ndim != 2 or tuple(target_weight.shape) != (self.dim, self.dim):
            raise ValueError("dense merge target has incompatible shape")
        delta = self.current_dense_delta().to(target_weight) * self.scale
        norm = float(delta.float().norm().item())
        target_weight.add_(delta)
        self.current_B.zero_()
        self.current_active.zero_()
        self.current_train_A.zero_()
        self.current_A.requires_grad_(False)
        self.current_B.requires_grad_(False)
        return {"delta_norm": norm, "target_norm": float(target_weight.float().norm().item())}

    def freeze_except_current(self):
        self.current_A.requires_grad_(
            bool(self.current_active.item()) and bool(self.current_train_A.item())
        )
        self.current_B.requires_grad_(bool(self.current_active.item()))


@torch.no_grad()
def update_layerwise_history_sketch(
    basis_state,
    energy_state,
    size_state,
    observations,
    rank,
    seed,
):
    """Update a fixed-memory eigensketch for every Transformer layer."""
    if basis_state.ndim != 3 or energy_state.ndim != 2 or size_state.ndim != 1:
        raise ValueError("layerwise sketch buffers have invalid shape")
    if len(observations) != int(basis_state.size(0)):
        raise ValueError("one observation matrix is required per layer")
    records = []
    for layer, values in enumerate(observations):
        active = int(size_state[layer].item())
        basis, energy = update_fixed_rank_activation_sketch(
            basis_state[layer, :active],
            energy_state[layer, :active],
            values.to(basis_state.device),
            rank=int(rank),
            seed=int(seed) + 97 * int(layer),
        )
        count = int(basis.size(0))
        basis_state[layer].zero_()
        energy_state[layer].zero_()
        basis_state[layer, :count].copy_(basis.to(basis_state))
        energy_state[layer, :count].copy_(energy.to(energy_state))
        size_state[layer] = count
        records.append({"layer": int(layer), "rank": count, "energy": float(energy.sum().item())})
    return records


@torch.no_grad()
def update_layerwise_moment_sketch(
    basis_state,
    energy_state,
    size_state,
    observations,
    rank,
    seed,
):
    """Fixed-memory update for functional-risk or gradient moment rows."""
    if basis_state.ndim != 3 or energy_state.ndim != 2 or size_state.ndim != 1:
        raise ValueError("layerwise moment buffers have invalid shape")
    if len(observations) != int(basis_state.size(0)):
        raise ValueError("one moment matrix is required per layer")
    records = []
    for layer, values in enumerate(observations):
        active = int(size_state[layer].item())
        basis, energy = update_fixed_rank_moment_sketch(
            basis_state[layer, :active],
            energy_state[layer, :active],
            values.to(basis_state.device),
            rank=int(rank),
            seed=int(seed) + 97 * int(layer),
        )
        count = int(basis.size(0))
        basis_state[layer].zero_()
        energy_state[layer].zero_()
        basis_state[layer, :count].copy_(basis.to(basis_state))
        energy_state[layer, :count].copy_(energy.to(energy_state))
        size_state[layer] = count
        records.append({"layer": int(layer), "rank": count, "energy": float(energy.sum().item())})
    return records
