"""Fixed-memory activation protection for cumulative residual LoRAs."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def project_rows_to_complement(rows, basis, restore_norm=False, eps=1.0e-8):
    """Project row vectors away from an orthonormal historical row basis."""
    if rows.ndim != 2 or basis.ndim != 2:
        raise ValueError("rows and basis must be matrices")
    if rows.size(1) != basis.size(1):
        raise ValueError("rows and basis must share the feature dimension")
    if basis.size(0) == 0:
        return rows.clone()
    basis = basis.to(device=rows.device, dtype=rows.dtype)
    original_norm = rows.norm(dim=1, keepdim=True)
    projected = rows - (rows @ basis.t()) @ basis
    if restore_norm:
        projected_norm = projected.norm(dim=1, keepdim=True)
        projected = torch.where(
            projected_norm > float(eps),
            projected * (original_norm / projected_norm.clamp_min(float(eps))),
            projected,
        )
    return projected


@torch.no_grad()
def update_fixed_rank_activation_sketch(
    old_basis,
    old_energy,
    observations,
    rank,
    seed,
    oversample=8,
):
    """Merge normalized activation rows into a fixed-rank covariance sketch.

    ``old_energy`` stores covariance eigenvalues corresponding to the rows of
    ``old_basis``.  The update reconstructs their weighted sketch rows, appends
    the current normalized observations, and keeps the leading right singular
    vectors.  RNG state is restored so the boundary sketch cannot perturb the
    next task's training/data-order randomness.
    """
    if old_basis.ndim != 2 or old_energy.ndim != 1 or observations.ndim != 2:
        raise ValueError("activation sketch inputs have invalid ranks")
    if old_basis.size(0) != old_energy.numel():
        raise ValueError("basis rows and energy values must align")
    if old_basis.size(1) != observations.size(1):
        raise ValueError("historical and current activation dimensions differ")
    rank = int(rank)
    if rank <= 0:
        raise ValueError("rank must be positive")
    observations = F.normalize(observations.float(), p=2, dim=1)
    old_basis = old_basis.float()
    old_energy = old_energy.float().clamp_min(0.0)
    parts = []
    if old_basis.size(0) > 0:
        parts.append(old_basis * old_energy.sqrt().unsqueeze(1))
    if observations.size(0) > 0:
        parts.append(observations)
    if not parts:
        return old_basis.new_empty((0, old_basis.size(1))), old_energy.new_empty(0)
    matrix = torch.cat(parts, dim=0)
    active = min(rank, int(matrix.size(0)), int(matrix.size(1)))
    if active <= 0:
        return old_basis.new_empty((0, old_basis.size(1))), old_energy.new_empty(0)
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
    basis = vectors[:, :active].t().contiguous()
    energy = singular[:active].square().contiguous()
    return basis, energy


def relative_overlap(rows, basis, eps=1.0e-8):
    if basis.numel() == 0:
        return rows.new_zeros(())
    projected = rows @ basis.to(device=rows.device, dtype=rows.dtype).t()
    return projected.square().sum() / rows.square().sum().clamp_min(float(eps))


@torch.no_grad()
def energy_separated_activation_rows(
    observations,
    historical_basis,
    historical_energy,
    rank,
    candidate_rank,
    ridge=0.05,
    seed=0,
    oversample=8,
):
    """Select current-active directions with low historical response.

    Unlike a strict historical-nullspace projection, every returned row is a
    principal direction of the arriving task.  Historical energy is used only
    to rank a wider current-task candidate set.  This prevents choosing a
    mathematically novel direction that is inactive for both current and old
    data, which was the capacity failure mode of nullspace-protected CARM.
    """
    if observations.ndim != 2 or historical_basis.ndim != 2:
        raise ValueError("activation observations and historical basis must be matrices")
    if historical_energy.ndim != 1:
        raise ValueError("historical energy must be a vector")
    if historical_basis.size(0) != historical_energy.numel():
        raise ValueError("historical basis and energy must align")
    if observations.size(1) != historical_basis.size(1):
        raise ValueError("current and historical activation dimensions differ")
    rank = int(rank)
    if rank <= 0:
        raise ValueError("rank must be positive")
    active = min(rank, int(observations.size(0)), int(observations.size(1)))
    if active <= 0:
        raise ValueError("cannot initialize SIER from empty observations")
    candidate_rank = max(active, int(candidate_rank))
    candidate_rank = min(
        candidate_rank,
        int(observations.size(0)),
        int(observations.size(1)),
    )
    q = min(
        candidate_rank + max(0, int(oversample)),
        int(observations.size(0)),
        int(observations.size(1)),
    )
    normalized = F.normalize(observations.float(), p=2, dim=1)

    cpu_state = torch.random.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if normalized.is_cuda else None
    try:
        torch.manual_seed(int(seed))
        if normalized.is_cuda:
            torch.cuda.manual_seed_all(int(seed))
        _, singular, vectors = torch.pca_lowrank(
            normalized,
            q=q,
            center=False,
            niter=2,
        )
    finally:
        torch.random.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)

    candidates = vectors[:, :candidate_rank].t().contiguous()
    current_energy = singular[:candidate_rank].square()
    current_energy = current_energy / current_energy.max().clamp_min(1.0e-12)
    if historical_basis.size(0) == 0:
        historical_response = current_energy.new_zeros(candidate_rank)
    else:
        basis = historical_basis.to(device=candidates.device, dtype=candidates.dtype)
        energy = historical_energy.to(
            device=candidates.device,
            dtype=candidates.dtype,
        ).clamp_min(0.0)
        energy = energy / energy.max().clamp_min(1.0e-12)
        historical_response = (
            (candidates @ basis.t()).square() * energy.unsqueeze(0)
        ).sum(dim=1)

    score = current_energy / (historical_response + float(ridge))
    selected = score.topk(active, largest=True, sorted=True).indices
    rows = candidates.index_select(0, selected).contiguous()
    return rows, {
        "candidate_rank": int(candidate_rank),
        "selected_rank": int(active),
        "current_energy_fraction": float(
            current_energy.index_select(0, selected).sum().item()
            / current_energy.sum().clamp_min(1.0e-12).item()
        ),
        "historical_response_mean": float(
            historical_response.index_select(0, selected).mean().item()
        ),
        "score_mean": float(score.index_select(0, selected).mean().item()),
    }
