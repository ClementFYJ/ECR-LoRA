"""Restricted generalized-eigen diagnostics for spectral expert birth.

This module is deliberately independent of the training path.  It supports the
P0.5 theory audit without changing the already running Current-SIER jobs.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _validate_inputs(observations, historical_basis, historical_energy):
    if observations.ndim != 2 or historical_basis.ndim != 2:
        raise ValueError("observations and historical_basis must be matrices")
    if historical_energy.ndim != 1:
        raise ValueError("historical_energy must be a vector")
    if historical_basis.size(0) != historical_energy.numel():
        raise ValueError("historical basis and energy must align")
    if observations.size(1) != historical_basis.size(1):
        raise ValueError("current and historical feature dimensions differ")
    if observations.size(0) == 0:
        raise ValueError("observations cannot be empty")


def _orthonormal_row_span(rows):
    if rows.ndim != 2:
        raise ValueError("rows must be a matrix")
    basis, _ = torch.linalg.qr(rows.transpose(0, 1), mode="reduced")
    return basis.transpose(0, 1).contiguous()


@torch.no_grad()
def current_pca_candidates(
    observations,
    candidate_rank,
    seed=0,
    oversample=8,
):
    """Return deterministic top-q current activation directions and energy."""
    if observations.ndim != 2 or observations.size(0) == 0:
        raise ValueError("observations must be a non-empty matrix")
    normalized = F.normalize(observations.float(), p=2, dim=1)
    candidate_rank = min(
        max(1, int(candidate_rank)),
        int(normalized.size(0)),
        int(normalized.size(1)),
    )
    q = min(
        candidate_rank + max(0, int(oversample)),
        int(normalized.size(0)),
        int(normalized.size(1)),
    )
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
    rows = vectors[:, :candidate_rank].transpose(0, 1).contiguous()
    energy = singular[:candidate_rank].square().contiguous()
    return rows, energy


@torch.no_grad()
def restricted_ge_sier_rows(
    observations,
    historical_basis,
    historical_energy,
    rank,
    candidate_rank=40,
    ridge=0.05,
    seed=0,
    oversample=8,
):
    """Solve the restricted GE-SIER problem in the current PCA subspace.

    Let ``C`` be the q-row current PCA basis.  We solve

        diag(current_energy) a = gamma H a,

    where ``H`` is the historical covariance sketch projected into ``C`` plus
    ``ridge * I``.  The returned rows are an Euclidean-orthonormal basis of the
    same optimal rank-r subspace; this is appropriate for LoRA initialization
    because basis changes inside a fixed low-rank row span are immaterial when
    B is subsequently learned.
    """
    _validate_inputs(observations, historical_basis, historical_energy)
    rank = int(rank)
    if rank <= 0:
        raise ValueError("rank must be positive")
    if float(ridge) <= 0.0:
        raise ValueError("ridge must be positive")
    candidates, current_energy = current_pca_candidates(
        observations,
        candidate_rank=max(rank, int(candidate_rank)),
        seed=seed,
        oversample=oversample,
    )
    q = int(candidates.size(0))
    active = min(rank, q)
    current_energy = current_energy / current_energy.max().clamp_min(1.0e-12)

    if historical_basis.size(0) == 0:
        historical_metric = candidates.new_zeros((q, q))
    else:
        basis = historical_basis.to(candidates).float()
        energy = historical_energy.to(candidates).float().clamp_min(0.0)
        energy = energy / energy.max().clamp_min(1.0e-12)
        overlap = candidates @ basis.transpose(0, 1)
        historical_metric = (overlap * energy.unsqueeze(0)) @ overlap.transpose(0, 1)

    metric = historical_metric.clone()
    metric.diagonal().add_(float(ridge))
    metric = 0.5 * (metric + metric.transpose(0, 1))
    current_metric = torch.diag(current_energy)
    chol = torch.linalg.cholesky(metric)
    left = torch.linalg.solve_triangular(chol, current_metric, upper=False)
    whitened = torch.linalg.solve_triangular(
        chol,
        left.transpose(0, 1),
        upper=False,
    ).transpose(0, 1)
    whitened = 0.5 * (whitened + whitened.transpose(0, 1))
    eigenvalues, whitened_vectors = torch.linalg.eigh(whitened)
    order = eigenvalues.argsort(descending=True)[:active]
    whitened_vectors = whitened_vectors.index_select(1, order)
    coefficients = torch.linalg.solve_triangular(
        chol.transpose(0, 1),
        whitened_vectors,
        upper=True,
    )
    rows = _orthonormal_row_span(coefficients.transpose(0, 1) @ candidates)
    return rows, {
        "candidate_rank": q,
        "selected_rank": active,
        "generalized_eigenvalues": eigenvalues.index_select(0, order).cpu(),
        "generalized_objective": float(
            eigenvalues.index_select(0, order).sum().item()
        ),
        "current_energy": current_energy.cpu(),
        "historical_metric": historical_metric.cpu(),
    }


@torch.no_grad()
def response_metrics(rows, observations, historical_basis, historical_energy):
    """Measure current response and historical-sketch occupancy of a row span."""
    _validate_inputs(observations, historical_basis, historical_energy)
    rows = _orthonormal_row_span(rows.float())
    normalized = F.normalize(observations.float(), p=2, dim=1)
    current = (normalized @ rows.transpose(0, 1)).square().sum(dim=1).mean()
    if historical_basis.size(0) == 0:
        historical = current.new_zeros(())
    else:
        energy = historical_energy.float().clamp_min(0.0)
        energy = energy / energy.max().clamp_min(1.0e-12)
        overlap = rows @ historical_basis.float().transpose(0, 1)
        historical = (overlap.square() * energy.unsqueeze(0)).sum()
    return {
        "current_response": float(current.item()),
        "historical_occupancy": float(historical.item()),
        "response_ratio": float(
            (current / historical.clamp_min(1.0e-12)).item()
        ),
    }


@torch.no_grad()
def principal_angles_degrees(first_rows, second_rows):
    """Principal angles between two row spans, in degrees."""
    first = _orthonormal_row_span(first_rows.float())
    second = _orthonormal_row_span(second_rows.float())
    singular = torch.linalg.svdvals(first @ second.transpose(0, 1))
    singular = singular.clamp(0.0, 1.0)
    return torch.rad2deg(torch.acos(singular))

