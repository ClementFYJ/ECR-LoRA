"""Causal multi-component descriptors for forward-compatible retrieval.

The helpers in this module are deliberately independent from ECR-LoRA's
training graph.  They summarize only the currently visible class descriptors
and move previously retained diagonal mixtures with a shared transport fitted
from paired pre/post-Core-merge descriptors.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


@torch.no_grad()
def balanced_sinkhorn_mixture(
    features,
    component_count,
    *,
    epsilon=0.05,
    outer_iterations=8,
    sinkhorn_iterations=40,
):
    """Fit a balanced entropic-OT mixture to one currently visible class.

    Every component receives the same target mass.  This prevents a few dense
    modes from swallowing small semantic modes, which is the failure mode we
    want to contrast with ordinary Lloyd compression.  The returned state is
    sufficient statistics only; no input descriptor is retained.
    """
    features = F.normalize(torch.as_tensor(features).float(), dim=1)
    if features.ndim != 2 or int(features.size(0)) <= 0:
        raise ValueError("features must be a non-empty matrix")
    components = min(int(component_count), int(features.size(0)))
    if components <= 0:
        raise ValueError("component_count must be positive")
    if float(epsilon) <= 0.0:
        raise ValueError("epsilon must be positive")

    # Deterministic farthest-point initialization avoids consuming the global
    # training RNG and gives the sidecar no path to alter ECR optimization.
    class_direction = F.normalize(features.mean(dim=0, keepdim=True), dim=1)
    first = (features @ class_direction.t()).squeeze(1).argmax()
    indices = [int(first.item())]
    closest_cost = 1.0 - features @ features[first]
    for _ in range(1, components):
        index = int(closest_cost.argmax().item())
        indices.append(index)
        candidate_cost = 1.0 - features @ features[index]
        closest_cost = torch.minimum(closest_cost, candidate_cost)
    means = features[indices].clone()

    sample_log_mass = features.new_full(
        (features.size(0),), -torch.log(features.new_tensor(float(features.size(0))))
    )
    component_log_mass = features.new_full(
        (components,), -torch.log(features.new_tensor(float(components)))
    )
    plan = None
    for _ in range(max(1, int(outer_iterations))):
        directions = F.normalize(means, dim=1)
        log_kernel = -(
            1.0 - features @ directions.transpose(0, 1)
        ) / float(epsilon)
        log_u = features.new_zeros(features.size(0))
        log_v = features.new_zeros(components)
        for _ in range(max(1, int(sinkhorn_iterations))):
            log_u = sample_log_mass - torch.logsumexp(
                log_kernel + log_v.unsqueeze(0), dim=1
            )
            log_v = component_log_mass - torch.logsumexp(
                log_kernel + log_u.unsqueeze(1), dim=0
            )
        plan = torch.exp(
            log_u.unsqueeze(1) + log_kernel + log_v.unsqueeze(0)
        )
        mass = plan.sum(dim=0).clamp_min(1.0e-12)
        means = plan.transpose(0, 1).matmul(features) / mass.unsqueeze(1)

    if plan is None:
        raise RuntimeError("Sinkhorn mixture was not initialized")
    mass = plan.sum(dim=0).clamp_min(1.0e-12)
    difference = features.unsqueeze(1) - means.unsqueeze(0)
    variances = (
        plan.unsqueeze(2) * difference.square()
    ).sum(dim=0) / mass.unsqueeze(1)
    global_variance = features.var(dim=0, unbiased=False).clamp_min(1.0e-8)
    variances = torch.where(
        (mass * float(features.size(0))).unsqueeze(1) > 1.0,
        variances.clamp_min(1.0e-8),
        global_variance.unsqueeze(0),
    )
    weights = mass / mass.sum()
    return {
        "means": means,
        "variances": variances,
        "weights": weights,
        "effective_counts": weights * float(features.size(0)),
        "source_class_mean": features.mean(dim=0),
    }


@torch.no_grad()
def fit_shared_low_rank_transport(old_features, new_features, *, rank=8, ridge=0.01):
    """Fit x_new ~= x_old + offset + (x_old-center) B C."""
    old_features = F.normalize(torch.as_tensor(old_features).float(), dim=1)
    new_features = F.normalize(torch.as_tensor(new_features).float(), dim=1)
    if old_features.shape != new_features.shape or old_features.ndim != 2:
        raise ValueError("paired feature matrices must have equal shapes")
    if int(old_features.size(0)) <= 0:
        raise ValueError("paired feature matrices must be non-empty")
    displacement = new_features - old_features
    offset = displacement.mean(dim=0, keepdim=True)
    center = old_features.mean(dim=0, keepdim=True)
    centered_old = old_features - center
    centered_displacement = displacement - offset
    _, singular_values, vh = torch.linalg.svd(centered_old, full_matrices=False)
    numerical_rank = int(
        (singular_values > torch.finfo(singular_values.dtype).eps).sum().item()
    )
    retained_rank = min(int(rank), numerical_rank, int(vh.size(0)))
    if retained_rank <= 0:
        basis = old_features.new_zeros(old_features.size(1), 0)
        coefficients = old_features.new_zeros(0, old_features.size(1))
        fitted = centered_displacement.new_zeros(centered_displacement.shape)
    else:
        basis = vh[:retained_rank].transpose(0, 1)
        coordinates = centered_old @ basis
        gram = coordinates.transpose(0, 1) @ coordinates
        gram.diagonal().add_(float(ridge))
        coefficients = torch.linalg.solve(
            gram,
            coordinates.transpose(0, 1) @ centered_displacement,
        )
        fitted = coordinates @ coefficients
    residual = centered_displacement - fitted
    total_energy = centered_displacement.square().sum().clamp_min(1.0e-12)
    explained = (1.0 - residual.square().sum() / total_energy).clamp(-1.0, 1.0)
    return {
        "center": center,
        "offset": offset,
        "basis": basis,
        "coefficients": coefficients,
        "rank": retained_rank,
        "explained_fraction": float(explained.item()),
        "mean_drift_norm": float(displacement.norm(dim=1).mean().item()),
    }


@torch.no_grad()
def transport_diagonal_mixture(means, variances, transport):
    """Move component means and diagonal variances with a low-rank affine map.

    For row-vector map M = I + B C, the returned diagonal is exactly
    diag(M^T diag(v) M).  Only the subsequent unit-sphere normalization is a
    first-order approximation for covariance; component concentrations are
    retained to match ECR's normalized descriptor statistics.
    """
    means = torch.as_tensor(means).float()
    variances = torch.as_tensor(variances).float()
    if means.shape != variances.shape or means.ndim < 2:
        raise ValueError("means and variances must have equal [..., dimension] shapes")
    original_shape = means.shape
    flat_means = means.reshape(-1, means.size(-1))
    flat_variances = variances.reshape(-1, variances.size(-1))
    concentration = flat_means.norm(dim=1, keepdim=True).clamp_min(1.0e-8)
    direction = flat_means / concentration
    center = transport["center"].to(direction)
    offset = transport["offset"].to(direction)
    basis = transport["basis"].to(direction)
    coefficients = transport["coefficients"].to(direction)
    local = (direction - center) @ basis @ coefficients
    moved_direction = F.normalize(direction + offset + local, dim=1)
    moved_means = moved_direction * concentration

    if int(basis.size(1)) <= 0:
        moved_variances = flat_variances
    else:
        # diag((I+BC)^T D (I+BC)) without materializing a dense D x D map.
        linear_diagonal = (basis * coefficients.transpose(0, 1)).sum(dim=1)
        weighted_gram = torch.einsum(
            "ni,ir,is->nrs", flat_variances, basis, basis
        )
        quadratic = torch.einsum(
            "rj,nrs,sj->nj", coefficients, weighted_gram, coefficients
        )
        moved_variances = (
            flat_variances
            + 2.0 * flat_variances * linear_diagonal.unsqueeze(0)
            + quadratic
        ).clamp_min(1.0e-8)
    return (
        moved_means.reshape(original_shape),
        moved_variances.reshape(original_shape),
    )
