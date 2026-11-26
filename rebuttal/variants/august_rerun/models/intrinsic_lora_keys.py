"""Differentiable utilities for self-indexing residual LoRA keys.

The down projection of a LoRA operator, ``A h``, is available before the
expensive residual suffix is executed.  A small, fixed prefix of the LoRA rank
can therefore act as an intrinsic retrieval key without adding a router or
checkpoint parameters.  These functions contain no ECR-LoRA model knowledge;
they operate on token and key-bank tensors so training and inference use the
same score definition.
"""
from __future__ import annotations

from typing import Iterable, Tuple

import torch
import torch.nn.functional as F


def normalized_key_response(
    tokens: torch.Tensor,
    key_bank: torch.Tensor,
    eps: float = 1.0e-8,
) -> torch.Tensor:
    """Return bounded response scores for a bank of LoRA down-projection keys.

    Args:
        tokens: Layer-normalized split tokens with shape ``[B, N, D]`` or a
            CLS-only tensor with shape ``[B, D]``.
        key_bank: LoRA key rows with shape ``[T, P, Rk, D]``, where ``T`` is
            tasks, ``P`` projections and ``Rk`` the reserved routing rank.

    For every token and projection the score is

    ``||A_key h||^2 / (||A_key||_F^2 ||h||^2 + eps)``.

    The Frobenius inequality bounds each term by one.  Averaging over tokens
    and projections makes the scale comparable across tasks and rank choices.
    The implementation intentionally remains differentiable for the current
    task's key rows.
    """
    if tokens.ndim not in {2, 3}:
        raise ValueError("tokens must have shape [B,D] or [B,N,D]")
    if key_bank.ndim != 4:
        raise ValueError("key_bank must have shape [T,P,Rk,D]")
    if tokens.size(-1) != key_bank.size(-1):
        raise ValueError("token and key feature dimensions differ")
    if key_bank.size(0) <= 0 or key_bank.size(1) <= 0 or key_bank.size(2) <= 0:
        raise ValueError("key bank dimensions must be positive")

    work_tokens = tokens.float()
    work_keys = key_bank.float()
    key_norm_sq = work_keys.pow(2).sum(dim=(2, 3)).clamp_min(float(eps))
    if work_tokens.ndim == 2:
        low_rank = torch.einsum("bd,tprd->btpr", work_tokens, work_keys)
        numerator = low_rank.pow(2).sum(dim=3)
        input_norm_sq = work_tokens.pow(2).sum(dim=1)
        denominator = input_norm_sq[:, None, None] * key_norm_sq[None, :, :]
        return (numerator / denominator.clamp_min(float(eps))).mean(dim=2)

    low_rank = torch.einsum("bnd,tprd->btnpr", work_tokens, work_keys)
    numerator = low_rank.pow(2).sum(dim=4)
    input_norm_sq = work_tokens.pow(2).sum(dim=2)
    denominator = (
        input_norm_sq[:, None, :, None] * key_norm_sq[None, :, None, :]
    )
    return (numerator / denominator.clamp_min(float(eps))).mean(dim=(2, 3))


def normalized_operator_response(
    tokens: torch.Tensor,
    matrix_a: torch.Tensor,
    matrix_b: torch.Tensor,
    eps: float = 1.0e-8,
) -> torch.Tensor:
    """Return the bounded response of rank-sliced LoRA operators ``B A``.

    ``matrix_a`` has shape ``[T,P,Rk,Din]`` and ``matrix_b`` has shape
    ``[T,P,Dout,Rk]``.  The response is

    ``||B A h||^2 / (||B A||_F^2 ||h||^2 + eps)``.

    It is evaluated without materializing either ``B A`` or the ``Dout``-wide
    token outputs.  ``G=B^T B`` reduces each token numerator to ``u^T G u``
    with ``u=A h``.  Consequently a full residual bank still costs only a
    batched low-rank probe.  The Frobenius inequality bounds each projection
    response by one, while dependence on both factors aligns the routing key
    with the operator that actually modifies the residual stream.
    """
    if tokens.ndim not in {2, 3}:
        raise ValueError("tokens must have shape [B,D] or [B,N,D]")
    if matrix_a.ndim != 4 or matrix_b.ndim != 4:
        raise ValueError("LoRA banks must have shape [T,P,R,D] and [T,P,D,R]")
    if matrix_a.shape[:3] != (
        matrix_b.size(0),
        matrix_b.size(1),
        matrix_b.size(3),
    ):
        raise ValueError("LoRA A/B task, projection, or rank dimensions differ")
    if tokens.size(-1) != matrix_a.size(-1):
        raise ValueError("token and LoRA-A input dimensions differ")
    if matrix_a.size(0) <= 0 or matrix_a.size(1) <= 0 or matrix_a.size(2) <= 0:
        raise ValueError("LoRA bank dimensions must be positive")

    work_tokens = tokens.float()
    work_a = matrix_a.float()
    work_b = matrix_b.float()
    gram_b = torch.einsum("tpdr,tpdk->tprk", work_b, work_b)
    gram_a = torch.einsum("tprd,tpkd->tprk", work_a, work_a)
    operator_norm_sq = (gram_b * gram_a).sum(dim=(2, 3)).clamp_min(float(eps))

    if work_tokens.ndim == 2:
        low_rank = torch.einsum("bd,tprd->btpr", work_tokens, work_a)
        numerator = torch.einsum(
            "btpr,tprk,btpk->btp", low_rank, gram_b, low_rank
        )
        input_norm_sq = work_tokens.pow(2).sum(dim=1)
        denominator = input_norm_sq[:, None, None] * operator_norm_sq[None, :, :]
        return (numerator / denominator.clamp_min(float(eps))).mean(dim=2)

    low_rank = torch.einsum("bnd,tprd->btnpr", work_tokens, work_a)
    numerator = torch.einsum(
        "btnpr,tprk,btnpk->btnp", low_rank, gram_b, low_rank
    )
    input_norm_sq = work_tokens.pow(2).sum(dim=2)
    denominator = (
        input_norm_sq[:, None, :, None] * operator_norm_sq[None, :, None, :]
    )
    return (numerator / denominator.clamp_min(float(eps))).mean(dim=(2, 3))


def intrinsic_key_classification_loss(
    response: torch.Tensor,
    current_task: int,
    temperature: float,
) -> torch.Tensor:
    """Train the current task key against frozen historical key responses."""
    if response.ndim != 2:
        raise ValueError("response must have shape [B,T]")
    current_task = int(current_task)
    if not 0 <= current_task < response.size(1):
        raise ValueError("current_task is outside the response bank")
    temperature = float(temperature)
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    labels = torch.full(
        (response.size(0),),
        current_task,
        dtype=torch.long,
        device=response.device,
    )
    return F.cross_entropy(response / temperature, labels)


def lifetime_future_negative_margin_loss(
    response: torch.Tensor,
    owner_tasks: torch.Tensor,
    current_task: int,
    margin: float,
) -> torch.Tensor:
    """Prevent a newly appended key from stealing historical descriptors.

    ``response`` contains historical anchor responses to every visible key.
    Each anchor has an immutable ``owner_tasks`` id.  Only the newly appended
    key is pushed below the anchor owner's frozen response:

    ``[margin + rho_current(anchor) - stopgrad(rho_owner(anchor))]_+``.

    This supplies the reverse direction missing from current-task-only
    self-indexing without storing or replaying images.
    """
    if response.ndim != 2:
        raise ValueError("response must have shape [anchors,tasks]")
    owner_tasks = torch.as_tensor(
        owner_tasks, device=response.device, dtype=torch.long
    ).view(-1)
    if owner_tasks.numel() != response.size(0):
        raise ValueError("owner_tasks must contain one id per anchor")
    current_task = int(current_task)
    if not 0 <= current_task < response.size(1):
        raise ValueError("current_task is outside the response bank")
    if owner_tasks.numel() == 0:
        return response[:, current_task].sum() * 0.0
    if bool((owner_tasks < 0).any()) or int(owner_tasks.max().item()) >= current_task:
        raise ValueError("lifetime anchors must belong to historical tasks")
    rows = torch.arange(response.size(0), device=response.device)
    owner_response = response[rows, owner_tasks].detach()
    current_response = response[:, current_task]
    return F.relu(float(margin) + current_response - owner_response).mean()


@torch.no_grad()
def historical_key_bases(
    historical_keys: torch.Tensor,
    relative_tolerance: float = 1.0e-5,
) -> Tuple[torch.Tensor, ...]:
    """Build one orthonormal historical row-space basis per projection.

    ``historical_keys`` has shape ``[T_old,P,Rk,D]``.  SVD rank truncation is
    important: QR would add arbitrary orthogonal directions when historical
    key rows are linearly dependent and would over-regularize the new task.
    """
    if historical_keys.ndim != 4:
        raise ValueError("historical_keys must have shape [T,P,Rk,D]")
    if historical_keys.size(0) == 0:
        return tuple(
            historical_keys.new_empty((historical_keys.size(-1), 0))
            for _ in range(historical_keys.size(1))
        )
    tolerance = max(0.0, float(relative_tolerance))
    bases = []
    for projection in range(historical_keys.size(1)):
        rows = historical_keys[:, projection].reshape(-1, historical_keys.size(-1)).float()
        _, singular, vh = torch.linalg.svd(rows, full_matrices=False)
        if singular.numel() == 0 or float(singular.max().item()) <= 0.0:
            bases.append(rows.new_empty((rows.size(1), 0)))
            continue
        keep = singular > singular.max() * tolerance
        bases.append(vh[keep].transpose(0, 1).contiguous())
    return tuple(bases)


@torch.no_grad()
def activation_row_basis(
    activation_rows: torch.Tensor,
    relative_tolerance: float = 1.0e-5,
) -> torch.Tensor:
    """Return an orthonormal basis for stored activation row directions.

    Unlike :func:`historical_key_bases`, activation inputs have no projection
    axis because q/v LoRA down projections consume the same normalized token.
    The returned tensor has shape ``[D, effective_rank]`` and can therefore be
    shared by every silent-key projection.
    """
    if activation_rows.ndim != 2:
        raise ValueError("activation_rows must have shape [rows,D]")
    rows = activation_rows.float()
    if rows.size(0) == 0:
        return rows.new_empty((rows.size(1), 0))
    _, singular, vh = torch.linalg.svd(rows, full_matrices=False)
    if singular.numel() == 0 or float(singular.max().item()) <= 0.0:
        return rows.new_empty((rows.size(1), 0))
    tolerance = max(0.0, float(relative_tolerance))
    keep = singular > singular.max() * tolerance
    return vh[keep].transpose(0, 1).contiguous()


@torch.no_grad()
def principal_activation_rows(
    activations: torch.Tensor,
    rank: int,
) -> torch.Tensor:
    """Compress current-task activations to fixed-rank right-singular rows.

    The uncentered second moment is intentional: intrinsic routing uses
    squared key response, so the task mean is itself an important activation
    direction rather than a nuisance intercept.
    """
    if activations.ndim != 2:
        raise ValueError("activations must have shape [samples,D]")
    rank = int(rank)
    if rank <= 0 or rank > min(activations.shape):
        raise ValueError("rank must be positive and no larger than the activation matrix")
    _, _, vh = torch.linalg.svd(activations.float(), full_matrices=False)
    return vh[:rank].contiguous()


def key_subspace_orthogonality_loss(
    current_keys: torch.Tensor,
    historical_bases: Iterable[torch.Tensor],
    eps: float = 1.0e-8,
) -> torch.Tensor:
    """Fraction of current key energy lying in historical key subspaces."""
    if current_keys.ndim != 3:
        raise ValueError("current_keys must have shape [P,Rk,D]")
    bases = tuple(historical_bases)
    if len(bases) != current_keys.size(0):
        raise ValueError("one historical basis is required per projection")
    losses = []
    for projection, basis in enumerate(bases):
        keys = current_keys[projection].float()
        if basis.ndim != 2 or basis.size(0) != keys.size(1):
            raise ValueError("historical basis has the wrong shape")
        if basis.size(1) == 0:
            losses.append(keys.sum() * 0.0)
            continue
        projected = keys @ basis.to(device=keys.device, dtype=keys.dtype)
        losses.append(
            projected.pow(2).sum() / keys.pow(2).sum().clamp_min(float(eps))
        )
    return torch.stack(losses).mean()
