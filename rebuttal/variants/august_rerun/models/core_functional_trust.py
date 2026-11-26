"""Functional-response trust filtering for ECR's shared-new LoRA updates.

The optimizer is ordinary non-Nesterov SGD for every parameter except the
registered shared-new LoRA-B matrices.  For those matrices, the *realized*
momentum/weight-decay direction is damped in the historical low-rank response
metric.  This keeps the intervention in the optimizer rather than adding a
new training loss.
"""

from __future__ import annotations

import math
from collections import defaultdict

import torch
from torch.optim import Optimizer


def functional_drift(update: torch.Tensor, metric: torch.Tensor) -> torch.Tensor:
    """Return ``Tr(update metric update^T)`` in the rank-sized coordinate."""
    if update.ndim != 2 or metric.ndim != 2:
        raise ValueError("functional drift expects matrices")
    if metric.shape[0] != metric.shape[1] or update.size(1) != metric.size(0):
        raise ValueError("functional drift dimensions are incompatible")
    value = update.detach().float()
    geometry = metric.detach().to(device=value.device, dtype=torch.float32)
    return torch.einsum("dr,rs,ds->", value, geometry, value).clamp_min(0.0)


class CoreFunctionalTrustSGD(Optimizer):
    """Matched SGD with an analytic response budget on selected LoRA-Bs."""

    def __init__(
        self,
        params,
        *,
        lr: float,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
        constraint_map=None,
        drift_budget_ratio: float = 0.25,
    ) -> None:
        if lr < 0.0 or momentum < 0.0 or weight_decay < 0.0:
            raise ValueError("invalid SGD hyperparameters")
        if not 0.0 < float(drift_budget_ratio) <= 1.0:
            raise ValueError("drift_budget_ratio must be in (0, 1]")
        defaults = dict(
            lr=float(lr),
            momentum=float(momentum),
            weight_decay=float(weight_decay),
        )
        super().__init__(params, defaults)
        self.constraint_map = {}
        for parameter_id, (metric, branch_index) in dict(constraint_map or {}).items():
            geometry = metric() if callable(metric) else metric
            geometry = geometry.detach().float()
            geometry = 0.5 * (geometry + geometry.transpose(0, 1))
            eigenvalues, eigenvectors = torch.linalg.eigh(geometry)
            self.constraint_map[int(parameter_id)] = (
                geometry,
                eigenvalues.clamp_min(0.0),
                eigenvectors,
                int(branch_index),
            )
        self.drift_budget_ratio = float(drift_budget_ratio)
        self._diagnostics = defaultdict(list)

    @staticmethod
    def _smallest_lambda(coefficients, spectrum, budget):
        if sum(coefficients) <= float(budget) + 1.0e-12:
            return 0.0

        def drift_at(value):
            return sum(
                coefficient / ((1.0 + value * eigenvalue) ** 2)
                for coefficient, eigenvalue in zip(coefficients, spectrum)
            )

        lower, upper = 0.0, 1.0
        while drift_at(upper) > float(budget):
            upper *= 2.0
            if upper > 1.0e30:
                raise RuntimeError("failed to bracket CoreTrust damping")
        for _ in range(48):
            middle = 0.5 * (lower + upper)
            if drift_at(middle) <= float(budget):
                upper = middle
            else:
                lower = middle
        return float(upper)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = float(group["lr"])
            momentum = float(group["momentum"])
            weight_decay = float(group["weight_decay"])
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                direction = parameter.grad.detach()
                if weight_decay != 0.0:
                    direction = direction.add(parameter, alpha=weight_decay)
                if momentum != 0.0:
                    state = self.state[parameter]
                    if "momentum_buffer" not in state:
                        buffer = state["momentum_buffer"] = direction.clone()
                    else:
                        buffer = state["momentum_buffer"]
                        buffer.mul_(momentum).add_(direction)
                    direction = buffer

                record = self.constraint_map.get(id(parameter))
                if record is None:
                    parameter.add_(direction, alpha=-lr)
                    continue

                metric, eigenvalues, eigenvectors, branch_index = record
                metric = metric.to(device=parameter.device, dtype=torch.float32)
                eigenvalues = eigenvalues.to(device=parameter.device, dtype=torch.float32)
                eigenvectors = eigenvectors.to(device=parameter.device, dtype=torch.float32)
                if float(eigenvalues.max().item()) <= 1.0e-12:
                    # Task 0 has no historical contract.  Preserve the exact
                    # ordinary-SGD arithmetic path instead of reconstructing
                    # an unconstrained update through an arbitrary eigenspace.
                    parameter.add_(direction, alpha=-lr)
                    continue
                projected = direction.float() @ eigenvectors
                energy = projected.square().sum(dim=0)
                coefficients = (
                    (lr**2) * energy * eigenvalues
                ).detach().cpu().tolist()
                spectrum = eigenvalues.detach().cpu().tolist()
                raw_drift = float(sum(coefficients))
                budget = raw_drift * self.drift_budget_ratio
                damping = self._smallest_lambda(coefficients, spectrum, budget)
                coordinates = projected / (1.0 + damping * eigenvalues)[None, :]
                update = (-lr * (coordinates @ eigenvectors.transpose(0, 1))).to(parameter)
                safe_drift = float(functional_drift(update, metric))
                if safe_drift > budget and safe_drift > 0.0:
                    # Only compensate numerical eigendecomposition roundoff.
                    update.mul_(
                        min(1.0, math.sqrt(budget / safe_drift) * (1.0 - 1.0e-6))
                    )
                    safe_drift = float(functional_drift(update, metric))
                parameter.add_(update)
                raw_norm = float((lr * direction.float()).norm())
                self._diagnostics[branch_index].append(
                    {
                        "raw_drift": raw_drift,
                        "safe_drift": safe_drift,
                        "lambda": damping,
                        "raw_update_norm": raw_norm,
                        "safe_update_norm": float(update.float().norm()),
                    }
                )
        return loss

    def consume_diagnostics(self):
        rows = dict(self._diagnostics)
        self._diagnostics.clear()
        return rows
