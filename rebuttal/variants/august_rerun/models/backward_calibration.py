"""Closed-form feature-interface calibration for evolving ECR cores.

All observations are row vectors.  A reduced-rank backward map is therefore

    y_hat = x + mean_drift + (x - mean_x) @ A @ P.T,

where ``P`` contains dominant output drift directions and ``rank(A @ P.T)`` is
bounded by the requested rank.  The module deliberately contains no optimizer
or model mutation so it can be used as a post-hoc diagnostic first.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable

import torch


@dataclass
class PairedMoments:
    """Double-precision sufficient statistics for paired row features."""

    dim: int
    device: str | torch.device = "cpu"
    dtype: torch.dtype = torch.float64
    count: int = 0
    sum_x: torch.Tensor | None = None
    sum_y: torch.Tensor | None = None
    xtx: torch.Tensor | None = None
    xty: torch.Tensor | None = None
    yty: torch.Tensor | None = None

    def __post_init__(self):
        d = int(self.dim)
        self.sum_x = torch.zeros(d, dtype=self.dtype, device=self.device)
        self.sum_y = torch.zeros(d, dtype=self.dtype, device=self.device)
        self.xtx = torch.zeros(d, d, dtype=self.dtype, device=self.device)
        self.xty = torch.zeros(d, d, dtype=self.dtype, device=self.device)
        self.yty = torch.zeros(d, d, dtype=self.dtype, device=self.device)

    @torch.no_grad()
    def update(self, x: torch.Tensor, y: torch.Tensor) -> None:
        if x.shape != y.shape or x.ndim != 2 or x.shape[1] != self.dim:
            raise ValueError(f"expected paired [N,{self.dim}] tensors, got {x.shape}, {y.shape}")
        x = x.detach().to(device=self.device, dtype=self.dtype)
        y = y.detach().to(device=self.device, dtype=self.dtype)
        self.count += int(x.shape[0])
        self.sum_x += x.sum(dim=0)
        self.sum_y += y.sum(dim=0)
        self.xtx += x.T @ x
        self.xty += x.T @ y
        self.yty += y.T @ y

    def centered(self) -> Dict[str, torch.Tensor]:
        if self.count < 2:
            raise RuntimeError("at least two paired observations are required")
        n = float(self.count)
        mean_x = self.sum_x / n
        mean_y = self.sum_y / n
        cxx = self.xtx - n * torch.outer(mean_x, mean_x)
        cxy = self.xty - n * torch.outer(mean_x, mean_y)
        cyy = self.yty - n * torch.outer(mean_y, mean_y)
        cdd = cyy + cxx - cxy - cxy.T
        cxd = cxy - cxx
        return {
            "mean_x": mean_x,
            "mean_y": mean_y,
            "mean_drift": mean_y - mean_x,
            "cxx": (cxx + cxx.T) * 0.5,
            "cxy": cxy,
            "cyy": (cyy + cyy.T) * 0.5,
            "cdd": (cdd + cdd.T) * 0.5,
            "cxd": cxd,
        }


def _ridge_matrix(cxx: torch.Tensor, ridge: float) -> torch.Tensor:
    scale = cxx.diagonal().mean().abs().clamp_min(1.0e-12)
    return cxx + float(ridge) * scale * torch.eye(
        cxx.shape[0], dtype=cxx.dtype, device=cxx.device
    )


def drift_spectrum(moments: PairedMoments, ranks: Iterable[int]) -> Dict[str, object]:
    stats = moments.centered()
    values = torch.linalg.eigvalsh(stats["cdd"]).clamp_min(0).flip(0)
    total = values.sum().clamp_min(1.0e-30)
    return {
        "eigenvalues": values.float().tolist(),
        "energy": {
            str(int(rank)): float(values[: min(int(rank), values.numel())].sum() / total)
            for rank in ranks
        },
    }


def fit_identity(moments: PairedMoments) -> Dict[str, object]:
    return {"kind": "identity", "dim": int(moments.dim)}


def fit_procrustes(moments: PairedMoments) -> Dict[str, object]:
    stats = moments.centered()
    u, _, vh = torch.linalg.svd(stats["cxy"], full_matrices=False)
    return {
        "kind": "procrustes",
        "mean_x": stats["mean_x"].float(),
        "mean_y": stats["mean_y"].float(),
        "matrix": (u @ vh).float(),
    }


def fit_full_ridge(moments: PairedMoments, ridge: float = 1.0e-3) -> Dict[str, object]:
    stats = moments.centered()
    matrix = torch.linalg.solve(_ridge_matrix(stats["cxx"], ridge), stats["cxy"])
    return {
        "kind": "full_ridge",
        "mean_x": stats["mean_x"].float(),
        "mean_y": stats["mean_y"].float(),
        "matrix": matrix.float(),
        "ridge": float(ridge),
    }


def fit_reduced_rank(
    moments: PairedMoments,
    rank: int,
    ridge: float = 1.0e-3,
) -> Dict[str, object]:
    stats = moments.centered()
    rank = max(1, min(int(rank), int(moments.dim)))
    _, vectors = torch.linalg.eigh(stats["cdd"])
    basis = vectors[:, -rank:].flip(1)
    coefficients = torch.linalg.solve(
        _ridge_matrix(stats["cxx"], ridge), stats["cxd"] @ basis
    )
    return {
        "kind": "reduced_rank",
        "mean_x": stats["mean_x"].float(),
        "mean_drift": stats["mean_drift"].float(),
        "coefficients": coefficients.float(),
        "basis": basis.float(),
        "rank": rank,
        "ridge": float(ridge),
    }


def apply_calibrator(features: torch.Tensor, calibrator: Dict[str, object]) -> torch.Tensor:
    """Apply a fitted map to ``[..., D]`` features without mutating the model."""
    kind = str(calibrator["kind"])
    if kind == "identity":
        return features

    def tensor(name: str) -> torch.Tensor:
        return calibrator[name].to(device=features.device, dtype=features.dtype)

    centered = features - tensor("mean_x")
    if kind in {"procrustes", "full_ridge"}:
        return centered @ tensor("matrix") + tensor("mean_y")
    if kind == "reduced_rank":
        return (
            features
            + tensor("mean_drift")
            + (centered @ tensor("coefficients")) @ tensor("basis").T
        )
    raise ValueError(f"unknown calibrator kind: {kind}")


def linear_cka(moments: PairedMoments) -> float:
    stats = moments.centered()
    numerator = stats["cxy"].square().sum()
    denominator = (
        stats["cxx"].square().sum().sqrt()
        * stats["cyy"].square().sum().sqrt()
    ).clamp_min(1.0e-30)
    return float(numerator / denominator)
