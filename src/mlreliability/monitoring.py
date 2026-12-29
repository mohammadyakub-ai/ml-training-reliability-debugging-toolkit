"""Numerical stability checks, gradient diagnostics and input validation."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn


class InvalidInputError(ValueError):
    """Raised when input tensors are malformed or contain non-finite values."""


def _count_nonfinite(tensor: torch.Tensor) -> tuple[int, int, int]:
    detached = tensor.detach()
    if detached.numel() == 0:
        return 0, 0, 0
    if bool(torch.isfinite(detached).all().item()):
        return 0, 0, 0
    nan_count = int(torch.isnan(detached).sum().item())
    pos_inf_count = int(torch.isposinf(detached).sum().item())
    neg_inf_count = int(torch.isneginf(detached).sum().item())
    return nan_count, pos_inf_count, neg_inf_count


def _kind_from_counts(nan_count: int, pos_inf_count: int, neg_inf_count: int) -> str:
    if nan_count == 0 and pos_inf_count == 0 and neg_inf_count == 0:
        return "finite"
    if nan_count > 0:
        if pos_inf_count > 0 or neg_inf_count > 0:
            return "mixed"
        return "nan"
    if pos_inf_count > 0 and neg_inf_count > 0:
        return "mixed"
    return "pos_inf" if pos_inf_count > 0 else "neg_inf"


@dataclass
class TensorCheck:
    name: str
    numel: int
    shape: tuple[int, ...]
    finite: bool
    kind: str
    nan_count: int
    pos_inf_count: int
    neg_inf_count: int
    max_abs: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "numel": self.numel,
            "shape": list(self.shape),
            "finite": self.finite,
            "kind": self.kind,
            "nan_count": self.nan_count,
            "pos_inf_count": self.pos_inf_count,
            "neg_inf_count": self.neg_inf_count,
            "max_abs": self.max_abs,
        }


def check_tensor(tensor: torch.Tensor, name: str) -> TensorCheck:
    """Inspect a tensor for NaN, +Inf and -Inf values."""
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    nan_count, pos_inf_count, neg_inf_count = _count_nonfinite(tensor)
    finite = nan_count == 0 and pos_inf_count == 0 and neg_inf_count == 0
    max_abs: float | None = None
    if finite and tensor.numel() > 0:
        max_abs = float(tensor.detach().to(torch.float64).abs().max().item())
    return TensorCheck(
        name=name,
        numel=int(tensor.numel()),
        shape=tuple(tensor.shape),
        finite=finite,
        kind=_kind_from_counts(nan_count, pos_inf_count, neg_inf_count),
        nan_count=nan_count,
        pos_inf_count=pos_inf_count,
        neg_inf_count=neg_inf_count,
        max_abs=max_abs,
    )


def is_finite_tensor(tensor: torch.Tensor) -> bool:
    return bool(torch.isfinite(tensor).all().item())


def loss_is_finite(loss: torch.Tensor | float) -> bool:
    if isinstance(loss, torch.Tensor):
        return bool(torch.isfinite(loss.detach()).all().item()) and loss.numel() == 1
    return math.isfinite(float(loss))


@dataclass
class GradientReport:
    finite: bool
    kind: str
    global_l2_norm: float
    max_abs_grad: float
    num_grad_tensors: int
    nan_count: int
    pos_inf_count: int
    neg_inf_count: int
    nonfinite_parameter_names: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "finite": self.finite,
            "kind": self.kind,
            "global_l2_norm": self.global_l2_norm,
            "max_abs_grad": self.max_abs_grad,
            "num_grad_tensors": self.num_grad_tensors,
            "nan_count": self.nan_count,
            "pos_inf_count": self.pos_inf_count,
            "neg_inf_count": self.neg_inf_count,
            "nonfinite_parameter_names": list(self.nonfinite_parameter_names),
        }


def gradient_report(model: nn.Module) -> GradientReport:
    """Measure global L2 norm, max absolute gradient and finiteness.

    Squared gradients are accumulated in float64 so that finite float32
    gradients near the top of the float32 range do not overflow while we are
    merely trying to measure them.
    """
    total_sq = torch.zeros((), dtype=torch.float64)
    max_abs = 0.0
    num_grad_tensors = 0
    nan_count = pos_inf_count = neg_inf_count = 0
    nonfinite_names: list[str] = []

    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        grad = param.grad.detach()
        num_grad_tensors += 1
        n_nan, n_pos, n_neg = _count_nonfinite(grad)
        if n_nan or n_pos or n_neg:
            nan_count += n_nan
            pos_inf_count += n_pos
            neg_inf_count += n_neg
            nonfinite_names.append(name)
            continue
        grad64 = grad.to(torch.float64)
        total_sq = total_sq + torch.sum(grad64 * grad64)
        if grad.numel() > 0:
            max_abs = max(max_abs, float(grad64.abs().max().item()))

    kind = _kind_from_counts(nan_count, pos_inf_count, neg_inf_count)
    finite = kind == "finite"
    if finite:
        global_norm = math.sqrt(float(total_sq.item()))
        max_abs_value = max_abs
    else:
        # NaN dominates; otherwise the gradient norm/max is infinite.
        sentinel = math.nan if nan_count > 0 else math.inf
        global_norm = sentinel
        max_abs_value = sentinel
    return GradientReport(
        finite=finite,
        kind=kind,
        global_l2_norm=global_norm,
        max_abs_grad=max_abs_value,
        num_grad_tensors=num_grad_tensors,
        nan_count=nan_count,
        pos_inf_count=pos_inf_count,
        neg_inf_count=neg_inf_count,
        nonfinite_parameter_names=nonfinite_names,
    )


@dataclass
class ParameterReport:
    finite: bool
    kind: str
    total_params: int
    nonfinite_parameter_names: list[str]
    nan_count: int
    pos_inf_count: int
    neg_inf_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "finite": self.finite,
            "kind": self.kind,
            "total_params": self.total_params,
            "nonfinite_parameter_names": list(self.nonfinite_parameter_names),
            "nan_count": self.nan_count,
            "pos_inf_count": self.pos_inf_count,
            "neg_inf_count": self.neg_inf_count,
        }


def parameter_report(model: nn.Module) -> ParameterReport:
    nan_count = pos_inf_count = neg_inf_count = 0
    nonfinite_names: list[str] = []
    total_params = 0
    for name, param in model.named_parameters():
        total_params += int(param.numel())
        n_nan, n_pos, n_neg = _count_nonfinite(param)
        if n_nan or n_pos or n_neg:
            nan_count += n_nan
            pos_inf_count += n_pos
            neg_inf_count += n_neg
            nonfinite_names.append(name)
    kind = _kind_from_counts(nan_count, pos_inf_count, neg_inf_count)
    return ParameterReport(
        finite=kind == "finite",
        kind=kind,
        total_params=total_params,
        nonfinite_parameter_names=nonfinite_names,
        nan_count=nan_count,
        pos_inf_count=pos_inf_count,
        neg_inf_count=neg_inf_count,
    )


def validate_batch(x: torch.Tensor, y: torch.Tensor, input_dim: int, output_dim: int) -> None:
    """Validate shapes, dtypes, empty batches and finiteness before any forward pass.

    Raises:
        InvalidInputError: with a message that states which check failed.
    """
    if not isinstance(x, torch.Tensor):
        raise InvalidInputError(f"x must be a torch.Tensor, got {type(x).__name__}")
    if not isinstance(y, torch.Tensor):
        raise InvalidInputError(f"y must be a torch.Tensor, got {type(y).__name__}")
    if x.dim() != 2:
        raise InvalidInputError(f"x must be 2-D [batch, features], got shape {tuple(x.shape)}")
    if y.dim() != 2:
        raise InvalidInputError(f"y must be 2-D [batch, output_dim], got shape {tuple(y.shape)}")
    if x.shape[0] == 0 or y.shape[0] == 0:
        raise InvalidInputError(
            f"empty batch is not allowed: x shape={tuple(x.shape)}, y shape={tuple(y.shape)}"
        )
    if x.shape[1] != input_dim:
        raise InvalidInputError(
            f"x feature dimension mismatch: expected {input_dim}, got {x.shape[1]} (shape={tuple(x.shape)})"
        )
    if y.shape[1] != output_dim:
        raise InvalidInputError(
            f"y output dimension mismatch: expected {output_dim}, got {y.shape[1]} (shape={tuple(y.shape)})"
        )
    if x.shape[0] != y.shape[0]:
        raise InvalidInputError(
            f"batch size mismatch: x has {x.shape[0]} samples, y has {y.shape[0]} samples"
        )
    if not x.is_floating_point():
        raise InvalidInputError(f"x must have a floating point dtype, got {x.dtype}")
    if not y.is_floating_point():
        raise InvalidInputError(f"y must have a floating point dtype, got {y.dtype}")

    x_check = check_tensor(x, "x")
    if not x_check.finite:
        raise InvalidInputError(
            f"x contains non-finite values: kind={x_check.kind}, nan={x_check.nan_count}, "
            f"pos_inf={x_check.pos_inf_count}, neg_inf={x_check.neg_inf_count}"
        )
    y_check = check_tensor(y, "y")
    if not y_check.finite:
        raise InvalidInputError(
            f"y contains non-finite values: kind={y_check.kind}, nan={y_check.nan_count}, "
            f"pos_inf={y_check.pos_inf_count}, neg_inf={y_check.neg_inf_count}"
        )


def make_event(
    *,
    failure_type: str,
    epoch: int | None,
    batch_index: int | None,
    tensor_name: str,
    details: dict[str, Any],
    diagnostic: str,
    recovery_action: str,
    event_status: str,
    category: str = "failure",
) -> dict[str, Any]:
    """Create a structured failure/recovery event record."""
    return {
        "failure_type": failure_type,
        "category": category,
        "epoch": epoch,
        "batch_index": batch_index,
        "tensor_name": tensor_name,
        "details": details,
        "diagnostic": diagnostic,
        "recovery_action": recovery_action,
        "event_status": event_status,
    }
