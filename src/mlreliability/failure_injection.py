"""Deterministic, controlled failure injection utilities."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Mapping

import torch
from torch import nn

from .config import ConfigError
from .monitoring import InvalidInputError, validate_batch

_KIND_VALUES = {"nan": float("nan"), "inf": float("inf"), "neg_inf": float("-inf")}


class BaseInjector:
    scenario_type = "none"
    applied_count = 0

    def apply_loss(self, loss: torch.Tensor, epoch: int, batch_index: int) -> tuple[torch.Tensor, bool]:
        return loss, False

    def perturb_gradients(self, model: nn.Module, epoch: int, batch_index: int) -> bool:
        return False


class NonFiniteLossInjector(BaseInjector):
    """Replace the loss with NaN / +Inf / -Inf at configured (epoch, batch) positions."""

    scenario_type = "nonfinite_loss"

    def __init__(self, injections: list[Mapping[str, Any]]) -> None:
        self.injections = [dict(item) for item in injections]
        self._lookup = {(int(item["epoch"]), int(item["batch_index"])): str(item["kind"]) for item in self.injections}
        if not self.injections:
            raise ValueError("NonFiniteLossInjector requires at least one injection")

    def apply_loss(self, loss: torch.Tensor, epoch: int, batch_index: int) -> tuple[torch.Tensor, bool]:
        kind = self._lookup.get((int(epoch), int(batch_index)))
        if kind is None:
            return loss, False
        self.applied_count += 1
        return torch.full_like(loss, _KIND_VALUES[kind]), True


class NonFiniteGradientInjector(BaseInjector):
    """Corrupt a parameter gradient with NaN / +Inf / -Inf after backpropagation."""

    scenario_type = "nonfinite_gradient"

    def __init__(self, injections: list[Mapping[str, Any]]) -> None:
        self.injections = [dict(item) for item in injections]
        self._lookup = {
            (int(item["epoch"]), int(item["batch_index"])): (str(item["kind"]), item.get("parameter"))
            for item in self.injections
        }
        if not self.injections:
            raise ValueError("NonFiniteGradientInjector requires at least one injection")

    def perturb_gradients(self, model: nn.Module, epoch: int, batch_index: int) -> bool:
        spec = self._lookup.get((int(epoch), int(batch_index)))
        if spec is None:
            return False
        kind, param_index = spec
        params = [p for p in model.parameters() if p.grad is not None]
        if not params:
            raise RuntimeError("Cannot inject a non-finite gradient: model has no gradients")
        if param_index is None:
            target = params[0]
        else:
            param_index = int(param_index)
            if param_index < 0 or param_index >= len(params):
                raise IndexError(
                    f"Gradient injection parameter index {param_index} out of range for {len(params)} gradient tensors"
                )
            target = params[param_index]
        with torch.no_grad():
            target.grad.fill_(_KIND_VALUES[kind])
        self.applied_count += 1
        return True


class LossScaleInjector(BaseInjector):
    """Multiply the loss, and therefore all gradients, by a large finite scale."""

    scenario_type = "exploding_gradients"

    def __init__(self, injections: list[Mapping[str, Any]]) -> None:
        self.injections = [dict(item) for item in injections]
        self._lookup = {
            (int(item["epoch"]), int(item["batch_index"])): float(item["loss_scale"]) for item in self.injections
        }
        if not self.injections:
            raise ValueError("LossScaleInjector requires at least one injection")

    def apply_loss(self, loss: torch.Tensor, epoch: int, batch_index: int) -> tuple[torch.Tensor, bool]:
        scale = self._lookup.get((int(epoch), int(batch_index)))
        if scale is None:
            return loss, False
        self.applied_count += 1
        return loss * scale, True


def build_injector(
    failure_cfg: Mapping[str, Any] | None,
    *,
    epochs: int,
    num_batches_per_epoch: int,
) -> BaseInjector | None:
    """Validate injection positions against the training schedule and build an injector."""
    if failure_cfg is None:
        return None
    ftype = failure_cfg.get("type")
    if ftype == "unstable_learning_rate":
        return None
    if ftype == "invalid_input":
        return None
    if ftype not in {"nonfinite_loss", "nonfinite_gradient", "exploding_gradients"}:
        raise ConfigError(f"Unsupported failure injection type: {ftype!r}")
    injections = failure_cfg.get("injections", [])
    if not injections:
        raise ConfigError(f"Failure injection type {ftype!r} requires at least one injection")
    seen: set[tuple[int, int]] = set()
    for index, spec in enumerate(injections):
        epoch = spec.get("epoch")
        batch_index = spec.get("batch_index")
        if not isinstance(epoch, int) or isinstance(epoch, bool) or epoch < 1 or epoch > epochs:
            raise ConfigError(
                f"Injection #{index} epoch {epoch!r} is outside the configured training epochs 1..{epochs}"
            )
        if (
            not isinstance(batch_index, int)
            or isinstance(batch_index, bool)
            or batch_index < 0
            or batch_index >= num_batches_per_epoch
        ):
            raise ConfigError(
                f"Injection #{index} batch_index {batch_index!r} is outside 0..{num_batches_per_epoch - 1} "
                f"({num_batches_per_epoch} batches per epoch)"
            )
        key = (epoch, batch_index)
        if key in seen:
            raise ConfigError(f"Duplicate injection position epoch={epoch}, batch_index={batch_index}")
        seen.add(key)

    if ftype == "nonfinite_loss":
        return NonFiniteLossInjector(injections)
    if ftype == "nonfinite_gradient":
        return NonFiniteGradientInjector(injections)
    return LossScaleInjector(injections)


def parameter_digest(model: nn.Module) -> str:
    """SHA-256 digest of all parameter bytes, used to prove parameters did not change."""
    digest = hashlib.sha256()
    for name, param in model.named_parameters():
        digest.update(name.encode("utf-8"))
        array = param.detach().cpu().contiguous().numpy()
        digest.update(array.tobytes())
    return digest.hexdigest()


@dataclass
class InvalidInputCase:
    name: str
    description: str
    x: torch.Tensor
    y: torch.Tensor


def build_invalid_input_cases(x: torch.Tensor, y: torch.Tensor) -> list[InvalidInputCase]:
    """Construct deterministic malformed batches from a valid clean batch."""
    if x.ndim != 2 or y.ndim != 2:
        raise ValueError("clean batch x and y must be 2-D")
    if x.shape[0] < 2:
        raise ValueError("clean batch needs at least two samples to construct malformed cases")
    n = x.shape[0]
    cases: list[InvalidInputCase] = []

    def changed_x(name: str, description: str, mutator) -> None:
        x_bad = x.clone()
        mutator(x_bad)
        cases.append(InvalidInputCase(name=name, description=description, x=x_bad, y=y.clone()))

    def changed_y(name: str, description: str, mutator) -> None:
        y_bad = y.clone()
        mutator(y_bad)
        cases.append(InvalidInputCase(name=name, description=description, x=x.clone(), y=y_bad))

    changed_x("input_nan", "single NaN in x", lambda t: t.__setitem__((0, 0), float("nan")))
    changed_x("input_pos_inf", "single +Inf in x", lambda t: t.__setitem__((0, 0), float("inf")))
    changed_x("input_neg_inf", "single -Inf in x", lambda t: t.__setitem__((0, 0), float("-inf")))
    changed_y("target_nan", "single NaN in y", lambda t: t.__setitem__((0, 0), float("nan")))
    changed_y("target_pos_inf", "single +Inf in y", lambda t: t.__setitem__((0, 0), float("inf")))
    changed_y("target_neg_inf", "single -Inf in y", lambda t: t.__setitem__((0, 0), float("-inf")))
    cases.append(
        InvalidInputCase(
            name="wrong_input_dim",
            description="x with one feature removed",
            x=x[:, :-1].clone() if x.shape[1] > 1 else x[:, :0].clone(),
            y=y.clone(),
        )
    )
    cases.append(
        InvalidInputCase(
            name="wrong_target_dim",
            description="y with an extra trailing dimension",
            x=x.clone(),
            y=y.unsqueeze(-1).clone(),
        )
    )
    cases.append(
        InvalidInputCase(
            name="empty_batch",
            description="zero samples in x and y",
            x=x[:0].clone(),
            y=y[:0].clone(),
        )
    )
    cases.append(
        InvalidInputCase(
            name="mismatched_lengths",
            description="x has one fewer sample than y",
            x=x[: n - 1].clone(),
            y=y.clone(),
        )
    )
    cases.append(
        InvalidInputCase(
            name="non_2d_input",
            description="x is 1-D instead of [batch, features]",
            x=x[0].clone(),
            y=y.clone(),
        )
    )
    return cases


def run_invalid_input_checks(
    x: torch.Tensor,
    y: torch.Tensor,
    input_dim: int,
    output_dim: int,
) -> dict[str, Any]:
    """Run every malformed case through the input gate and record the result."""
    validate_batch(x, y, input_dim, output_dim)
    results: list[dict[str, Any]] = []
    for case in build_invalid_input_cases(x, y):
        entry: dict[str, Any] = {
            "case": case.name,
            "description": case.description,
            "rejected": False,
            "error_type": None,
            "message": None,
        }
        try:
            validate_batch(case.x, case.y, input_dim, output_dim)
        except InvalidInputError as exc:
            entry["rejected"] = True
            entry["error_type"] = type(exc).__name__
            entry["message"] = str(exc)
        except Exception as exc:  # unexpected failure type is still recorded honestly
            entry["error_type"] = type(exc).__name__
            entry["message"] = str(exc)
        results.append(entry)
    return {
        "clean_batch_accepted": True,
        "cases": results,
        "all_rejected": all(item["rejected"] for item in results),
        "num_cases": len(results),
        "num_rejected": sum(1 for item in results if item["rejected"]),
    }
