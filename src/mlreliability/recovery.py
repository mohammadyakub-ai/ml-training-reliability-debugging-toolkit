"""Recovery mechanisms: gradient clipping, learning-rate guard, early stopping
and evidence-based recovery outcome classification."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping

import torch
from torch import nn

from .monitoring import GradientReport, gradient_report

OUTCOME_STATUSES = ("recovered", "partially_recovered", "not_recovered", "not_applicable")

RECOVERY_CRITERIA = (
    "training_completed_safely",
    "parameters_finite",
    "final_losses_finite",
    "post_recovery_losses_finite",
    "subsequent_optimizer_updates",
    "validation_quality_ok",
)


def validate_positive_finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return value


@dataclass
class ClipResult:
    max_norm: float
    clipped: bool
    pre_report: GradientReport
    post_report: GradientReport
    torch_returned_norm: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_norm": self.max_norm,
            "clipped": self.clipped,
            "pre_report": self.pre_report.to_dict(),
            "post_report": self.post_report.to_dict(),
            "torch_returned_norm": self.torch_returned_norm,
        }


def clip_gradients(
    model: nn.Module,
    max_norm: float,
    pre_report: GradientReport | None = None,
) -> ClipResult:
    """Clip gradients with ``torch.nn.utils.clip_grad_norm_`` and measure both norms.

    The global norm before clipping is computed independently in float64. The
    norm returned by PyTorch is recorded too for transparency; the post-clip
    report is measured again after the in-place clipping call.
    """
    max_norm = validate_positive_finite(max_norm, "max_norm")
    if pre_report is None:
        pre_report = gradient_report(model)
    returned = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)
    returned_norm = float(returned.item()) if isinstance(returned, torch.Tensor) else float(returned)
    post_report = gradient_report(model)
    clipped = bool(pre_report.finite and pre_report.global_l2_norm > max_norm)
    return ClipResult(
        max_norm=max_norm,
        clipped=clipped,
        pre_report=pre_report,
        post_report=post_report,
        torch_returned_norm=returned_norm,
    )


@dataclass
class LearningRateGuard:
    """Reduce the learning rate after sustained deterioration of validation loss."""

    patience: int = 4
    factor: float = 0.5
    min_lr: float = 1e-5
    min_delta: float = 1e-4
    best_loss: float | None = None
    num_bad_epochs: int = 0
    reductions: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not isinstance(self.patience, int) or isinstance(self.patience, bool) or self.patience < 1:
            raise ValueError(f"patience must be an integer >= 1, got {self.patience!r}")
        validate_positive_finite(self.factor, "factor")
        if not (0 < self.factor < 1):
            raise ValueError(f"factor must be in (0, 1), got {self.factor!r}")
        validate_positive_finite(self.min_lr, "min_lr")
        if not math.isfinite(self.min_delta) or self.min_delta < 0:
            raise ValueError(f"min_delta must be finite and >= 0, got {self.min_delta!r}")

    def step(self, val_loss: float, epoch: int, current_lr: float) -> dict[str, Any] | None:
        """Update the guard with one epoch's validation loss.

        Returns a reduction event when the learning rate was reduced, else None.
        A non-finite validation loss is counted as a bad epoch.
        """
        val_loss = float(val_loss)
        is_finite = math.isfinite(val_loss)
        improved = is_finite and (
            self.best_loss is None or val_loss < self.best_loss - self.min_delta
        )
        if improved:
            self.best_loss = val_loss
            self.num_bad_epochs = 0
            return None

        self.num_bad_epochs += 1
        if self.num_bad_epochs < self.patience:
            return None

        if current_lr <= self.min_lr * (1.0 + 1e-12):
            self.num_bad_epochs = self.patience
            return None

        new_lr = max(float(current_lr) * self.factor, self.min_lr)
        if new_lr >= current_lr:
            self.num_bad_epochs = self.patience
            return None

        if is_finite:
            reason = (
                f"validation loss did not improve by more than {self.min_delta} "
                f"for {self.patience} consecutive epochs"
            )
        else:
            reason = f"validation loss was non-finite for {self.patience} consecutive epochs"
        event = {
            "epoch": int(epoch),
            "old_lr": float(current_lr),
            "new_lr": float(new_lr),
            "factor": float(self.factor),
            "patience": int(self.patience),
            "reason": reason,
            "val_loss": val_loss if is_finite else None,
            "val_loss_kind": "finite" if is_finite else "nonfinite",
            "best_loss": float(self.best_loss) if self.best_loss is not None else None,
        }
        self.reductions.append(event)
        self.num_bad_epochs = 0
        return event

    def state_dict(self) -> dict[str, Any]:
        return {
            "patience": self.patience,
            "factor": self.factor,
            "min_lr": self.min_lr,
            "min_delta": self.min_delta,
            "best_loss": self.best_loss,
            "num_bad_epochs": self.num_bad_epochs,
            "reductions": [dict(item) for item in self.reductions],
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.patience = int(state["patience"])
        self.factor = float(state["factor"])
        self.min_lr = float(state["min_lr"])
        self.min_delta = float(state["min_delta"])
        self.best_loss = None if state["best_loss"] is None else float(state["best_loss"])
        self.num_bad_epochs = int(state["num_bad_epochs"])
        self.reductions = [dict(item) for item in state["reductions"]]


@dataclass
class EarlyStopping:
    """Track best validation loss and stop after ``patience`` non-improving epochs."""

    enabled: bool = True
    patience: int = 25
    min_delta: float = 1e-4
    best_loss: float | None = None
    best_epoch: int | None = None
    num_bad_epochs: int = 0
    stopped: bool = False
    stop_reason: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.patience, int) or isinstance(self.patience, bool) or self.patience < 1:
            raise ValueError(f"patience must be an integer >= 1, got {self.patience!r}")
        if not math.isfinite(self.min_delta) or self.min_delta < 0:
            raise ValueError(f"min_delta must be finite and >= 0, got {self.min_delta!r}")

    def step(self, val_loss: float, epoch: int) -> bool:
        """Record one epoch. Returns True when early stopping should trigger."""
        val_loss = float(val_loss)
        improved = math.isfinite(val_loss) and (
            self.best_loss is None or val_loss < self.best_loss - self.min_delta
        )
        if improved:
            self.best_loss = val_loss
            self.best_epoch = int(epoch)
            self.num_bad_epochs = 0
        else:
            self.num_bad_epochs += 1

        if self.enabled and self.num_bad_epochs >= self.patience:
            self.stopped = True
            self.stop_reason = (
                f"validation loss did not improve by more than {self.min_delta} "
                f"for {self.patience} consecutive epochs"
            )
            return True
        return False

    def state_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "patience": self.patience,
            "min_delta": self.min_delta,
            "best_loss": self.best_loss,
            "best_epoch": self.best_epoch,
            "num_bad_epochs": self.num_bad_epochs,
            "stopped": self.stopped,
            "stop_reason": self.stop_reason,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.enabled = bool(state["enabled"])
        self.patience = int(state["patience"])
        self.min_delta = float(state["min_delta"])
        self.best_loss = None if state["best_loss"] is None else float(state["best_loss"])
        self.best_epoch = None if state["best_epoch"] is None else int(state["best_epoch"])
        self.num_bad_epochs = int(state["num_bad_epochs"])
        self.stopped = bool(state["stopped"])
        self.stop_reason = state["stop_reason"]


def classify_recovery_outcome(
    criteria: Mapping[str, bool],
    *,
    not_applicable_reason: str | None = None,
) -> dict[str, Any]:
    """Classify a recovery attempt from explicit evidence-based criteria.

    Rule:
      - ``not_applicable`` when ``not_applicable_reason`` is supplied (baseline,
        control run, or a failure prevented before training).
      - ``not_recovered`` if any safety criterion fails: safe completion, finite
        parameters, finite final losses, or finite losses after the last
        recovery action.
      - ``recovered`` if every safety criterion holds AND subsequent optimizer
        updates succeeded AND validation quality reached the configured
        baseline-relative tolerance.
      - ``partially_recovered`` if the run is numerically safe but either no
        optimizer update happened after the last recovery action or validation
        quality did not meet the tolerance.
    """
    normalized = {key: bool(criteria.get(key, False)) for key in RECOVERY_CRITERIA}
    if not_applicable_reason is not None:
        return {
            "status": "not_applicable",
            "criteria": normalized,
            "summary": not_applicable_reason,
        }

    safety_keys = (
        "training_completed_safely",
        "parameters_finite",
        "final_losses_finite",
        "post_recovery_losses_finite",
    )
    safety_ok = all(normalized[key] for key in safety_keys)
    if not safety_ok:
        failed = [key for key in safety_keys if not normalized[key]]
        return {
            "status": "not_recovered",
            "criteria": normalized,
            "summary": "Numerical safety criteria failed: " + ", ".join(failed),
        }

    if normalized["subsequent_optimizer_updates"] and normalized["validation_quality_ok"]:
        return {
            "status": "recovered",
            "criteria": normalized,
            "summary": (
                "Run remained numerically safe, optimizer updates resumed after the last "
                "recovery action, and validation quality reached the configured tolerance."
            ),
        }

    reasons = []
    if not normalized["subsequent_optimizer_updates"]:
        reasons.append("no successful optimizer update after the last recovery action")
    if not normalized["validation_quality_ok"]:
        reasons.append("validation quality did not reach the configured tolerance")
    return {
        "status": "partially_recovered",
        "criteria": normalized,
        "summary": "Numerically safe, but " + "; ".join(reasons),
    }
