"""Checkpoint saving, safe loading, state verification and resume support."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn

from .config import Config

CHECKPOINT_FORMAT_VERSION = 1

_REQUIRED_KEYS = (
    "format_version",
    "epoch",
    "best_val_loss",
    "best_epoch",
    "learning_rate",
    "seed",
    "config",
    "model_state_dict",
    "optimizer_state_dict",
    "history",
    "trainer_state",
    "torch_rng_state",
)


class CheckpointError(RuntimeError):
    """Raised when a checkpoint is missing, corrupted or structurally invalid."""


def _validate_payload(payload: Any, path: str | Path) -> None:
    if not isinstance(payload, Mapping):
        raise CheckpointError(f"Checkpoint {path} does not contain a mapping payload")
    missing = [key for key in _REQUIRED_KEYS if key not in payload]
    if missing:
        raise CheckpointError(f"Checkpoint {path} is missing required keys: {missing}")
    if payload["format_version"] != CHECKPOINT_FORMAT_VERSION:
        raise CheckpointError(
            f"Unsupported checkpoint format_version {payload['format_version']!r} "
            f"(expected {CHECKPOINT_FORMAT_VERSION})"
        )
    epoch = payload["epoch"]
    if not isinstance(epoch, int) or isinstance(epoch, bool) or epoch < 0:
        raise CheckpointError(f"Checkpoint epoch must be a non-negative integer, got {epoch!r}")
    lr = payload["learning_rate"]
    if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not math.isfinite(float(lr)) or lr <= 0:
        raise CheckpointError(f"Checkpoint learning_rate must be finite and > 0, got {lr!r}")
    seed = payload["seed"]
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise CheckpointError(f"Checkpoint seed must be a non-negative integer, got {seed!r}")
    if not isinstance(payload["model_state_dict"], Mapping):
        raise CheckpointError("Checkpoint model_state_dict must be a mapping")
    for key, value in payload["model_state_dict"].items():
        if not isinstance(value, torch.Tensor):
            raise CheckpointError(f"Checkpoint model_state_dict[{key!r}] is not a tensor")
    if not isinstance(payload["optimizer_state_dict"], Mapping):
        raise CheckpointError("Checkpoint optimizer_state_dict must be a mapping")
    if not isinstance(payload["history"], list):
        raise CheckpointError("Checkpoint history must be a list")
    if not isinstance(payload["trainer_state"], Mapping):
        raise CheckpointError("Checkpoint trainer_state must be a mapping")
    if not isinstance(payload["config"], Mapping):
        raise CheckpointError("Checkpoint config must be a mapping")
    if not isinstance(payload["torch_rng_state"], torch.Tensor):
        raise CheckpointError("Checkpoint torch_rng_state must be a tensor")


def save_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_val_loss: float | None,
    best_epoch: int | None,
    learning_rate: float,
    history: list[dict[str, Any]],
    seed: int,
    config: Config | Mapping[str, Any],
    trainer_state: Mapping[str, Any],
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically save a full training checkpoint (model, optimizer and run state)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    config_dict = config.to_dict() if isinstance(config, Config) else dict(config)
    payload: dict[str, Any] = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "epoch": int(epoch),
        "best_val_loss": None if best_val_loss is None else float(best_val_loss),
        "best_epoch": None if best_epoch is None else int(best_epoch),
        "learning_rate": float(learning_rate),
        "seed": int(seed),
        "config": config_dict,
        "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "optimizer_state_dict": state_dict_to_cpu(optimizer.state_dict()),
        "history": [dict(item) for item in history],
        "trainer_state": _to_plain(trainer_state),
        "torch_rng_state": torch.get_rng_state().clone(),
        "extra": _to_plain(extra or {}),
    }
    tmp_path = path.with_name(path.name + ".tmp")
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return path


def state_dict_to_cpu(state: Any) -> Any:
    if torch.is_tensor(state):
        return state.detach().cpu().clone()
    if isinstance(state, Mapping):
        return {key: state_dict_to_cpu(value) for key, value in state.items()}
    if isinstance(state, list):
        return [state_dict_to_cpu(value) for value in state]
    if isinstance(state, tuple):
        return tuple(state_dict_to_cpu(value) for value in state)
    return state


def _to_plain(value: Any) -> Any:
    """Convert mappings/lists to plain dict/list copies (values are primitives/tensors)."""
    if isinstance(value, Mapping):
        return {key: _to_plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_plain(item) for item in value]
    return value


def load_checkpoint(
    path: str | Path,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load a checkpoint with ``weights_only=True`` and validate its schema.

    Trust assumptions: ``weights_only=True`` prevents arbitrary Python object
    deserialization, but checkpoint files are still external input. Only load
    checkpoints you created or trust, because a malicious file could be huge
    (memory exhaustion) or contain unexpected tensors.
    """
    path = Path(path)
    if not path.exists():
        raise CheckpointError(f"Checkpoint file not found: {path}")
    try:
        payload = torch.load(path, map_location=map_location, weights_only=True)
    except Exception as exc:  # torch raises several exception types for bad files
        raise CheckpointError(f"Could not load checkpoint {path}: {exc}") from exc
    _validate_payload(payload, path)
    return dict(payload)


def _move_optimizer_state_to_device(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    for state in optimizer.state.values():
        for key, value in list(state.items()):
            if torch.is_tensor(value):
                state[key] = value.to(device)


def apply_checkpoint(
    checkpoint: Mapping[str, Any],
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, Any]:
    """Load model (and optionally optimizer) state into live objects and verify it."""
    try:
        model.load_state_dict(checkpoint["model_state_dict"])
    except Exception as exc:
        raise CheckpointError(f"Failed to load model state from checkpoint: {exc}") from exc
    if optimizer is not None:
        try:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        except Exception as exc:
            raise CheckpointError(f"Failed to load optimizer state from checkpoint: {exc}") from exc
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")
        _move_optimizer_state_to_device(optimizer, device)
    return verify_restored_state(checkpoint, model, optimizer)


def restore_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    map_location: str | torch.device = "cpu",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load a checkpoint file, apply it and return ``(checkpoint, verification_report)``."""
    checkpoint = load_checkpoint(path, map_location=map_location)
    report = apply_checkpoint(checkpoint, model, optimizer)
    return checkpoint, report


def _tensors_match(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.shape != b.shape:
        return False
    return bool(torch.equal(a.detach().cpu(), b.detach().cpu()))


def _values_match(current: Any, saved: Any) -> bool:
    if torch.is_tensor(current) or torch.is_tensor(saved):
        if not (torch.is_tensor(current) and torch.is_tensor(saved)):
            return False
        return _tensors_match(current, saved)
    if isinstance(current, Mapping) and isinstance(saved, Mapping):
        if set(current.keys()) != set(saved.keys()):
            return False
        return all(_values_match(current[key], saved[key]) for key in current)
    if isinstance(current, (list, tuple)) and isinstance(saved, (list, tuple)):
        if len(current) != len(saved):
            return False
        return all(_values_match(a, b) for a, b in zip(current, saved))
    if isinstance(current, float) and isinstance(saved, float):
        if math.isnan(current) and math.isnan(saved):
            return True
    return current == saved


def verify_restored_state(
    checkpoint: Mapping[str, Any],
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, Any]:
    """Compare live model/optimizer state against the checkpoint contents."""
    saved_model = checkpoint["model_state_dict"]
    current_model = model.state_dict()
    model_mismatch = []
    for key in saved_model:
        if key not in current_model or not _tensors_match(current_model[key], saved_model[key]):
            model_mismatch.append(key)
    for key in current_model:
        if key not in saved_model:
            model_mismatch.append(key)
    model_weights_match = len(model_mismatch) == 0

    report: dict[str, Any] = {
        "model_weights_match": model_weights_match,
        "model_mismatch_keys": model_mismatch,
        "optimizer_checked": optimizer is not None,
        "optimizer_state_match": False,
        "optimizer_param_groups_match": False,
        "optimizer_state_nonempty": False,
        "optimizer_state_entries": 0,
        "optimizer_mismatch_keys": [],
        "learning_rate_matches": False,
        "saved_epoch": checkpoint.get("epoch"),
        "saved_seed": checkpoint.get("seed"),
    }

    if optimizer is not None:
        saved_opt = checkpoint["optimizer_state_dict"]
        current_opt = optimizer.state_dict()
        saved_state = saved_opt.get("state", {})
        current_state = current_opt.get("state", {})
        report["optimizer_state_entries"] = len(current_state)
        report["optimizer_state_nonempty"] = len(current_state) > 0 and len(saved_state) > 0

        mismatch_keys = []
        if set(saved_state.keys()) != set(current_state.keys()):
            mismatch_keys.append("state_keys")
        else:
            for key in saved_state:
                if not _values_match(current_state[key], saved_state[key]):
                    mismatch_keys.append(f"state[{key}]")
        report["optimizer_state_match"] = len(mismatch_keys) == 0
        report["optimizer_mismatch_keys"] = mismatch_keys

        groups_match = _values_match(current_opt.get("param_groups", []), saved_opt.get("param_groups", []))
        if not groups_match:
            report["optimizer_mismatch_keys"] = mismatch_keys + ["param_groups"]
        report["optimizer_param_groups_match"] = groups_match

        lrs = [float(group.get("lr", math.nan)) for group in current_opt.get("param_groups", [])]
        report["learning_rate_matches"] = all(
            math.isfinite(lr) and abs(lr - float(checkpoint["learning_rate"])) <= 1e-12 for lr in lrs
        )

    optimizer_ok = (
        report["optimizer_state_match"]
        and report["optimizer_param_groups_match"]
        and report["learning_rate_matches"]
        and (report["optimizer_state_nonempty"] if checkpoint["optimizer_state_dict"].get("state") else True)
    ) if optimizer is not None else True
    report["all_ok"] = bool(model_weights_match and optimizer_ok)
    return report


def read_optimizer_state_entries(optimizer: torch.optim.Optimizer) -> int:
    return len(optimizer.state_dict().get("state", {}))
