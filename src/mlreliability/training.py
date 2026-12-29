"""Reusable PyTorch training engine with monitoring, recovery and checkpointing."""

from __future__ import annotations

import copy
import math
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .checkpoint import (
    CheckpointError,
    apply_checkpoint,
    load_checkpoint,
    save_checkpoint,
    state_dict_to_cpu,
)
from .config import Config, ConfigError, validate_config
from .data import DatasetSplit, iter_batches, num_batches
from .failure_injection import BaseInjector
from .model import build_model, set_global_seed
from .monitoring import (
    InvalidInputError,
    check_tensor,
    gradient_report,
    make_event,
    parameter_report,
    validate_batch,
)
from .recovery import EarlyStopping, LearningRateGuard, clip_gradients


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        return torch.device("cuda")
    if device == "cpu":
        return torch.device("cpu")
    raise ConfigError(f"Unsupported device {device!r}")


class TrainingEngine:
    """Train a feed-forward network with numerical safety checks and recovery."""

    def __init__(
        self,
        config: Config,
        model: nn.Module | None = None,
        device: str | torch.device | None = None,
        run_name: str = "run",
    ) -> None:
        errors = validate_config(config)
        if errors:
            raise ConfigError("Invalid configuration:\n  - " + "\n  - ".join(errors))
        self.config = config
        self.run_name = run_name
        self.device = torch.device(device) if device is not None else resolve_device(config.training.device)
        set_global_seed(config.seed)
        if model is None:
            model = build_model(config)
        self.model = model.to(self.device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=float(config.training.lr),
            weight_decay=float(config.training.weight_decay),
        )
        self.loss_fn = nn.MSELoss()

        self.events: list[dict[str, Any]] = []
        self.history: list[dict[str, Any]] = []
        self.best_val_loss: float | None = None
        self.best_epoch: int | None = None
        self.skipped_optimizer_updates = 0
        self.gradient_clipped_steps = 0
        self.successful_optimizer_updates = 0
        self.consecutive_nonfinite_batches = 0
        self.stopped_early = False
        self.stop_reason: str | None = None
        self.aborted = False
        self.abort_reason: str | None = None
        self.restored_best_weights = False
        self.completed_epochs = 0

        r = config.recovery
        self.lr_guard: LearningRateGuard | None = None
        if r.lr_reduction_enabled:
            self.lr_guard = LearningRateGuard(
                patience=r.lr_patience,
                factor=r.lr_factor,
                min_lr=r.min_lr,
                min_delta=r.lr_min_delta,
            )
        self.early_stopping = EarlyStopping(
            enabled=r.early_stopping_enabled,
            patience=r.early_stopping_patience,
            min_delta=r.early_stopping_min_delta,
        )

        self._best_model_state: dict[str, torch.Tensor] | None = None
        self._best_optimizer_state: dict[str, Any] | None = None
        self._best_history: list[dict[str, Any]] | None = None
        self._best_snapshot_epoch: int | None = None

    # ------------------------------------------------------------------ helpers
    def current_lr(self) -> float:
        return float(self.optimizer.param_groups[0]["lr"])

    def _set_lr(self, lr: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = float(lr)

    def _snapshot_model(self) -> dict[str, torch.Tensor]:
        return {key: value.detach().cpu().clone() for key, value in self.model.state_dict().items()}

    def _update_best_snapshot(self, epoch: int) -> None:
        self._best_model_state = self._snapshot_model()
        self._best_optimizer_state = state_dict_to_cpu(self.optimizer.state_dict())
        self._best_history = [dict(item) for item in self.history]
        self._best_snapshot_epoch = epoch

    def _restore_best_snapshot(self) -> None:
        if self._best_model_state is None:
            return
        self.model.load_state_dict(self._best_model_state)
        self.restored_best_weights = True

    def _trainer_state(self) -> dict[str, Any]:
        return {
            "best_val_loss": self.best_val_loss,
            "best_epoch": self.best_epoch,
            "skipped_optimizer_updates": self.skipped_optimizer_updates,
            "gradient_clipped_steps": self.gradient_clipped_steps,
            "successful_optimizer_updates": self.successful_optimizer_updates,
            "consecutive_nonfinite_batches": self.consecutive_nonfinite_batches,
            "events": copy.deepcopy(self.events),
            "lr_guard": self.lr_guard.state_dict() if self.lr_guard is not None else None,
            "early_stopping": self.early_stopping.state_dict(),
            "stopped_early": self.stopped_early,
            "stop_reason": self.stop_reason,
            "aborted": self.aborted,
            "abort_reason": self.abort_reason,
            "restored_best_weights": self.restored_best_weights,
            "best_snapshot_epoch": self._best_snapshot_epoch,
        }

    def _best_extra(self) -> dict[str, Any]:
        return {
            "best_model_state_dict": copy.deepcopy(self._best_model_state),
            "best_optimizer_state_dict": copy.deepcopy(self._best_optimizer_state),
            "best_history": copy.deepcopy(self._best_history),
        }

    def _restore_trainer_state(self, checkpoint: dict[str, Any]) -> None:
        state = checkpoint["trainer_state"]
        self.best_val_loss = state.get("best_val_loss")
        self.best_epoch = state.get("best_epoch")
        self.skipped_optimizer_updates = int(state.get("skipped_optimizer_updates", 0))
        self.gradient_clipped_steps = int(state.get("gradient_clipped_steps", 0))
        self.successful_optimizer_updates = int(state.get("successful_optimizer_updates", 0))
        self.consecutive_nonfinite_batches = int(state.get("consecutive_nonfinite_batches", 0))
        self.events = [dict(item) for item in state.get("events", [])]
        self.stopped_early = bool(state.get("stopped_early", False))
        self.stop_reason = state.get("stop_reason")
        self.aborted = bool(state.get("aborted", False))
        self.abort_reason = state.get("abort_reason")
        self.restored_best_weights = bool(state.get("restored_best_weights", False))
        self.history = [dict(item) for item in checkpoint.get("history", [])]
        if self.lr_guard is not None and state.get("lr_guard") is not None:
            self.lr_guard.load_state_dict(state["lr_guard"])
        if state.get("early_stopping") is not None:
            self.early_stopping.load_state_dict(state["early_stopping"])

        extra = checkpoint.get("extra") or {}
        self._best_model_state = extra.get("best_model_state_dict")
        self._best_optimizer_state = extra.get("best_optimizer_state_dict")
        self._best_history = extra.get("best_history")
        self._best_snapshot_epoch = state.get("best_snapshot_epoch")

    def _save_checkpoint(self, path: Path, epoch: int, learning_rate: float) -> None:
        save_checkpoint(
            path,
            model=self.model,
            optimizer=self.optimizer,
            epoch=epoch,
            best_val_loss=self.best_val_loss,
            best_epoch=self.best_epoch,
            learning_rate=learning_rate,
            history=self.history,
            seed=self.config.seed,
            config=self.config,
            trainer_state=self._trainer_state(),
            extra=self._best_extra(),
        )

    def _apply_resume_checkpoint(self, resume_from: str | Path) -> int:
        checkpoint = load_checkpoint(resume_from, map_location=self.device)
        report = apply_checkpoint(checkpoint, self.model, self.optimizer)
        if not report.get("all_ok", False):
            raise CheckpointError(f"Checkpoint verification failed after loading {resume_from}: {report}")
        self._restore_trainer_state(checkpoint)
        try:
            rng_state = checkpoint["torch_rng_state"]
            if isinstance(rng_state, torch.Tensor):
                torch.set_rng_state(rng_state.cpu())
        except Exception:
            pass
        return int(checkpoint["epoch"])

    # ---------------------------------------------------------------- evaluation
    def evaluate(self, x: torch.Tensor, y: torch.Tensor, split_name: str = "eval") -> dict[str, Any]:
        """Evaluate the model without gradients. Always validates the inputs."""
        validate_batch(x, y, self.config.data.input_dim, self.config.data.output_dim)
        n = int(x.shape[0])
        was_training = self.model.training
        self.model.eval()
        total_sq = 0.0
        total_abs = 0.0
        chunk_size = max(int(self.config.training.batch_size), 1024)
        try:
            with torch.no_grad():
                for start in range(0, n, chunk_size):
                    xb = x[start : start + chunk_size].to(self.device)
                    yb = y[start : start + chunk_size].to(self.device)
                    pred = self.model(xb)
                    pred_check = check_tensor(pred.detach(), "predictions")
                    if not pred_check.finite:
                        sentinel = math.nan if pred_check.nan_count > 0 else math.inf
                        return {
                            "split": split_name,
                            "loss": sentinel,
                            "mse": sentinel,
                            "rmse": sentinel,
                            "mae": sentinel,
                            "n_samples": n,
                            "finite": False,
                            "kind": pred_check.kind,
                            "prediction_check": pred_check.to_dict(),
                        }
                    diff = pred.detach().to(torch.float64) - yb.detach().to(torch.float64)
                    total_sq += float((diff * diff).sum().item())
                    total_abs += float(diff.abs().sum().item())
        finally:
            if was_training:
                self.model.train()
        mse = total_sq / n
        return {
            "split": split_name,
            "loss": mse,
            "mse": mse,
            "rmse": math.sqrt(mse),
            "mae": total_abs / n,
            "n_samples": n,
            "finite": True,
            "kind": "finite",
            "prediction_check": None,
        }

    def evaluate_split(self, split: DatasetSplit, split_name: str = "eval") -> dict[str, Any]:
        return self.evaluate(split.x, split.y, split_name=split_name)

    # ------------------------------------------------------------------- training
    def train(
        self,
        train_split: DatasetSplit,
        val_split: DatasetSplit,
        *,
        injector: BaseInjector | None = None,
        resume_from: str | Path | None = None,
    ) -> dict[str, Any]:
        """Run (or resume) training and return a summary dictionary."""
        cfg = self.config
        if cfg.monitoring.check_inputs:
            try:
                validate_batch(train_split.x, train_split.y, cfg.data.input_dim, cfg.data.output_dim)
                validate_batch(val_split.x, val_split.y, cfg.data.input_dim, cfg.data.output_dim)
            except InvalidInputError as exc:
                raise InvalidInputError(f"Training/validation data failed validation: {exc}") from exc

        start_epoch = 1
        if resume_from is not None:
            last_checkpoint_epoch = self._apply_resume_checkpoint(resume_from)
            start_epoch = last_checkpoint_epoch + 1

        checkpoint_enabled = cfg.checkpoint.enabled
        checkpoint_dir = Path(cfg.checkpoint.directory)
        if checkpoint_enabled:
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
        latest_path = checkpoint_dir / "latest.pt"
        best_path = checkpoint_dir / "best.pt"

        grad_clip_norm = cfg.training.grad_clip_norm
        warn_threshold = cfg.monitoring.gradient_norm_warn_threshold
        max_consecutive = cfg.monitoring.max_consecutive_nonfinite_batches
        n_train_batches = num_batches(train_split.n_samples, cfg.training.batch_size)

        for epoch in range(start_epoch, cfg.training.epochs + 1):
            if self.aborted:
                break
            t0 = time.perf_counter()
            epoch_lr = self.current_lr()
            if injector is not None:
                if hasattr(injector, "batches_per_epoch") and injector.batches_per_epoch is None:
                    injector.batches_per_epoch = n_train_batches

            weighted_loss_sum = 0.0
            weighted_loss_count = 0
            finite_batch_count = 0
            pre_norms: list[float] = []
            post_norms: list[float] = []
            max_abs_grads: list[float] = []
            clip_steps_epoch = 0
            skipped_epoch = 0
            successful_epoch = 0
            nonfinite_events_epoch = 0
            exploding_events_epoch = 0
            injected_this_epoch = 0
            epoch_events_before = len(self.events)

            self.model.train()
            for batch_index, x_cpu, y_cpu in iter_batches(
                train_split,
                cfg.training.batch_size,
                cfg.seed,
                epoch,
                shuffle=cfg.training.shuffle,
            ):
                xb = x_cpu.to(self.device)
                yb = y_cpu.to(self.device)

                if cfg.monitoring.check_inputs:
                    validate_batch(xb, yb, cfg.data.input_dim, cfg.data.output_dim)

                self.optimizer.zero_grad(set_to_none=True)
                predictions = self.model(xb)
                pred_check = check_tensor(predictions.detach(), "predictions")
                if not pred_check.finite:
                    self.events.append(
                        make_event(
                            failure_type="nonfinite_prediction",
                            epoch=epoch,
                            batch_index=batch_index,
                            tensor_name="predictions",
                            details=pred_check.to_dict(),
                            diagnostic=(
                                f"Non-finite model predictions detected before loss: kind={pred_check.kind}, "
                                f"nan={pred_check.nan_count}, pos_inf={pred_check.pos_inf_count}, "
                                f"neg_inf={pred_check.neg_inf_count}"
                            ),
                            recovery_action="skipped_optimizer_update",
                            event_status="contained",
                        )
                    )
                    self._record_skip()
                    skipped_epoch += 1
                    nonfinite_events_epoch += 1
                    self.optimizer.zero_grad(set_to_none=True)
                    if self.aborted:
                        break
                    continue

                loss = self.loss_fn(predictions, yb)
                loss_injected = False
                if injector is not None:
                    loss, loss_injected = injector.apply_loss(loss, epoch, batch_index)
                    if loss_injected:
                        injected_this_epoch += 1

                loss_check = check_tensor(loss.detach(), "loss")
                if not loss_check.finite:
                    self.events.append(
                        make_event(
                            failure_type="nonfinite_loss",
                            epoch=epoch,
                            batch_index=batch_index,
                            tensor_name="loss",
                            details={
                                **loss_check.to_dict(),
                                "loss_injection_applied": loss_injected,
                            },
                            diagnostic=(
                                f"Non-finite loss detected before backward: kind={loss_check.kind}, "
                                f"nan={loss_check.nan_count}, pos_inf={loss_check.pos_inf_count}, "
                                f"neg_inf={loss_check.neg_inf_count}"
                            ),
                            recovery_action="skipped_optimizer_update",
                            event_status="contained",
                        )
                    )
                    self._record_skip()
                    skipped_epoch += 1
                    nonfinite_events_epoch += 1
                    self.optimizer.zero_grad(set_to_none=True)
                    if self.aborted:
                        break
                    continue

                loss.backward()

                if injector is not None:
                    if injector.perturb_gradients(self.model, epoch, batch_index):
                        injected_this_epoch += 1

                grad_before = gradient_report(self.model)
                if not grad_before.finite:
                    self.events.append(
                        make_event(
                            failure_type="nonfinite_gradient",
                            epoch=epoch,
                            batch_index=batch_index,
                            tensor_name="gradients",
                            details=grad_before.to_dict(),
                            diagnostic=(
                                f"Non-finite gradients detected before clipping/optimizer step: "
                                f"kind={grad_before.kind}, nonfinite_tensors={grad_before.nonfinite_parameter_names}"
                            ),
                            recovery_action="skipped_optimizer_update",
                            event_status="contained",
                        )
                    )
                    self._record_skip()
                    skipped_epoch += 1
                    nonfinite_events_epoch += 1
                    self.optimizer.zero_grad(set_to_none=True)
                    if self.aborted:
                        break
                    continue

                pre_norm = grad_before.global_l2_norm
                pre_norms.append(pre_norm)
                max_abs_grads.append(grad_before.max_abs_grad)

                if grad_clip_norm is not None:
                    clip_result = clip_gradients(self.model, grad_clip_norm, pre_report=grad_before)
                    post_report = clip_result.post_report
                    clipped = clip_result.clipped
                else:
                    clip_result = None
                    post_report = grad_before
                    clipped = False

                post_norm = post_report.global_l2_norm
                post_norms.append(post_norm)
                if clipped:
                    clip_steps_epoch += 1
                    self.gradient_clipped_steps += 1

                excessive = pre_norm > warn_threshold
                if excessive or loss_injected:
                    self.events.append(
                        make_event(
                            failure_type="exploding_gradients",
                            epoch=epoch,
                            batch_index=batch_index,
                            tensor_name="gradients",
                            details={
                                "pre_clip_global_l2_norm": pre_norm,
                                "pre_clip_max_abs_grad": grad_before.max_abs_grad,
                                "gradient_norm_warn_threshold": warn_threshold,
                                "gradient_clip_max_norm": float(grad_clip_norm) if grad_clip_norm is not None else None,
                                "clipped": clipped,
                                "post_clip_global_l2_norm": post_norm,
                                "post_clip_max_abs_grad": post_report.max_abs_grad,
                                "pre_clip_gradients_finite": True,
                                "post_clip_gradients_finite": post_report.finite,
                                "loss_injection_applied": loss_injected,
                            },
                            diagnostic=(
                                f"Excessive gradient norm detected: pre-clip L2={pre_norm:.6g} "
                                f"(warn threshold={warn_threshold:.6g}, clip max={grad_clip_norm}); "
                                f"post-clip L2={post_norm:.6g}, clipped={clipped}"
                            ),
                            recovery_action="gradient_clipped" if clipped else "none",
                            event_status=(
                                "mitigated" if clipped and post_report.finite
                                else ("uncontained" if not post_report.finite else "detected_no_action")
                            ),
                        )
                    )
                    exploding_events_epoch += 1

                if not post_report.finite:
                    self.events.append(
                        make_event(
                            failure_type="nonfinite_gradient",
                            epoch=epoch,
                            batch_index=batch_index,
                            tensor_name="gradients",
                            details=post_report.to_dict(),
                            diagnostic=(
                                f"Non-finite gradients remain after clipping: kind={post_report.kind}; "
                                "optimizer step skipped"
                            ),
                            recovery_action="skipped_optimizer_update",
                            event_status="contained",
                        )
                    )
                    self._record_skip()
                    skipped_epoch += 1
                    nonfinite_events_epoch += 1
                    self.optimizer.zero_grad(set_to_none=True)
                    if self.aborted:
                        break
                    continue

                self.optimizer.step()
                self.consecutive_nonfinite_batches = 0

                param_check = parameter_report(self.model)
                if not param_check.finite:
                    self.events.append(
                        make_event(
                            failure_type="nonfinite_parameter",
                            epoch=epoch,
                            batch_index=batch_index,
                            tensor_name="parameters",
                            details=param_check.to_dict(),
                            diagnostic=(
                                f"Model parameters became non-finite after optimizer.step(): kind={param_check.kind}; "
                                "training aborted safely"
                            ),
                            recovery_action="stop_training",
                            event_status="unrecoverable",
                        )
                    )
                    self.aborted = True
                    self.abort_reason = "non-finite model parameters after optimizer step"
                    nonfinite_events_epoch += 1
                    break

                successful_epoch += 1
                self.successful_optimizer_updates += 1
                if loss_check.finite:
                    loss_value = float(loss.detach().item())
                    weighted_loss_sum += loss_value * int(xb.shape[0])
                    weighted_loss_count += int(xb.shape[0])
                    finite_batch_count += 1

            if self.aborted:
                break

            train_loss = (weighted_loss_sum / weighted_loss_count) if weighted_loss_count > 0 else None
            val_eval = self.evaluate(val_split.x, val_split.y, split_name="val")
            val_loss = float(val_eval["loss"])
            val_finite = bool(val_eval["finite"]) and math.isfinite(val_loss)
            if not val_finite:
                if "prediction_check" in val_eval and val_eval["prediction_check"]:
                    details = val_eval["prediction_check"]
                else:
                    details = {"kind": val_eval.get("kind", "nonfinite"), "split": "val"}
                self.events.append(
                    make_event(
                        failure_type="nonfinite_validation_loss",
                        epoch=epoch,
                        batch_index=None,
                        tensor_name="validation_loss",
                        details=details,
                        diagnostic=f"Validation loss is non-finite at epoch {epoch}: kind={val_eval.get('kind')}",
                        recovery_action="none",
                        event_status="detected",
                    )
                )
                nonfinite_events_epoch += 1

            lr_reduction_event = None
            if self.lr_guard is not None:
                lr_reduction_event = self.lr_guard.step(val_loss, epoch, self.current_lr())
                if lr_reduction_event is not None:
                    self._set_lr(lr_reduction_event["new_lr"])
                    self.events.append(
                        make_event(
                            failure_type="learning_rate_reduction",
                            epoch=epoch,
                            batch_index=None,
                            tensor_name="learning_rate",
                            details=lr_reduction_event,
                            diagnostic=lr_reduction_event["reason"],
                            recovery_action="reduce_learning_rate",
                            event_status="applied",
                            category="recovery",
                        )
                    )

            stop_now = self.early_stopping.step(val_loss, epoch)
            if stop_now:
                self.stopped_early = True
                self.stop_reason = self.early_stopping.stop_reason
                self.events.append(
                    make_event(
                        failure_type="early_stopping",
                        epoch=epoch,
                        batch_index=None,
                        tensor_name="validation_loss",
                        details={
                            "best_loss": self.early_stopping.best_loss,
                            "best_epoch": self.early_stopping.best_epoch,
                            "patience": self.early_stopping.patience,
                            "min_delta": self.early_stopping.min_delta,
                            "num_bad_epochs": self.early_stopping.num_bad_epochs,
                        },
                        diagnostic=self.early_stopping.stop_reason or "early stopping triggered",
                        recovery_action=(
                            "stop_training_and_restore_best_weights"
                            if cfg.recovery.restore_best_weights
                            else "stop_training"
                        ),
                        event_status="applied",
                        category="recovery",
                    )
                )

            lr_after = self.current_lr()
            duration = time.perf_counter() - t0
            record: dict[str, Any] = {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_loss_finite": train_loss is not None and math.isfinite(train_loss),
                "val_loss": val_loss if val_finite else None,
                "val_loss_finite": val_finite,
                "val_loss_kind": "finite" if val_finite else str(val_eval.get("kind", "nonfinite")),
                "learning_rate": epoch_lr,
                "learning_rate_after": lr_after,
                "lr_reduced_this_epoch": lr_reduction_event is not None,
                "grad_norm_mean_pre_clip": float(sum(pre_norms) / len(pre_norms)) if pre_norms else None,
                "grad_norm_max_pre_clip": float(max(pre_norms)) if pre_norms else None,
                "grad_norm_mean_post_clip": float(sum(post_norms) / len(post_norms)) if post_norms else None,
                "grad_norm_max_post_clip": float(max(post_norms)) if post_norms else None,
                "max_abs_grad": float(max(max_abs_grads)) if max_abs_grads else None,
                "grad_clipped_steps": clip_steps_epoch,
                "skipped_optimizer_updates": skipped_epoch,
                "successful_optimizer_updates": successful_epoch,
                "nonfinite_events": nonfinite_events_epoch,
                "exploding_gradient_events": exploding_events_epoch,
                "injected_events": injected_this_epoch,
                "num_batches": n_train_batches,
                "finite_batches": finite_batch_count,
                "epoch_duration_sec": duration,
            }
            self.history.append(record)
            self.completed_epochs = epoch

            new_best = val_finite and (self.best_val_loss is None or val_loss < self.best_val_loss)
            if new_best:
                self.best_val_loss = val_loss
                self.best_epoch = epoch
                self._update_best_snapshot(epoch)

            if checkpoint_enabled and cfg.checkpoint.save_best and new_best:
                self._save_checkpoint(best_path, epoch=epoch, learning_rate=lr_after)

            if checkpoint_enabled and cfg.checkpoint.save_latest:
                self._save_checkpoint(latest_path, epoch=epoch, learning_rate=lr_after)

            if stop_now:
                break

        # Restore the best validation weights for final model quality.
        if cfg.recovery.restore_best_weights and self._best_model_state is not None and not self.aborted:
            self._restore_best_snapshot()

        return self.summary()

    def _record_skip(self) -> None:
        self.skipped_optimizer_updates += 1
        self.consecutive_nonfinite_batches += 1
        if self.consecutive_nonfinite_batches >= self.config.monitoring.max_consecutive_nonfinite_batches:
            if not self.aborted:
                self.events.append(
                    make_event(
                        failure_type="training_aborted",
                        epoch=self.history[-1]["epoch"] + 1 if self.history else 1,
                        batch_index=None,
                        tensor_name="training",
                        details={"consecutive_nonfinite_batches": self.consecutive_nonfinite_batches},
                        diagnostic=(
                            f"Training aborted after {self.consecutive_nonfinite_batches} consecutive "
                            "non-finite batches"
                        ),
                        recovery_action="stop_training",
                        event_status="unrecoverable",
                    )
                )
            self.aborted = True
            self.abort_reason = (
                f"aborted after {self.consecutive_nonfinite_batches} consecutive non-finite batches"
            )

    def summary(self) -> dict[str, Any]:
        last = self.history[-1] if self.history else None
        return {
            "run_name": self.run_name,
            "requested_epochs": int(self.config.training.epochs),
            "completed_epochs": int(self.completed_epochs),
            "stopped_early": bool(self.stopped_early),
            "stop_reason": self.stop_reason or self.abort_reason or (
                "completed configured epochs" if not self.aborted else self.abort_reason
            ),
            "aborted": bool(self.aborted),
            "abort_reason": self.abort_reason,
            "restored_best_weights": bool(self.restored_best_weights),
            "best_val_loss": self.best_val_loss,
            "best_epoch": self.best_epoch,
            "final_learning_rate": self.current_lr(),
            "last_train_loss": last["train_loss"] if last else None,
            "last_val_loss": last["val_loss"] if last else None,
            "skipped_optimizer_updates": int(self.skipped_optimizer_updates),
            "gradient_clipped_steps": int(self.gradient_clipped_steps),
            "successful_optimizer_updates": int(self.successful_optimizer_updates),
            "num_lr_reductions": len(self.lr_guard.reductions) if self.lr_guard is not None else 0,
            "lr_reductions": (
                [dict(item) for item in self.lr_guard.reductions] if self.lr_guard is not None else []
            ),
            "history": [dict(item) for item in self.history],
            "events": [dict(item) for item in self.events],
        }
