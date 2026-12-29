"""Experiment runner: baseline, controlled failure scenarios, comparison and resume check."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping

import torch

from .checkpoint import load_checkpoint, verify_restored_state
from .config import (
    Config,
    ExperimentSpec,
    load_experiment_suite,
    with_checkpoint_directory,
)
from .data import DatasetBundle, make_dataset, num_batches
from .failure_injection import build_injector, parameter_digest, run_invalid_input_checks
from .monitoring import make_event, parameter_report
from .recovery import classify_recovery_outcome
from .training import TrainingEngine

RECOVERY_ACTIONS = {
    "skipped_optimizer_update",
    "gradient_clipped",
    "reduce_learning_rate",
}


def _finite_or_none(value: float | None) -> float | None:
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _last_recovery_epoch(events: list[dict[str, Any]]) -> int | None:
    epochs = [
        int(event["epoch"])
        for event in events
        if event.get("epoch") is not None and event.get("recovery_action") in RECOVERY_ACTIONS
    ]
    return max(epochs) if epochs else None


def _build_metrics(
    summary: Mapping[str, Any],
    events: list[dict[str, Any]],
    final_val: Mapping[str, Any],
    test_eval: Mapping[str, Any],
    final_params,
) -> dict[str, Any]:
    history = summary["history"]

    def finite_values(key: str) -> list[float]:
        values = []
        for record in history:
            value = record.get(key)
            if value is not None and math.isfinite(float(value)):
                values.append(float(value))
        return values

    pre_means = finite_values("grad_norm_mean_pre_clip")
    pre_maxes = finite_values("grad_norm_max_pre_clip")
    post_means = finite_values("grad_norm_mean_post_clip")
    post_maxes = finite_values("grad_norm_max_post_clip")
    max_abs_grads = finite_values("max_abs_grad")

    def mean(values: list[float]) -> float | None:
        return float(sum(values) / len(values)) if values else None

    def maximum(values: list[float]) -> float | None:
        return float(max(values)) if values else None

    failure_events = [event for event in events if event.get("category") == "failure"]
    recovery_action_events = [event for event in events if event.get("recovery_action") not in (None, "none")]

    return {
        "initial_train_loss": _finite_or_none(history[0]["train_loss"]) if history else None,
        "final_train_loss": _finite_or_none(history[-1]["train_loss"]) if history else None,
        "best_val_loss": _finite_or_none(summary["best_val_loss"]),
        "best_epoch": summary["best_epoch"],
        "last_epoch_val_loss": _finite_or_none(history[-1]["val_loss"]) if history else None,
        "final_val_loss": _finite_or_none(final_val["loss"]) if final_val["finite"] else None,
        "final_val_loss_kind": final_val.get("kind", "nonfinite" if not final_val["finite"] else "finite"),
        "final_val_rmse": _finite_or_none(final_val["rmse"]) if final_val["finite"] else None,
        "final_val_mae": _finite_or_none(final_val["mae"]) if final_val["finite"] else None,
        "test_loss": _finite_or_none(test_eval["loss"]) if test_eval["finite"] else None,
        "test_rmse": _finite_or_none(test_eval["rmse"]) if test_eval["finite"] else None,
        "test_mae": _finite_or_none(test_eval["mae"]) if test_eval["finite"] else None,
        "test_loss_finite": bool(test_eval["finite"]),
        "epochs_requested": int(summary["requested_epochs"]),
        "epochs_completed": int(summary["completed_epochs"]),
        "stopped_early": bool(summary["stopped_early"]),
        "stop_reason": summary["stop_reason"],
        "aborted": bool(summary["aborted"]),
        "abort_reason": summary["abort_reason"],
        "restored_best_weights": bool(summary["restored_best_weights"]),
        "training_duration_sec": float(sum(float(r["epoch_duration_sec"]) for r in history)),
        "grad_norm_mean_pre_clip": mean(pre_means),
        "grad_norm_max_pre_clip": maximum(pre_maxes),
        "grad_norm_mean_post_clip": mean(post_means),
        "grad_norm_max_post_clip": maximum(post_maxes),
        "max_abs_grad": maximum(max_abs_grads),
        "num_detected_failures": len(failure_events),
        "num_recovery_actions": len(recovery_action_events),
        "num_nonfinite_events": sum(
            1 for event in failure_events if str(event.get("failure_type", "")).startswith("nonfinite")
        ),
        "num_exploding_gradient_events": sum(
            1 for event in failure_events if event.get("failure_type") == "exploding_gradients"
        ),
        "num_invalid_input_events": sum(
            1 for event in failure_events if event.get("failure_type") == "invalid_input"
        ),
        "skipped_optimizer_updates": int(summary["skipped_optimizer_updates"]),
        "gradient_clipped_steps": int(summary["gradient_clipped_steps"]),
        "successful_optimizer_updates": int(summary["successful_optimizer_updates"]),
        "num_lr_reductions": int(summary["num_lr_reductions"]),
        "lr_reductions": [dict(item) for item in summary["lr_reductions"]],
        "final_learning_rate": float(summary["final_learning_rate"]),
        "final_parameters_finite": bool(final_params.finite),
        "final_parameters_kind": final_params.kind,
        "num_batches_per_epoch": history[0]["num_batches"] if history else None,
    }


def _evaluate_outcome(
    *,
    spec: ExperimentSpec,
    summary: Mapping[str, Any],
    events: list[dict[str, Any]],
    metrics: Mapping[str, Any],
    final_val: Mapping[str, Any],
    final_params,
    baseline_result: Mapping[str, Any] | None,
    invalid_checks: Mapping[str, Any] | None,
    parameters_unchanged: bool | None,
) -> dict[str, Any]:
    history = summary["history"]
    last_recovery_epoch = _last_recovery_epoch(events)
    if last_recovery_epoch is None:
        post_records = list(history)
        subsequent_updates = 0
    else:
        post_records = [record for record in history if record["epoch"] > last_recovery_epoch]
        subsequent_updates = sum(int(record["successful_optimizer_updates"]) for record in post_records)

    post_losses_finite = all(
        bool(record["train_loss_finite"])
        and bool(record["val_loss_finite"])
        and int(record["nonfinite_events"]) == 0
        for record in post_records
    )

    training_completed_safely = (not summary["aborted"]) and int(summary["completed_epochs"]) > 0
    parameters_finite = bool(final_params.finite)
    last_record = history[-1] if history else None
    final_losses_finite = bool(
        final_val["finite"]
        and last_record is not None
        and bool(last_record["train_loss_finite"])
    )
    baseline_best = None
    if baseline_result is not None:
        baseline_best = baseline_result["metrics"]["best_val_loss"]
    tolerance = float(spec.config.evaluation.recovery_val_loss_relative_tolerance)
    allowed_best = (
        float(baseline_best) * (1.0 + tolerance)
        if baseline_best is not None and math.isfinite(float(baseline_best))
        else None
    )
    best_val = metrics["best_val_loss"]
    validation_quality_ok = bool(
        allowed_best is not None
        and best_val is not None
        and float(best_val) <= allowed_best
    )
    criteria = {
        "training_completed_safely": bool(training_completed_safely),
        "parameters_finite": bool(parameters_finite),
        "final_losses_finite": bool(final_losses_finite),
        "post_recovery_losses_finite": bool(post_losses_finite),
        "subsequent_optimizer_updates": bool(subsequent_updates > 0),
        "validation_quality_ok": bool(validation_quality_ok),
    }

    not_applicable_reason = None
    if spec.scenario == "baseline":
        not_applicable_reason = (
            "Baseline reference run: no failure was injected, so there is no recovery outcome to classify."
        )
    elif spec.is_control:
        not_applicable_reason = (
            "Control run with the relevant recovery mechanism disabled; it is reported for comparison "
            "and is not a recovery attempt."
        )
    elif spec.scenario == "invalid_input":
        prevention_ok = bool(
            invalid_checks is not None
            and invalid_checks.get("all_rejected", False)
            and parameters_unchanged
        )
        if prevention_ok:
            not_applicable_reason = (
                "Invalid batches were rejected at the input boundary before any model computation. "
                "No in-training recovery was required; clean training completed on valid data."
            )
        else:
            outcome = classify_recovery_outcome(
                {**criteria, "training_completed_safely": False}
            )
            outcome["summary"] = "Input validation failed to reject every malformed batch or model parameters changed."
            outcome["evidence"] = {
                "invalid_input_checks": invalid_checks,
                "parameters_unchanged": parameters_unchanged,
            }
            return outcome

    outcome = classify_recovery_outcome(criteria, not_applicable_reason=not_applicable_reason)
    if spec.scenario == "invalid_input":
        # A rejected batch is a prevention action, not an in-training recovery.
        outcome["criteria"] = criteria
    outcome["evidence"] = {
        "baseline_best_val_loss": baseline_best,
        "allowed_best_val_loss": allowed_best,
        "relative_tolerance": tolerance,
        "last_recovery_action_epoch": last_recovery_epoch,
        "post_recovery_epochs_checked": [record["epoch"] for record in post_records],
        "post_recovery_optimizer_updates": int(subsequent_updates),
        "final_val_loss": metrics["final_val_loss"],
        "final_test_loss": metrics["test_loss"],
        "final_parameters_finite": parameters_finite,
        "skipped_optimizer_updates": metrics["skipped_optimizer_updates"],
        "injections_expected": metrics["injections_expected"],
        "injections_applied": metrics["injections_applied"],
    }
    if spec.scenario == "invalid_input":
        outcome["evidence"]["invalid_input_checks"] = invalid_checks
        outcome["evidence"]["parameters_unchanged"] = parameters_unchanged
        if invalid_checks is not None:
            outcome["evidence"]["clean_training_matches_baseline"] = invalid_checks.get(
                "clean_training_matches_baseline"
            )
    return outcome


def run_single_experiment(
    spec: ExperimentSpec,
    data: DatasetBundle,
    *,
    baseline_result: Mapping[str, Any] | None,
    results_dir: Path,
) -> dict[str, Any]:
    cfg = spec.config
    if cfg.checkpoint.enabled:
        cfg = with_checkpoint_directory(cfg, results_dir / "checkpoints" / spec.name)

    n_batches = num_batches(data.train.n_samples, cfg.training.batch_size)
    injector = build_injector(
        spec.failure_injection,
        epochs=cfg.training.epochs,
        num_batches_per_epoch=n_batches,
    )
    engine = TrainingEngine(cfg, run_name=spec.name)

    invalid_checks: dict[str, Any] | None = None
    parameters_unchanged: bool | None = None
    pre_events: list[dict[str, Any]] = []

    if spec.scenario == "invalid_input":
        clean_x = data.train.x[: min(cfg.training.batch_size, data.train.n_samples)]
        clean_y = data.train.y[: min(cfg.training.batch_size, data.train.n_samples)]
        digest_before = parameter_digest(engine.model)
        invalid_checks = run_invalid_input_checks(
            clean_x, clean_y, cfg.data.input_dim, cfg.data.output_dim
        )
        digest_after = parameter_digest(engine.model)
        parameters_unchanged = bool(digest_before == digest_after)
        invalid_checks["parameters_unchanged"] = parameters_unchanged
        for case in invalid_checks["cases"]:
            pre_events.append(
                make_event(
                    failure_type="invalid_input",
                    epoch=None,
                    batch_index=None,
                    tensor_name="batch",
                    details={
                        "case": case["case"],
                        "description": case["description"],
                        "error_type": case["error_type"],
                    },
                    diagnostic=case["message"] or "malformed case was not rejected",
                    recovery_action="rejected_before_forward" if case["rejected"] else "none",
                    event_status="prevented" if case["rejected"] else "not_prevented",
                )
            )

    summary = engine.train(data.train, data.val, injector=injector)

    if injector is not None and hasattr(injector, "injections"):
        expected = len(injector.injections)
        if injector.applied_count != expected:
            raise RuntimeError(
                f"Experiment {spec.name!r}: expected {expected} injections but applied {injector.applied_count}; "
                "the scenario did not run as configured"
            )

    events = list(pre_events) + list(summary["events"])
    final_val = engine.evaluate_split(data.val, "val")
    test_eval = engine.evaluate_split(data.test, "test")
    final_params = parameter_report(engine.model)

    metrics = _build_metrics(summary, events, final_val, test_eval, final_params)
    metrics["injections_expected"] = (
        len(injector.injections) if injector is not None and hasattr(injector, "injections") else 0
    )
    metrics["injections_applied"] = (
        int(injector.applied_count) if injector is not None else 0
    )

    if spec.scenario == "invalid_input" and baseline_result is not None and invalid_checks is not None:
        base_metrics = baseline_result["metrics"]
        clean_match = bool(
            metrics["best_val_loss"] is not None
            and base_metrics["best_val_loss"] is not None
            and abs(float(metrics["best_val_loss"]) - float(base_metrics["best_val_loss"])) <= 1e-7
            and metrics["test_loss"] is not None
            and base_metrics["test_loss"] is not None
            and abs(float(metrics["test_loss"]) - float(base_metrics["test_loss"])) <= 1e-7
        )
        invalid_checks["clean_training_matches_baseline"] = clean_match

    outcome = _evaluate_outcome(
        spec=spec,
        summary=summary,
        events=events,
        metrics=metrics,
        final_val=final_val,
        final_params=final_params,
        baseline_result=baseline_result,
        invalid_checks=invalid_checks,
        parameters_unchanged=parameters_unchanged,
    )
    if spec.scenario == "invalid_input":
        # The rejection itself is the preventive action; the clean training is ordinary training.
        outcome["summary"] = (
            "Invalid batches were rejected at the input boundary before any model computation. "
            "No in-training recovery was required; clean training completed on valid data."
            if invalid_checks is not None
            and invalid_checks.get("all_rejected")
            and parameters_unchanged
            else outcome["summary"]
        )

    result: dict[str, Any] = {
        "name": spec.name,
        "description": spec.description,
        "scenario": spec.scenario,
        "is_control": bool(spec.is_control),
        "config": spec.config.to_dict(),
        "metrics": metrics,
        "recovery_outcome": outcome,
        "history": [dict(record) for record in summary["history"]],
        "events": events,
    }
    if invalid_checks is not None:
        result["invalid_input_checks"] = invalid_checks
    return result


def verify_resume_equivalence(
    base_config: Config,
    data: DatasetBundle,
    workdir: str | Path,
    *,
    pause_epoch: int = 2,
    total_epochs: int = 4,
) -> dict[str, Any]:
    """Compare uninterrupted training against pause -> checkpoint -> resume training."""
    workdir = Path(workdir)
    atol = float(base_config.evaluation.resume_equivalence_atol)

    def make_cfg(epochs: int, directory: Path) -> Config:
        return replace(
            base_config,
            training=replace(base_config.training, epochs=epochs),
            recovery=replace(
                base_config.recovery,
                early_stopping_enabled=False,
                restore_best_weights=False,
            ),
            checkpoint=replace(
                base_config.checkpoint,
                enabled=True,
                directory=str(directory),
                save_latest=True,
                save_best=True,
            ),
        )

    uninterrupted_dir = workdir / "uninterrupted"
    interrupted_dir = workdir / "interrupted"
    cfg_final = make_cfg(total_epochs, uninterrupted_dir)
    cfg_paused = make_cfg(pause_epoch, interrupted_dir)
    cfg_resumed = make_cfg(total_epochs, interrupted_dir)

    uninterrupted_engine = TrainingEngine(cfg_final, run_name="uninterrupted")
    uninterrupted_summary = uninterrupted_engine.train(data.train, data.val)

    paused_engine = TrainingEngine(cfg_paused, run_name="paused")
    paused_summary = paused_engine.train(data.train, data.val)
    latest_path = interrupted_dir / "latest.pt"
    if not latest_path.exists():
        raise RuntimeError(f"Resume verification failed: latest checkpoint was not written at {latest_path}")

    checkpoint = load_checkpoint(latest_path, map_location="cpu")
    checkpoint_report = verify_restored_state(checkpoint, paused_engine.model, paused_engine.optimizer)

    resumed_engine = TrainingEngine(cfg_resumed, run_name="resumed")
    resumed_summary = resumed_engine.train(data.train, data.val, resume_from=latest_path)

    saved_model = uninterrupted_engine.model.state_dict()
    resumed_model = resumed_engine.model.state_dict()
    max_param_diff = 0.0
    for key in saved_model:
        diff = (saved_model[key].detach().cpu().float() - resumed_model[key].detach().cpu().float()).abs().max()
        max_param_diff = max(max_param_diff, float(diff.item()))

    def optimizer_diff(opt_a, opt_b) -> float:
        state_a = opt_a.state_dict().get("state", {})
        state_b = opt_b.state_dict().get("state", {})
        if set(state_a) != set(state_b):
            return math.inf
        max_diff = 0.0
        for key in state_a:
            for subkey, value_a in state_a[key].items():
                value_b = state_b[key].get(subkey)
                if torch.is_tensor(value_a) and torch.is_tensor(value_b):
                    diff = (value_a.detach().cpu().double() - value_b.detach().cpu().double()).abs().max()
                elif isinstance(value_a, (int, float)) and isinstance(value_b, (int, float)):
                    diff = torch.tensor(abs(float(value_a) - float(value_b)))
                else:
                    continue
                max_diff = max(max_diff, float(diff.item()))
        return max_diff

    max_optimizer_diff = optimizer_diff(uninterrupted_engine.optimizer, resumed_engine.optimizer)

    hist_a = uninterrupted_summary["history"]
    hist_b = resumed_summary["history"]
    lengths_match = len(hist_a) == len(hist_b)
    epochs_match = [r["epoch"] for r in hist_a] == [r["epoch"] for r in hist_b]

    def max_history_diff(field: str) -> float:
        if not lengths_match:
            return math.inf
        max_diff = 0.0
        for record_a, record_b in zip(hist_a, hist_b):
            value_a = record_a.get(field)
            value_b = record_b.get(field)
            if value_a is None and value_b is None:
                continue
            if value_a is None or value_b is None:
                return math.inf
            max_diff = max(max_diff, abs(float(value_a) - float(value_b)))
        return max_diff

    max_train_loss_diff = max_history_diff("train_loss")
    max_val_loss_diff = max_history_diff("val_loss")
    max_lr_diff = max_history_diff("learning_rate")
    max_grad_diff = max_history_diff("grad_norm_mean_pre_clip")

    best_val_match = (
        uninterrupted_summary["best_val_loss"] is not None
        and resumed_summary["best_val_loss"] is not None
        and abs(float(uninterrupted_summary["best_val_loss"]) - float(resumed_summary["best_val_loss"])) <= atol
    )
    best_epoch_match = uninterrupted_summary["best_epoch"] == resumed_summary["best_epoch"]
    epochs_ok = resumed_summary["completed_epochs"] == total_epochs
    checkpoint_ok = bool(checkpoint_report.get("all_ok"))
    checkpoint_epoch_ok = int(checkpoint.get("epoch", -1)) == pause_epoch

    passed = bool(
        lengths_match
        and epochs_match
        and epochs_ok
        and checkpoint_ok
        and checkpoint_epoch_ok
        and max_param_diff <= atol
        and max_optimizer_diff <= atol
        and max_train_loss_diff <= atol
        and max_val_loss_diff <= atol
        and max_lr_diff <= atol
        and max_grad_diff <= atol
        and best_val_match
        and best_epoch_match
    )

    return {
        "pause_epoch": int(pause_epoch),
        "total_epochs": int(total_epochs),
        "paused_checkpoint_path": str(latest_path),
        "paused_checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "checkpoint_verification": checkpoint_report,
        "resumed_completed_epochs": int(resumed_summary["completed_epochs"]),
        "history_lengths_match": lengths_match,
        "epoch_sequences_match": epochs_match,
        "max_parameter_abs_diff": max_param_diff,
        "max_optimizer_state_abs_diff": max_optimizer_diff,
        "max_train_loss_abs_diff": max_train_loss_diff,
        "max_val_loss_abs_diff": max_val_loss_diff,
        "max_learning_rate_abs_diff": max_lr_diff,
        "max_grad_norm_abs_diff": max_grad_diff,
        "best_val_loss_match": bool(best_val_match),
        "best_epoch_match": bool(best_epoch_match),
        "tolerance": atol,
        "passed": passed,
    }


def run_experiment_suite(
    base_config: Config,
    specs: list[ExperimentSpec],
    results_dir: str | Path,
    *,
    include_resume_check: bool = False,
) -> dict[str, Any]:
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    ordered = [spec for spec in specs if spec.scenario == "baseline"] + [
        spec for spec in specs if spec.scenario != "baseline"
    ]
    data_cache: dict[str, DatasetBundle] = {}

    def get_data(config: Config) -> DatasetBundle:
        key = json.dumps(config.data.to_dict(), sort_keys=True)
        if key not in data_cache:
            data_cache[key] = make_dataset(config.data)
        return data_cache[key]

    results_by_name: dict[str, Any] = {}
    baseline_result: dict[str, Any] | None = None
    baseline_name: str | None = None

    for spec in ordered:
        data = get_data(spec.config)
        result = run_single_experiment(
            spec,
            data,
            baseline_result=baseline_result,
            results_dir=results_dir,
        )
        results_by_name[spec.name] = result
        if spec.scenario == "baseline" and baseline_result is None:
            baseline_result = result
            baseline_name = spec.name

    resume_check = None
    if include_resume_check:
        base_data = get_data(base_config)
        resume_check = verify_resume_equivalence(
            base_config,
            base_data,
            results_dir / "checkpoints" / "resume_verification",
        )

    return {
        "schema_version": 1,
        "baseline_experiment": baseline_name,
        "experiment_order": [spec.name for spec in ordered],
        "experiments": results_by_name,
        "resume_verification": resume_check,
    }


def run_experiments_from_file(
    path: str | Path,
    results_dir: str | Path,
    *,
    include_resume_check: bool = True,
) -> dict[str, Any]:
    base_config, specs = load_experiment_suite(path)
    return run_experiment_suite(
        base_config,
        specs,
        results_dir,
        include_resume_check=include_resume_check,
    )
