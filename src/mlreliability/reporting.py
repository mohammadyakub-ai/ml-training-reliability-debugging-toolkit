"""Serialization, failure log, recovery report and plots from actual experiment data."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PLOT_FILENAMES = (
    "loss_curves.png",
    "gradient_norms.png",
    "learning_rate_schedule.png",
    "baseline_vs_recovery.png",
)


def json_safe(value: Any) -> Any:
    """Recursively convert values to strict-JSON-safe Python objects.

    Non-finite floats (NaN, +Inf, -Inf) are converted to None because standard
    JSON has no representation for them.
    """
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    # numpy scalars / torch scalars
    if hasattr(value, "item"):
        try:
            return json_safe(value.item())
        except Exception:
            pass
    return str(value)


def write_results_json(results: Mapping[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = json_safe(results)
    text = json.dumps(clean, indent=2, allow_nan=False)
    path.write_text(text + "\n")
    return path


def write_results_csv(results: Mapping[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "experiment",
        "scenario",
        "is_control",
        "recovery_outcome",
        "epochs_completed",
        "stopped_early",
        "aborted",
        "initial_train_loss",
        "final_train_loss",
        "best_val_loss",
        "best_epoch",
        "final_val_loss",
        "test_loss",
        "test_rmse",
        "final_parameters_finite",
        "training_duration_sec",
        "grad_norm_mean_pre_clip",
        "grad_norm_max_pre_clip",
        "grad_norm_mean_post_clip",
        "grad_norm_max_post_clip",
        "max_abs_grad",
        "num_detected_failures",
        "num_recovery_actions",
        "skipped_optimizer_updates",
        "gradient_clipped_steps",
        "num_lr_reductions",
        "final_learning_rate",
    ]
    experiments = results.get("experiments", {})
    order = results.get("experiment_order") or list(experiments.keys())
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for name in order:
            result = experiments[name]
            metrics = result["metrics"]
            row: dict[str, Any] = {
                "experiment": name,
                "scenario": result["scenario"],
                "is_control": result.get("is_control", False),
                "recovery_outcome": result["recovery_outcome"]["status"],
            }
            for column in columns:
                if column in row:
                    continue
                value = metrics.get(column)
                if value is None:
                    row[column] = ""
                elif isinstance(value, bool):
                    row[column] = str(value)
                elif isinstance(value, float):
                    row[column] = f"{value:.12g}"
                else:
                    row[column] = value
            writer.writerow(row)
    return path


def collect_failure_log(results: Mapping[str, Any]) -> list[dict[str, Any]]:
    experiments = results.get("experiments", {})
    order = results.get("experiment_order") or list(experiments.keys())
    entries: list[dict[str, Any]] = []
    for name in order:
        result = experiments[name]
        outcome = result["recovery_outcome"]["status"]
        for event in result.get("events", []):
            entry = dict(event)
            entry["experiment"] = name
            entry["scenario"] = result.get("scenario")
            entry["is_control"] = bool(result.get("is_control", False))
            entry["scenario_outcome"] = outcome
            entry["final_outcome"] = outcome
            entries.append(entry)
    return entries


def write_failure_log(results: Mapping[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "experiment_order": results.get("experiment_order", []),
        "events": collect_failure_log(results),
    }
    path.write_text(json.dumps(json_safe(payload), indent=2, allow_nan=False) + "\n")
    return path


def _fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return str(value)
        return f"{value:.{digits}g}"
    return str(value)


def _outcome_line(result: Mapping[str, Any]) -> str:
    outcome = result["recovery_outcome"]
    line = f"**Outcome:** `{outcome['status']}` — {outcome.get('summary', '')}"
    return line


def _criteria_sentence(result: Mapping[str, Any]) -> str:
    criteria = result["recovery_outcome"].get("criteria", {})
    if not criteria:
        return "No criteria recorded."
    return "Criteria: " + ", ".join(f"`{key}={bool(value)}`" for key, value in criteria.items()) + "."


def _nonfinite_events(result: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return [e for e in result.get("events", []) if e.get("failure_type") == "nonfinite_loss"]


def _exploding_events(result: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return [e for e in result.get("events", []) if e.get("failure_type") == "exploding_gradients"]


def _lr_reduction_events(result: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return [e for e in result.get("events", []) if e.get("failure_type") == "learning_rate_reduction"]


def _metrics_summary_line(result: Mapping[str, Any]) -> str:
    m = result["metrics"]
    return (
        f"Best val loss={_fmt(m['best_val_loss'])} (epoch {m['best_epoch']}), "
        f"final val loss={_fmt(m['final_val_loss'])}, test loss={_fmt(m['test_loss'])}, "
        f"completed epochs={m['epochs_completed']}/{m['epochs_requested']}, "
        f"skipped updates={m['skipped_optimizer_updates']}, LR reductions={m['num_lr_reductions']}, "
        f"clipped steps={m['gradient_clipped_steps']}, final params finite={m['final_parameters_finite']}."
    )


def _evidence_line(result: Mapping[str, Any]) -> str:
    evidence = result["recovery_outcome"].get("evidence", {})
    m = result["metrics"]
    return (
        f"Baseline best val={_fmt(evidence.get('baseline_best_val_loss'))}, "
        f"allowed best val={_fmt(evidence.get('allowed_best_val_loss'))} "
        f"(relative tolerance={_fmt(evidence.get('relative_tolerance'))}); "
        f"last recovery action epoch={_fmt(evidence.get('last_recovery_action_epoch'))}; "
        f"post-recovery optimizer updates={_fmt(evidence.get('post_recovery_optimizer_updates'))}; "
        f"injections applied={m['injections_applied']}/{m['injections_expected']}; "
        f"final parameters finite={m['final_parameters_finite']}; "
        f"test loss finite={m['test_loss_finite']}. "
        + _criteria_sentence(result)
    )


def _scenario_table_rows(result: Mapping[str, Any], baseline: Mapping[str, Any] | None) -> list[tuple[str, str]]:
    scenario = result["scenario"]
    m = result["metrics"]
    outcome = result["recovery_outcome"]["status"]
    events = result.get("events", [])
    baseline_best = baseline["metrics"]["best_val_loss"] if baseline is not None else None
    is_control = bool(result.get("is_control", False))

    if scenario == "nonfinite_loss":
        nf = _nonfinite_events(result)
        positions = "; ".join(
            f"epoch {e['epoch']} batch {e['batch_index']} kind={e['details'].get('kind')}"
            for e in nf
        ) or "none recorded"
        failed = (
            f"{len(nf)} non-finite loss injection(s) were observed: {positions}. "
            if nf
            else "The configured non-finite loss injection was not observed (injection not applied). "
        )
        why = (
            "The injector replaces the batch loss with NaN, +Inf or -Inf at the configured batch. "
            "In real training, non-finite losses arise from overflow, division by zero, invalid data, "
            "log(0) or unstable parameter updates that make activations/losses leave the finite float range."
        )
        detected = (
            f"Before backward, `check_tensor`/`torch.isfinite` inspected the scalar loss and classified "
            f"NaN, +Inf and -Inf; {m['num_nonfinite_events']} non-finite failure events were recorded in the failure log."
        )
        recovery = (
            "`optimizer.zero_grad` and a skipped optimizer update: the non-finite loss never reached "
            "`loss.backward()` or `optimizer.step()`, so parameters and Adam moments were untouched. "
            f"Skipped updates={m['skipped_optimizer_updates']}."
        )
        why_work = (
            "If a loss is non-finite, its gradient is also non-finite (or undefined). Updating parameters with it "
            "would poison weights and optimizer moments with NaN/Inf. Skipping the step preserves finite state "
            "and lets later finite batches continue. LR reduction/early stopping are still available if the "
            "symptom persists."
        )
        when_fail = (
            "Skipping does not fix the root cause. If every batch is non-finite, or if weights were already "
            "corrupted by a previous finite-but-overflowing step, skipping alone cannot recover. It also does "
            "not help if invalid values enter the model through inputs rather than the loss, or if a check is "
            "bypassed before the optimizer update."
        )
    elif scenario == "exploding_gradients":
        exp = _exploding_events(result)
        if exp:
            worst = max(exp, key=lambda e: e["details"].get("pre_clip_global_l2_norm", 0.0))
            details = worst["details"]
            first_positions = "; ".join(f"epoch {e['epoch']} batch {e['batch_index']}" for e in exp[:5])
            more = "" if len(exp) <= 5 else f" (+{len(exp) - 5} more)"
            failed = (
                f"{len(exp)} excessive-gradient event(s) were detected (first at {first_positions}{more}). "
                f"Largest pre-clip global L2 norm={_fmt(details.get('pre_clip_global_l2_norm'))} at epoch "
                f"{worst['epoch']} batch {worst['batch_index']}; clipped={details.get('clipped')}; "
                f"post-clip global L2 norm={_fmt(details.get('post_clip_global_l2_norm'))}."
            )
        else:
            failed = "No excessive-gradient event was recorded."
        why = (
            "The controlled loss-scale injector multiplied one batch loss by a large finite factor, scaling "
            "all gradients by that factor. In real training, exploding gradients come from unstable large "
            "weights, excessive learning rates, deep/RNN repeated products, or overflow-prone loss scaling."
        )
        detected = (
            "`gradient_report` computes the global L2 norm by accumulating squared gradients in float64, "
            "plus maximum absolute gradient and NaN/Inf counts, before and after clipping. A finite norm above "
            f"the warning threshold ({_fmt(result['config']['monitoring']['gradient_norm_warn_threshold'])}) "
            "raises an `exploding_gradients` event that records pre-clip and post-clip values."
        )
        clip_cfg = result["config"]["training"]["grad_clip_norm"]
        if clip_cfg is None or is_control and m["gradient_clipped_steps"] == 0:
            recovery = (
                "No gradient clipping was applied in this control run (grad_clip_norm is null); "
                f"clipped steps over the run={m['gradient_clipped_steps']}."
            )
        else:
            recovery = (
                f"`torch.nn.utils.clip_grad_norm_` with max_norm={_fmt(clip_cfg)} "
                f"(clipped steps over the run={m['gradient_clipped_steps']}). "
                "The pre-clip and post-clip global norms are recorded in the event."
            )
        why_work = (
            "Gradient clipping rescales all gradients by one positive scalar so the global L2 norm is at most "
            "max_norm before `optimizer.step()`. It preserves the gradient direction while bounding the update. "
            "Adam is only approximately invariant to gradient scale: an enormous unclipped gradient makes every "
            "coordinate's normalized update large at once and heavily distorts Adam's moments, whereas clipping "
            "keeps that batch from dominating the step (compare with the unclipped control)."
        )
        when_fail = (
            "Clipping treats the symptom, not the cause: it cannot recover if gradients are already NaN/Inf, "
            "if the learning rate keeps driving the model to a bad region, or if the clipping threshold is so "
            "small that learning stalls. With extremely large float32 gradients the norm calculation itself "
            "can overflow (then clipping may zero the update). It also cannot undo damage from an earlier step."
        )
    elif scenario == "unstable_learning_rate":
        reds = _lr_reduction_events(result)
        red_text = "; ".join(
            f"epoch {e['epoch']}: {_fmt(e['details']['old_lr'])} -> {_fmt(e['details']['new_lr'])}"
            for e in reds[:12]
        ) or "none"
        if len(reds) > 12:
            red_text += f"; ... (+{len(reds) - 12} more)"
        failed = (
            f"Training started with learning rate {_fmt(result['config']['training']['lr'])} and produced "
            f"{m['num_exploding_gradient_events']} excessive-gradient event(s), "
            f"{m['num_nonfinite_events']} non-finite event(s), and best validation loss "
            f"{_fmt(m['best_val_loss'])} at epoch {m['best_epoch']} (final best-epoch run stopped at epoch "
            f"{m['epochs_completed']}, stopped_early={m['stopped_early']})."
        )
        why = (
            "A too-large learning rate makes each parameter step overshoot the loss valley. Loss can "
            "oscillate, gradient norms can jump, and eventually parameters or activations can overflow. "
            "This experiment is a controlled high-LR configuration compared with the stable baseline."
        )
        detected = (
            "The `LearningRateGuard` tracks the best validation loss (with `min_delta`) and counts epochs "
            "without sufficient improvement; non-finite validation loss counts as a bad epoch. After the "
            f"configured patience ({result['config']['recovery']['lr_patience']} epochs), it emits a reduction "
            f"event. Gradient and numerical monitors record supporting evidence ({m['num_detected_failures']} "
            "failure events in total)."
        )
        recovery = (
            f"Learning rate was multiplied by factor {_fmt(result['config']['recovery']['lr_factor'])}, "
            f"floored at {_fmt(result['config']['recovery']['min_lr'])}; reductions={red_text}. "
            f"Final learning rate={_fmt(m['final_learning_rate'])}. Early stopping was "
            f"{'enabled' if result['config']['recovery']['early_stopping_enabled'] else 'disabled'}; "
            f"restore_best_weights={result['config']['recovery']['restore_best_weights']}."
        )
        why_work = (
            "Reducing the learning rate shrinks parameter updates, allowing the optimizer to settle into a "
            "lower-loss region while keeping Adam's accumulated moments. Restoring the best validation weights "
            "ensures a bad late phase does not overwrite the best model. It cannot guarantee recovery if the "
            "model has already moved to a bad basin or if validation noise triggers unhelpful reductions."
        )
        when_fail = (
            "Validation loss is noisy, so a short patience may reduce the learning rate too early or count a "
            "temporarily worse epoch as deterioration. Repeated reductions can reach min_lr before the model "
            "escapes a bad region; severe high-LR runs may become numerically finite but stay at poor quality. "
            "Early stopping can also stop before a later recovery has time to happen, and restoring the best "
            "weights cannot invent a better solution if none was found."
        )
    elif scenario == "invalid_input":
        checks = result.get("invalid_input_checks", {})
        cases = checks.get("cases", [])
        names = ", ".join(case.get("case", "?") for case in cases)
        failed = (
            f"{checks.get('num_cases', 0)} malformed batch cases were constructed and passed to the input gate "
            f"({names}). Rejected={checks.get('num_rejected', 0)}/{checks.get('num_cases', 0)}; "
            f"all_rejected={checks.get('all_rejected')}; parameters_unchanged={checks.get('parameters_unchanged')}."
        )
        why = (
            "The cases deliberately inject NaN, +Inf and -Inf into inputs/targets, wrong tensor dimensions, "
            "an empty batch, mismatched sample counts and a 1-D input. Real pipelines hit these via corrupted "
            "files, bad normalization, wrong preprocessing shapes or empty shards."
        )
        detected = (
            "`validate_batch` runs before any forward pass: it checks tensor type, 2-D shape, non-empty batch, "
            "feature/output dimensions, matching batch length, floating dtype, then `torch.isfinite` on x and y. "
            "It raises `InvalidInputError` with the specific failing condition and counts; each rejection is "
            "logged as an `invalid_input` event."
        )
        recovery = (
            "Fail-fast rejection at the data boundary; the model is never called for malformed batches. "
            "The clean batch is accepted and clean training proceeds normally. The model parameter SHA-256 "
            "digest is identical before and after the checks."
        )
        why_work = (
            "Preventing invalid tensors from entering the model/autograd stops NaN/Inf and dimension errors at "
            "the source, instead of trying to repair corrupted gradients or weights afterwards. Raising an "
            "informative error also makes data-pipeline bugs visible."
        )
        when_fail = (
            "Validation only catches detectable structural/numerical problems. Valid-looking data can still be "
            "mislabeled or shifted, and a model can still produce non-finite outputs from finite inputs. If "
            "callers disable validation or bypass the gate, invalid data can still enter training."
        )
    else:
        failed = "No failure scenario."
        why = "n/a"
        detected = "n/a"
        recovery = "n/a"
        why_work = "n/a"
        when_fail = "n/a"

    if outcome == "not_applicable":
        if scenario == "invalid_input":
            did_recover = (
                f"Not applicable as an in-training recovery: the failure was prevented before training. "
                f"Evidence: all malformed batches rejected={checks.get('all_rejected') if scenario == 'invalid_input' else 'n/a'}, "
                f"parameters unchanged={checks.get('parameters_unchanged') if scenario == 'invalid_input' else 'n/a'}, "
                f"clean training matches baseline={checks.get('clean_training_matches_baseline') if scenario == 'invalid_input' else 'n/a'}. "
                + _metrics_summary_line(result)
            )
        elif is_control:
            did_recover = (
                f"Not classified because this is a control run without the recovery mechanism under test. "
                f"Observed result: {_metrics_summary_line(result)} "
                f"Baseline best val loss={_fmt(baseline_best)}. "
                + (
                    f"The control's best val loss stayed within the baseline-relative tolerance."
                    if baseline_best is not None
                    and m["best_val_loss"] is not None
                    and float(m["best_val_loss"]) <= float(baseline_best) * (
                        1.0 + float(result["config"]["evaluation"]["recovery_val_loss_relative_tolerance"])
                    )
                    else "The control's best val loss did not meet the baseline-relative tolerance."
                )
            )
        else:
            did_recover = f"Not applicable. {_metrics_summary_line(result)}"
    else:
        did_recover = (
            f"`{outcome}`. {_metrics_summary_line(result)} "
            + (
                f"Relative to baseline best val loss {_fmt(baseline_best)}, the configured tolerance allows at most "
                f"{_fmt(result['recovery_outcome'].get('evidence', {}).get('allowed_best_val_loss'))}. "
                if baseline_best is not None
                else ""
            )
            + _evidence_line(result)
        )

    return [
        ("What failed?", failed),
        ("Why did it happen?", why),
        ("How was it detected?", detected),
        ("What recovery was applied?", recovery),
        ("Why should it work?", why_work),
        ("When might it fail?", when_fail),
        ("Did it actually recover?", did_recover),
    ]


def generate_recovery_summary(results: Mapping[str, Any]) -> str:
    experiments = results.get("experiments", {})
    order = results.get("experiment_order") or list(experiments.keys())
    baseline = experiments.get(results.get("baseline_experiment")) if results.get("baseline_experiment") else None
    lines: list[str] = []
    lines.append("# Recovery Summary")
    lines.append("")
    lines.append(
        "All values below are generated from the measured experiment output. The test split is only evaluated "
        "after each run finishes; it is never used for early stopping, learning-rate decisions or recovery classification."
    )
    lines.append("")
    lines.append("## Outcome classification")
    lines.append("")
    lines.append("- `recovered`: safe completion, finite parameters and losses, finite losses after the last recovery action, successful optimizer updates after the last recovery action, and best validation loss within the baseline-relative tolerance.")
    lines.append("- `partially_recovered`: numerically safe and done, but either no optimizer update happened after the last recovery action or validation quality missed the tolerance.")
    lines.append("- `not_recovered`: a safety criterion failed (aborted training, non-finite parameters, non-finite final losses, or non-finite losses after the last recovery action).")
    lines.append("- `not_applicable`: baseline, control runs with the recovery mechanism disabled, or a failure prevented before training.")
    lines.append("")
    if baseline is not None:
        lines.append(
            f"Baseline reference: `{results.get('baseline_experiment')}`; best validation loss="
            f"{_fmt(baseline['metrics']['best_val_loss'])} at epoch {baseline['metrics']['best_epoch']}; "
            f"test loss={_fmt(baseline['metrics']['test_loss'])}; "
            f"relative validation tolerance={_fmt(baseline['config']['evaluation']['recovery_val_loss_relative_tolerance'])}."
        )
        lines.append("")
    lines.append("## Experiment overview")
    lines.append("")
    lines.append("| Experiment | Scenario | Control | Outcome | Best val | Final val | Test | Failures | Recovery actions | Skipped updates | LR reductions | Epochs |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name in order:
        result = experiments[name]
        m = result["metrics"]
        lines.append(
            f"| {name} | {result['scenario']} | {result.get('is_control', False)} | "
            f"`{result['recovery_outcome']['status']}` | {_fmt(m['best_val_loss'])} | "
            f"{_fmt(m['final_val_loss'])} | {_fmt(m['test_loss'])} | {m['num_detected_failures']} | "
            f"{m['num_recovery_actions']} | {m['skipped_optimizer_updates']} | {m['num_lr_reductions']} | "
            f"{m['epochs_completed']}/{m['epochs_requested']} |"
        )
    lines.append("")
    if baseline is not None:
        lines.append("## Baseline and controls")
        lines.append("")
        lines.append(
            f"Baseline (`{results.get('baseline_experiment')}`): {_metrics_summary_line(baseline)} "
            f"Baseline events are ordinary training controls; its outcome is `not_applicable` by definition."
        )
        lines.append("")
        controls = [experiments[name] for name in order if experiments[name].get("is_control")]
        if controls:
            for control in controls:
                lines.append(f"- Control `{control['name']}`: {_metrics_summary_line(control)}")
            lines.append("")
        else:
            lines.append("No control runs were included in this suite.")
            lines.append("")

    lines.append("## Failure scenarios")
    lines.append("")
    for name in order:
        result = experiments[name]
        if result["scenario"] == "baseline":
            continue
        label = "control" if result.get("is_control") else "recovery run"
        lines.append(f"### {name} ({result['scenario']}, {label})")
        lines.append("")
        if result.get("description"):
            lines.append(result["description"])
            lines.append("")
        lines.append(_outcome_line(result))
        lines.append("")
        lines.append("| Question | Explanation |")
        lines.append("|---|---|")
        for question, answer in _scenario_table_rows(result, baseline):
            safe_answer = str(answer).replace("|", "\\|").replace("\n", " ")
            lines.append(f"| {question} | {safe_answer} |")
        lines.append("")

    lines.append("## Honest notes and limitations")
    lines.append("")
    lines.append(
        "- Controlled non-finite losses and large-gradient events are injected at fixed, seeded positions; "
        "they are not random spontaneous failures."
    )
    lines.append(
        "- Gradient clipping is not a universal cure. Adam is only approximately invariant to gradient scale: "
        "a single huge clipped gradient is harmless in relative terms, but an unclipped one can dominate Adam's "
        "moments and produce a destructive step across all coordinates (the unclipped control run in this suite "
        "illustrates this)."
    )
    lines.append(
        "- Severe high-learning-rate runs can remain numerically finite but fail to reach baseline quality; "
        "the reported classification reflects that honestly instead of forcing `recovered`."
    )
    lines.append(
        "- Test loss is reported only for final evaluation. Recovery status uses validation loss, parameter "
        "finiteness, optimizer activity and configured completion criteria."
    )
    lines.append("")
    resume = results.get("resume_verification")
    if resume:
        lines.append("## Training resume verification")
        lines.append("")
        lines.append(
            f"Paused after epoch {resume['pause_epoch']} and resumed to epoch {resume['total_epochs']}; "
            f"checkpoint verification all_ok={resume['checkpoint_verification'].get('all_ok')}; "
            f"max parameter abs diff={_fmt(resume['max_parameter_abs_diff'])}, "
            f"max optimizer state abs diff={_fmt(resume['max_optimizer_state_abs_diff'])}, "
            f"max train loss diff={_fmt(resume['max_train_loss_abs_diff'])}, "
            f"max val loss diff={_fmt(resume['max_val_loss_abs_diff'])} "
            f"(tolerance {_fmt(resume['tolerance'])}); passed={resume['passed']}."
        )
        lines.append("")
    return "\n".join(lines)


def write_recovery_summary(results: Mapping[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(generate_recovery_summary(results))
    return path


def compare_text(results: Mapping[str, Any]) -> str:
    experiments = results.get("experiments", {})
    order = results.get("experiment_order") or list(experiments.keys())
    header = f"{'experiment':<32} {'scenario':<26} {'outcome':<20} {'best_val':>10} {'final_val':>10} {'test':>10} {'fails':>6} {'skip':>5} {'lr_red':>6}"
    lines = [header, "-" * len(header)]
    for name in order:
        result = experiments[name]
        m = result["metrics"]
        lines.append(
            f"{name:<32} {result['scenario']:<26} {result['recovery_outcome']['status']:<20} "
            f"{_fmt(m['best_val_loss'], 4):>10} {_fmt(m['final_val_loss'], 4):>10} {_fmt(m['test_loss'], 4):>10} "
            f"{m['num_detected_failures']:>6} {m['skipped_optimizer_updates']:>5} {m['num_lr_reductions']:>6}"
        )
    return "\n".join(lines)


def _loss_series(result: Mapping[str, Any], key: str) -> tuple[list[int], list[float]]:
    epochs: list[int] = []
    values: list[float] = []
    for record in result.get("history", []):
        value = record.get(key)
        if value is None or not math.isfinite(float(value)) or float(value) <= 0:
            continue
        epochs.append(int(record["epoch"]))
        values.append(float(value))
    return epochs, values


def generate_plots(results: Mapping[str, Any], output_dir: str | Path) -> list[Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    experiments = results.get("experiments", {})
    order = results.get("experiment_order") or list(experiments.keys())
    baseline_name = results.get("baseline_experiment")
    baseline = experiments.get(baseline_name) if baseline_name else None
    paths: list[Path] = []

    # 1. Training and validation loss
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    if baseline is not None:
        for key, label in (("train_loss", "baseline train"), ("val_loss", "baseline val")):
            x, y = _loss_series(baseline, key)
            axes[0].plot(x, y, label=label, marker="o", markersize=2)
    else:
        for name in order[:3]:
            x, y = _loss_series(experiments[name], "val_loss")
            axes[0].plot(x, y, label=f"{name} val")
    axes[0].set_title("Baseline training vs validation MSE loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE loss (log scale)")
    axes[0].set_yscale("log")
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend()

    for name in order:
        if name == baseline_name:
            continue
        x, y = _loss_series(experiments[name], "val_loss")
        if x:
            axes[1].plot(x, y, label=name, linewidth=1.4)
    axes[1].set_title("Validation loss across failure scenarios")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation MSE loss (log scale)")
    axes[1].set_yscale("log")
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend(fontsize=7)
    fig.suptitle("Loss curves from actual experiment histories")
    fig.tight_layout()
    path = output_dir / "loss_curves.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths.append(path)

    # 2. Gradient norm across epochs
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    if baseline is not None:
        for key, label in (
            ("grad_norm_mean_pre_clip", "baseline mean pre-clip"),
            ("grad_norm_mean_post_clip", "baseline mean post-clip"),
        ):
            x, y = _loss_series(baseline, key)
            axes[0].plot(x, y, label=label)
        warn = baseline["config"]["monitoring"]["gradient_norm_warn_threshold"]
        clip = baseline["config"]["training"]["grad_clip_norm"]
        axes[0].axhline(warn, color="red", linestyle="--", label="warn threshold")
        if clip is not None:
            axes[0].axhline(clip, color="green", linestyle=":", label="clip max_norm")
        axes[0].set_yscale("log")
    axes[0].set_title("Baseline gradient norm: pre-clip vs post-clip")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Global L2 norm (log scale)")
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend(fontsize=8)

    selected = [
        name
        for name in order
        if name != baseline_name
        and experiments[name]["metrics"]["num_exploding_gradient_events"] > 0
        or experiments[name]["scenario"] in {"exploding_gradients", "unstable_learning_rate"}
    ]
    if not selected:
        selected = [name for name in order if name != baseline_name][:4]
    for name in selected:
        x, y = _loss_series(experiments[name], "grad_norm_max_pre_clip")
        if x:
            axes[1].plot(x, y, label=name, marker=".", markersize=3)
    if baseline is not None:
        warn = baseline["config"]["monitoring"]["gradient_norm_warn_threshold"]
        axes[1].axhline(warn, color="red", linestyle="--", label="warn threshold")
        clip = baseline["config"]["training"]["grad_clip_norm"]
        if clip is not None:
            axes[1].axhline(clip, color="green", linestyle=":", label="clip max_norm")
    axes[1].set_title("Max pre-clip gradient norm in failure experiments")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Global L2 norm (log scale)")
    axes[1].set_yscale("log")
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend(fontsize=7)
    fig.suptitle("Gradient norm diagnostics (pre-clipping norm is measured before clip_grad_norm_)")
    fig.tight_layout()
    path = output_dir / "gradient_norms.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths.append(path)

    # 3. Learning-rate changes
    fig, ax = plt.subplots(figsize=(9, 5))
    lr_selected = [
        name
        for name in order
        if experiments[name]["metrics"]["num_lr_reductions"] > 0
        or experiments[name]["scenario"] in {"unstable_learning_rate", "baseline"}
    ]
    if not lr_selected:
        lr_selected = order
    for name in lr_selected:
        history = experiments[name].get("history", [])
        epochs = [record["epoch"] for record in history]
        lrs = [record.get("learning_rate_after", record.get("learning_rate")) for record in history]
        if epochs:
            ax.step(epochs, lrs, where="post", label=name)
        for event in experiments[name].get("events", []):
            if event.get("failure_type") == "learning_rate_reduction" and event.get("epoch") is not None:
                ax.axvline(event["epoch"], color="gray", alpha=0.08)
    ax.set_yscale("log")
    ax.set_title("Learning rate schedule and reductions")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning rate (log scale)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = output_dir / "learning_rate_schedule.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths.append(path)

    # 4. Baseline vs recovery comparison
    fig, ax = plt.subplots(figsize=(max(8, 1.4 * len(order)), 5))
    labels = []
    best_values: list[float] = []
    test_values: list[float] = []
    positions: list[int] = []
    for index, name in enumerate(order):
        result = experiments[name]
        m = result["metrics"]
        labels.append(name)
        best = m["best_val_loss"]
        test = m["test_loss"]
        positions.append(index)
        best_values.append(float(best) if best is not None and float(best) > 0 else float("nan"))
        test_values.append(float(test) if test is not None and float(test) > 0 else float("nan"))
    width = 0.38
    ax.bar([p - width / 2 for p in positions], best_values, width=width, label="best validation loss")
    ax.bar([p + width / 2 for p in positions], test_values, width=width, label="final test loss")
    ax.set_yscale("log")
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("MSE loss (log scale)")
    ax.set_title("Baseline vs recovery runs (outcome status above bars)")
    for index, name in enumerate(order):
        status = experiments[name]["recovery_outcome"]["status"]
        short = {
            "recovered": "rec",
            "partially_recovered": "partial",
            "not_recovered": "not",
            "not_applicable": "n/a",
        }.get(status, status)
        top = max(
            best_values[index] if math.isfinite(best_values[index]) else 0.0,
            test_values[index] if math.isfinite(test_values[index]) else 0.0,
        )
        if top > 0:
            ax.annotate(short, (positions[index], top), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=7)
    ax.grid(True, axis="y", which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = output_dir / "baseline_vs_recovery.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths.append(path)

    return paths


def write_all_reports(results: Mapping[str, Any], results_dir: str | Path) -> dict[str, Path]:
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    written = {
        "json": write_results_json(results, results_dir / "experiment_results.json"),
        "csv": write_results_csv(results, results_dir / "experiment_results.csv"),
        "failure_log": write_failure_log(results, results_dir / "failure_log.json"),
        "recovery_summary": write_recovery_summary(results, results_dir / "recovery_summary.md"),
    }
    return written
