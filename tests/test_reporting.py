from __future__ import annotations

import copy
import csv
import json
import math
from dataclasses import replace
from pathlib import Path

import pytest

from mlreliability.cli import main
from mlreliability.config import CheckpointConfig, ExperimentSpec, RecoveryConfig
from mlreliability.experiments import run_experiment_suite
from mlreliability.reporting import (
    PLOT_FILENAMES,
    collect_failure_log,
    compare_text,
    generate_plots,
    generate_recovery_summary,
    json_safe,
    write_all_reports,
    write_failure_log,
    write_results_csv,
    write_results_json,
)


def _base_config(tiny_config):
    return replace(
        tiny_config,
        training=replace(tiny_config.training, epochs=3, batch_size=32, lr=0.01),
        recovery=RecoveryConfig(
            lr_reduction_enabled=False,
            lr_patience=4,
            lr_factor=0.5,
            min_lr=1e-5,
            lr_min_delta=1e-4,
            early_stopping_enabled=False,
            early_stopping_patience=20,
            early_stopping_min_delta=1e-4,
            restore_best_weights=False,
        ),
        checkpoint=CheckpointConfig(
            enabled=False,
            directory="unused",
            save_latest=True,
            save_best=True,
        ),
    )


def _specs(base):
    unstable_config = replace(
        base,
        training=replace(base.training, lr=0.1, epochs=3),
        recovery=replace(
            base.recovery,
            lr_reduction_enabled=True,
            lr_patience=1,
            lr_factor=0.5,
            min_lr=1e-5,
            lr_min_delta=10.0,
        ),
    )
    no_clip_config = replace(base, training=replace(base.training, grad_clip_norm=None))
    return [
        ExperimentSpec(
            name="baseline",
            description="Reference run with no injected failure.",
            scenario="baseline",
            is_control=False,
            config=base,
            failure_injection=None,
        ),
        ExperimentSpec(
            name="nan_inf_loss",
            description="Inject a NaN loss at epoch 1 batch 0; the batch is skipped before backward.",
            scenario="nonfinite_loss",
            is_control=False,
            config=base,
            failure_injection={
                "type": "nonfinite_loss",
                "injections": [{"epoch": 1, "batch_index": 0, "kind": "nan"}],
            },
        ),
        ExperimentSpec(
            name="exploding_gradients",
            description="Scale one loss by 1e6 with clipping enabled.",
            scenario="exploding_gradients",
            is_control=False,
            config=base,
            failure_injection={
                "type": "exploding_gradients",
                "injections": [{"epoch": 1, "batch_index": 0, "loss_scale": 1e6}],
            },
        ),
        ExperimentSpec(
            name="exploding_gradients_no_clip",
            description="Control: same large loss scale without gradient clipping.",
            scenario="exploding_gradients",
            is_control=True,
            config=no_clip_config,
            failure_injection={
                "type": "exploding_gradients",
                "injections": [{"epoch": 1, "batch_index": 0, "loss_scale": 1e6}],
            },
        ),
        ExperimentSpec(
            name="unstable_learning_rate",
            description="High learning rate with LR reductions enabled.",
            scenario="unstable_learning_rate",
            is_control=False,
            config=unstable_config,
            failure_injection={"type": "unstable_learning_rate", "injections": []},
        ),
        ExperimentSpec(
            name="invalid_input",
            description="All malformed input cases should be rejected before forward.",
            scenario="invalid_input",
            is_control=False,
            config=base,
            failure_injection={"type": "invalid_input", "injections": []},
        ),
    ]


@pytest.fixture
def reporting_results(tiny_config, tmp_path):
    base = _base_config(tiny_config)
    suite_dir = tmp_path / "suite"
    return run_experiment_suite(
        base,
        _specs(base),
        suite_dir,
        include_resume_check=False,
    )


def test_suite_results_order_outcomes_and_event_evidence(reporting_results):
    results = reporting_results
    assert results["schema_version"] == 1
    assert results["baseline_experiment"] == "baseline"
    assert results["experiment_order"] == [
        "baseline",
        "nan_inf_loss",
        "exploding_gradients",
        "exploding_gradients_no_clip",
        "unstable_learning_rate",
        "invalid_input",
    ]
    experiments = results["experiments"]
    assert experiments["baseline"]["recovery_outcome"]["status"] == "not_applicable"
    assert experiments["nan_inf_loss"]["recovery_outcome"]["status"] == "recovered"
    assert experiments["exploding_gradients"]["recovery_outcome"]["status"] == "recovered"
    assert experiments["exploding_gradients_no_clip"]["recovery_outcome"]["status"] == "not_applicable"
    assert experiments["invalid_input"]["recovery_outcome"]["status"] == "not_applicable"
    assert experiments["invalid_input"]["is_control"] is False

    invalid_checks = experiments["invalid_input"]["invalid_input_checks"]
    assert invalid_checks["num_cases"] == 11
    assert invalid_checks["num_rejected"] == 11
    assert invalid_checks["all_rejected"] is True
    assert invalid_checks["parameters_unchanged"] is True
    assert invalid_checks["clean_training_matches_baseline"] is True
    invalid_events = [e for e in experiments["invalid_input"]["events"] if e["failure_type"] == "invalid_input"]
    assert len(invalid_events) == 11
    assert all(e["event_status"] == "prevented" for e in invalid_events)

    nan_events = [e for e in experiments["nan_inf_loss"]["events"] if e["failure_type"] == "nonfinite_loss"]
    assert len(nan_events) == 1
    assert experiments["nan_inf_loss"]["metrics"]["injections_applied"] == 1
    assert experiments["nan_inf_loss"]["metrics"]["skipped_optimizer_updates"] == 1

    explosion_events = [
        e for e in experiments["exploding_gradients"]["events"] if e["failure_type"] == "exploding_gradients"
    ]
    assert len(explosion_events) == 1
    assert explosion_events[0]["details"]["clipped"] is True
    control_events = [
        e
        for e in experiments["exploding_gradients_no_clip"]["events"]
        if e["failure_type"] == "exploding_gradients"
    ]
    assert len(control_events) == 1
    assert control_events[0]["details"]["clipped"] is False
    assert control_events[0]["event_status"] == "detected_no_action"

    lr_events = [
        e for e in experiments["unstable_learning_rate"]["events"] if e["failure_type"] == "learning_rate_reduction"
    ]
    assert len(lr_events) == experiments["unstable_learning_rate"]["metrics"]["num_lr_reductions"]
    assert len(lr_events) >= 1
    assert all(e["category"] == "recovery" for e in lr_events)

    for name, result in experiments.items():
        assert result["metrics"]["final_parameters_finite"] is True
        assert result["metrics"]["test_loss_finite"] is True
        assert len(result["history"]) == result["metrics"]["epochs_completed"]
        assert result["config"]["training"]["epochs"] == 3
        if result["metrics"]["epochs_completed"] > 0:
            assert result["metrics"]["best_val_loss"] is not None


def test_write_all_reports_creates_strict_json_csv_failure_log_and_summary(reporting_results, tmp_path):
    results = reporting_results
    out = tmp_path / "reports"
    written = write_all_reports(results, out)
    for key in ("json", "csv", "failure_log", "recovery_summary"):
        assert written[key].exists()

    def reject_constant(value):
        raise AssertionError(f"Non-strict JSON constant found: {value}")

    json_text = written["json"].read_text()
    parsed = json.loads(json_text, parse_constant=reject_constant)
    assert parsed["baseline_experiment"] == "baseline"
    assert parsed["experiment_order"] == results["experiment_order"]

    with written["csv"].open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len(results["experiment_order"])
    assert [row["experiment"] for row in rows] == results["experiment_order"]
    header = list(rows[0].keys())
    assert "recovery_outcome" in header and "best_val_loss" in header
    assert "num_detected_failures" in header and "gradient_clipped_steps" in header
    baseline_row = rows[0]
    assert baseline_row["scenario"] == "baseline"
    assert baseline_row["recovery_outcome"] == "not_applicable"
    assert float(baseline_row["best_val_loss"]) == pytest.approx(
        results["experiments"]["baseline"]["metrics"]["best_val_loss"]
    )
    assert float(baseline_row["test_loss"]) == pytest.approx(
        results["experiments"]["baseline"]["metrics"]["test_loss"]
    )

    failure_text = written["failure_log"].read_text()
    failure_payload = json.loads(failure_text, parse_constant=reject_constant)
    assert failure_payload["schema_version"] == 1
    assert failure_payload["experiment_order"] == results["experiment_order"]
    expected_events = sum(len(result["events"]) for result in results["experiments"].values())
    assert len(failure_payload["events"]) == expected_events
    assert collect_failure_log(results) == failure_payload["events"]
    for entry in failure_payload["events"]:
        assert {"experiment", "scenario", "is_control", "final_outcome", "failure_type"} <= set(entry)
    assert any(entry["experiment"] == "nan_inf_loss" for entry in failure_payload["events"])

    summary = written["recovery_summary"].read_text()
    assert summary.startswith("# Recovery Summary")
    assert "## Experiment overview" in summary
    assert "## Baseline and controls" in summary
    assert "## Honest notes and limitations" in summary
    assert "### nan_inf_loss (nonfinite_loss, recovery run)" in summary
    assert "### exploding_gradients_no_clip (exploding_gradients, control)" in summary
    assert "### unstable_learning_rate (unstable_learning_rate, recovery run)" in summary
    assert "### invalid_input (invalid_input, recovery run)" in summary
    for question in (
        "What failed?",
        "Why did it happen?",
        "How was it detected?",
        "What recovery was applied?",
        "Why should it work?",
        "When might it fail?",
        "Did it actually recover?",
    ):
        assert f"| {question} |" in summary
    assert "No gradient clipping was applied in this control run" in summary
    assert "partially_recovered" in summary or "not_recovered" in summary or "recovered" in summary
    assert "Baseline reference: `baseline`" in summary
    assert "Uniform" not in summary

    comparison = compare_text(results)
    assert "experiment" in comparison and "baseline" in comparison
    for name in results["experiment_order"]:
        assert name in comparison
    assert len(comparison.splitlines()) == len(results["experiment_order"]) + 2


def test_generate_plots_writes_four_valid_png_files(reporting_results, tmp_path):
    results = reporting_results
    out = tmp_path / "plots"
    paths = generate_plots(results, out)
    assert len(paths) == 4
    assert [path.name for path in paths] == list(PLOT_FILENAMES)
    for path in paths:
        assert path.exists()
        data = path.read_bytes()
        assert data.startswith(b"\x89PNG\r\n\x1a\n")
        assert len(data) > 1000
    # Re-generating overwrites cleanly.
    again = generate_plots(results, out)
    assert [path.name for path in again] == list(PLOT_FILENAMES)


def test_summary_and_plots_handle_resume_verification_and_missing_values(reporting_results, tmp_path):
    results = copy.deepcopy(reporting_results)
    results["resume_verification"] = {
        "pause_epoch": 2,
        "total_epochs": 4,
        "checkpoint_verification": {"all_ok": True},
        "max_parameter_abs_diff": 0.0,
        "max_optimizer_state_abs_diff": 0.0,
        "max_train_loss_abs_diff": 0.0,
        "max_val_loss_abs_diff": 0.0,
        "tolerance": 1e-6,
        "passed": True,
    }
    results["experiments"]["nan_inf_loss"]["metrics"]["best_val_loss"] = None
    results["experiments"]["nan_inf_loss"]["metrics"]["final_val_loss"] = None
    results["experiments"]["nan_inf_loss"]["metrics"]["test_loss"] = None

    summary = generate_recovery_summary(results)
    assert "## Training resume verification" in summary
    assert "passed=True" in summary
    assert "max parameter abs diff=0" in summary
    assert "| nan_inf_loss |" in summary
    assert "n/a" in summary
    comparison = compare_text(results)
    assert "nan_inf_loss" in comparison
    paths = generate_plots(results, tmp_path / "plots-edge")
    assert len(paths) == 4
    assert all(path.stat().st_size > 1000 for path in paths)


def test_json_safe_converts_all_nonfinite_values_recursively_and_writes_strict_json(tmp_path):
    payload = {
        "nan": float("nan"),
        "pos_inf": float("inf"),
        "neg_inf": float("-inf"),
        "nested": {"list": [1, float("nan"), True, None, "text"]},
        "path": Path("results/example.json"),
        "finite": 1.25,
    }
    safe = json_safe(payload)
    assert safe == {
        "nan": None,
        "pos_inf": None,
        "neg_inf": None,
        "nested": {"list": [1, None, True, None, "text"]},
        "path": "results/example.json",
        "finite": 1.25,
    }
    out = write_results_json(payload, tmp_path / "strict.json")
    text = out.read_text()
    loaded = json.loads(text, parse_constant=lambda bad: (_ for _ in ()).throw(AssertionError(bad)))
    assert loaded["nan"] is None
    assert loaded["nested"]["list"][1] is None
    assert loaded["path"] == "results/example.json"


def test_failure_log_and_csv_helpers_handle_empty_experiments(tmp_path):
    results = {"schema_version": 1, "experiment_order": [], "experiments": {}}
    assert collect_failure_log(results) == []
    failure_path = write_failure_log(results, tmp_path / "empty_failures.json")
    payload = json.loads(failure_path.read_text())
    assert payload["events"] == []
    csv_path = write_results_csv(results, tmp_path / "empty.csv")
    with csv_path.open(newline="") as handle:
        reader = csv.reader(handle)
        rows = list(reader)
    assert len(rows) == 1
    assert rows[0][0] == "experiment"
    assert compare_text(results).count("\n") == 1
    assert "Experiment overview" in generate_recovery_summary(results)


def test_experiment_suite_is_reproducible_modulo_durations(tiny_config, tmp_path):
    base = _base_config(tiny_config)
    specs = [spec for spec in _specs(base) if spec.name in {"baseline", "nan_inf_loss", "exploding_gradients", "invalid_input"}]
    results_a = run_experiment_suite(base, specs, tmp_path / "run_a", include_resume_check=False)
    results_b = run_experiment_suite(base, specs, tmp_path / "run_b", include_resume_check=False)

    def strip_durations(value):
        if isinstance(value, dict):
            return {
                key: strip_durations(item)
                for key, item in value.items()
                if key not in {"training_duration_sec", "epoch_duration_sec"}
            }
        if isinstance(value, list):
            return [strip_durations(item) for item in value]
        return value

    a = strip_durations(json_safe(results_a))
    b = strip_durations(json_safe(results_b))
    assert a == b
    assert results_a["experiment_order"] == ["baseline", "nan_inf_loss", "exploding_gradients", "invalid_input"]
    for name in ("baseline", "nan_inf_loss", "exploding_gradients", "invalid_input"):
        assert results_a["experiments"][name]["metrics"]["final_parameters_finite"] is True


def test_cli_compare_plot_and_error_exit_codes(reporting_results, tmp_path, capsys):
    out = tmp_path / "cli"
    write_results_json(reporting_results, out / "experiment_results.json")
    assert main(["compare", "--results-dir", str(out)]) == 0
    captured = capsys.readouterr().out
    assert "baseline" in captured
    assert (out / "experiment_results.csv").exists()
    assert (out / "failure_log.json").exists()
    assert (out / "recovery_summary.md").exists()

    assert main(["plot", "--results-dir", str(out)]) == 0
    captured = capsys.readouterr().out
    assert "Plots written" in captured
    for filename in PLOT_FILENAMES:
        assert (out / "plots" / filename).exists()

    missing = tmp_path / "does-not-exist"
    assert main(["compare", "--results-dir", str(missing)]) == 2
    assert "Results file not found" in capsys.readouterr().err
    assert main(["plot", "--results-dir", str(missing)]) == 2
    assert "Results file not found" in capsys.readouterr().err

    bad_results = tmp_path / "bad"
    bad_results.mkdir()
    (bad_results / "experiment_results.json").write_text("{not valid json")
    assert main(["compare", "--results-dir", str(bad_results)]) == 2
    assert "not valid JSON" in capsys.readouterr().err

    assert main(["train", "--config", str(tmp_path / "missing.yaml"), "--results-dir", str(out)]) == 2
    assert "not found" in capsys.readouterr().err


def test_cli_train_writes_result_and_can_resume_from_checkpoint(tmp_path, capsys):
    import yaml

    raw = _base_config_dict(tmp_path)
    config_path = tmp_path / "train.yaml"
    config_path.write_text(yaml.safe_dump(raw, sort_keys=False))
    results_dir = tmp_path / "train_results"
    assert main(["train", "--config", str(config_path), "--results-dir", str(results_dir)]) == 0
    output = capsys.readouterr().out
    assert "train: completed 3/3 epochs" in output
    result_path = results_dir / "train_result.json"
    assert result_path.exists()
    payload = json.loads(result_path.read_text())
    assert payload["summary"]["completed_epochs"] == 3
    assert payload["test_evaluation"]["finite"] is True
    assert payload["final_parameters"]["finite"] is True
    checkpoint_dir = Path(raw["checkpoint"]["directory"])
    assert (checkpoint_dir / "latest.pt").exists()

    raw["training"]["epochs"] = 5
    config_path.write_text(yaml.safe_dump(raw, sort_keys=False))
    assert main(
        [
            "train",
            "--config",
            str(config_path),
            "--resume-from",
            str(checkpoint_dir / "latest.pt"),
            "--results-dir",
            str(results_dir),
        ]
    ) == 0
    resumed_payload = json.loads(result_path.read_text())
    assert resumed_payload["summary"]["completed_epochs"] == 5
    assert len(resumed_payload["summary"]["history"]) == 5
    assert resumed_payload["summary"]["skipped_optimizer_updates"] == 0
    assert resumed_payload["test_evaluation"]["finite"] is True

    raw["training"]["epochs"] = 5
    config_path.write_text(yaml.safe_dump(raw, sort_keys=False))
    assert main(
        [
            "train",
            "--config",
            str(config_path),
            "--resume-from",
            str(checkpoint_dir / "latest.pt"),
            "--results-dir",
            str(results_dir),
        ]
    ) == 2
    assert "already at epoch" in capsys.readouterr().err


def _base_config_dict(tmp_path):
    return {
        "seed": 3,
        "data": {
            "n_samples": 160,
            "input_dim": 4,
            "output_dim": 1,
            "noise_std": 0.05,
            "train_ratio": 0.65,
            "val_ratio": 0.175,
            "test_ratio": 0.175,
            "seed": 5,
        },
        "model": {"hidden_dims": [16, 16], "activation": "relu"},
        "training": {
            "epochs": 3,
            "batch_size": 24,
            "lr": 0.01,
            "weight_decay": 0.0,
            "grad_clip_norm": 1.0,
            "device": "cpu",
            "shuffle": True,
        },
        "monitoring": {
            "gradient_norm_warn_threshold": 10.0,
            "max_consecutive_nonfinite_batches": 16,
            "check_inputs": True,
        },
        "recovery": {
            "lr_reduction_enabled": True,
            "lr_patience": 4,
            "lr_factor": 0.5,
            "min_lr": 1e-5,
            "lr_min_delta": 1e-4,
            "early_stopping_enabled": True,
            "early_stopping_patience": 10,
            "early_stopping_min_delta": 1e-4,
            "restore_best_weights": True,
        },
        "checkpoint": {
            "enabled": True,
            "directory": str(tmp_path / "cli_checkpoints"),
            "save_latest": True,
            "save_best": True,
        },
        "evaluation": {
            "recovery_val_loss_relative_tolerance": 0.25,
            "resume_equivalence_atol": 1e-6,
        },
    }
