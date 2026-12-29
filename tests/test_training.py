from __future__ import annotations

import math
from dataclasses import replace

import pytest
import torch

from mlreliability.checkpoint import load_checkpoint
from mlreliability.config import (
    CheckpointConfig,
    Config,
    ConfigError,
    EvaluationConfig,
    ModelConfig,
    MonitoringConfig,
    RecoveryConfig,
    TrainingConfig,
    config_from_dict,
    load_config,
    validate_config,
)
from mlreliability.data import DatasetSplit
from mlreliability.monitoring import InvalidInputError
from mlreliability.training import TrainingEngine, resolve_device


def test_validate_config_accepts_tiny_config(tiny_config):
    assert validate_config(tiny_config) == []


@pytest.mark.parametrize(
    "description,config_changes,needle",
    [
        ("lr_nan", {"training": {"lr": float("nan")}}, "training.lr"),
        ("lr_inf", {"training": {"lr": float("inf")}}, "training.lr"),
        ("lr_zero", {"training": {"lr": 0.0}}, "training.lr must be > 0"),
        ("lr_negative", {"training": {"lr": -0.1}}, "training.lr must be > 0"),
        ("weight_decay_nan", {"training": {"weight_decay": float("nan")}}, "weight_decay"),
        ("grad_clip_zero", {"training": {"grad_clip_norm": 0.0}}, "grad_clip_norm"),
        ("grad_clip_inf", {"training": {"grad_clip_norm": float("inf")}}, "grad_clip_norm"),
        ("warn_threshold_inf", {"monitoring": {"gradient_norm_warn_threshold": float("inf")}}, "gradient_norm_warn_threshold"),
        ("warn_threshold_below_clip", {"monitoring": {"gradient_norm_warn_threshold": 0.5}}, "should be >="),
        ("patience_zero", {"recovery": {"lr_patience": 0}}, "lr_patience"),
        ("lr_factor_nan", {"recovery": {"lr_factor": float("nan")}}, "lr_factor"),
        ("lr_factor_one", {"recovery": {"lr_factor": 1.0}}, "lr_factor"),
        ("lr_factor_zero", {"recovery": {"lr_factor": 0.0}}, "lr_factor"),
        ("min_lr_nan", {"recovery": {"min_lr": float("nan")}}, "min_lr"),
        ("min_lr_above_lr", {"recovery": {"min_lr": 1.0}}, "min_lr"),
        ("min_lr_zero", {"recovery": {"min_lr": 0.0}}, "min_lr"),
        ("max_consecutive_zero", {"monitoring": {"max_consecutive_nonfinite_batches": 0}}, "max_consecutive_nonfinite_batches"),
        ("epochs_zero", {"training": {"epochs": 0}}, "epochs"),
        ("batch_size_too_large", {"training": {"batch_size": 129}}, "batch_size"),
        ("batch_size_zero", {"training": {"batch_size": 0}}, "batch_size"),
        ("model_empty_hidden", {"model": {"hidden_dims": []}}, "hidden_dims"),
        ("model_zero_hidden", {"model": {"hidden_dims": [16, 0]}}, "hidden_dims"),
        ("model_activation", {"model": {"activation": "tanh"}}, "activation"),
        ("ratios_sum", {"data": {"train_ratio": 0.5, "val_ratio": 0.2, "test_ratio": 0.2}}, "sum to 1.0"),
        ("ratio_nan", {"data": {"val_ratio": float("nan")}}, "val_ratio"),
        ("noise_nan", {"data": {"noise_std": float("nan")}}, "noise_std"),
        ("output_dim_two", {"data": {"output_dim": 2}}, "output_dim"),
        ("eval_tolerance_nan", {"evaluation": {"recovery_val_loss_relative_tolerance": float("nan")}}, "recovery_val_loss_relative_tolerance"),
        ("resume_atol_inf", {"evaluation": {"resume_equivalence_atol": float("inf")}}, "resume_equivalence_atol"),
        ("checkpoint_no_saves", {"checkpoint": {"enabled": True, "save_latest": False, "save_best": False}}, "both save_latest"),
        ("device_invalid", {"training": {"device": "tpu"}}, "device"),
        ("seed_negative", {"seed": -1}, "seed"),
    ],
)
def test_config_from_dict_rejects_invalid_values_with_specific_errors(tiny_config, description, config_changes, needle):
    raw = tiny_config.to_dict()
    for section, updates in config_changes.items():
        if isinstance(updates, dict):
            raw[section].update(updates)
        else:
            raw[section] = updates
    with pytest.raises(ConfigError) as exc_info:
        config_from_dict(raw)
    assert needle in str(exc_info.value), f"{description}: {exc_info.value}"


def test_config_from_dict_rejects_unknown_keys_and_non_mappings():
    with pytest.raises(ConfigError, match="Unknown key"):
        config_from_dict({"training": {"lrr": 0.1}})
    with pytest.raises(ConfigError, match="Unknown key"):
        config_from_dict({"mystery_section": {}})
    with pytest.raises(ConfigError, match="mapping"):
        config_from_dict(["not", "a", "mapping"])  # type: ignore[arg-type]
    with pytest.raises(ConfigError, match="mapping"):
        config_from_dict({"training": "nope"})


def test_config_from_dict_and_load_config_roundtrip_valid_config(tiny_config, tmp_path):
    config = config_from_dict(tiny_config.to_dict())
    assert config.to_dict() == tiny_config.to_dict()
    assert config.model.hidden_dims == tuple(tiny_config.model.hidden_dims)
    assert config.training.lr == pytest.approx(tiny_config.training.lr)

    import yaml

    path = tmp_path / "valid.yaml"
    path.write_text(yaml.safe_dump(tiny_config.to_dict(), sort_keys=False))
    loaded = load_config(path)
    assert loaded.to_dict() == tiny_config.to_dict()


@pytest.mark.parametrize("literal", [".nan", ".inf", "-.inf"])
def test_load_config_rejects_nonfinite_yaml_values(tmp_path, literal):
    path = tmp_path / "bad.yaml"
    path.write_text(f"training:\n  lr: {literal}\n")
    with pytest.raises(ConfigError, match="training.lr"):
        load_config(path)


def test_load_config_rejects_missing_file_and_bad_yaml(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "missing.yaml")
    path = tmp_path / "broken.yaml"
    path.write_text("training: [unclosed\n")
    with pytest.raises(ConfigError, match="Could not parse YAML"):
        load_config(path)


def test_training_engine_rejects_invalid_config_before_model_creation(tiny_config):
    bad = replace(tiny_config, training=replace(tiny_config.training, lr=float("nan")))
    with pytest.raises(ConfigError, match="training.lr"):
        TrainingEngine(bad)


def test_resolve_device_handles_cpu_auto_invalid_and_unavailable_cuda():
    assert resolve_device("cpu") == torch.device("cpu")
    expected_auto = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert resolve_device("auto") == expected_auto
    with pytest.raises(ConfigError, match="Unsupported device"):
        resolve_device("tpu")
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA"):
            resolve_device("cuda")


def test_training_reduces_validation_loss_and_records_finite_history(quiet_config, tiny_data):
    config = replace(quiet_config, training=replace(quiet_config.training, epochs=10, lr=0.01))
    engine = TrainingEngine(config, run_name="baseline-ish")
    summary = engine.train(tiny_data.train, tiny_data.val)

    assert summary["completed_epochs"] == 10
    assert summary["requested_epochs"] == 10
    assert summary["aborted"] is False
    assert summary["stopped_early"] is False
    assert summary["skipped_optimizer_updates"] == 0
    assert summary["successful_optimizer_updates"] == 10 * 4
    assert summary["restored_best_weights"] is False
    assert len(summary["history"]) == 10
    first_val = summary["history"][0]["val_loss"]
    last_val = summary["history"][-1]["val_loss"]
    assert math.isfinite(first_val) and math.isfinite(last_val)
    assert last_val < first_val
    assert min(item["val_loss"] for item in summary["history"]) < first_val
    assert summary["best_val_loss"] == pytest.approx(min(item["val_loss"] for item in summary["history"]))
    assert summary["best_epoch"] == min(summary["history"], key=lambda item: item["val_loss"])["epoch"]
    assert summary["last_train_loss"] is not None and math.isfinite(summary["last_train_loss"])
    assert summary["last_val_loss"] == pytest.approx(last_val)

    required_history_fields = {
        "epoch",
        "train_loss",
        "val_loss",
        "learning_rate",
        "grad_norm_mean_pre_clip",
        "grad_norm_max_pre_clip",
        "grad_norm_mean_post_clip",
        "grad_norm_max_post_clip",
        "max_abs_grad",
        "grad_clipped_steps",
        "skipped_optimizer_updates",
        "successful_optimizer_updates",
        "nonfinite_events",
        "exploding_gradient_events",
        "injected_events",
        "num_batches",
        "finite_batches",
        "epoch_duration_sec",
    }
    for record in summary["history"]:
        assert required_history_fields <= set(record)
        assert record["num_batches"] == 4
        assert record["finite_batches"] == 4
        assert record["epoch_duration_sec"] >= 0.0
        assert record["train_loss_finite"] is True
        assert record["val_loss_finite"] is True
        assert record["grad_norm_mean_pre_clip"] >= 0.0
        assert record["grad_clipped_steps"] == 0 or record["grad_clipped_steps"] <= 4
    assert all(math.isfinite(p.detach().float().abs().sum().item()) for p in engine.model.parameters())


def test_same_seed_training_is_reproducible(quiet_config, tiny_data):
    config = replace(quiet_config, training=replace(quiet_config.training, epochs=4))
    engine_a = TrainingEngine(config, run_name="a")
    summary_a = engine_a.train(tiny_data.train, tiny_data.val)
    engine_b = TrainingEngine(config, run_name="b")
    summary_b = engine_b.train(tiny_data.train, tiny_data.val)

    for key in engine_a.model.state_dict():
        assert torch.equal(engine_a.model.state_dict()[key], engine_b.model.state_dict()[key])
    for item_a, item_b in zip(summary_a["history"], summary_b["history"]):
        for key in item_a:
            if key == "epoch_duration_sec":
                continue
            assert item_a[key] == pytest.approx(item_b[key]) if isinstance(item_a[key], float) else item_a[key] == item_b[key]
    state_a = engine_a.optimizer.state_dict()["state"]
    state_b = engine_b.optimizer.state_dict()["state"]
    assert set(state_a) == set(state_b)
    for key in state_a:
        for subkey, value in state_a[key].items():
            if torch.is_tensor(value):
                assert torch.equal(value, state_b[key][subkey])


def test_different_seed_changes_training_result(quiet_config, tiny_data):
    config_1 = replace(quiet_config, seed=1, training=replace(quiet_config.training, epochs=3))
    config_2 = replace(quiet_config, seed=2, training=replace(quiet_config.training, epochs=3))
    engine_1 = TrainingEngine(config_1)
    engine_2 = TrainingEngine(config_2)
    engine_1.train(tiny_data.train, tiny_data.val)
    engine_2.train(tiny_data.train, tiny_data.val)
    differences = [
        float((p1.detach() - p2.detach()).abs().max().item())
        for p1, p2 in zip(engine_1.model.parameters(), engine_2.model.parameters())
    ]
    assert max(differences) > 0.0


def test_validation_data_cannot_change_gradient_updates_when_automatic_recovery_is_disabled(quiet_config, tiny_data):
    config = replace(quiet_config, training=replace(quiet_config.training, epochs=3))
    other_val = DatasetSplit(
        x=tiny_data.val.x.clone(),
        y=tiny_data.val.y.clone() + 100.0,
        indices=tiny_data.val.indices.copy(),
    )
    engine_a = TrainingEngine(config, run_name="val-a")
    summary_a = engine_a.train(tiny_data.train, tiny_data.val)
    engine_b = TrainingEngine(config, run_name="val-b")
    summary_b = engine_b.train(tiny_data.train, other_val)

    for key in engine_a.model.state_dict():
        assert torch.equal(engine_a.model.state_dict()[key], engine_b.model.state_dict()[key])
    for record_a, record_b in zip(summary_a["history"], summary_b["history"]):
        assert record_a["train_loss"] == pytest.approx(record_b["train_loss"], abs=1e-12)
        assert record_a["grad_norm_mean_pre_clip"] == pytest.approx(record_b["grad_norm_mean_pre_clip"], abs=1e-12)
        assert record_a["successful_optimizer_updates"] == record_b["successful_optimizer_updates"]
    assert summary_a["best_val_loss"] != pytest.approx(summary_b["best_val_loss"])


def test_learning_rate_guard_integration_reduces_lr_and_logs_history(monkeypatch, tiny_config, tiny_data):
    config = replace(
        tiny_config,
        training=replace(tiny_config.training, epochs=3, lr=0.01),
        recovery=RecoveryConfig(
            lr_reduction_enabled=True,
            lr_patience=1,
            lr_factor=0.5,
            min_lr=1e-5,
            lr_min_delta=0.0,
            early_stopping_enabled=False,
            early_stopping_patience=5,
            early_stopping_min_delta=0.0,
            restore_best_weights=False,
        ),
    )
    engine = TrainingEngine(config, run_name="lr")
    losses = iter([1.0, 2.0, 3.0])

    def fake_evaluate(x, y, split_name="eval"):
        loss = next(losses)
        return {
            "split": split_name,
            "loss": loss,
            "mse": loss,
            "rmse": math.sqrt(loss),
            "mae": loss,
            "n_samples": int(x.shape[0]),
            "finite": True,
            "kind": "finite",
            "prediction_check": None,
        }

    monkeypatch.setattr(engine, "evaluate", fake_evaluate)
    summary = engine.train(tiny_data.train, tiny_data.val)

    assert summary["num_lr_reductions"] == 2
    assert summary["final_learning_rate"] == pytest.approx(0.0025)
    assert engine.current_lr() == pytest.approx(0.0025)
    assert [record["learning_rate"] for record in summary["history"]] == pytest.approx([0.01, 0.01, 0.005])
    assert [record["learning_rate_after"] for record in summary["history"]] == pytest.approx([0.01, 0.005, 0.0025])
    assert [record["lr_reduced_this_epoch"] for record in summary["history"]] == [False, True, True]
    assert [event["failure_type"] for event in summary["events"]].count("learning_rate_reduction") == 2
    reduction_events = [event for event in summary["events"] if event["failure_type"] == "learning_rate_reduction"]
    assert reduction_events[0]["details"]["old_lr"] == pytest.approx(0.01)
    assert reduction_events[0]["details"]["new_lr"] == pytest.approx(0.005)
    assert reduction_events[0]["category"] == "recovery"
    assert reduction_events[0]["event_status"] == "applied"
    assert all(group["lr"] == pytest.approx(0.0025) for group in engine.optimizer.param_groups)


def test_early_stopping_restores_best_model_weights_and_saves_consistent_checkpoints(
    monkeypatch, tiny_config, tiny_data, tmp_path
):
    config = replace(
        tiny_config,
        training=replace(tiny_config.training, epochs=10),
        recovery=replace(
            tiny_config.recovery,
            lr_reduction_enabled=False,
            early_stopping_enabled=True,
            early_stopping_patience=2,
            early_stopping_min_delta=0.0,
            restore_best_weights=True,
        ),
        checkpoint=CheckpointConfig(
            enabled=True,
            directory=str(tmp_path),
            save_latest=True,
            save_best=True,
        ),
    )
    engine = TrainingEngine(config, run_name="es")
    losses = iter([1.0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3])

    def fake_evaluate(x, y, split_name="eval"):
        loss = next(losses)
        return {
            "split": split_name,
            "loss": loss,
            "mse": loss,
            "rmse": math.sqrt(loss),
            "mae": loss,
            "n_samples": int(x.shape[0]),
            "finite": True,
            "kind": "finite",
            "prediction_check": None,
        }

    monkeypatch.setattr(engine, "evaluate", fake_evaluate)
    summary = engine.train(tiny_data.train, tiny_data.val)

    assert summary["stopped_early"] is True
    assert "2 consecutive epochs" in summary["stop_reason"]
    assert summary["completed_epochs"] == 4
    assert summary["best_epoch"] == 2
    assert summary["best_val_loss"] == pytest.approx(0.5)
    assert summary["restored_best_weights"] is True
    assert len(summary["history"]) == 4
    assert summary["successful_optimizer_updates"] == 16

    best_path = tmp_path / "best.pt"
    latest_path = tmp_path / "latest.pt"
    assert best_path.exists() and latest_path.exists()
    best_checkpoint = load_checkpoint(best_path)
    latest_checkpoint = load_checkpoint(latest_path)
    assert best_checkpoint["epoch"] == 2
    assert latest_checkpoint["epoch"] == 4
    assert len(best_checkpoint["optimizer_state_dict"]["state"]) > 0
    assert len(best_checkpoint["extra"]["best_optimizer_state_dict"]["state"]) > 0
    assert len(best_checkpoint["extra"]["best_history"]) == 2
    for key, value in engine.model.state_dict().items():
        assert torch.equal(value, best_checkpoint["model_state_dict"][key])

    stop_events = [event for event in summary["events"] if event["failure_type"] == "early_stopping"]
    assert len(stop_events) == 1
    assert stop_events[0]["details"]["best_epoch"] == 2
    assert stop_events[0]["details"]["patience"] == 2
    assert stop_events[0]["recovery_action"] == "stop_training_and_restore_best_weights"
    assert stop_events[0]["category"] == "recovery"


def test_early_stopping_without_restore_leaves_final_weights(monkeypatch, quiet_config, tiny_data, tmp_path):
    config = replace(
        quiet_config,
        training=replace(quiet_config.training, epochs=5),
        recovery=replace(
            quiet_config.recovery,
            early_stopping_enabled=True,
            early_stopping_patience=1,
            early_stopping_min_delta=0.0,
            restore_best_weights=False,
        ),
    )
    engine = TrainingEngine(config)
    losses = iter([1.0, 2.0, 3.0])
    calls = {"n": 0}

    def fake_evaluate(x, y, split_name="eval"):
        loss = next(losses)
        calls["n"] += 1
        return {"loss": loss, "finite": True, "kind": "finite", "prediction_check": None, "mse": loss, "rmse": loss**0.5, "mae": loss, "n_samples": int(x.shape[0]), "split": split_name}

    monkeypatch.setattr(engine, "evaluate", fake_evaluate)
    summary = engine.train(tiny_data.train, tiny_data.val)
    assert summary["stopped_early"] is True
    assert summary["completed_epochs"] == 2
    assert summary["restored_best_weights"] is False
    assert calls["n"] == 2
    assert summary["successful_optimizer_updates"] == 8


def test_evaluate_returns_consistent_metrics_and_validates_inputs(tiny_config, tiny_data):
    engine = TrainingEngine(tiny_config)
    result = engine.evaluate(tiny_data.val.x, tiny_data.val.y, split_name="val")
    assert result["finite"] is True
    assert result["split"] == "val"
    assert result["n_samples"] == tiny_data.val.n_samples
    assert result["mse"] == pytest.approx(result["loss"])
    assert result["rmse"] == pytest.approx(math.sqrt(result["mse"]))
    assert result["mae"] >= 0.0
    assert result["prediction_check"] is None
    with pytest.raises(InvalidInputError):
        engine.evaluate(tiny_data.val.x[:, :-1], tiny_data.val.y)
