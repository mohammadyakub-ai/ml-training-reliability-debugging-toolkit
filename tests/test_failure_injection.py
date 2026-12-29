from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from torch import nn

from mlreliability.config import ConfigError
from mlreliability.data import DatasetSplit
from mlreliability.failure_injection import (
    LossScaleInjector,
    NonFiniteGradientInjector,
    NonFiniteLossInjector,
    build_injector,
    build_invalid_input_cases,
    parameter_digest,
    run_invalid_input_checks,
)
from mlreliability.monitoring import InvalidInputError
from mlreliability.training import TrainingEngine


def _one_batch(split: DatasetSplit, n: int = 32) -> DatasetSplit:
    return DatasetSplit(
        x=split.x[:n].clone(),
        y=split.y[:n].clone(),
        indices=split.indices[:n].copy(),
    )


def _one_epoch_config(config, **training_updates):
    updates = {"epochs": 1, **training_updates}
    training = replace(config.training, **updates)
    return replace(config, training=training)


def test_build_injector_returns_none_for_non_injection_scenarios():
    assert build_injector(None, epochs=3, num_batches_per_epoch=2) is None
    assert build_injector({"type": "unstable_learning_rate"}, epochs=3, num_batches_per_epoch=2) is None
    assert build_injector({"type": "invalid_input"}, epochs=3, num_batches_per_epoch=2) is None


def test_build_injector_constructs_each_supported_type():
    loss_injector = build_injector(
        {"type": "nonfinite_loss", "injections": [{"epoch": 1, "batch_index": 0, "kind": "nan"}]},
        epochs=2,
        num_batches_per_epoch=2,
    )
    grad_injector = build_injector(
        {"type": "nonfinite_gradient", "injections": [{"epoch": 2, "batch_index": 1, "kind": "inf"}]},
        epochs=2,
        num_batches_per_epoch=2,
    )
    scale_injector = build_injector(
        {"type": "exploding_gradients", "injections": [{"epoch": 1, "batch_index": 1, "loss_scale": 100.0}]},
        epochs=2,
        num_batches_per_epoch=2,
    )
    assert isinstance(loss_injector, NonFiniteLossInjector)
    assert isinstance(grad_injector, NonFiniteGradientInjector)
    assert isinstance(scale_injector, LossScaleInjector)


@pytest.mark.parametrize(
    "failure_cfg,needle",
    [
        ({"type": "unknown_type", "injections": [{"epoch": 1, "batch_index": 0}]}, "Unsupported"),
        ({"type": "nonfinite_loss", "injections": []}, "requires at least one injection"),
        ({"type": "nonfinite_loss"}, "requires at least one injection"),
        ({"type": "nonfinite_loss", "injections": [{"epoch": 0, "batch_index": 0, "kind": "nan"}]}, "outside"),
        ({"type": "nonfinite_loss", "injections": [{"epoch": 4, "batch_index": 0, "kind": "nan"}]}, "outside"),
        ({"type": "nonfinite_loss", "injections": [{"epoch": True, "batch_index": 0, "kind": "nan"}]}, "outside"),
        ({"type": "nonfinite_loss", "injections": [{"epoch": 1, "batch_index": -1, "kind": "nan"}]}, "outside"),
        ({"type": "nonfinite_loss", "injections": [{"epoch": 1, "batch_index": 4, "kind": "nan"}]}, "outside"),
        ({"type": "nonfinite_loss", "injections": [{"epoch": 1, "batch_index": True, "kind": "nan"}]}, "outside"),
        (
            {
                "type": "nonfinite_loss",
                "injections": [
                    {"epoch": 1, "batch_index": 0, "kind": "nan"},
                    {"epoch": 1, "batch_index": 0, "kind": "inf"},
                ],
            },
            "Duplicate",
        ),
    ],
)
def test_build_injector_rejects_invalid_positions_and_types(failure_cfg, needle):
    with pytest.raises(ConfigError) as exc_info:
        build_injector(failure_cfg, epochs=3, num_batches_per_epoch=4)
    assert needle in str(exc_info.value)


@pytest.mark.parametrize("cls", [NonFiniteLossInjector, NonFiniteGradientInjector, LossScaleInjector])
def test_injectors_require_at_least_one_injection(cls):
    with pytest.raises(ValueError):
        cls([])


@pytest.mark.parametrize(
    "kind,checker",
    [
        ("nan", torch.isnan),
        ("inf", torch.isposinf),
        ("neg_inf", torch.isneginf),
    ],
)
def test_nonfinite_loss_injector_only_modifies_configured_position(kind, checker):
    injector = NonFiniteLossInjector([{"epoch": 2, "batch_index": 1, "kind": kind}])
    loss = torch.tensor(3.5)
    unchanged, applied = injector.apply_loss(loss, epoch=1, batch_index=1)
    assert applied is False
    assert unchanged is loss
    assert injector.applied_count == 0

    changed, applied = injector.apply_loss(loss, epoch=2, batch_index=1)
    assert applied is True
    assert injector.applied_count == 1
    assert changed.shape == loss.shape
    assert bool(checker(changed).item()) is True


def test_loss_scale_injector_multiplies_only_configured_position():
    injector = LossScaleInjector([{"epoch": 3, "batch_index": 0, "loss_scale": 1e6}])
    loss = torch.tensor(0.25)
    unchanged, applied = injector.apply_loss(loss, epoch=3, batch_index=1)
    assert applied is False and torch.equal(unchanged, loss)
    scaled, applied = injector.apply_loss(loss, epoch=3, batch_index=0)
    assert applied is True
    assert torch.allclose(scaled, torch.tensor(2.5e5))
    assert injector.applied_count == 1


@pytest.mark.parametrize(
    "kind,checker",
    [
        ("nan", torch.isnan),
        ("inf", torch.isposinf),
        ("neg_inf", torch.isneginf),
    ],
)
def test_nonfinite_gradient_injector_corrupts_requested_parameter_only(kind, checker):
    model = nn.Linear(2, 1, bias=True)
    model.weight.grad = torch.ones_like(model.weight)
    model.bias.grad = torch.ones_like(model.bias)
    injector = NonFiniteGradientInjector(
        [{"epoch": 1, "batch_index": 0, "kind": kind, "parameter": 1}]
    )
    assert injector.perturb_gradients(model, epoch=1, batch_index=1) is False
    assert injector.perturb_gradients(model, epoch=1, batch_index=0) is True
    assert injector.applied_count == 1
    assert torch.equal(model.weight.grad, torch.ones_like(model.weight))
    assert bool(checker(model.bias.grad).all().item()) is True


def test_nonfinite_gradient_injector_defaults_to_first_parameter_and_validates_index():
    model = nn.Linear(2, 1, bias=True)
    model.weight.grad = torch.ones_like(model.weight)
    model.bias.grad = torch.ones_like(model.bias)
    injector = NonFiniteGradientInjector([{"epoch": 1, "batch_index": 0, "kind": "nan"}])
    assert injector.perturb_gradients(model, 1, 0) is True
    assert torch.isnan(model.weight.grad).all()
    assert torch.equal(model.bias.grad, torch.ones_like(model.bias))

    out_of_range = NonFiniteGradientInjector(
        [{"epoch": 1, "batch_index": 0, "kind": "nan", "parameter": 5}]
    )
    with pytest.raises(IndexError):
        out_of_range.perturb_gradients(model, 1, 0)

    no_grad_model = nn.Linear(2, 1)
    with pytest.raises(RuntimeError):
        injector.perturb_gradients(no_grad_model, 1, 0)


@pytest.mark.parametrize(
    "kind,expected_report_kind",
    [("nan", "nan"), ("inf", "pos_inf"), ("neg_inf", "neg_inf")],
)
def test_engine_skips_optimizer_update_on_nonfinite_loss_and_preserves_parameters(
    tiny_config, quiet_config, tiny_data, kind, expected_report_kind
):
    config = _one_epoch_config(quiet_config)
    train_split = _one_batch(tiny_data.train)
    engine = TrainingEngine(config, run_name="loss-injection")
    before_model = parameter_digest(engine.model)
    before_val = engine.evaluate(tiny_data.val.x, tiny_data.val.y)
    injector = NonFiniteLossInjector([{"epoch": 1, "batch_index": 0, "kind": kind}])

    summary = engine.train(train_split, tiny_data.val, injector=injector)

    assert injector.applied_count == 1
    assert summary["skipped_optimizer_updates"] == 1
    assert summary["successful_optimizer_updates"] == 0
    assert summary["completed_epochs"] == 1
    assert parameter_digest(engine.model) == before_model
    assert len(engine.optimizer.state_dict()["state"]) == 0
    assert len(summary["history"]) == 1
    assert summary["history"][0]["train_loss"] is None
    assert summary["history"][0]["finite_batches"] == 0
    assert engine.evaluate(tiny_data.val.x, tiny_data.val.y)["loss"] == pytest.approx(before_val["loss"])
    loss_event = next(event for event in summary["events"] if event["failure_type"] == "nonfinite_loss")
    assert loss_event["details"]["kind"] == expected_report_kind
    assert loss_event["details"]["loss_injection_applied"] is True
    assert loss_event["recovery_action"] == "skipped_optimizer_update"
    assert loss_event["event_status"] == "contained"
    assert (loss_event["epoch"], loss_event["batch_index"]) == (1, 0)


@pytest.mark.parametrize(
    "kind,expected_report_kind",
    [("nan", "nan"), ("inf", "pos_inf"), ("neg_inf", "neg_inf")],
)
def test_engine_skips_optimizer_update_on_nonfinite_gradient_and_preserves_parameters(
    quiet_config, tiny_data, kind, expected_report_kind
):
    config = _one_epoch_config(quiet_config)
    train_split = _one_batch(tiny_data.train)
    engine = TrainingEngine(config, run_name="grad-injection")
    before_model = parameter_digest(engine.model)
    injector = NonFiniteGradientInjector([{"epoch": 1, "batch_index": 0, "kind": kind}])

    summary = engine.train(train_split, tiny_data.val, injector=injector)

    assert injector.applied_count == 1
    assert summary["skipped_optimizer_updates"] == 1
    assert summary["successful_optimizer_updates"] == 0
    assert parameter_digest(engine.model) == before_model
    assert len(engine.optimizer.state_dict()["state"]) == 0
    grad_event = next(event for event in summary["events"] if event["failure_type"] == "nonfinite_gradient")
    assert grad_event["details"]["kind"] == expected_report_kind
    assert grad_event["recovery_action"] == "skipped_optimizer_update"
    assert grad_event["event_status"] == "contained"
    assert grad_event["epoch"] == 1 and grad_event["batch_index"] == 0


def test_exploding_gradient_is_clipped_and_measured(tiny_config, quiet_config, tiny_data):
    config = _one_epoch_config(quiet_config, grad_clip_norm=1.0)
    config = replace(config, monitoring=replace(config.monitoring, gradient_norm_warn_threshold=10.0))
    engine = TrainingEngine(config, run_name="clip")
    injector = LossScaleInjector([{"epoch": 1, "batch_index": 0, "loss_scale": 1e6}])

    summary = engine.train(tiny_data.train, tiny_data.val, injector=injector)

    assert injector.applied_count == 1
    assert summary["skipped_optimizer_updates"] == 0
    assert summary["successful_optimizer_updates"] == 4
    assert summary["gradient_clipped_steps"] >= 1
    assert summary["completed_epochs"] == 1
    assert torch.isfinite(torch.tensor(summary["last_val_loss"])).item()
    explosion = next(event for event in summary["events"] if event["failure_type"] == "exploding_gradients")
    details = explosion["details"]
    assert details["clipped"] is True
    assert details["pre_clip_global_l2_norm"] > 10.0
    assert details["post_clip_global_l2_norm"] <= 1.0 + 1e-4
    assert details["gradient_clip_max_norm"] == pytest.approx(1.0)
    assert details["pre_clip_gradients_finite"] is True
    assert details["post_clip_gradients_finite"] is True
    assert details["loss_injection_applied"] is True
    assert explosion["recovery_action"] == "gradient_clipped"
    assert explosion["event_status"] == "mitigated"


def test_exploding_gradient_without_clipping_is_measured_but_not_mitigated(quiet_config, tiny_data):
    config = _one_epoch_config(quiet_config, grad_clip_norm=None)
    config = replace(config, monitoring=replace(config.monitoring, gradient_norm_warn_threshold=10.0))
    engine = TrainingEngine(config, run_name="no-clip")
    injector = LossScaleInjector([{"epoch": 1, "batch_index": 0, "loss_scale": 1e6}])

    summary = engine.train(tiny_data.train, tiny_data.val, injector=injector)

    assert summary["skipped_optimizer_updates"] == 0
    assert summary["successful_optimizer_updates"] == 4
    assert summary["gradient_clipped_steps"] == 0
    explosion = next(event for event in summary["events"] if event["failure_type"] == "exploding_gradients")
    details = explosion["details"]
    assert details["clipped"] is False
    assert details["pre_clip_global_l2_norm"] > 10.0
    assert details["post_clip_global_l2_norm"] == pytest.approx(details["pre_clip_global_l2_norm"])
    assert details["gradient_clip_max_norm"] is None
    assert explosion["recovery_action"] == "none"
    assert explosion["event_status"] == "detected_no_action"
    assert torch.isfinite(torch.tensor(summary["last_val_loss"])).item()


def test_consecutive_nonfinite_batches_abort_training_safely(quiet_config, tiny_data):
    monitoring = replace(quiet_config.monitoring, max_consecutive_nonfinite_batches=1)
    config = replace(_one_epoch_config(quiet_config), monitoring=monitoring)
    train_split = _one_batch(tiny_data.train)
    engine = TrainingEngine(config, run_name="abort")
    before = parameter_digest(engine.model)
    injector = NonFiniteLossInjector([{"epoch": 1, "batch_index": 0, "kind": "nan"}])

    summary = engine.train(train_split, tiny_data.val, injector=injector)

    assert summary["aborted"] is True
    assert summary["completed_epochs"] == 0
    assert summary["history"] == []
    assert "consecutive non-finite batches" in summary["abort_reason"]
    assert parameter_digest(engine.model) == before
    assert any(event["failure_type"] == "training_aborted" for event in summary["events"])
    abort_event = next(event for event in summary["events"] if event["failure_type"] == "training_aborted")
    assert abort_event["recovery_action"] == "stop_training"
    assert abort_event["event_status"] == "unrecoverable"


def test_invalid_input_cases_all_rejected_by_input_gate_and_parameters_untouched(quiet_config, tiny_data):
    clean_x = tiny_data.train.x[:32].clone()
    clean_y = tiny_data.train.y[:32].clone()
    cases = build_invalid_input_cases(clean_x, clean_y)
    assert len(cases) == 11
    assert {case.name for case in cases} == {
        "input_nan",
        "input_pos_inf",
        "input_neg_inf",
        "target_nan",
        "target_pos_inf",
        "target_neg_inf",
        "wrong_input_dim",
        "wrong_target_dim",
        "empty_batch",
        "mismatched_lengths",
        "non_2d_input",
    }
    engine = TrainingEngine(_one_epoch_config(quiet_config), run_name="invalid")
    before = parameter_digest(engine.model)
    result = run_invalid_input_checks(
        clean_x,
        clean_y,
        input_dim=clean_x.shape[1],
        output_dim=clean_y.shape[1],
    )
    assert result["clean_batch_accepted"] is True
    assert result["all_rejected"] is True
    assert result["num_cases"] == 11
    assert result["num_rejected"] == 11
    assert all(item["rejected"] for item in result["cases"])
    assert all(item["error_type"] == "InvalidInputError" for item in result["cases"])
    assert all(item["message"] for item in result["cases"])
    assert parameter_digest(engine.model) == before
    assert len(engine.optimizer.state_dict()["state"]) == 0


def test_engine_rejects_invalid_training_data_before_forward_pass(quiet_config, tiny_data):
    config = replace(
        _one_epoch_config(quiet_config, epochs=2),
        checkpoint=replace(quiet_config.checkpoint),
    )
    engine = TrainingEngine(config, run_name="preflight")
    before = parameter_digest(engine.model)
    calls = []
    engine.model.register_forward_hook(lambda module, inputs, output: calls.append(1))
    bad_train = replace(tiny_data.train, x=tiny_data.train.x.clone(), y=tiny_data.train.y.clone())
    bad_train.x[0, 0] = float("nan")

    with pytest.raises(InvalidInputError, match="failed validation"):
        engine.train(bad_train, tiny_data.val)

    assert calls == []
    assert engine.history == []
    assert engine.events == []
    assert engine.skipped_optimizer_updates == 0
    assert parameter_digest(engine.model) == before
    assert len(engine.optimizer.state_dict()["state"]) == 0
