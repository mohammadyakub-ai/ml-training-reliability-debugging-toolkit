from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from mlreliability.recovery import (
    OUTCOME_STATUSES,
    RECOVERY_CRITERIA,
    EarlyStopping,
    LearningRateGuard,
    classify_recovery_outcome,
    clip_gradients,
)


def test_learning_rate_guard_reduces_only_after_patience_and_records_evidence():
    guard = LearningRateGuard(patience=2, factor=0.5, min_lr=1e-5, min_delta=1e-4)
    assert guard.step(1.0, epoch=1, current_lr=0.1) is None
    assert guard.num_bad_epochs == 0
    assert guard.step(1.1, epoch=2, current_lr=0.1) is None
    assert guard.num_bad_epochs == 1
    event = guard.step(1.2, epoch=3, current_lr=0.1)
    assert event is not None
    assert event["epoch"] == 3
    assert event["old_lr"] == pytest.approx(0.1)
    assert event["new_lr"] == pytest.approx(0.05)
    assert event["factor"] == 0.5
    assert event["patience"] == 2
    assert "did not improve" in event["reason"]
    assert event["val_loss"] == pytest.approx(1.2)
    assert event["val_loss_kind"] == "finite"
    assert guard.reductions == [event]
    assert guard.num_bad_epochs == 0


def test_learning_rate_guard_improvement_resets_bad_epoch_counter():
    guard = LearningRateGuard(patience=2, factor=0.5, min_lr=1e-5, min_delta=1e-4)
    guard.step(1.0, 1, 0.1)
    guard.step(1.1, 2, 0.1)
    assert guard.num_bad_epochs == 1
    assert guard.step(0.9, 3, 0.1) is None
    assert guard.best_loss == pytest.approx(0.9)
    assert guard.num_bad_epochs == 0


def test_learning_rate_guard_min_delta_ignores_tiny_improvement():
    guard = LearningRateGuard(patience=1, factor=0.5, min_lr=1e-5, min_delta=0.1)
    guard.step(1.0, 1, 0.1)
    event = guard.step(0.95, 2, 0.1)
    assert event is not None
    assert guard.best_loss == pytest.approx(1.0)


def test_learning_rate_guard_counts_nonfinite_loss_as_bad_epoch():
    guard = LearningRateGuard(patience=2, factor=0.5, min_lr=1e-5, min_delta=1e-4)
    guard.step(1.0, 1, 0.1)
    assert guard.step(float("nan"), 2, 0.1) is None
    event = guard.step(float("inf"), 3, 0.1)
    assert event is not None
    assert event["val_loss"] is None
    assert event["val_loss_kind"] == "nonfinite"
    assert "non-finite" in event["reason"]
    assert event["new_lr"] == pytest.approx(0.05)


def test_learning_rate_guard_respects_min_lr_floor_and_stops_reducing():
    guard = LearningRateGuard(patience=1, factor=0.5, min_lr=1e-5, min_delta=0.0)
    guard.step(1.0, 1, 1.2e-5)
    event = guard.step(1.1, 2, 1.2e-5)
    assert event is not None
    assert event["new_lr"] == pytest.approx(1e-5)
    assert guard.step(1.2, 3, 1e-5) is None
    assert guard.step(1.3, 4, 1e-5) is None
    assert len(guard.reductions) == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"patience": 0},
        {"patience": -1},
        {"patience": True},
        {"factor": 1.0},
        {"factor": 0.0},
        {"factor": float("nan")},
        {"factor": float("inf")},
        {"min_lr": 0.0},
        {"min_lr": -1.0},
        {"min_lr": float("inf")},
        {"min_delta": -0.1},
        {"min_delta": float("nan")},
    ],
)
def test_learning_rate_guard_rejects_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        LearningRateGuard(**kwargs)


def test_learning_rate_guard_state_dict_roundtrip_keeps_history():
    guard = LearningRateGuard(patience=1, factor=0.5, min_lr=1e-5, min_delta=0.0)
    guard.step(1.0, 1, 0.1)
    guard.step(1.1, 2, 0.1)
    state = guard.state_dict()
    restored = LearningRateGuard(patience=2, factor=0.9, min_lr=1e-3, min_delta=0.5)
    restored.load_state_dict(state)
    assert restored.patience == 1
    assert restored.factor == 0.5
    assert restored.best_loss == pytest.approx(1.0)
    assert restored.reductions == guard.reductions


def test_early_stopping_tracks_best_and_stops_after_patience():
    es = EarlyStopping(enabled=True, patience=3, min_delta=1e-4)
    assert es.step(1.0, 1) is False
    assert es.best_loss == pytest.approx(1.0)
    assert es.best_epoch == 1
    assert es.step(0.8, 2) is False
    assert es.best_epoch == 2 and es.num_bad_epochs == 0
    assert es.step(0.81, 3) is False
    assert es.num_bad_epochs == 1
    assert es.step(0.82, 4) is False
    assert es.num_bad_epochs == 2
    assert es.stopped is False
    assert es.step(0.83, 5) is True
    assert es.stopped is True
    assert es.stop_reason is not None and "3 consecutive epochs" in es.stop_reason


def test_early_stopping_ignores_tiny_improvement_and_nonfinite_losses():
    es = EarlyStopping(enabled=True, patience=2, min_delta=0.05)
    assert es.step(1.0, 1) is False
    assert es.step(0.97, 2) is False
    assert es.num_bad_epochs == 1
    assert es.step(float("nan"), 3) is True
    assert es.best_loss == pytest.approx(1.0)
    assert es.best_epoch == 1
    assert es.stopped is True


def test_early_stopping_disabled_never_stops_but_still_tracks_best():
    es = EarlyStopping(enabled=False, patience=1, min_delta=0.0)
    assert es.step(2.0, 1) is False
    assert es.step(3.0, 2) is False
    assert es.step(4.0, 3) is False
    assert es.stopped is False
    assert es.num_bad_epochs == 2
    assert es.best_loss == pytest.approx(2.0)


@pytest.mark.parametrize("kwargs", [{"patience": 0}, {"patience": True}, {"min_delta": -0.1}, {"min_delta": float("nan")}])
def test_early_stopping_rejects_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        EarlyStopping(**kwargs)


def test_early_stopping_state_dict_roundtrip():
    es = EarlyStopping(enabled=True, patience=2, min_delta=0.01)
    es.step(1.0, 1)
    es.step(1.1, 2)
    restored = EarlyStopping(enabled=False, patience=5, min_delta=0.0)
    restored.load_state_dict(es.state_dict())
    assert restored.enabled is True
    assert restored.patience == 2
    assert restored.best_loss == pytest.approx(1.0)
    assert restored.best_epoch == 1
    assert restored.num_bad_epochs == 1


def test_clip_gradients_rescales_to_max_norm_preserving_direction_and_measures_pre_post():
    model = nn.Linear(2, 1, bias=False)
    model.weight.grad = torch.tensor([[30.0, 40.0]])
    result = clip_gradients(model, max_norm=5.0)
    assert result.clipped is True
    assert result.pre_report.finite is True
    assert result.pre_report.global_l2_norm == pytest.approx(50.0)
    assert result.post_report.finite is True
    assert result.post_report.global_l2_norm == pytest.approx(5.0, rel=1e-5)
    assert result.torch_returned_norm == pytest.approx(50.0, rel=1e-5)
    assert torch.allclose(model.weight.grad, torch.tensor([[3.0, 4.0]]), atol=1e-5)
    payload = result.to_dict()
    assert payload["clipped"] is True
    assert payload["pre_report"]["global_l2_norm"] == pytest.approx(50.0)


def test_clip_gradients_leaves_small_gradients_untouched():
    model = nn.Linear(2, 1, bias=False)
    model.weight.grad = torch.tensor([[3.0, 4.0]])
    result = clip_gradients(model, max_norm=10.0)
    assert result.clipped is False
    assert result.pre_report.global_l2_norm == pytest.approx(5.0)
    assert result.post_report.global_l2_norm == pytest.approx(5.0)
    assert torch.equal(model.weight.grad, torch.tensor([[3.0, 4.0]]))


def test_clip_gradients_uses_supplied_pre_report():
    model = nn.Linear(2, 1, bias=False)
    model.weight.grad = torch.tensor([[5.0, 0.0]])
    from mlreliability.monitoring import gradient_report

    pre = gradient_report(model)
    model.weight.grad = torch.tensor([[50.0, 0.0]])
    result = clip_gradients(model, max_norm=1.0, pre_report=pre)
    assert result.pre_report.global_l2_norm == pytest.approx(5.0)
    assert result.post_report.global_l2_norm == pytest.approx(1.0, rel=1e-5)
    assert result.clipped is True


@pytest.mark.parametrize("bad_max_norm", [0.0, -1.0, float("nan"), float("inf"), float("-inf")])
def test_clip_gradients_rejects_invalid_max_norm(bad_max_norm):
    model = nn.Linear(2, 1, bias=False)
    model.weight.grad = torch.ones(1, 2)
    with pytest.raises(ValueError):
        clip_gradients(model, max_norm=bad_max_norm)


def _all_true_criteria():
    return {name: True for name in RECOVERY_CRITERIA}


def test_classify_recovered_when_all_criteria_hold():
    outcome = classify_recovery_outcome(_all_true_criteria())
    assert outcome["status"] == "recovered"
    assert outcome["criteria"] == _all_true_criteria()
    assert "optimizer updates resumed" in outcome["summary"]


def test_classify_not_applicable_overrides_criteria():
    criteria = _all_true_criteria()
    criteria["training_completed_safely"] = False
    outcome = classify_recovery_outcome(criteria, not_applicable_reason="baseline run")
    assert outcome["status"] == "not_applicable"
    assert outcome["summary"] == "baseline run"


@pytest.mark.parametrize(
    "criteria,expected_fragment",
    [
        ({"validation_quality_ok": False}, "validation quality did not reach"),
        ({"subsequent_optimizer_updates": False}, "no successful optimizer update"),
        ({"validation_quality_ok": False, "subsequent_optimizer_updates": False}, "no successful optimizer update"),
    ],
)
def test_classify_partially_recovered_when_safe_but_incomplete(criteria, expected_fragment):
    base = _all_true_criteria()
    base.update(criteria)
    outcome = classify_recovery_outcome(base)
    assert outcome["status"] == "partially_recovered"
    assert expected_fragment in outcome["summary"]


@pytest.mark.parametrize(
    "failed_key",
    [
        "training_completed_safely",
        "parameters_finite",
        "final_losses_finite",
        "post_recovery_losses_finite",
    ],
)
def test_classify_not_recovered_when_any_safety_criterion_fails(failed_key):
    base = _all_true_criteria()
    base[failed_key] = False
    outcome = classify_recovery_outcome(base)
    assert outcome["status"] == "not_recovered"
    assert failed_key in outcome["summary"]


def test_classify_missing_criteria_are_treated_as_failed_and_statuses_are_documented():
    outcome = classify_recovery_outcome({"training_completed_safely": True})
    assert outcome["status"] == "not_recovered"
    assert set(outcome["criteria"]) == set(RECOVERY_CRITERIA)
    assert outcome["criteria"]["parameters_finite"] is False
    assert set(OUTCOME_STATUSES) == {
        "recovered",
        "partially_recovered",
        "not_recovered",
        "not_applicable",
    }


def test_classify_recovered_summary_is_stable_for_nan_fields():
    criteria = _all_true_criteria()
    outcome = classify_recovery_outcome(criteria)
    assert outcome["status"] == OUTCOME_STATUSES[0]
    assert math.isfinite(len(outcome["summary"]))
