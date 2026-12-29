from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from mlreliability.monitoring import (
    InvalidInputError,
    check_tensor,
    gradient_report,
    is_finite_tensor,
    loss_is_finite,
    make_event,
    parameter_report,
    validate_batch,
)


@pytest.mark.parametrize(
    "value,expected_kind",
    [
        (float("nan"), "nan"),
        (float("inf"), "pos_inf"),
        (float("-inf"), "neg_inf"),
    ],
)
def test_check_tensor_detects_each_nonfinite_kind(value, expected_kind):
    tensor = torch.tensor([1.0, value, 2.0], dtype=torch.float32)
    report = check_tensor(tensor, "probe")
    assert report.finite is False
    assert report.kind == expected_kind
    assert report.numel == 3
    assert report.max_abs is None
    assert report.nan_count + report.pos_inf_count + report.neg_inf_count == 1
    if expected_kind == "nan":
        assert report.nan_count == 1
    elif expected_kind == "pos_inf":
        assert report.pos_inf_count == 1
    else:
        assert report.neg_inf_count == 1


def test_check_tensor_reports_mixed_nonfinite_kind():
    report = check_tensor(torch.tensor([float("nan"), float("inf")]), "mixed")
    assert report.finite is False
    assert report.kind == "mixed"
    assert report.nan_count == 1 and report.pos_inf_count == 1


def test_check_tensor_finite_reports_max_abs_and_serializes():
    report = check_tensor(torch.tensor([-3.0, 1.5]), "finite")
    assert report.finite is True
    assert report.kind == "finite"
    assert report.max_abs == pytest.approx(3.0)
    assert report.to_dict()["shape"] == [2]
    assert report.to_dict()["name"] == "finite"
    empty = check_tensor(torch.empty(0), "empty")
    assert empty.finite is True
    assert empty.max_abs is None


def test_check_tensor_rejects_non_tensor():
    with pytest.raises(TypeError):
        check_tensor([1.0, 2.0], "bad")  # type: ignore[arg-type]


def test_is_finite_tensor_and_loss_is_finite_handle_each_case():
    assert is_finite_tensor(torch.tensor([1.0, 2.0])) is True
    assert is_finite_tensor(torch.tensor([1.0, float("nan")])) is False
    assert is_finite_tensor(torch.tensor([float("inf")])) is False

    assert loss_is_finite(torch.tensor(1.5)) is True
    assert loss_is_finite(2.0) is True
    assert loss_is_finite(torch.tensor(float("nan"))) is False
    assert loss_is_finite(torch.tensor(float("inf"))) is False
    assert loss_is_finite(torch.tensor(float("-inf"))) is False
    assert loss_is_finite(torch.tensor([1.0, 2.0])) is False


def test_gradient_report_computes_exact_global_norm_and_max_abs():
    model = nn.Linear(2, 1, bias=False)
    model.weight.grad = torch.tensor([[3.0, 4.0]])
    report = gradient_report(model)
    assert report.finite is True
    assert report.kind == "finite"
    assert report.global_l2_norm == pytest.approx(5.0)
    assert report.max_abs_grad == pytest.approx(4.0)
    assert report.num_grad_tensors == 1
    assert report.nan_count == report.pos_inf_count == report.neg_inf_count == 0
    assert report.nonfinite_parameter_names == []


def test_gradient_report_combines_all_tensor_gradients_and_skips_missing():
    class TwoLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.first = nn.Parameter(torch.zeros(2))
            self.unused = nn.Parameter(torch.zeros(2))
            self.second = nn.Parameter(torch.zeros(2))

    model = TwoLayer()
    model.first.grad = torch.tensor([3.0, 0.0])
    model.second.grad = torch.tensor([0.0, 4.0])
    report = gradient_report(model)
    assert report.finite is True
    assert report.num_grad_tensors == 2
    assert report.global_l2_norm == pytest.approx(5.0)
    assert report.max_abs_grad == pytest.approx(4.0)
    assert report.nonfinite_parameter_names == []


def test_gradient_report_no_gradients_is_zero_norm():
    model = nn.Linear(2, 1)
    report = gradient_report(model)
    assert report.finite is True
    assert report.num_grad_tensors == 0
    assert report.global_l2_norm == 0.0
    assert report.max_abs_grad == 0.0


@pytest.mark.parametrize(
    "value,expected_kind",
    [
        (float("nan"), "nan"),
        (float("inf"), "pos_inf"),
        (float("-inf"), "neg_inf"),
    ],
)
def test_gradient_report_detects_each_nonfinite_grad_kind(value, expected_kind):
    model = nn.Linear(2, 1, bias=False)
    model.weight.grad = torch.tensor([[1.0, value]])
    report = gradient_report(model)
    assert report.finite is False
    assert report.kind == expected_kind
    assert report.nonfinite_parameter_names == ["weight"]
    assert report.num_grad_tensors == 1
    if expected_kind == "nan":
        assert math.isnan(report.global_l2_norm)
        assert math.isnan(report.max_abs_grad)
    else:
        assert math.isinf(report.global_l2_norm)
        assert math.isinf(report.max_abs_grad)
    assert report.to_dict()["finite"] is False


def test_gradient_report_accumulates_squares_in_float64_to_avoid_overflow():
    class LargeGrads(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Parameter(torch.zeros(1))
            self.b = nn.Parameter(torch.zeros(1))

    model = LargeGrads()
    model.a.grad = torch.tensor([3.0e20], dtype=torch.float32)
    model.b.grad = torch.tensor([4.0e20], dtype=torch.float32)
    report = gradient_report(model)
    assert report.finite is True
    assert math.isfinite(report.global_l2_norm)
    assert report.global_l2_norm == pytest.approx(5.0e20, rel=1e-6)
    assert report.max_abs_grad == pytest.approx(4.0e20, rel=1e-6)


@pytest.mark.parametrize(
    "value,expected_kind",
    [
        (float("nan"), "nan"),
        (float("inf"), "pos_inf"),
        (float("-inf"), "neg_inf"),
    ],
)
def test_parameter_report_detects_each_nonfinite_parameter_kind(value, expected_kind):
    model = nn.Linear(2, 1, bias=True)
    with torch.no_grad():
        model.bias.fill_(value)
    report = parameter_report(model)
    assert report.finite is False
    assert report.kind == expected_kind
    assert report.nonfinite_parameter_names == ["bias"]
    assert report.total_params == model.weight.numel() + model.bias.numel()
    assert report.to_dict()["nonfinite_parameter_names"] == ["bias"]


def test_parameter_report_finite_model_has_expected_count():
    model = nn.Linear(3, 2)
    report = parameter_report(model)
    assert report.finite is True
    assert report.kind == "finite"
    assert report.total_params == 3 * 2 + 2
    assert report.nonfinite_parameter_names == []
    assert report.nan_count == report.pos_inf_count == report.neg_inf_count == 0


def test_validate_batch_accepts_valid_batch():
    x = torch.randn(8, 5)
    y = torch.randn(8, 1)
    assert validate_batch(x, y, input_dim=5, output_dim=1) is None


@pytest.mark.parametrize(
    "x,y,needle",
    [
        (torch.tensor([1.0, 2.0]), torch.zeros(2, 1), "x must be 2-D"),
        (torch.zeros(4, 5), torch.tensor([1.0, 2.0, 3.0, 4.0]), "y must be 2-D"),
        (torch.empty(0, 5), torch.empty(0, 1), "empty batch"),
        (torch.zeros(4, 4), torch.zeros(4, 1), "feature dimension mismatch"),
        (torch.zeros(4, 5), torch.zeros(4, 2), "output dimension mismatch"),
        (torch.zeros(4, 5), torch.zeros(3, 1), "batch size mismatch"),
        (torch.zeros(4, 5, dtype=torch.int64), torch.zeros(4, 1), "floating point dtype"),
        (torch.zeros(4, 5), torch.zeros(4, 1, dtype=torch.int64), "floating point dtype"),
    ],
)
def test_validate_batch_rejects_structural_problems_with_specific_messages(x, y, needle):
    with pytest.raises(InvalidInputError) as exc_info:
        validate_batch(x, y, input_dim=5, output_dim=1)
    assert needle in str(exc_info.value)


@pytest.mark.parametrize("bad_value,needle", [(float("nan"), "nan"), (float("inf"), "pos_inf"), (float("-inf"), "neg_inf")])
def test_validate_batch_rejects_nonfinite_x(bad_value, needle):
    x = torch.zeros(4, 5)
    x[1, 2] = bad_value
    with pytest.raises(InvalidInputError) as exc_info:
        validate_batch(x, torch.zeros(4, 1), input_dim=5, output_dim=1)
    message = str(exc_info.value)
    assert "x contains non-finite values" in message
    assert f"kind={needle}" in message


@pytest.mark.parametrize("bad_value,needle", [(float("nan"), "nan"), (float("inf"), "pos_inf"), (float("-inf"), "neg_inf")])
def test_validate_batch_rejects_nonfinite_y(bad_value, needle):
    y = torch.zeros(4, 1)
    y[3, 0] = bad_value
    with pytest.raises(InvalidInputError) as exc_info:
        validate_batch(torch.zeros(4, 5), y, input_dim=5, output_dim=1)
    message = str(exc_info.value)
    assert "y contains non-finite values" in message
    assert f"kind={needle}" in message


def test_validate_batch_rejects_non_tensor_inputs():
    with pytest.raises(InvalidInputError):
        validate_batch([[1.0]], torch.zeros(1, 1), 1, 1)  # type: ignore[arg-type]
    with pytest.raises(InvalidInputError):
        validate_batch(torch.zeros(1, 1), [1.0], 1, 1)  # type: ignore[arg-type]


def test_make_event_schema_is_complete():
    event = make_event(
        failure_type="nan_loss",
        epoch=2,
        batch_index=5,
        tensor_name="loss",
        details={"kind": "nan"},
        diagnostic="loss is NaN",
        recovery_action="skipped_optimizer_update",
        event_status="contained",
    )
    assert set(event) == {
        "failure_type",
        "category",
        "epoch",
        "batch_index",
        "tensor_name",
        "details",
        "diagnostic",
        "recovery_action",
        "event_status",
    }
    assert event["category"] == "failure"
    assert event["failure_type"] == "nan_loss"
    assert event["epoch"] == 2 and event["batch_index"] == 5
    recovery_event = make_event(
        failure_type="learning_rate_reduction",
        epoch=3,
        batch_index=None,
        tensor_name="learning_rate",
        details={},
        diagnostic="plateau",
        recovery_action="reduce_learning_rate",
        event_status="applied",
        category="recovery",
    )
    assert recovery_event["category"] == "recovery"
