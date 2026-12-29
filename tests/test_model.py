from __future__ import annotations

import pytest
import torch
from torch import nn

from mlreliability.config import ModelConfig
from mlreliability.model import FeedForwardNet, build_model, set_global_seed


def test_set_global_seed_makes_initialization_reproducible():
    set_global_seed(123)
    model_a = FeedForwardNet(input_dim=5, hidden_dims=(16, 8), output_dim=1)
    torch.manual_seed(999)
    _ = torch.rand(10)
    set_global_seed(123)
    model_b = FeedForwardNet(input_dim=5, hidden_dims=(16, 8), output_dim=1)
    for (name, pa), (_, pb) in zip(model_a.named_parameters(), model_b.named_parameters()):
        assert torch.equal(pa, pb), name


def test_different_seeds_produce_different_initial_weights():
    set_global_seed(1)
    model_a = FeedForwardNet(input_dim=5, hidden_dims=(16,), output_dim=1)
    set_global_seed(2)
    model_b = FeedForwardNet(input_dim=5, hidden_dims=(16,), output_dim=1)
    assert any(not torch.equal(pa, pb) for pa, pb in zip(model_a.parameters(), model_b.parameters()))


def test_set_global_seed_rejects_invalid_seed():
    with pytest.raises(ValueError):
        set_global_seed(-1)
    with pytest.raises(ValueError):
        set_global_seed("42")  # type: ignore[arg-type]


def test_architecture_has_expected_layers_and_parameter_count():
    model = FeedForwardNet(input_dim=5, hidden_dims=(24, 24), output_dim=1)
    linears = model.linear_layers()
    relus = [module for module in model.net if isinstance(module, nn.ReLU)]
    assert len(linears) == 3
    assert len(relus) == 2
    assert [layer.in_features for layer in linears] == [5, 24, 24]
    assert [layer.out_features for layer in linears] == [24, 24, 1]
    expected = (5 * 24 + 24) + (24 * 24 + 24) + (24 * 1 + 1)
    assert model.parameter_count() == expected
    assert sum(p.numel() for p in model.parameters()) == expected


@pytest.mark.parametrize(
    "input_dim,hidden_dims,output_dim",
    [
        (5, (24, 24), 1),
        (3, (8,), 2),
        (12, (16, 8, 4), 1),
        (1, (4, 4), 3),
    ],
)
def test_forward_output_shape_is_batch_by_output_dim(input_dim, hidden_dims, output_dim):
    set_global_seed(0)
    model = FeedForwardNet(input_dim=input_dim, hidden_dims=hidden_dims, output_dim=output_dim)
    x = torch.randn(11, input_dim)
    output = model(x)
    assert output.shape == (11, output_dim)
    assert torch.all(torch.isfinite(output))


def test_forward_rejects_wrong_input_feature_dimension():
    model = FeedForwardNet(input_dim=5, hidden_dims=(8,), output_dim=1)
    with pytest.raises(RuntimeError):
        model(torch.randn(4, 4))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"input_dim": 0, "hidden_dims": (8,), "output_dim": 1},
        {"input_dim": 5, "hidden_dims": (), "output_dim": 1},
        {"input_dim": 5, "hidden_dims": (8, 0), "output_dim": 1},
        {"input_dim": 5, "hidden_dims": (8,), "output_dim": 0},
        {"input_dim": 5, "hidden_dims": (8,), "output_dim": 1, "activation": "tanh"},
        {"input_dim": 5, "hidden_dims": (8,), "output_dim": 1, "activation": "gelu"},
    ],
)
def test_invalid_model_arguments_raise_value_error(kwargs):
    with pytest.raises(ValueError):
        FeedForwardNet(**kwargs)


def test_build_model_uses_config_dimensions_and_does_not_seed_differently(tiny_config):
    set_global_seed(tiny_config.seed)
    model = build_model(tiny_config)
    assert isinstance(model, FeedForwardNet)
    assert model.input_dim == tiny_config.data.input_dim
    assert model.output_dim == tiny_config.data.output_dim
    assert model.hidden_dims == tiny_config.model.hidden_dims
    assert model.linear_layers()[0].in_features == 5
    assert model.linear_layers()[-1].out_features == 1


def test_build_model_with_custom_activation_config_rejected_by_config_validation(tiny_config):
    from dataclasses import replace

    from mlreliability.config import validate_config

    bad = replace(tiny_config, model=ModelConfig(hidden_dims=(8,), activation="tanh"))
    errors = validate_config(bad)
    assert any("activation" in message for message in errors)
