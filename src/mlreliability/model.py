"""Small feed-forward regression network and seeding helpers."""

from __future__ import annotations

import random
from typing import Iterable

import numpy as np
import torch
from torch import nn

from .config import Config


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch RNGs for reproducible experiments."""
    if not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class FeedForwardNet(nn.Module):
    """Input -> Linear -> ReLU -> ... -> Linear output.

    The default configuration has two hidden layers:
    ``Input -> Linear -> ReLU -> Linear -> ReLU -> Output``.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Iterable[int] = (64, 64),
        output_dim: int = 1,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        hidden_dims = tuple(hidden_dims)
        if not isinstance(input_dim, int) or input_dim <= 0:
            raise ValueError(f"input_dim must be a positive integer, got {input_dim!r}")
        if not isinstance(output_dim, int) or output_dim <= 0:
            raise ValueError(f"output_dim must be a positive integer, got {output_dim!r}")
        if len(hidden_dims) == 0:
            raise ValueError("hidden_dims must contain at least one layer dimension")
        for index, dim in enumerate(hidden_dims):
            if not isinstance(dim, int) or dim <= 0:
                raise ValueError(f"hidden_dims[{index}] must be a positive integer, got {dim!r}")
        if activation != "relu":
            raise ValueError(f"Unsupported activation {activation!r}; only 'relu' is implemented")

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dims = hidden_dims

        layers: list[nn.Module] = []
        prev_dim = input_dim
        for dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, dim))
            layers.append(nn.ReLU())
            prev_dim = dim
        layers.append(nn.Linear(prev_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def linear_layers(self) -> list[nn.Linear]:
        return [module for module in self.net if isinstance(module, nn.Linear)]


def build_model(config: Config) -> FeedForwardNet:
    """Construct the model from configuration without touching global RNG state."""
    return FeedForwardNet(
        input_dim=config.data.input_dim,
        hidden_dims=config.model.hidden_dims,
        output_dim=config.data.output_dim,
        activation=config.model.activation,
    )
