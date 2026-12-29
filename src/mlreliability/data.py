"""Synthetic regression dataset, deterministic splits and deterministic batching."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .config import DataConfig


@dataclass
class DatasetSplit:
    x: torch.Tensor
    y: torch.Tensor
    indices: np.ndarray

    @property
    def n_samples(self) -> int:
        return int(self.x.shape[0])


@dataclass
class DatasetBundle:
    train: DatasetSplit
    val: DatasetSplit
    test: DatasetSplit


def regression_target(x: np.ndarray) -> np.ndarray:
    """A smooth non-linear function of the input features (no noise added)."""
    if x.ndim != 2:
        raise ValueError(f"x must be 2-D, got shape {x.shape}")
    n, dim = x.shape
    if dim < 1:
        raise ValueError("input_dim must be at least 1")
    linear_coefficients = np.array([1.2, -0.8, 0.5, 0.4, 0.25], dtype=np.float64)
    if dim <= len(linear_coefficients):
        y = x @ linear_coefficients[:dim]
    else:
        extra = 0.2 * np.cos(np.arange(dim - len(linear_coefficients)) + 1.0)
        y = x @ np.concatenate([linear_coefficients, extra])
    if dim >= 2:
        y = y + 0.5 * x[:, 0] * x[:, 1]
    if dim >= 3:
        y = y + 0.7 * np.sin(2.0 * x[:, 2])
    if dim >= 4:
        y = y + 0.4 * x[:, 3] ** 2
    if dim >= 5:
        y = y - 0.3 * x[:, 3] * x[:, 4]
    return y.astype(np.float64)


def generate_synthetic_regression(
    n_samples: int,
    input_dim: int,
    noise_std: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate ``(X, y)`` arrays with additive Gaussian label noise."""
    if n_samples <= 0:
        raise ValueError(f"n_samples must be positive, got {n_samples}")
    if input_dim <= 0:
        raise ValueError(f"input_dim must be positive, got {input_dim}")
    if noise_std < 0 or not np.isfinite(noise_std):
        raise ValueError(f"noise_std must be finite and >= 0, got {noise_std}")
    rng = np.random.default_rng(seed)
    x = rng.normal(loc=0.0, scale=1.0, size=(n_samples, input_dim))
    y = regression_target(x)
    if noise_std > 0:
        y = y + rng.normal(loc=0.0, scale=noise_std, size=n_samples)
    return x.astype(np.float32), y.astype(np.float32).reshape(-1, 1)


def compute_split_sizes(n_samples: int, train_ratio: float, val_ratio: float) -> tuple[int, int, int]:
    """Split sizes used everywhere so configuration and data always agree."""
    n_train = int(n_samples * train_ratio)
    n_val = int(n_samples * val_ratio)
    n_test = n_samples - n_train - n_val
    return n_train, n_val, n_test


def make_dataset(config: DataConfig) -> DatasetBundle:
    """Generate the data and split it into disjoint train / validation / test sets."""
    x, y = generate_synthetic_regression(config.n_samples, config.input_dim, config.noise_std, config.seed)
    n = x.shape[0]
    n_train, n_val, n_test = compute_split_sizes(n, config.train_ratio, config.val_ratio)
    if n_train < 1 or n_val < 1 or n_test < 1:
        raise ValueError(
            f"Empty split for n_samples={n}, ratios=({config.train_ratio}, {config.val_ratio}, {config.test_ratio})"
        )
    rng = np.random.default_rng(config.seed + 1)
    permutation = rng.permutation(n)
    train_idx = permutation[:n_train]
    val_idx = permutation[n_train : n_train + n_val]
    test_idx = permutation[n_train + n_val :]

    def make_split(indices: np.ndarray) -> DatasetSplit:
        return DatasetSplit(
            x=torch.from_numpy(x[indices]).to(torch.float32),
            y=torch.from_numpy(y[indices]).to(torch.float32),
            indices=indices.copy(),
        )

    return DatasetBundle(train=make_split(train_idx), val=make_split(val_idx), test=make_split(test_idx))


def num_batches(n_samples: int, batch_size: int) -> int:
    return (n_samples + batch_size - 1) // batch_size


def epoch_seed(seed: int, epoch: int) -> int:
    """Derive a deterministic per-epoch seed so resume does not depend on RNG state."""
    return (int(seed) * 1_000_003 + int(epoch) * 97_409 + 17) % (2**63 - 1)


def iter_batches(
    split: DatasetSplit,
    batch_size: int,
    seed: int,
    epoch: int,
    shuffle: bool = True,
):
    """Yield ``(batch_index, x_batch, y_batch)`` in a reproducible order.

    The permutation for an epoch is derived from ``seed`` and ``epoch`` only.
    That makes batch order independent of how many epochs ran before a resume
    and avoids relying on global RNG state.
    """
    n = split.n_samples
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if n == 0:
        return
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(epoch_seed(seed, epoch))
        order = torch.randperm(n, generator=generator)
    else:
        order = torch.arange(n)
    batch_index = 0
    for start in range(0, n, batch_size):
        idx = order[start : start + batch_size]
        yield batch_index, split.x[idx], split.y[idx]
        batch_index += 1
