from __future__ import annotations

import numpy as np
import pytest
import torch

from mlreliability.config import Config, DataConfig, validate_config
from mlreliability.data import (
    DatasetSplit,
    compute_split_sizes,
    generate_synthetic_regression,
    iter_batches,
    make_dataset,
    regression_target,
)


def test_generate_synthetic_regression_is_deterministic_and_noiseless_matches():
    x1, y1 = generate_synthetic_regression(n_samples=64, input_dim=5, noise_std=0.0, seed=123)
    x2, y2 = generate_synthetic_regression(n_samples=64, input_dim=5, noise_std=0.0, seed=123)
    assert np.array_equal(x1, x2)
    assert np.array_equal(y1, y2)
    assert x1.shape == (64, 5)
    assert y1.shape == (64, 1)
    assert x1.dtype == np.float32 and y1.dtype == np.float32
    assert np.allclose(y1[:, 0], regression_target(x1.astype(np.float64)), atol=1e-5)


def test_different_data_seeds_change_dataset():
    x1, y1 = generate_synthetic_regression(32, 5, 0.1, seed=1)
    x2, y2 = generate_synthetic_regression(32, 5, 0.1, seed=2)
    assert not np.array_equal(x1, x2)
    assert not np.array_equal(y1, y2)


def test_noise_changes_targets_but_not_features():
    x1, y_clean = generate_synthetic_regression(32, 4, 0.0, seed=5)
    x2, y_noisy = generate_synthetic_regression(32, 4, 0.5, seed=5)
    assert np.array_equal(x1, x2)
    assert not np.array_equal(y_clean, y_noisy)


def test_compute_split_sizes_sums_to_total():
    sizes = compute_split_sizes(1001, 0.7, 0.15)
    assert sum(sizes) == 1001
    assert sizes == (700, 150, 151)


def test_make_dataset_splits_are_disjoint_cover_all_and_match_arrays():
    cfg = DataConfig(
        n_samples=120,
        input_dim=4,
        output_dim=1,
        noise_std=0.05,
        train_ratio=0.6,
        val_ratio=0.2,
        test_ratio=0.2,
        seed=999,
    )
    dataset = make_dataset(cfg)
    x_all, y_all = generate_synthetic_regression(
        n_samples=120,
        input_dim=4,
        noise_std=0.05,
        seed=999,
    )
    assert dataset.train.n_samples + dataset.val.n_samples + dataset.test.n_samples == 120
    indices = list(dataset.train.indices) + list(dataset.val.indices) + list(dataset.test.indices)
    assert sorted(int(i) for i in indices) == list(range(120))
    assert len(set(int(i) for i in indices)) == 120

    train_idx = torch.as_tensor(dataset.train.indices, dtype=torch.long)
    assert dataset.train.x.shape == (72, 4)
    assert dataset.train.y.shape == (72, 1)
    assert torch.equal(dataset.train.x, torch.from_numpy(x_all[dataset.train.indices]))
    assert torch.equal(dataset.train.y, torch.from_numpy(y_all[dataset.train.indices]))
    assert dataset.train.x.dtype == torch.float32
    assert torch.equal(dataset.train.x, torch.from_numpy(x_all)[train_idx])


def test_make_dataset_is_reproducible_for_same_seed():
    cfg = DataConfig(n_samples=40, input_dim=3, output_dim=1, noise_std=0.0, seed=4)
    a = make_dataset(cfg)
    b = make_dataset(cfg)
    for split_a, split_b in ((a.train, b.train), (a.val, b.val), (a.test, b.test)):
        assert np.array_equal(split_a.indices, split_b.indices)
        assert torch.equal(split_a.x, split_b.x)
        assert torch.equal(split_a.y, split_b.y)


def _manual_split(n: int = 23) -> DatasetSplit:
    values = np.arange(n, dtype=np.float32)
    return DatasetSplit(
        x=torch.from_numpy(values).unsqueeze(1),
        y=torch.from_numpy(values).unsqueeze(1) * 2.0,
        indices=np.arange(n, dtype=np.int64),
    )


def test_iter_batches_covers_every_sample_once_including_last_partial_batch():
    split = _manual_split(23)
    batches = list(iter_batches(split, batch_size=5, seed=0, epoch=0, shuffle=False))
    assert [batch_index for batch_index, _, _ in batches] == [0, 1, 2, 3, 4]
    assert [xb.shape[0] for _, xb, _ in batches] == [5, 5, 5, 5, 3]
    seen_x = torch.cat([xb.squeeze(1) for _, xb, _ in batches])
    seen_y = torch.cat([yb.squeeze(1) for _, _, yb in batches])
    assert torch.equal(seen_x, torch.arange(23, dtype=torch.float32))
    assert torch.equal(seen_y, torch.arange(23, dtype=torch.float32) * 2.0)


def test_iter_batches_is_deterministic_for_seed_and_epoch_and_independent_of_global_rng():
    split = _manual_split(40)
    first = [xb.squeeze(1).tolist() for _, xb, _ in iter_batches(split, 8, seed=17, epoch=2, shuffle=True)]
    torch.manual_seed(999)
    _ = torch.rand(100)
    second = [xb.squeeze(1).tolist() for _, xb, _ in iter_batches(split, 8, seed=17, epoch=2, shuffle=True)]
    third = [xb.squeeze(1).tolist() for _, xb, _ in iter_batches(split, 8, seed=17, epoch=3, shuffle=True)]
    fourth = [xb.squeeze(1).tolist() for _, xb, _ in iter_batches(split, 8, seed=18, epoch=2, shuffle=True)]

    assert first == second
    assert first != third
    assert first != fourth
    assert sorted(sum(first, [])) == list(range(40))


def test_iter_batches_rejects_nonpositive_batch_size():
    split = _manual_split(8)
    with pytest.raises(ValueError):
        list(iter_batches(split, 0, seed=0, epoch=0))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"noise_std": float("nan")},
        {"noise_std": float("inf")},
        {"noise_std": -0.1},
        {"n_samples": 0},
        {"input_dim": 0},
    ],
)
def test_generate_synthetic_regression_rejects_invalid_arguments(kwargs):
    base = {"n_samples": 16, "input_dim": 3, "noise_std": 0.0, "seed": 0}
    base.update(kwargs)
    with pytest.raises(ValueError):
        generate_synthetic_regression(**base)


def test_regression_target_handles_standard_and_higher_dimensions_and_rejects_bad_shape():
    x5 = np.linspace(-1.0, 1.0, 30, dtype=np.float64).reshape(10, 3)
    y3 = regression_target(x5[:, :3])
    assert y3.shape == (10,)
    assert np.all(np.isfinite(y3))
    x8 = np.linspace(-1.0, 1.0, 160, dtype=np.float64).reshape(20, 8)
    y8 = regression_target(x8)
    assert y8.shape == (20,)
    assert np.all(np.isfinite(y8))
    with pytest.raises(ValueError):
        regression_target(np.arange(5, dtype=np.float64))


def test_data_config_rejects_ratios_not_summing_to_one():
    cfg = DataConfig(
        n_samples=100,
        input_dim=3,
        output_dim=1,
        noise_std=0.1,
        train_ratio=0.5,
        val_ratio=0.2,
        test_ratio=0.2,
        seed=0,
    )
    errors = validate_config(Config(data=cfg))
    assert any("ratios" in msg and "sum" in msg for msg in errors)


def test_data_config_accepts_ratios_summing_to_one(tiny_config):
    cfg = tiny_config
    assert abs(cfg.data.train_ratio + cfg.data.val_ratio + cfg.data.test_ratio - 1.0) < 1e-9
    assert validate_config(cfg) == []
