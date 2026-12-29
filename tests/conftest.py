from __future__ import annotations

from dataclasses import replace

import pytest

from mlreliability.config import (
    CheckpointConfig,
    Config,
    DataConfig,
    EvaluationConfig,
    ModelConfig,
    MonitoringConfig,
    RecoveryConfig,
    TrainingConfig,
)
from mlreliability.data import make_dataset


@pytest.fixture
def tiny_config() -> Config:
    """Small deterministic configuration that is still a valid training setup."""
    return Config(
        seed=7,
        data=DataConfig(
            n_samples=200,
            input_dim=5,
            output_dim=1,
            noise_std=0.05,
            train_ratio=0.64,
            val_ratio=0.18,
            test_ratio=0.18,
            seed=11,
        ),
        model=ModelConfig(hidden_dims=(24, 24), activation="relu"),
        training=TrainingConfig(
            epochs=6,
            batch_size=32,
            lr=0.01,
            weight_decay=0.0,
            grad_clip_norm=1.0,
            device="cpu",
            shuffle=True,
        ),
        monitoring=MonitoringConfig(
            gradient_norm_warn_threshold=10.0,
            max_consecutive_nonfinite_batches=128,
            check_inputs=True,
        ),
        recovery=RecoveryConfig(
            lr_reduction_enabled=True,
            lr_patience=4,
            lr_factor=0.5,
            min_lr=1e-5,
            lr_min_delta=1e-4,
            early_stopping_enabled=True,
            early_stopping_patience=20,
            early_stopping_min_delta=1e-4,
            restore_best_weights=True,
        ),
        checkpoint=CheckpointConfig(
            enabled=False,
            directory="unused",
            save_latest=True,
            save_best=True,
        ),
        evaluation=EvaluationConfig(
            recovery_val_loss_relative_tolerance=0.25,
            resume_equivalence_atol=1e-6,
        ),
    )


@pytest.fixture
def tiny_data(tiny_config: Config):
    return make_dataset(tiny_config.data)


@pytest.fixture
def quiet_config(tiny_config: Config) -> Config:
    """Tiny config with automatic recovery disabled so tests isolate training math."""
    return replace(
        tiny_config,
        recovery=replace(
            tiny_config.recovery,
            lr_reduction_enabled=False,
            early_stopping_enabled=False,
            restore_best_weights=False,
        ),
    )
