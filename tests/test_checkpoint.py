from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from mlreliability.checkpoint import (
    CHECKPOINT_FORMAT_VERSION,
    CheckpointError,
    load_checkpoint,
    restore_checkpoint,
    save_checkpoint,
    verify_restored_state,
)
from mlreliability.config import CheckpointConfig
from mlreliability.experiments import verify_resume_equivalence
from mlreliability.training import TrainingEngine


def _checkpoint_config(config, directory):
    return replace(
        config,
        training=replace(config.training, epochs=3),
        recovery=replace(
            config.recovery,
            early_stopping_enabled=False,
            restore_best_weights=False,
        ),
        checkpoint=CheckpointConfig(
            enabled=True,
            directory=str(directory),
            save_latest=True,
            save_best=True,
        ),
    )


def _trained_engine(config, data, directory):
    engine = TrainingEngine(_checkpoint_config(config, directory), run_name="ckpt-test")
    summary = engine.train(data.train, data.val)
    return engine, summary


def test_checkpoint_save_creates_latest_and_best_and_roundtrips_optimizer_and_model(tiny_config, tiny_data, tmp_path):
    engine, summary = _trained_engine(tiny_config, tiny_data, tmp_path)
    latest_path = tmp_path / "latest.pt"
    best_path = tmp_path / "best.pt"
    assert latest_path.exists() and best_path.exists()
    assert not (tmp_path / "latest.pt.tmp").exists()

    checkpoint = load_checkpoint(latest_path, map_location="cpu")
    assert checkpoint["format_version"] == CHECKPOINT_FORMAT_VERSION
    assert checkpoint["epoch"] == 3
    assert checkpoint["seed"] == tiny_config.seed
    assert checkpoint["learning_rate"] == pytest.approx(engine.current_lr())
    assert checkpoint["best_val_loss"] == pytest.approx(summary["best_val_loss"])
    assert checkpoint["best_epoch"] == summary["best_epoch"]
    assert len(checkpoint["history"]) == 3
    assert set(checkpoint["config"]) == set(tiny_config.to_dict())
    assert checkpoint["model_state_dict"].keys() == engine.model.state_dict().keys()
    assert len(checkpoint["optimizer_state_dict"]["state"]) > 0
    assert "extra" in checkpoint
    assert "best_model_state_dict" in checkpoint["extra"]

    report = verify_restored_state(checkpoint, engine.model, engine.optimizer)
    assert report["all_ok"] is True
    assert report["model_weights_match"] is True
    assert report["optimizer_state_match"] is True
    assert report["optimizer_param_groups_match"] is True
    assert report["optimizer_state_nonempty"] is True
    assert report["optimizer_state_entries"] > 0
    assert report["learning_rate_matches"] is True
    assert report["saved_epoch"] == 3


def test_restore_checkpoint_into_fresh_model_and_optimizer_verifies_all_state(tiny_config, tiny_data, tmp_path):
    engine, _ = _trained_engine(tiny_config, tiny_data, tmp_path)
    latest_path = tmp_path / "latest.pt"

    fresh = TrainingEngine(_checkpoint_config(tiny_config, tmp_path), run_name="fresh")
    assert len(fresh.optimizer.state_dict()["state"]) == 0
    _, report = restore_checkpoint(latest_path, fresh.model, fresh.optimizer)
    assert report["all_ok"] is True
    assert report["optimizer_checked"] is True
    assert report["optimizer_state_nonempty"] is True
    assert report["optimizer_state_entries"] == len(engine.optimizer.state_dict()["state"])
    assert report["learning_rate_matches"] is True

    for key in engine.model.state_dict():
        assert torch.equal(engine.model.state_dict()[key], fresh.model.state_dict()[key])
    for key, state in engine.optimizer.state_dict()["state"].items():
        for subkey, value in state.items():
            if torch.is_tensor(value):
                assert torch.equal(value, fresh.optimizer.state_dict()["state"][key][subkey])


def test_verify_restored_state_detects_tampered_model_weights(tiny_config, tiny_data, tmp_path):
    engine, _ = _trained_engine(tiny_config, tiny_data, tmp_path)
    checkpoint = load_checkpoint(tmp_path / "latest.pt")
    first_key = next(iter(engine.model.state_dict()))
    with torch.no_grad():
        engine.model.state_dict()[first_key].add_(1.0)
    report = verify_restored_state(checkpoint, engine.model, engine.optimizer)
    assert report["model_weights_match"] is False
    assert first_key in report["model_mismatch_keys"]
    assert report["all_ok"] is False


def test_verify_restored_state_detects_tampered_optimizer_state(tiny_config, tiny_data, tmp_path):
    engine, _ = _trained_engine(tiny_config, tiny_data, tmp_path)
    checkpoint = load_checkpoint(tmp_path / "latest.pt")
    first_state = next(iter(engine.optimizer.state.values()))
    for value in first_state.values():
        if torch.is_tensor(value):
            value.zero_()
            break
    report = verify_restored_state(checkpoint, engine.model, engine.optimizer)
    assert report["model_weights_match"] is True
    assert report["optimizer_state_match"] is False
    assert report["all_ok"] is False


def test_load_checkpoint_rejects_corrupt_missing_and_invalid_schema(tiny_config, tiny_data, tmp_path):
    _trained_engine(tiny_config, tiny_data, tmp_path)
    valid_path = tmp_path / "latest.pt"
    valid_checkpoint = load_checkpoint(valid_path)

    corrupt = tmp_path / "corrupt.pt"
    corrupt.write_bytes(b"this is not a torch checkpoint")
    with pytest.raises(CheckpointError, match="Could not load"):
        load_checkpoint(corrupt)

    missing = tmp_path / "missing.pt"
    with pytest.raises(CheckpointError, match="not found"):
        load_checkpoint(missing)

    partial = tmp_path / "partial.pt"
    torch.save({"format_version": CHECKPOINT_FORMAT_VERSION, "epoch": 1}, partial)
    with pytest.raises(CheckpointError, match="missing required keys"):
        load_checkpoint(partial)

    not_mapping = tmp_path / "list.pt"
    torch.save([1, 2, 3], not_mapping)
    with pytest.raises(CheckpointError, match="mapping payload"):
        load_checkpoint(not_mapping)

    bad_version = tmp_path / "bad_version.pt"
    payload = dict(valid_checkpoint)
    payload["format_version"] = 999
    torch.save(payload, bad_version)
    with pytest.raises(CheckpointError, match="Unsupported checkpoint format_version"):
        load_checkpoint(bad_version)

    bad_lr = tmp_path / "bad_lr.pt"
    payload = dict(valid_checkpoint)
    payload["learning_rate"] = float("nan")
    torch.save(payload, bad_lr)
    with pytest.raises(CheckpointError, match="learning_rate"):
        load_checkpoint(bad_lr)

    bad_epoch = tmp_path / "bad_epoch.pt"
    payload = dict(valid_checkpoint)
    payload["epoch"] = -1
    torch.save(payload, bad_epoch)
    with pytest.raises(CheckpointError, match="epoch"):
        load_checkpoint(bad_epoch)

    bad_model_state = tmp_path / "bad_model_state.pt"
    payload = dict(valid_checkpoint)
    payload["model_state_dict"] = {"x": "not a tensor"}
    torch.save(payload, bad_model_state)
    with pytest.raises(CheckpointError, match="not a tensor"):
        load_checkpoint(bad_model_state)


def test_restore_checkpoint_rejects_incompatible_model_architecture(tiny_config, tiny_data, tmp_path):
    _trained_engine(tiny_config, tiny_data, tmp_path)
    latest_path = tmp_path / "latest.pt"
    other_data = replace(tiny_config.data, input_dim=4)
    other = replace(tiny_config, data=other_data)
    fresh = TrainingEngine(_checkpoint_config(other, tmp_path), run_name="incompatible")
    with pytest.raises(CheckpointError, match="Failed to load model state"):
        restore_checkpoint(latest_path, fresh.model, fresh.optimizer)


def test_best_checkpoint_matches_best_epoch_and_latest_matches_final_epoch(tiny_config, tiny_data, tmp_path):
    engine, summary = _trained_engine(tiny_config, tiny_data, tmp_path)
    latest = load_checkpoint(tmp_path / "latest.pt")
    best = load_checkpoint(tmp_path / "best.pt")
    assert latest["epoch"] == 3
    assert best["epoch"] == summary["best_epoch"]
    assert best["best_val_loss"] == pytest.approx(summary["best_val_loss"])
    for key, tensor in best["model_state_dict"].items():
        assert tensor.shape == engine.model.state_dict()[key].shape


def test_atomic_save_overwrites_existing_file_and_leaves_no_temp_file(tiny_config, tmp_path):
    engine = TrainingEngine(_checkpoint_config(tiny_config, tmp_path), run_name="atomic")
    target = tmp_path / "manual.pt"
    for epoch in (1, 2):
        save_checkpoint(
            target,
            model=engine.model,
            optimizer=engine.optimizer,
            epoch=epoch,
            best_val_loss=0.5,
            best_epoch=1,
            learning_rate=0.01,
            history=[],
            seed=tiny_config.seed,
            config=tiny_config,
            trainer_state={"events": []},
            extra={},
        )
        loaded = load_checkpoint(target)
        assert loaded["epoch"] == epoch
        assert not target.with_name(target.name + ".tmp").exists()


def test_verify_resume_equivalence_continuous_vs_paused_is_within_tolerance(tiny_config, tiny_data, tmp_path):
    workdir = tmp_path / "resume"
    result = verify_resume_equivalence(
        tiny_config,
        tiny_data,
        workdir,
        pause_epoch=2,
        total_epochs=4,
    )
    assert result["passed"] is True
    assert result["paused_checkpoint_epoch"] == 2
    assert result["resumed_completed_epochs"] == 4
    assert result["history_lengths_match"] is True
    assert result["epoch_sequences_match"] is True
    assert result["checkpoint_verification"]["all_ok"] is True
    assert result["checkpoint_verification"]["optimizer_state_nonempty"] is True
    assert result["max_parameter_abs_diff"] <= tiny_config.evaluation.resume_equivalence_atol
    assert result["max_optimizer_state_abs_diff"] <= tiny_config.evaluation.resume_equivalence_atol
    assert result["max_train_loss_abs_diff"] <= tiny_config.evaluation.resume_equivalence_atol
    assert result["max_val_loss_abs_diff"] <= tiny_config.evaluation.resume_equivalence_atol
    assert result["max_learning_rate_abs_diff"] <= tiny_config.evaluation.resume_equivalence_atol
    assert result["best_epoch_match"] is True
    assert result["best_val_loss_match"] is True
    assert (workdir / "interrupted" / "latest.pt").exists()
