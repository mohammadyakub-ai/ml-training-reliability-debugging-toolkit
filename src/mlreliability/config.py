"""Configuration loading, merging and validation.

All floating point configuration values are checked with ``math.isfinite`` so
that NaN, +Inf and -Inf are rejected instead of silently flowing into training.
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping

import yaml


class ConfigError(ValueError):
    """Raised when a configuration file is malformed or contains invalid values."""


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _require_positive_int(errors: list[str], name: str, value: Any) -> None:
    if not _is_int(value) or value <= 0:
        errors.append(f"{name} must be a positive integer, got {value!r}")


def _require_nonnegative_int(errors: list[str], name: str, value: Any) -> None:
    if not _is_int(value) or value < 0:
        errors.append(f"{name} must be a non-negative integer, got {value!r}")


def _require_finite(errors: list[str], name: str, value: Any) -> bool:
    if not _is_number(value) or not math.isfinite(float(value)):
        errors.append(f"{name} must be a finite number, got {value!r}")
        return False
    return True


def _require_bool(errors: list[str], name: str, value: Any) -> None:
    if not isinstance(value, bool):
        errors.append(f"{name} must be a boolean, got {value!r}")


def _require_str(errors: list[str], name: str, value: Any) -> None:
    if not isinstance(value, str) or not value.strip():
        errors.append(f"{name} must be a non-empty string, got {value!r}")


@dataclass
class DataConfig:
    n_samples: int = 4000
    input_dim: int = 5
    output_dim: int = 1
    noise_std: float = 0.1
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ModelConfig:
    hidden_dims: tuple[int, ...] = (64, 64)
    activation: str = "relu"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["hidden_dims"] = list(self.hidden_dims)
        return data


@dataclass
class TrainingConfig:
    epochs: int = 60
    batch_size: int = 64
    lr: float = 0.001
    weight_decay: float = 0.0
    grad_clip_norm: float | None = 1.0
    device: str = "auto"
    shuffle: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MonitoringConfig:
    gradient_norm_warn_threshold: float = 10.0
    max_consecutive_nonfinite_batches: int = 128
    check_inputs: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RecoveryConfig:
    lr_reduction_enabled: bool = True
    lr_patience: int = 4
    lr_factor: float = 0.5
    min_lr: float = 1e-5
    lr_min_delta: float = 1e-4
    early_stopping_enabled: bool = True
    early_stopping_patience: int = 25
    early_stopping_min_delta: float = 1e-4
    restore_best_weights: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CheckpointConfig:
    enabled: bool = True
    directory: str = "results/checkpoints"
    save_latest: bool = True
    save_best: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EvaluationConfig:
    recovery_val_loss_relative_tolerance: float = 0.25
    resume_equivalence_atol: float = 1e-6

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Config:
    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    monitoring: MonitoringConfig = field(default_factory=MonitoringConfig)
    recovery: RecoveryConfig = field(default_factory=RecoveryConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "data": self.data.to_dict(),
            "model": self.model.to_dict(),
            "training": self.training.to_dict(),
            "monitoring": self.monitoring.to_dict(),
            "recovery": self.recovery.to_dict(),
            "checkpoint": self.checkpoint.to_dict(),
            "evaluation": self.evaluation.to_dict(),
        }


_TOP_LEVEL_FIELDS = {
    "seed",
    "data",
    "model",
    "training",
    "monitoring",
    "recovery",
    "checkpoint",
    "evaluation",
}

_SECTION_FIELDS = {
    "data": set(DataConfig.__dataclass_fields__),
    "model": set(ModelConfig.__dataclass_fields__),
    "training": set(TrainingConfig.__dataclass_fields__),
    "monitoring": set(MonitoringConfig.__dataclass_fields__),
    "recovery": set(RecoveryConfig.__dataclass_fields__),
    "checkpoint": set(CheckpointConfig.__dataclass_fields__),
    "evaluation": set(EvaluationConfig.__dataclass_fields__),
}


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = copy.deepcopy(dict(base))
    for key, value in override.items():
        if key in merged and isinstance(merged[key], Mapping) and isinstance(value, Mapping):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _check_unknown_keys(errors: list[str], section: str, mapping: Mapping[str, Any], allowed: set[str]) -> None:
    for key in mapping:
        if key not in allowed:
            errors.append(f"Unknown key {key!r} in section {section!r}")


def config_from_dict(raw: Mapping[str, Any] | None) -> Config:
    """Build a Config from a nested mapping, rejecting unknown keys and bad values."""
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        raise ConfigError(f"Configuration must be a mapping, got {type(raw).__name__}")

    errors: list[str] = []
    _check_unknown_keys(errors, "<root>", raw, _TOP_LEVEL_FIELDS)

    section_values: dict[str, dict[str, Any]] = {}
    for section in _SECTION_FIELDS:
        value = raw.get(section, {})
        if value is None:
            value = {}
        if not isinstance(value, Mapping):
            errors.append(f"Section {section!r} must be a mapping, got {type(value).__name__}")
            value = {}
        else:
            _check_unknown_keys(errors, section, value, _SECTION_FIELDS[section])
        section_values[section] = dict(value)

    seed = raw.get("seed", Config.seed)
    if not _is_int(seed) or seed < 0:
        errors.append(f"seed must be a non-negative integer, got {seed!r}")

    model_values = section_values["model"]
    if "hidden_dims" in model_values:
        dims = model_values["hidden_dims"]
        if isinstance(dims, (list, tuple)):
            model_values["hidden_dims"] = tuple(dims)
        else:
            errors.append(f"model.hidden_dims must be a list of integers, got {dims!r}")
            model_values["hidden_dims"] = ModelConfig.hidden_dims

    if errors:
        raise ConfigError("Invalid configuration:\n  - " + "\n  - ".join(errors))

    config = Config(
        seed=seed,
        data=DataConfig(**section_values["data"]),
        model=ModelConfig(**model_values),
        training=TrainingConfig(**section_values["training"]),
        monitoring=MonitoringConfig(**section_values["monitoring"]),
        recovery=RecoveryConfig(**section_values["recovery"]),
        checkpoint=CheckpointConfig(**section_values["checkpoint"]),
        evaluation=EvaluationConfig(**section_values["evaluation"]),
    )

    validation_errors = validate_config(config)
    if validation_errors:
        raise ConfigError("Invalid configuration:\n  - " + "\n  - ".join(validation_errors))
    return config


def load_config(path: str | Path) -> Config:
    """Load and validate a YAML configuration file."""
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"Configuration file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text())
    except yaml.YAMLError as exc:
        raise ConfigError(f"Could not parse YAML configuration {path}: {exc}") from exc
    return config_from_dict(raw)


def validate_config(config: Config) -> list[str]:
    errors: list[str] = []

    if not _is_int(config.seed) or config.seed < 0:
        errors.append(f"seed must be a non-negative integer, got {config.seed!r}")

    d = config.data
    _require_positive_int(errors, "data.n_samples", d.n_samples)
    _require_positive_int(errors, "data.input_dim", d.input_dim)
    _require_positive_int(errors, "data.output_dim", d.output_dim)
    if _is_int(d.output_dim) and d.output_dim != 1:
        errors.append("data.output_dim must be 1 for this synthetic regression task")
    if _require_finite(errors, "data.noise_std", d.noise_std) and d.noise_std < 0:
        errors.append(f"data.noise_std must be >= 0, got {d.noise_std!r}")
    if not _is_int(d.seed) or d.seed < 0:
        errors.append(f"data.seed must be a non-negative integer, got {d.seed!r}")

    ratio_values = [("train_ratio", d.train_ratio), ("val_ratio", d.val_ratio), ("test_ratio", d.test_ratio)]
    ratios_finite = True
    for name, value in ratio_values:
        if _require_finite(errors, f"data.{name}", value):
            if not (0 < float(value) < 1):
                errors.append(f"data.{name} must be in (0, 1), got {value!r}")
                ratios_finite = False
        else:
            ratios_finite = False
    if ratios_finite:
        total = float(d.train_ratio) + float(d.val_ratio) + float(d.test_ratio)
        if abs(total - 1.0) > 1e-6:
            errors.append(f"data split ratios must sum to 1.0, got {total!r}")

    m = config.model
    if not isinstance(m.hidden_dims, (tuple, list)) or len(m.hidden_dims) == 0:
        errors.append("model.hidden_dims must be a non-empty sequence of positive integers")
    else:
        for index, dim in enumerate(m.hidden_dims):
            if not _is_int(dim) or dim <= 0:
                errors.append(f"model.hidden_dims[{index}] must be a positive integer, got {dim!r}")
    if m.activation != "relu":
        errors.append(f"model.activation must be 'relu', got {m.activation!r}")

    t = config.training
    _require_positive_int(errors, "training.epochs", t.epochs)
    _require_positive_int(errors, "training.batch_size", t.batch_size)
    if _require_finite(errors, "training.lr", t.lr) and t.lr <= 0:
        errors.append(f"training.lr must be > 0, got {t.lr!r}")
    if _require_finite(errors, "training.weight_decay", t.weight_decay) and t.weight_decay < 0:
        errors.append(f"training.weight_decay must be >= 0, got {t.weight_decay!r}")
    if t.grad_clip_norm is not None:
        if _require_finite(errors, "training.grad_clip_norm", t.grad_clip_norm) and t.grad_clip_norm <= 0:
            errors.append(f"training.grad_clip_norm must be > 0 when set, got {t.grad_clip_norm!r}")
    if t.device not in {"auto", "cpu", "cuda"}:
        errors.append(f"training.device must be one of 'auto', 'cpu', 'cuda', got {t.device!r}")
    _require_bool(errors, "training.shuffle", t.shuffle)

    mon = config.monitoring
    if _require_finite(errors, "monitoring.gradient_norm_warn_threshold", mon.gradient_norm_warn_threshold):
        if mon.gradient_norm_warn_threshold <= 0:
            errors.append("monitoring.gradient_norm_warn_threshold must be > 0")
    if _is_int(t.grad_clip_norm) or _is_number(t.grad_clip_norm):
        if _is_number(t.grad_clip_norm) and _is_number(mon.gradient_norm_warn_threshold):
            if math.isfinite(float(mon.gradient_norm_warn_threshold)) and float(mon.gradient_norm_warn_threshold) < float(t.grad_clip_norm):
                errors.append("monitoring.gradient_norm_warn_threshold should be >= training.grad_clip_norm")
    _require_positive_int(errors, "monitoring.max_consecutive_nonfinite_batches", mon.max_consecutive_nonfinite_batches)
    _require_bool(errors, "monitoring.check_inputs", mon.check_inputs)

    r = config.recovery
    _require_bool(errors, "recovery.lr_reduction_enabled", r.lr_reduction_enabled)
    _require_positive_int(errors, "recovery.lr_patience", r.lr_patience)
    if _require_finite(errors, "recovery.lr_factor", r.lr_factor) and not (0 < r.lr_factor < 1):
        errors.append(f"recovery.lr_factor must be in (0, 1), got {r.lr_factor!r}")
    if _require_finite(errors, "recovery.min_lr", r.min_lr):
        if r.min_lr <= 0:
            errors.append(f"recovery.min_lr must be > 0, got {r.min_lr!r}")
        if _require_finite(errors, "training.lr", t.lr) and r.min_lr > t.lr:
            errors.append(f"recovery.min_lr ({r.min_lr}) must be <= training.lr ({t.lr})")
    if _require_finite(errors, "recovery.lr_min_delta", r.lr_min_delta) and r.lr_min_delta < 0:
        errors.append(f"recovery.lr_min_delta must be >= 0, got {r.lr_min_delta!r}")
    _require_bool(errors, "recovery.early_stopping_enabled", r.early_stopping_enabled)
    _require_positive_int(errors, "recovery.early_stopping_patience", r.early_stopping_patience)
    if _require_finite(errors, "recovery.early_stopping_min_delta", r.early_stopping_min_delta) and r.early_stopping_min_delta < 0:
        errors.append(f"recovery.early_stopping_min_delta must be >= 0, got {r.early_stopping_min_delta!r}")
    _require_bool(errors, "recovery.restore_best_weights", r.restore_best_weights)

    c = config.checkpoint
    _require_bool(errors, "checkpoint.enabled", c.enabled)
    _require_str(errors, "checkpoint.directory", c.directory)
    _require_bool(errors, "checkpoint.save_latest", c.save_latest)
    _require_bool(errors, "checkpoint.save_best", c.save_best)
    if c.enabled and not (c.save_latest or c.save_best):
        errors.append("checkpoint.enabled is true but both save_latest and save_best are false")

    e = config.evaluation
    if _require_finite(errors, "evaluation.recovery_val_loss_relative_tolerance", e.recovery_val_loss_relative_tolerance):
        if e.recovery_val_loss_relative_tolerance < 0:
            errors.append("evaluation.recovery_val_loss_relative_tolerance must be >= 0")
    if _require_finite(errors, "evaluation.resume_equivalence_atol", e.resume_equivalence_atol) and e.resume_equivalence_atol <= 0:
        errors.append("evaluation.resume_equivalence_atol must be > 0")

    # Data split and batching feasibility.
    if _is_int(d.n_samples) and d.n_samples >= 1 and ratios_finite:
        n_train = int(d.n_samples * d.train_ratio)
        n_val = int(d.n_samples * d.val_ratio)
        n_test = d.n_samples - n_train - n_val
        if n_train < 1:
            errors.append(f"training split is empty for n_samples={d.n_samples} and ratios")
        if n_val < 1:
            errors.append(f"validation split is empty for n_samples={d.n_samples} and ratios")
        if n_test < 1:
            errors.append(f"test split is empty for n_samples={d.n_samples} and ratios")
        if _is_int(t.batch_size) and t.batch_size >= 1 and n_train >= 1 and t.batch_size > n_train:
            errors.append(f"training.batch_size ({t.batch_size}) must not exceed training split size ({n_train})")

    return errors


def _parse_failure_injection(raw: Any, where: str) -> dict[str, Any] | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ConfigError(f"{where}: failure_injection must be a mapping or null")
    allowed_top = {"type", "injections"}
    for key in raw:
        if key not in allowed_top:
            raise ConfigError(f"{where}: unknown failure_injection key {key!r}")
    ftype = raw.get("type")
    valid_types = {
        "nonfinite_loss",
        "nonfinite_gradient",
        "exploding_gradients",
        "unstable_learning_rate",
        "invalid_input",
    }
    if ftype not in valid_types:
        raise ConfigError(f"{where}: failure_injection.type must be one of {sorted(valid_types)}, got {ftype!r}")

    if ftype in {"nonfinite_loss", "nonfinite_gradient"}:
        injections = raw.get("injections")
        if not isinstance(injections, list) or len(injections) == 0:
            raise ConfigError(f"{where}: failure_injection.injections must be a non-empty list")
        cleaned = []
        for index, spec in enumerate(injections):
            if not isinstance(spec, Mapping):
                raise ConfigError(f"{where}: injection #{index} must be a mapping")
            allowed = {"epoch", "batch_index", "kind"} | ({"parameter"} if ftype == "nonfinite_gradient" else set())
            for key in spec:
                if key not in allowed:
                    raise ConfigError(f"{where}: unknown key {key!r} in injection #{index}")
            epoch = spec.get("epoch")
            batch_index = spec.get("batch_index")
            kind = spec.get("kind")
            if not _is_int(epoch) or epoch < 1:
                raise ConfigError(f"{where}: injection #{index} epoch must be an integer >= 1")
            if not _is_int(batch_index) or batch_index < 0:
                raise ConfigError(f"{where}: injection #{index} batch_index must be an integer >= 0")
            if kind not in {"nan", "inf", "neg_inf"}:
                raise ConfigError(f"{where}: injection #{index} kind must be 'nan', 'inf' or 'neg_inf'")
            item = {"epoch": epoch, "batch_index": batch_index, "kind": kind}
            if ftype == "nonfinite_gradient":
                param = spec.get("parameter", 0)
                if param is not None and not (_is_int(param) and param >= 0):
                    raise ConfigError(f"{where}: injection #{index} parameter must be an integer >= 0 or null")
                item["parameter"] = param
            cleaned.append(item)
        return {"type": ftype, "injections": cleaned}

    if ftype == "exploding_gradients":
        injections = raw.get("injections")
        if not isinstance(injections, list) or len(injections) == 0:
            raise ConfigError(f"{where}: failure_injection.injections must be a non-empty list")
        cleaned = []
        for index, spec in enumerate(injections):
            if not isinstance(spec, Mapping):
                raise ConfigError(f"{where}: injection #{index} must be a mapping")
            allowed = {"epoch", "batch_index", "loss_scale"}
            for key in spec:
                if key not in allowed:
                    raise ConfigError(f"{where}: unknown key {key!r} in injection #{index}")
            epoch = spec.get("epoch")
            batch_index = spec.get("batch_index")
            loss_scale = spec.get("loss_scale")
            if not _is_int(epoch) or epoch < 1:
                raise ConfigError(f"{where}: injection #{index} epoch must be an integer >= 1")
            if not _is_int(batch_index) or batch_index < 0:
                raise ConfigError(f"{where}: injection #{index} batch_index must be an integer >= 0")
            if not _is_number(loss_scale) or not math.isfinite(float(loss_scale)) or float(loss_scale) <= 0:
                raise ConfigError(f"{where}: injection #{index} loss_scale must be finite and > 0")
            cleaned.append({"epoch": epoch, "batch_index": batch_index, "loss_scale": float(loss_scale)})
        return {"type": ftype, "injections": cleaned}

    if raw.get("injections") is not None:
        raise ConfigError(f"{where}: failure_injection.type {ftype!r} does not take injections")
    return {"type": ftype, "injections": []}


@dataclass
class ExperimentSpec:
    name: str
    description: str
    scenario: str
    is_control: bool
    config: Config
    failure_injection: dict[str, Any] | None = None


_EXPERIMENT_FIELDS = {"description", "scenario", "is_control", "overrides", "failure_injection"}
_SCENARIOS = {"baseline", "nonfinite_loss", "exploding_gradients", "unstable_learning_rate", "invalid_input"}


def load_experiment_suite(path: str | Path) -> tuple[Config, list[ExperimentSpec]]:
    """Load the experiment suite file.

    The YAML file must contain ``base`` (a full configuration mapping) and
    ``experiments`` (a mapping of experiment name to an experiment definition).
    """
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"Experiment configuration file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text())
    except yaml.YAMLError as exc:
        raise ConfigError(f"Could not parse YAML configuration {path}: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise ConfigError("Experiment configuration must be a mapping with 'base' and 'experiments'")
    unknown_top = set(raw) - {"base", "experiments"}
    if unknown_top:
        raise ConfigError(f"Unknown top-level keys in experiment configuration: {sorted(unknown_top)}")
    base_raw = raw.get("base")
    experiments_raw = raw.get("experiments")
    if not isinstance(base_raw, Mapping):
        raise ConfigError("Experiment configuration requires a 'base' mapping")
    if not isinstance(experiments_raw, Mapping) or len(experiments_raw) == 0:
        raise ConfigError("Experiment configuration requires a non-empty 'experiments' mapping")

    base_config = config_from_dict(base_raw)
    specs: list[ExperimentSpec] = []
    for name, entry in experiments_raw.items():
        if not isinstance(name, str) or not name.strip():
            raise ConfigError(f"Experiment names must be non-empty strings, got {name!r}")
        if not isinstance(entry, Mapping):
            raise ConfigError(f"Experiment {name!r} must be a mapping")
        for key in entry:
            if key not in _EXPERIMENT_FIELDS:
                raise ConfigError(f"Experiment {name!r}: unknown key {key!r}")
        description = entry.get("description", "")
        if not isinstance(description, str):
            raise ConfigError(f"Experiment {name!r}: description must be a string")
        scenario = entry.get("scenario")
        if scenario not in _SCENARIOS:
            raise ConfigError(f"Experiment {name!r}: scenario must be one of {sorted(_SCENARIOS)}, got {scenario!r}")
        is_control = entry.get("is_control", False)
        if not isinstance(is_control, bool):
            raise ConfigError(f"Experiment {name!r}: is_control must be a boolean")
        overrides = entry.get("overrides") or {}
        if not isinstance(overrides, Mapping):
            raise ConfigError(f"Experiment {name!r}: overrides must be a mapping")
        merged = _deep_merge(base_raw, overrides)
        try:
            config = config_from_dict(merged)
        except ConfigError as exc:
            raise ConfigError(f"Experiment {name!r} has an invalid configuration: {exc}") from exc
        failure_injection = _parse_failure_injection(entry.get("failure_injection"), f"experiment {name!r}")
        if scenario == "baseline" and failure_injection is not None:
            raise ConfigError(f"Experiment {name!r}: baseline scenario cannot have failure_injection")
        if scenario == "invalid_input" and failure_injection is not None:
            if failure_injection.get("type") != "invalid_input":
                raise ConfigError(f"Experiment {name!r}: scenario is invalid_input but failure type is {failure_injection.get('type')!r}")
        if scenario in {"nonfinite_loss", "exploding_gradients", "unstable_learning_rate", "invalid_input"}:
            expected_type = {
                "nonfinite_loss": "nonfinite_loss",
                "exploding_gradients": "exploding_gradients",
                "unstable_learning_rate": "unstable_learning_rate",
                "invalid_input": "invalid_input",
            }[scenario]
            if failure_injection is not None and failure_injection.get("type") != expected_type:
                raise ConfigError(
                    f"Experiment {name!r}: scenario {scenario!r} requires failure_injection type {expected_type!r}"
                )
        specs.append(
            ExperimentSpec(
                name=name,
                description=description,
                scenario=scenario,
                is_control=is_control,
                config=config,
                failure_injection=failure_injection,
            )
        )
    return base_config, specs


def with_checkpoint_directory(config: Config, directory: str | Path) -> Config:
    """Return a copy of config with a new checkpoint directory."""
    return replace(config, checkpoint=replace(config.checkpoint, directory=str(directory)))
