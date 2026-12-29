<div align="center">

# ML Training Reliability & Debugging Toolkit

**A deterministic PyTorch training reliability lab — inject failures, catch training regressions, and prove recovery with evidence.**

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-215%20passing-brightgreen?logo=pytest&logoColor=white)
![CPU First](https://img.shields.io/badge/CPU--First-verified-success)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)

<p>
  <a href="#features">Features</a> •
  <a href="#results-at-a-glance">Results</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#installation">Installation</a> •
  <a href="#cli-usage">Usage</a> •
  <a href="#measured-results">Experiments</a> •
  <a href="#known-limitations">Limitations</a>
</p>

</div>

---

A deterministic, evidence-driven PyTorch system for detecting training regressions and numerical failures, applying bounded recovery, and verifying whether recovery actually worked. Failures are injected at fixed seeded epoch/batch positions so every result is traceable to measured evidence.

> **Detect before corruption. Recover safely. Prove recovery with evidence.**

The project is intentionally CPU-first and scoped to a synthetic regression task with a small feed-forward network. Reliability logic, not benchmark accuracy, is the subject of the system. The Python package remains `mlreliability`.

## Features

- Strict, YAML-driven configuration with unknown-key rejection and finite-value validation.
- Deterministic data generation, disjoint train/validation/test splits, and epoch-seeded batch order.
- Input gate that rejects malformed shapes, dtypes, empty batches, and non-finite values before forward.
- Numerical monitoring for predictions, losses, gradients, and parameters at every safety checkpoint.
- Gradient clipping with independently measured pre-clip and post-clip global L2 norms.
- Learning-rate reduction guard, early stopping, and best-weight restoration.
- Atomic checkpoints with `weights_only=True` loading, schema checks, and restore verification.
- Uninterrupted-vs-resumed training equivalence check covering model, optimizer, history, and RNG state.
- Controlled failure injection:
  - NaN, +Inf, and -Inf losses.
  - Non-finite gradients.
  - Exploding gradients with an unclipped control.
  - Unstable learning rates with recovery and no-recovery controls.
  - Malformed and non-finite inputs.
- Evidence-based outcome classification: `recovered`, `partially_recovered`, `not_recovered`, or `not_applicable`.
- Strict JSON/CSV outputs, structured failure log, diagnostic markdown report, and four plots.
- CLI commands and a **215-test** pytest suite covering core behavior, edge cases, CLI, and reports.

## Results at a Glance

Measured on a CPU-only Linux environment with PyTorch `2.16.0+cpu` and seed `42` (full tables and methodology notes below):

- **8 controlled experiments** completed: 3 `recovered`, 1 `partially_recovered`, and 4 `not_applicable` (baseline, controls, and prevention).
- **Non-finite loss containment:** 3/3 injected NaN/+Inf/-Inf losses were skipped before backward; training recovered with best validation loss `0.05367` vs baseline `0.05346`.
- **Exploding gradients:** a pre-clip norm of about `573,426` was clipped to about `1.0`; the run recovered with validation loss `0.05362`.
- **Unclipped control:** the same injection without clipping degraded to best validation loss `0.36650`, produced 274 excessive-gradient events, and early-stopped at epoch `30/50`.
- **Honest failure case:** severe `lr=1.0` remained numerically safe but ended at validation loss `4.15313` and is classified `partially_recovered`, not forced into `recovered`.
- **Resume equivalence:** uninterrupted and paused/resumed runs matched with `max parameter abs diff = 0`, `max optimizer state abs diff = 0`, and matching losses and learning rates.
- **Tests:** `215 passed` in the development environment.

## Architecture

```mermaid
flowchart TD
    A["YAML Configuration"] --> B["Strict Config Validation"]
    B --> C["Deterministic Synthetic Regression Data"]
    C --> D["Feed-Forward Network + Adam"]
    D --> E["Training Engine"]

    F["Controlled Failure Injection"] --> E
    E --> G["Input Gate and Numerical Monitoring"]
    E --> H["Recovery: Clipping, LR Guard, Early Stopping"]
    E --> I["Atomic Checkpoints and Resume Verification"]

    G --> J["Structured Events and Metrics"]
    H --> J
    I --> J
    J --> K["Evidence-Based Outcome Classifier"]
    K --> L["JSON / CSV / Failure Log / Markdown Report"]
    L --> M["Four Diagnostic Plots"]
```

The training loop checks safety before backward and before every optimizer update:

`zero_grad` -> validation/forward -> prediction check -> loss -> optional injection -> loss check -> backward -> optional gradient injection -> gradient check -> clip and post-clip check -> `optimizer.step()` -> parameter check.

Invalid steps are skipped with gradients cleared. The test split is evaluated only after training, never for recovery decisions.

## Project Structure

```text
ml-training-reliability-debugging-toolkit/
├── src/mlreliability/
│   ├── __init__.py
│   ├── checkpoint.py         # Atomic save/load, schema checks, state verification
│   ├── cli.py                # train / run-failures / compare / plot / run-all
│   ├── config.py             # Dataclasses, strict YAML parsing, validation
│   ├── data.py               # Synthetic data, disjoint splits, deterministic batching
│   ├── experiments.py        # Suite runner, metrics, outcome classification
│   ├── failure_injection.py  # Deterministic injectors and invalid-input cases
│   ├── model.py              # Feed-forward network, seeding, model builder
│   ├── monitoring.py         # Input gate, tensor/gradient/parameter checks
│   ├── recovery.py           # Clipping, LR guard, early stopping, classification
│   ├── reporting.py          # Strict JSON/CSV, failure log, markdown, plots
│   └── training.py           # TrainingEngine
├── configs/
│   ├── default.yaml          # Single reliable training run
│   └── experiments.yaml      # Baseline, failure scenarios, and controls
├── scripts/run_all.py        # Full suite + reports + plots
├── tests/                    # 8 test modules + conftest fixture (215 tests)
├── results/                  # Generated reports, plots, and ignored checkpoints
├── .gitignore
├── LICENSE
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Installation

Requires **Python 3.11+**. The verified environment uses Python `3.12.13` and CPU PyTorch `2.16.0+cpu`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip

# CPU-first PyTorch; skip if a suitable torch is already installed.
pip install torch --index-url https://download.pytorch.org/whl/cpu

pip install -r requirements.txt
pip install -e .
```

This installs the `mlreliability` package and CLI helper. A fresh virtual environment was verified with these commands: `pip check` reported no broken requirements and all 215 tests passed.

## CLI Usage

Run from the repository root:

```bash
# Full suite: experiments, reports, and four plots
python -m mlreliability.cli run-all \
  --config configs/experiments.yaml \
  --results-dir results

# Equivalent repository script
python scripts/run_all.py \
  --config configs/experiments.yaml \
  --results-dir results

# Single reliable training run
python -m mlreliability.cli train \
  --config configs/default.yaml \
  --results-dir results

# Resume from a checkpoint (training.epochs must exceed checkpoint epoch)
python -m mlreliability.cli train \
  --config configs/default.yaml \
  --resume-from results/checkpoints/latest.pt \
  --results-dir results

# Experiments only (includes resume verification)
python -m mlreliability.cli run-failures \
  --config configs/experiments.yaml \
  --results-dir results

# Refresh reports from existing experiment_results.json
python -m mlreliability.cli compare --results-dir results

# Regenerate the four plots
python -m mlreliability.cli plot --results-dir results
```

Exit codes: `0` success, `2` expected configuration/checkpoint/data error, `1` unexpected failure, `130` interrupt.

## Configuration

- `configs/default.yaml` defines one 60-epoch training run: 4,000 synthetic samples, 5 input features, `64 -> 64` ReLU hidden layers, batch size 64, Adam `lr=0.001`, clipping at norm `1.0`, LR reduction, early stopping, best-weight restoration, and checkpointing.
- `configs/experiments.yaml` defines 8 50-epoch runs sharing a base config:
  - `baseline`
  - `nan_inf_loss`
  - `exploding_gradients`
  - `exploding_gradients_no_clip` (control)
  - `unstable_learning_rate`
  - `unstable_learning_rate_severe`
  - `unstable_learning_rate_no_recovery` (control)
  - `invalid_input`

All numeric values are validated as finite, unknown keys are rejected, recovery thresholds are configurable, and failure schedules are explicit in YAML.

## Failure Scenarios and Recovery Classification

| Experiment | Scenario | Control | Injection or purpose |
|---|---|---|---|
| `baseline` | baseline | no | Stable reference run |
| `nan_inf_loss` | nonfinite_loss | no | NaN, +Inf, -Inf losses at fixed batches |
| `exploding_gradients` | exploding_gradients | no | Loss scale `1e6` with clipping enabled |
| `exploding_gradients_no_clip` | exploding_gradients | yes | Same injection with clipping disabled |
| `unstable_learning_rate` | unstable_learning_rate | no | `lr=0.1` with recovery enabled |
| `unstable_learning_rate_severe` | unstable_learning_rate | no | `lr=1.0` to test honest partial recovery |
| `unstable_learning_rate_no_recovery` | unstable_learning_rate | yes | `lr=0.1` with recovery disabled |
| `invalid_input` | invalid_input | no | 11 malformed batches rejected before training |

Outcome statuses are assigned from explicit evidence criteria:

| Status | Meaning |
|---|---|
| `recovered` | Safe completion; finite parameters, losses, and post-recovery losses; at least one successful optimizer update after the last recovery action; validation quality within the configured relative tolerance of baseline. |
| `partially_recovered` | Numerically safe, but no optimizer update succeeded after the last recovery action or validation quality missed tolerance. |
| `not_recovered` | A safety criterion failed: aborted training, non-finite parameters, or non-finite final/post-recovery losses. |
| `not_applicable` | Baseline, a control with the relevant recovery mechanism disabled, or a prevention case with no in-training recovery attempt. |

The test split is never used in classification.

## Measured Results

Recorded from `results/experiment_results.json` on the verified environment:

| Component | Version |
|---|---|
| OS | `Linux-6.8.0-149-generic-x86_64-with-glibc2.35` |
| Python | `3.12.13` |
| PyTorch | `2.16.0+cpu` |
| NumPy | `2.5.5` |
| Matplotlib | `3.11.2` |
| PyYAML | `6.0.5` |
| Pytest | `9.2.0` |

Baseline-relative validation tolerance is `0.25`. For baseline best validation loss `0.0534636`, the allowed best validation loss is `0.0668295`.

| Experiment | Outcome | Best val | Final val | Test | Failures | Skipped updates | LR reductions | Epochs |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | `not_applicable` | 0.05346 | 0.05346 | 0.06040 | 0 | 0 | 1 | 50/50 |
| `nan_inf_loss` | `recovered` | 0.05367 | 0.05367 | 0.05939 | 3 | 3 | 1 | 50/50 |
| `exploding_gradients` | `recovered` | 0.05362 | 0.05362 | 0.06040 | 1 | 0 | 1 | 50/50 |
| `exploding_gradients_no_clip` | `not_applicable` | 0.36650 | 0.36650 | 0.34710 | 274 | 0 | 6 | 30/50 |
| `unstable_learning_rate` | `recovered` | 0.03897 | 0.03897 | 0.04945 | 8 | 0 | 8 | 47/50 |
| `unstable_learning_rate_severe` | `partially_recovered` | 4.15313 | 4.15313 | 3.27425 | 40 | 0 | 10 | 38/50 |
| `unstable_learning_rate_no_recovery` | `not_applicable` | 0.04241 | 0.05387 | 0.06171 | 2 | 0 | 0 | 50/50 |
| `invalid_input` | `not_applicable` | 0.05346 | 0.05346 | 0.06040 | 11 | 0 | 1 | 50/50 |

### What the experiments show

1. **Non-finite losses are contained.** All 3/3 NaN/+Inf/-Inf injections were detected before backward, their optimizer updates skipped, and training continued within quality tolerance.
2. **Gradient clipping protects Adam from a single massive transient.** The exploding-gradient run's pre-clip norm of about `573,426` was reduced to about `1.0`.
3. **Clipping is not cosmetic.** Without it, the unclipped control entered a high-loss region, logged 274 excessive-gradient events from one injection, reduced LR 6 times, and early-stopped at epoch `30/50` with validation loss `0.36650`. Adam is only approximately scale-invariant: a huge unclipped gradient can dominate its moments and produce a destructive normalized step.
4. **Recovery can improve quality.** The `lr=0.1` run recovered and finished with lower validation and test loss than baseline (`0.03897` / `0.04945`).
5. **Not every safe run is recovered.** Severe `lr=1.0` stayed finite and completed 38 epochs but reached only `4.15313` validation loss, so it is honestly labeled `partially_recovered`.
6. **Invalid inputs are prevented, not recovered.** All 11 malformed cases were rejected at the input boundary with unchanged parameters; clean training then matched baseline exactly.
7. **Resume is equivalent.** Uninterrupted 4-epoch training and pause-at-2/resume-to-4 training matched with zero differences in parameters, optimizer state, losses, and learning rate.

### Generated Outputs

After `run-all` or `scripts/run_all.py`:

| Path | Purpose |
|---|---|
| `results/experiment_results.json` | Full raw evidence: configs, histories, events, metrics, outcomes, resume verification |
| `results/experiment_results.csv` | One-row-per-experiment comparison table |
| `results/failure_log.json` | Every injected/detected failure and recovery event with context |
| `results/recovery_summary.md` | Diagnostic report with seven questions answered per scenario |
| `results/plots/loss_curves.png` | Baseline train/validation and scenario validation loss |
| `results/plots/gradient_norms.png` | Pre-clip/post-clip gradient norms with thresholds |
| `results/plots/learning_rate_schedule.png` | Learning-rate schedule and reduction epochs |
| `results/plots/baseline_vs_recovery.png` | Best validation and test loss by experiment with outcome labels |
| `results/train_result.json` | Output of the single training command |
| `results/checkpoints/` | Per-experiment/checkpoint outputs, intentionally git-ignored |

## Testing and Reproducibility

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/pytest
```

Verified result:

```text
215 passed in 8.78s
```

`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` avoids a conflict with unrelated globally installed ROS pytest plugins in this development environment; a normal clean virtual environment does not need it.

- Seeds are explicit; batch order is derived from `(seed, epoch)` rather than global RNG state.
- Data splits are disjoint, and test data is touched only after training.
- Checkpoints include model, optimizer, epoch, history, trainer state, seed, config, RNG state, and best snapshots.
- Outputs use strict JSON serialization (`allow_nan=False`); non-finite values are represented as `null`.
- Every new failure path records a structured event with type, epoch, batch, tensor, details, action, status, and category.

## Known Limitations

- Failures are controlled deterministic injections at fixed positions, not spontaneous production failures.
- The task is synthetic 5-feature regression with a small ReLU MLP; results do not claim large-model, real-dataset, or distributed-training behavior.
- Only CPU was verified. CUDA paths exist but GPU numerics, mixed precision, AMP, and gradient accumulation were not tested.
- Skipping non-finite steps contains isolated events; it cannot repair already-corrupted state or recover if every batch fails.
- Gradient clipping cannot fix NaN/Inf gradients (those are skipped) and cannot by itself repair an unstable learning rate; the severe-LR result demonstrates this.
- The LR guard and early-stopping settings are configurable heuristics that can react to noisy validation.
- Recovery classification uses a baseline-relative validation tolerance and single-seed experiments, not a multi-seed statistical guarantee.
- `weights_only=True` reduces checkpoint deserialization risk, but checkpoint size limits and cryptographic verification are not implemented. Only load trusted checkpoints.
- The unclipped control's 274 gradient events are consequences of one destabilizing injection, not 274 configured injections.
- The `invalid_input` row shows one LR reduction because its clean training segment follows baseline behavior; invalid input handling is prevention and classified `not_applicable`.

## License

MIT License. See [`LICENSE`](LICENSE).
