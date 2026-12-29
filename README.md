# ML Training Reliability & Debugging Toolkit

A small, deterministic, interview-ready PyTorch project that builds a reliable training loop, detects numerical and gradient failures, applies recovery mechanisms, and measures whether recovery actually worked. Failures are injected at fixed seeded positions so every claim is backed by measured evidence.

The project is intentionally scoped to a **synthetic regression** task and a **CPU-first** PyTorch workflow. Correctness, inspectability and honest reporting are prioritized over model sophistication.

## What this project demonstrates

- A validated, YAML-driven training configuration with explicit rejection of unknown keys and non-finite values.
- Deterministic data generation, disjoint train/validation/test splits, and per-epoch deterministic batch ordering.
- A PyTorch training loop with Adam, MSE and a feed-forward ReLU network.
- Numerical monitoring before backward, after backward, after clipping and after the optimizer step.
- Strict input validation that prevents malformed or non-finite batches from reaching the model.
- Gradient clipping with independently measured pre-clip and post-clip global L2 norms.
- A learning-rate reduction guard, early stopping, and best-weight restoration.
- Full training checkpoints and an empirical uninterrupted-vs-resumed equivalence check.
- Controlled failure injection for NaN/+Inf/-Inf losses, non-finite gradients, exploding gradients, unstable learning rates, and invalid inputs.
- Evidence-based recovery classification (`recovered`, `partially_recovered`, `not_recovered`, `not_applicable`) that never uses the test split for decisions.
- Strict JSON/CSV outputs, a structured failure log, a markdown recovery report, four plots, CLI commands, and 215 automated tests.

## Installation

Requires **Python 3.11+**. The verified development environment used Python 3.12 with CPU PyTorch.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# CPU-first PyTorch install. On a machine that already has a suitable torch,
# this step can be skipped.
pip install torch --index-url https://download.pytorch.org/whl/cpu

pip install -r requirements.txt
pip install -e .
```

The package is installable as `ml-training-reliability-toolkit` and exposes the `mlreliability` console script.

> Environment note: on a machine with unrelated global pytest plugins (for example ROS `launch_testing`), run pytest with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`. The verified environment needed that variable. A normal clean virtual environment should not need it.

## Quick start

Run the full experiment suite, reports and plots:

```bash
.venv/bin/python -m mlreliability.cli run-all \
  --config configs/experiments.yaml \
  --results-dir results
```

Equivalent repository script:

```bash
.venv/bin/python scripts/run_all.py \
  --config configs/experiments.yaml \
  --results-dir results
```

Run a single reliable training job:

```bash
.venv/bin/python -m mlreliability.cli train \
  --config configs/default.yaml \
  --results-dir results
```

Resume a run from a checkpoint (config `training.epochs` must be larger than the checkpoint epoch):

```bash
.venv/bin/python -m mlreliability.cli train \
  --config configs/default.yaml \
  --resume-from results/checkpoints/latest.pt \
  --results-dir results
```

Other CLI commands:

```bash
# Run experiments and refresh reports (includes resume verification).
.venv/bin/python -m mlreliability.cli run-failures \
  --config configs/experiments.yaml --results-dir results

# Refresh CSV, failure log and summary from an existing experiment_results.json.
.venv/bin/python -m mlreliability.cli compare --results-dir results

# Regenerate the four plots from results/experiment_results.json.
.venv/bin/python -m mlreliability.cli plot --results-dir results
```

Expected exit codes: `0` success, `2` expected/configuration/checkpoint/data error, `1` unexpected failure, `130` interrupt.

## Tests

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/pytest
```

Verified result in the development environment:

```text
215 passed in 5.97s
```

The 215 tests cover config validation, data generation/splitting/batching, model construction, every monitoring check (including parameterized NaN/+Inf/-Inf cases), clipping, learning-rate guard, early stopping, recovery classification, checkpoint save/load/verify, resume equivalence, every injector, invalid-input rejection, training-loop behavior, early stopping restoration, reporting, strict JSON, plots, CLI commands and suite reproducibility.

## Generated outputs

After `run-all` (or `scripts/run_all.py`) the `results/` folder contains:

| Path | Purpose |
|---|---|
| `results/experiment_results.json` | Full raw evidence: configs, histories, events, metrics, outcomes, resume verification |
| `results/experiment_results.csv` | One-row-per-experiment comparison table |
| `results/failure_log.json` | Every injected/detected failure and recovery event with context |
| `results/recovery_summary.md` | Human-readable report with the seven diagnostic questions per scenario |
| `results/plots/loss_curves.png` | Baseline train/validation loss and validation loss across scenarios |
| `results/plots/gradient_norms.png` | Pre-clip/post-clip gradient norms with warn and clip thresholds |
| `results/plots/learning_rate_schedule.png` | Learning-rate schedule and reduction epochs |
| `results/plots/baseline_vs_recovery.png` | Best validation and test loss by experiment with outcome labels |
| `results/checkpoints/` | Per-experiment latest/best checkpoints and resume verification checkpoints |
| `results/train_result.json` | Output of the `train` CLI command |

## Experiment suite and measured results

`configs/experiments.yaml` defines 8 runs. The baseline is always executed first. Each failed run is compared with the baseline's best validation loss using a configured relative tolerance of 0.25. The test split is evaluated only **after** training completes.

Measured results from the committed run (`results/experiment_results.json`):

| Experiment | Scenario | Control | Outcome | Best val | Final val | Test | Failures | Skipped updates | LR reductions | Epochs |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | baseline | no | `not_applicable` | 0.05346 | 0.05346 | 0.06040 | 0 | 0 | 1 | 50/50 |
| `nan_inf_loss` | nonfinite_loss | no | `recovered` | 0.05367 | 0.05367 | 0.05939 | 3 | 3 | 1 | 50/50 |
| `exploding_gradients` | exploding_gradients | no | `recovered` | 0.05362 | 0.05362 | 0.06040 | 1 | 0 | 1 | 50/50 |
| `exploding_gradients_no_clip` | exploding_gradients | yes | `not_applicable` | 0.36650 | 0.36650 | 0.34710 | 274 | 0 | 6 | 30/50 |
| `unstable_learning_rate` | unstable_learning_rate | no | `recovered` | 0.03897 | 0.03897 | 0.04945 | 8 | 0 | 8 | 47/50 |
| `unstable_learning_rate_severe` | unstable_learning_rate | no | `partially_recovered` | 4.15313 | 4.15313 | 3.27425 | 40 | 0 | 10 | 38/50 |
| `unstable_learning_rate_no_recovery` | unstable_learning_rate | yes | `not_applicable` | 0.04241 | 0.05387 | 0.06171 | 2 | 0 | 0 | 50/50 |
| `invalid_input` | invalid_input | no | `not_applicable` | 0.05346 | 0.05346 | 0.06040 | 11 | 0 | 1 | 50/50 |

### What the experiments show

1. **Non-finite losses (`nan_inf_loss`)**: NaN, +Inf and -Inf losses were injected at three fixed batches. Each time the loss and its finiteness were checked before backward, the optimizer update was skipped, gradients were cleared, and training continued. All 3/3 injections were applied. Final model quality was within tolerance and no parameters were corrupted. Skipping contains the symptom; it does not fix a root cause if every batch is non-finite.
2. **Exploding gradients (`exploding_gradients`)**: a loss-scale injection of `1e6` at epoch 6 batch 4 produced a pre-clip norm of about `573,426` and a post-clip norm of about `1.0`. Training completed with recovered quality. Clipping alone is not a cure for an unstable learning rate, but it kept one extreme batch from overwhelming the optimizer update.
3. **Exploding-gradient control (`exploding_gradients_no_clip`)**: the same injection without clipping was not merely harmless. The unclipped run suffered 274 excessive-gradient events, 6 LR reductions, early-stopped at epoch 30/50, and never improved beyond its pre-injection best (`0.3665` vs baseline `0.05346`). This is the honest, somewhat counterintuitive lesson: Adam is only approximately scale-invariant. An enormous unclipped gradient dominates Adam's first/second moments and produces a destructive normalized step across coordinates; clipping prevents that transient from taking over.
4. **Unstable learning rate (`unstable_learning_rate`)**: starting at `lr=0.1` caused 8 excessive-gradient events. With LR reduction and best-weight restoration enabled, the run recovered and actually reached a lower validation and test loss than baseline (`0.03897` / `0.04945`). The control without recovery did not diverge dramatically at this learning rate, but finished worse than its own best (`0.05387` final vs `0.04241` best).
5. **Severe unstable learning rate (`unstable_learning_rate_severe`)**: starting at `lr=1.0` is too aggressive for this setup. Even with 10 LR reductions, gradient clipping and early stopping, the run remained numerically safe but settled at a poor validation loss (`4.153`). It is honestly classified as `partially_recovered`, not forced into `recovered`.
6. **Invalid input (`invalid_input`)**: all 11 malformed cases (input NaN/+Inf/-Inf, target NaN/+Inf/-Inf, wrong input dimension, wrong target dimension, empty batch, mismatched batch lengths, 1-D input) were rejected at the input boundary before a forward pass. Model parameters were unchanged. Clean training on valid data matched baseline exactly, so the outcome is `not_applicable` (a prevention result, not an in-training recovery).
7. **Resume verification**: uninterrupted 4-epoch training and pause-at-2/resume-to-4 training matched with `max parameter abs diff = 0`, `max optimizer state abs diff = 0`, matching losses and learning rates, and a verified checkpoint (`passed=True`).

## Project structure

```text
ml-training-reliability-debugging-toolkit/
├── configs/
│   ├── default.yaml                  # Single training job
│   └── experiments.yaml              # Baseline, failure scenarios and controls
├── results/                          # Generated outputs and checkpoints
├── scripts/
│   └── run_all.py                    # Full suite + reports + plots
├── src/mlreliability/
│   ├── __init__.py
│   ├── checkpoint.py                 # Atomic save, safe load, state verification
│   ├── cli.py                        # train / run-failures / compare / plot / run-all
│   ├── config.py                     # Dataclasses, YAML parsing, validation
│   ├── data.py                       # Synthetic data, splits, deterministic batching
│   ├── experiments.py                # Suite runner, metrics, recovery outcome evaluation
│   ├── failure_injection.py          # Loss/gradient/loss-scale injectors + invalid cases
│   ├── model.py                      # FeedForwardNet, seeding, model builder
│   ├── monitoring.py                 # Tensor/gradient/parameter checks, input gate
│   ├── recovery.py                   # Clipping, LR guard, early stopping, classification
│   ├── reporting.py                  # Strict JSON/CSV, failure log, markdown, plots
│   └── training.py                   # TrainingEngine
├── tests/                            # 8 test modules + conftest fixture, 215 tests
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Architecture in brief

- **Config → data → model/optimizer → training loop → experiments → reports/plots.**
- `TrainingEngine.train` validates train/validation batches up front and every batch before forward.
- Each batch follows: `zero_grad` → forward → prediction check → loss → optional loss injection → loss check → backward → optional gradient injection → gradient check → clip (if enabled) & post-clip check → optimizer step → parameter check.
- Invalid steps are skipped **before** backward or **before** optimizer step, with gradients cleared. Consecutive non-finite batches can abort training safely.
- Learning-rate reduction and early stopping happen after validation at the end of an epoch. The test split is never used for decisions.
- Checkpoints store model, optimizer, epoch, history, trainer state, seed, config, PyTorch RNG state and best snapshots. Saving is atomic (temporary file + `os.replace`) and loading uses `weights_only=True` plus schema and state verification.
- Recovery classification is a separate evidence stage. It checks safety, finite losses, optimizer activity after the last recovery action, and validation quality relative to baseline.

## Recovery classification

| Status | Meaning |
|---|---|
| `recovered` | Safe completion; finite parameters and losses; finite post-recovery losses; successful optimizer update(s) after the last recovery action; best validation loss within the configured relative tolerance of baseline. |
| `partially_recovered` | Numerically safe, but either no optimizer update happened after the last recovery action or validation quality missed tolerance. |
| `not_recovered` | A safety criterion failed (aborted training, non-finite parameters, non-finite final losses or non-finite post-recovery losses). |
| `not_applicable` | Baseline, a control with the relevant recovery mechanism disabled, or a failure/prevention case with no in-training recovery attempt. |

The test loss is reported for final evaluation only and is not part of the classification criteria.

## Known limitations and honest notes

- All failures are **controlled deterministic injections** at fixed epoch/batch positions, not spontaneous random failures.
- The task is a synthetic 5-feature regression problem with a small ReLU MLP; results are not claims about large models or real datasets.
- CPU-first, no mixed precision, no distributed training, no gradient accumulation, no AMP `GradScaler`, no CUDA-specific numerical testing. Device selection supports CPU and CUDA when available, but only CPU was verified here.
- Skipping a non-finite loss/gradient contains the symptom. It cannot recover if every batch fails or if parameters are corrupted by a prior finite-but-overflowing step.
- Gradient clipping is not a universal cure. It cannot repair NaN/Inf gradients (those are detected and skipped), and a bad learning rate may still prevent convergence. The unclipped control demonstrates why clipping matters for Adam even though Adam is often described as scale-invariant.
- Severe high learning rate remains `partially_recovered` with poor loss (`4.153`); the project does not hide this.
- `LearningRateGuard` uses validation loss and can react to noisy validation; the chosen patience/factor are experiment-specific, not universal.
- Checkpoint loading uses `weights_only=True` and validates structure and restored state, but does not protect against a maliciously huge checkpoint file or untrusted files in general. Only load checkpoints you trust.
- The unclipped control's 274 excessive-gradient events occur because training enters a high-loss region after the destructive step, not because 274 injections occurred (only 1 injection was configured).
- The `invalid_input` row reports an LR reduction count of 1 because the clean training portion follows the baseline; invalid rejection itself is preventive and is classified `not_applicable`.
