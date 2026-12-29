# Recovery Summary

All values below are generated from the measured experiment output. The test split is only evaluated after each run finishes; it is never used for early stopping, learning-rate decisions or recovery classification.

## Outcome classification

- `recovered`: safe completion, finite parameters and losses, finite losses after the last recovery action, successful optimizer updates after the last recovery action, and best validation loss within the baseline-relative tolerance.
- `partially_recovered`: numerically safe and done, but either no optimizer update happened after the last recovery action or validation quality missed the tolerance.
- `not_recovered`: a safety criterion failed (aborted training, non-finite parameters, non-finite final losses, or non-finite losses after the last recovery action).
- `not_applicable`: baseline, control runs with the recovery mechanism disabled, or a failure prevented before training.

Baseline reference: `baseline`; best validation loss=0.0534636 at epoch 49; test loss=0.0603979; relative validation tolerance=0.25.

## Experiment overview

| Experiment | Scenario | Control | Outcome | Best val | Final val | Test | Failures | Recovery actions | Skipped updates | LR reductions | Epochs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | baseline | False | `not_applicable` | 0.0534636 | 0.0534636 | 0.0603979 | 0 | 1 | 0 | 1 | 50/50 |
| nan_inf_loss | nonfinite_loss | False | `recovered` | 0.0536686 | 0.0536686 | 0.0593913 | 3 | 4 | 3 | 1 | 50/50 |
| exploding_gradients | exploding_gradients | False | `recovered` | 0.0536218 | 0.0536218 | 0.0603977 | 1 | 2 | 0 | 1 | 50/50 |
| exploding_gradients_no_clip | exploding_gradients | True | `not_applicable` | 0.366502 | 0.366502 | 0.347099 | 274 | 7 | 0 | 6 | 30/50 |
| unstable_learning_rate | unstable_learning_rate | False | `recovered` | 0.038966 | 0.038966 | 0.0494502 | 8 | 17 | 0 | 8 | 47/50 |
| unstable_learning_rate_severe | unstable_learning_rate | False | `partially_recovered` | 4.15313 | 4.15313 | 3.27425 | 40 | 51 | 0 | 10 | 38/50 |
| unstable_learning_rate_no_recovery | unstable_learning_rate | True | `not_applicable` | 0.0424079 | 0.0538717 | 0.0617134 | 2 | 0 | 0 | 0 | 50/50 |
| invalid_input | invalid_input | False | `not_applicable` | 0.0534636 | 0.0534636 | 0.0603979 | 11 | 12 | 0 | 1 | 50/50 |

## Baseline and controls

Baseline (`baseline`): Best val loss=0.0534636 (epoch 49), final val loss=0.0534636, test loss=0.0603979, completed epochs=50/50, skipped updates=0, LR reductions=1, clipped steps=159, final params finite=True. Baseline events are ordinary training controls; its outcome is `not_applicable` by definition.

- Control `exploding_gradients_no_clip`: Best val loss=0.366502 (epoch 5), final val loss=0.366502, test loss=0.347099, completed epochs=30/50, skipped updates=0, LR reductions=6, clipped steps=0, final params finite=True.
- Control `unstable_learning_rate_no_recovery`: Best val loss=0.0424079 (epoch 46), final val loss=0.0538717, test loss=0.0617134, completed epochs=50/50, skipped updates=0, LR reductions=0, clipped steps=0, final params finite=True.

## Failure scenarios

### nan_inf_loss (nonfinite_loss, recovery run)

Inject NaN, +Inf and -Inf losses at fixed epoch/batch positions while training otherwise follows the baseline.

**Outcome:** `recovered` — Run remained numerically safe, optimizer updates resumed after the last recovery action, and validation quality reached the configured tolerance.

| Question | Explanation |
|---|---|
| What failed? | 3 non-finite loss injection(s) were observed: epoch 4 batch 3 kind=nan; epoch 8 batch 7 kind=pos_inf; epoch 12 batch 12 kind=neg_inf.  |
| Why did it happen? | The injector replaces the batch loss with NaN, +Inf or -Inf at the configured batch. In real training, non-finite losses arise from overflow, division by zero, invalid data, log(0) or unstable parameter updates that make activations/losses leave the finite float range. |
| How was it detected? | Before backward, `check_tensor`/`torch.isfinite` inspected the scalar loss and classified NaN, +Inf and -Inf; 3 non-finite failure events were recorded in the failure log. |
| What recovery was applied? | `optimizer.zero_grad` and a skipped optimizer update: the non-finite loss never reached `loss.backward()` or `optimizer.step()`, so parameters and Adam moments were untouched. Skipped updates=3. |
| Why should it work? | If a loss is non-finite, its gradient is also non-finite (or undefined). Updating parameters with it would poison weights and optimizer moments with NaN/Inf. Skipping the step preserves finite state and lets later finite batches continue. LR reduction/early stopping are still available if the symptom persists. |
| When might it fail? | Skipping does not fix the root cause. If every batch is non-finite, or if weights were already corrupted by a previous finite-but-overflowing step, skipping alone cannot recover. It also does not help if invalid values enter the model through inputs rather than the loss, or if a check is bypassed before the optimizer update. |
| Did it actually recover? | `recovered`. Best val loss=0.0536686 (epoch 49), final val loss=0.0536686, test loss=0.0593913, completed epochs=50/50, skipped updates=3, LR reductions=1, clipped steps=156, final params finite=True. Relative to baseline best val loss 0.0534636, the configured tolerance allows at most 0.0668295. Baseline best val=0.0534636, allowed best val=0.0668295 (relative tolerance=0.25); last recovery action epoch=34; post-recovery optimizer updates=352; injections applied=3/3; final parameters finite=True; test loss finite=True. Criteria: `training_completed_safely=True`, `parameters_finite=True`, `final_losses_finite=True`, `post_recovery_losses_finite=True`, `subsequent_optimizer_updates=True`, `validation_quality_ok=True`. |

### exploding_gradients (exploding_gradients, recovery run)

Multiply the loss and all gradients at epoch 6 batch 4 by 1000000.0; gradient clipping is enabled.

**Outcome:** `recovered` — Run remained numerically safe, optimizer updates resumed after the last recovery action, and validation quality reached the configured tolerance.

| Question | Explanation |
|---|---|
| What failed? | 1 excessive-gradient event(s) were detected (first at epoch 6 batch 4). Largest pre-clip global L2 norm=573426 at epoch 6 batch 4; clipped=True; post-clip global L2 norm=1. |
| Why did it happen? | The controlled loss-scale injector multiplied one batch loss by a large finite factor, scaling all gradients by that factor. In real training, exploding gradients come from unstable large weights, excessive learning rates, deep/RNN repeated products, or overflow-prone loss scaling. |
| How was it detected? | `gradient_report` computes the global L2 norm by accumulating squared gradients in float64, plus maximum absolute gradient and NaN/Inf counts, before and after clipping. A finite norm above the warning threshold (10) raises an `exploding_gradients` event that records pre-clip and post-clip values. |
| What recovery was applied? | `torch.nn.utils.clip_grad_norm_` with max_norm=1 (clipped steps over the run=159). The pre-clip and post-clip global norms are recorded in the event. |
| Why should it work? | Gradient clipping rescales all gradients by one positive scalar so the global L2 norm is at most max_norm before `optimizer.step()`. It preserves the gradient direction while bounding the update. Adam is only approximately invariant to gradient scale: an enormous unclipped gradient makes every coordinate's normalized update large at once and heavily distorts Adam's moments, whereas clipping keeps that batch from dominating the step (compare with the unclipped control). |
| When might it fail? | Clipping treats the symptom, not the cause: it cannot recover if gradients are already NaN/Inf, if the learning rate keeps driving the model to a bad region, or if the clipping threshold is so small that learning stalls. With extremely large float32 gradients the norm calculation itself can overflow (then clipping may zero the update). It also cannot undo damage from an earlier step. |
| Did it actually recover? | `recovered`. Best val loss=0.0536218 (epoch 49), final val loss=0.0536218, test loss=0.0603977, completed epochs=50/50, skipped updates=0, LR reductions=1, clipped steps=159, final params finite=True. Relative to baseline best val loss 0.0534636, the configured tolerance allows at most 0.0668295. Baseline best val=0.0534636, allowed best val=0.0668295 (relative tolerance=0.25); last recovery action epoch=34; post-recovery optimizer updates=352; injections applied=1/1; final parameters finite=True; test loss finite=True. Criteria: `training_completed_safely=True`, `parameters_finite=True`, `final_losses_finite=True`, `post_recovery_losses_finite=True`, `subsequent_optimizer_updates=True`, `validation_quality_ok=True`. |

### exploding_gradients_no_clip (exploding_gradients, control)

Control: same large-gradient injection as exploding_gradients, but gradient clipping is disabled.

**Outcome:** `not_applicable` — Control run with the relevant recovery mechanism disabled; it is reported for comparison and is not a recovery attempt.

| Question | Explanation |
|---|---|
| What failed? | 274 excessive-gradient event(s) were detected (first at epoch 6 batch 4; epoch 7 batch 6; epoch 7 batch 16; epoch 7 batch 19; epoch 7 batch 20 (+269 more)). Largest pre-clip global L2 norm=866668 at epoch 6 batch 4; clipped=False; post-clip global L2 norm=866668. |
| Why did it happen? | The controlled loss-scale injector multiplied one batch loss by a large finite factor, scaling all gradients by that factor. In real training, exploding gradients come from unstable large weights, excessive learning rates, deep/RNN repeated products, or overflow-prone loss scaling. |
| How was it detected? | `gradient_report` computes the global L2 norm by accumulating squared gradients in float64, plus maximum absolute gradient and NaN/Inf counts, before and after clipping. A finite norm above the warning threshold (10) raises an `exploding_gradients` event that records pre-clip and post-clip values. |
| What recovery was applied? | No gradient clipping was applied in this control run (grad_clip_norm is null); clipped steps over the run=0. |
| Why should it work? | Gradient clipping rescales all gradients by one positive scalar so the global L2 norm is at most max_norm before `optimizer.step()`. It preserves the gradient direction while bounding the update. Adam is only approximately invariant to gradient scale: an enormous unclipped gradient makes every coordinate's normalized update large at once and heavily distorts Adam's moments, whereas clipping keeps that batch from dominating the step (compare with the unclipped control). |
| When might it fail? | Clipping treats the symptom, not the cause: it cannot recover if gradients are already NaN/Inf, if the learning rate keeps driving the model to a bad region, or if the clipping threshold is so small that learning stalls. With extremely large float32 gradients the norm calculation itself can overflow (then clipping may zero the update). It also cannot undo damage from an earlier step. |
| Did it actually recover? | Not classified because this is a control run without the recovery mechanism under test. Observed result: Best val loss=0.366502 (epoch 5), final val loss=0.366502, test loss=0.347099, completed epochs=30/50, skipped updates=0, LR reductions=6, clipped steps=0, final params finite=True. Baseline best val loss=0.0534636. The control's best val loss did not meet the baseline-relative tolerance. |

### unstable_learning_rate (unstable_learning_rate, recovery run)

Deliberately high initial lr=0.1 with LR reduction (patience 2, factor 0.3), early stopping and best-weight restoration.

**Outcome:** `recovered` — Run remained numerically safe, optimizer updates resumed after the last recovery action, and validation quality reached the configured tolerance.

| Question | Explanation |
|---|---|
| What failed? | Training started with learning rate 0.1 and produced 8 excessive-gradient event(s), 0 non-finite event(s), and best validation loss 0.038966 at epoch 26 (final best-epoch run stopped at epoch 47, stopped_early=True). |
| Why did it happen? | A too-large learning rate makes each parameter step overshoot the loss valley. Loss can oscillate, gradient norms can jump, and eventually parameters or activations can overflow. This experiment is a controlled high-LR configuration compared with the stable baseline. |
| How was it detected? | The `LearningRateGuard` tracks the best validation loss (with `min_delta`) and counts epochs without sufficient improvement; non-finite validation loss counts as a bad epoch. After the configured patience (2 epochs), it emits a reduction event. Gradient and numerical monitors record supporting evidence (8 failure events in total). |
| What recovery was applied? | Learning rate was multiplied by factor 0.3, floored at 1e-05; reductions=epoch 8: 0.1 -> 0.03; epoch 14: 0.03 -> 0.009; epoch 17: 0.009 -> 0.0027; epoch 19: 0.0027 -> 0.00081; epoch 24: 0.00081 -> 0.000243; epoch 26: 0.000243 -> 7.29e-05; epoch 28: 7.29e-05 -> 2.187e-05; epoch 30: 2.187e-05 -> 1e-05. Final learning rate=1e-05. Early stopping was enabled; restore_best_weights=True. |
| Why should it work? | Reducing the learning rate shrinks parameter updates, allowing the optimizer to settle into a lower-loss region while keeping Adam's accumulated moments. Restoring the best validation weights ensures a bad late phase does not overwrite the best model. It cannot guarantee recovery if the model has already moved to a bad basin or if validation noise triggers unhelpful reductions. |
| When might it fail? | Validation loss is noisy, so a short patience may reduce the learning rate too early or count a temporarily worse epoch as deterioration. Repeated reductions can reach min_lr before the model escapes a bad region; severe high-LR runs may become numerically finite but stay at poor quality. Early stopping can also stop before a later recovery has time to happen, and restoring the best weights cannot invent a better solution if none was found. |
| Did it actually recover? | `recovered`. Best val loss=0.038966 (epoch 26), final val loss=0.038966, test loss=0.0494502, completed epochs=47/50, skipped updates=0, LR reductions=8, clipped steps=169, final params finite=True. Relative to baseline best val loss 0.0534636, the configured tolerance allows at most 0.0668295. Baseline best val=0.0534636, allowed best val=0.0668295 (relative tolerance=0.25); last recovery action epoch=30; post-recovery optimizer updates=374; injections applied=0/0; final parameters finite=True; test loss finite=True. Criteria: `training_completed_safely=True`, `parameters_finite=True`, `final_losses_finite=True`, `post_recovery_losses_finite=True`, `subsequent_optimizer_updates=True`, `validation_quality_ok=True`. |

### unstable_learning_rate_severe (unstable_learning_rate, recovery run)

Severe unstable run: lr=1.0 with the same recovery configuration. Used to test whether recovery can fail honestly.

**Outcome:** `partially_recovered` — Numerically safe, but validation quality did not reach the configured tolerance

| Question | Explanation |
|---|---|
| What failed? | Training started with learning rate 1 and produced 40 excessive-gradient event(s), 0 non-finite event(s), and best validation loss 4.15313 at epoch 13 (final best-epoch run stopped at epoch 38, stopped_early=True). |
| Why did it happen? | A too-large learning rate makes each parameter step overshoot the loss valley. Loss can oscillate, gradient norms can jump, and eventually parameters or activations can overflow. This experiment is a controlled high-LR configuration compared with the stable baseline. |
| How was it detected? | The `LearningRateGuard` tracks the best validation loss (with `min_delta`) and counts epochs without sufficient improvement; non-finite validation loss counts as a bad epoch. After the configured patience (2 epochs), it emits a reduction event. Gradient and numerical monitors record supporting evidence (40 failure events in total). |
| What recovery was applied? | Learning rate was multiplied by factor 0.3, floored at 1e-05; reductions=epoch 6: 1 -> 0.3; epoch 8: 0.3 -> 0.09; epoch 10: 0.09 -> 0.027; epoch 15: 0.027 -> 0.0081; epoch 17: 0.0081 -> 0.00243; epoch 19: 0.00243 -> 0.000729; epoch 21: 0.000729 -> 0.0002187; epoch 23: 0.0002187 -> 6.561e-05; epoch 25: 6.561e-05 -> 1.9683e-05; epoch 27: 1.9683e-05 -> 1e-05. Final learning rate=1e-05. Early stopping was enabled; restore_best_weights=True. |
| Why should it work? | Reducing the learning rate shrinks parameter updates, allowing the optimizer to settle into a lower-loss region while keeping Adam's accumulated moments. Restoring the best validation weights ensures a bad late phase does not overwrite the best model. It cannot guarantee recovery if the model has already moved to a bad basin or if validation noise triggers unhelpful reductions. |
| When might it fail? | Validation loss is noisy, so a short patience may reduce the learning rate too early or count a temporarily worse epoch as deterioration. Repeated reductions can reach min_lr before the model escapes a bad region; severe high-LR runs may become numerically finite but stay at poor quality. Early stopping can also stop before a later recovery has time to happen, and restoring the best weights cannot invent a better solution if none was found. |
| Did it actually recover? | `partially_recovered`. Best val loss=4.15313 (epoch 13), final val loss=4.15313, test loss=3.27425, completed epochs=38/50, skipped updates=0, LR reductions=10, clipped steps=63, final params finite=True. Relative to baseline best val loss 0.0534636, the configured tolerance allows at most 0.0668295. Baseline best val=0.0534636, allowed best val=0.0668295 (relative tolerance=0.25); last recovery action epoch=27; post-recovery optimizer updates=242; injections applied=0/0; final parameters finite=True; test loss finite=True. Criteria: `training_completed_safely=True`, `parameters_finite=True`, `final_losses_finite=True`, `post_recovery_losses_finite=True`, `subsequent_optimizer_updates=True`, `validation_quality_ok=False`. |

### unstable_learning_rate_no_recovery (unstable_learning_rate, control)

Control: lr=0.1 with LR reduction, early stopping, best-weight restoration and gradient clipping disabled.

**Outcome:** `not_applicable` — Control run with the relevant recovery mechanism disabled; it is reported for comparison and is not a recovery attempt.

| Question | Explanation |
|---|---|
| What failed? | Training started with learning rate 0.1 and produced 2 excessive-gradient event(s), 0 non-finite event(s), and best validation loss 0.0424079 at epoch 46 (final best-epoch run stopped at epoch 50, stopped_early=False). |
| Why did it happen? | A too-large learning rate makes each parameter step overshoot the loss valley. Loss can oscillate, gradient norms can jump, and eventually parameters or activations can overflow. This experiment is a controlled high-LR configuration compared with the stable baseline. |
| How was it detected? | The `LearningRateGuard` tracks the best validation loss (with `min_delta`) and counts epochs without sufficient improvement; non-finite validation loss counts as a bad epoch. After the configured patience (4 epochs), it emits a reduction event. Gradient and numerical monitors record supporting evidence (2 failure events in total). |
| What recovery was applied? | Learning rate was multiplied by factor 0.5, floored at 1e-05; reductions=none. Final learning rate=0.1. Early stopping was disabled; restore_best_weights=False. |
| Why should it work? | Reducing the learning rate shrinks parameter updates, allowing the optimizer to settle into a lower-loss region while keeping Adam's accumulated moments. Restoring the best validation weights ensures a bad late phase does not overwrite the best model. It cannot guarantee recovery if the model has already moved to a bad basin or if validation noise triggers unhelpful reductions. |
| When might it fail? | Validation loss is noisy, so a short patience may reduce the learning rate too early or count a temporarily worse epoch as deterioration. Repeated reductions can reach min_lr before the model escapes a bad region; severe high-LR runs may become numerically finite but stay at poor quality. Early stopping can also stop before a later recovery has time to happen, and restoring the best weights cannot invent a better solution if none was found. |
| Did it actually recover? | Not classified because this is a control run without the recovery mechanism under test. Observed result: Best val loss=0.0424079 (epoch 46), final val loss=0.0538717, test loss=0.0617134, completed epochs=50/50, skipped updates=0, LR reductions=0, clipped steps=0, final params finite=True. Baseline best val loss=0.0534636. The control's best val loss stayed within the baseline-relative tolerance. |

### invalid_input (invalid_input, recovery run)

Run malformed batches through the input gate (NaN/Inf, wrong dimensions, empty batch, mismatched lengths), then train on clean data.

**Outcome:** `not_applicable` — Invalid batches were rejected at the input boundary before any model computation. No in-training recovery was required; clean training completed on valid data.

| Question | Explanation |
|---|---|
| What failed? | 11 malformed batch cases were constructed and passed to the input gate (input_nan, input_pos_inf, input_neg_inf, target_nan, target_pos_inf, target_neg_inf, wrong_input_dim, wrong_target_dim, empty_batch, mismatched_lengths, non_2d_input). Rejected=11/11; all_rejected=True; parameters_unchanged=True. |
| Why did it happen? | The cases deliberately inject NaN, +Inf and -Inf into inputs/targets, wrong tensor dimensions, an empty batch, mismatched sample counts and a 1-D input. Real pipelines hit these via corrupted files, bad normalization, wrong preprocessing shapes or empty shards. |
| How was it detected? | `validate_batch` runs before any forward pass: it checks tensor type, 2-D shape, non-empty batch, feature/output dimensions, matching batch length, floating dtype, then `torch.isfinite` on x and y. It raises `InvalidInputError` with the specific failing condition and counts; each rejection is logged as an `invalid_input` event. |
| What recovery was applied? | Fail-fast rejection at the data boundary; the model is never called for malformed batches. The clean batch is accepted and clean training proceeds normally. The model parameter SHA-256 digest is identical before and after the checks. |
| Why should it work? | Preventing invalid tensors from entering the model/autograd stops NaN/Inf and dimension errors at the source, instead of trying to repair corrupted gradients or weights afterwards. Raising an informative error also makes data-pipeline bugs visible. |
| When might it fail? | Validation only catches detectable structural/numerical problems. Valid-looking data can still be mislabeled or shifted, and a model can still produce non-finite outputs from finite inputs. If callers disable validation or bypass the gate, invalid data can still enter training. |
| Did it actually recover? | Not applicable as an in-training recovery: the failure was prevented before training. Evidence: all malformed batches rejected=True, parameters unchanged=True, clean training matches baseline=True. Best val loss=0.0534636 (epoch 49), final val loss=0.0534636, test loss=0.0603979, completed epochs=50/50, skipped updates=0, LR reductions=1, clipped steps=159, final params finite=True. |

## Honest notes and limitations

- Controlled non-finite losses and large-gradient events are injected at fixed, seeded positions; they are not random spontaneous failures.
- Gradient clipping is not a universal cure. Adam is only approximately invariant to gradient scale: a single huge clipped gradient is harmless in relative terms, but an unclipped one can dominate Adam's moments and produce a destructive step across all coordinates (the unclipped control run in this suite illustrates this).
- Severe high-learning-rate runs can remain numerically finite but fail to reach baseline quality; the reported classification reflects that honestly instead of forcing `recovered`.
- Test loss is reported only for final evaluation. Recovery status uses validation loss, parameter finiteness, optimizer activity and configured completion criteria.

## Training resume verification

Paused after epoch 2 and resumed to epoch 4; checkpoint verification all_ok=True; max parameter abs diff=0, max optimizer state abs diff=0, max train loss diff=0, max val loss diff=0 (tolerance 1e-06); passed=True.
