# Milestone 1E · Decision record

We wrote this internal record during training, before inspecting R scores. The FD references and a separate replay of Milestone 1D were prepared earlier. This is an internal holdout with a versioned decision record, without an external preregistration. Development used the previous P1, P4 and P6 shots. The 52 B simulations still supply all fitted responses through canonical +2.40 s. No R record or measured initial history is available during training, shot conditioning or prediction.

## Hypotheses

1. Explicit agreement with direct predictions at 80, 160, 320 and 640 ms reduces drift in the repeated 80 ms prediction. Compare JEPA to the identical fit with the agreement coefficient zero, then compare with the same number of additional updates on state error alone. Separately compare with the original 1D model on the same eight R shots.
2. Training on moving targets helps more than fixed projections, unprojected motion, direct supervision or fixed POD messages. Claim a JEPA-specific benefit only if there is at least a 5% median paired reduction in late 3D error and seven wins out of eight against **each** of frozen, plain, direct, fixed and state. Apply the same improvement and win thresholds against free for a meaningful consistency benefit. Small positive differences below this threshold are descriptive.
3. Retain the 3% accuracy goal separately for 3D displacement and receiver line on every shot during physical (+2.40, +3.20] s. A whole-record pass cannot replace either. Report every result even if the timing or accuracy targets fail.

## Fixed experiment

The reference and [shot roster](CASES.md) use eight distinct homogeneous isotropic 3D solids and new oblique vector forces. Evaluate all cases with seeds 17, 43 and 83 using the final saved fit. Keep the same DMDc source response, +1.60 s canonical handoff, directional messages, four history taps, 224 coordinates per block, six transition matrices, depth packing, output sampling and receiver readout as in [1D](../horizon/README.md). All arms deploy one learned 80 ms recurrence. Auxiliary predictions are used only in training. The test provides no speed advantage to an arm that uses fewer auxiliary training losses.

| Arm | 1D start | Four direct predictions | Future features | Agreement |
| --- | --- | --- | --- | --- |
| jepa | state | yes | learned, EMA teacher | yes |
| free | state | yes | learned, EMA teacher | no |
| frozen | state | yes | learned, fixed teacher | yes |
| plain | state | yes | all 32 channels | yes |
| state | state | no | none | no |
| direct | direct | yes | all 32 channels | yes |
| fixed | fixed | yes | all 32 channels | yes |

All starts used the same 1D state and regional motion losses. The first five retain JEPA messages from 1C. Direct and fixed have no JEPA stage. The original 1D JEPA forecast is an external comparison, with different training history. The state arm compared with the 1D state replay isolates further fine-tuning with the revised schedule and state-only loss. The 1D state replay was added during code review, before inspecting holdout scores. The two paths share anchor time. The recurrent path retains delayed local states and the direct map sees one compressed global snapshot. Agreement tests compatibility of those two predictors. It cannot establish a semigroup law.

For each B shot and anchor index 7 through 14, flatten the leading 32 motion-weighted local coordinates across the grid. Fit all four direct linear maps by dual ridge regression with penalty 0.002 on the same 416 contexts, scaling both context and targets by the context norm. Direct maps see one whole latent state. Their coefficients stay fixed during recurrent training. For learned features use four separate 32 to 16 orthonormal online projections with a stop-gradient target, updated by 20% exponential averaging unless frozen. The loss includes relative state error at all leads, plus four sets of direct-to-target, recurrent-to-target and direct-to-recurrent residuals with overall weight 0.75. The free model sets only the last term to zero. Unprojected controls omit the projection and its dimension correction.

Use two additional epochs with 13 batches of four per epoch. Begin at a token index from 6 to 11, draw a later anchor through index 14 and predict freely to index 22. Only the initial history uses observed states. At the anchor both paths start from the same predicted state. Gradients enter both paths and the earlier trajectory. The optimizer, schedules and draws are shared across arms within a seed. The deployed weights are stored in half precision and used in single precision.

## Measurement

- Primary outcome is the relative L2 error on all three signed displacement components after +2.40 s. For each shot average per-fit errors across seeds. Report the median over shots. For paired gain take one minus the error ratio for each shot, then the median. Positive values favor the first model. Descriptive 95% intervals use 20,000 paired shot resamples with all three seeds held together. Report seed-level medians as a sensitivity check.
- Also report vertical gather error, full-record, (+2.00, +3.20] and (+2.60, +3.20] errors, time-lag and amplitude diagnostics. Retain the 3%, 5%, 3% checks for 3D through +2.00 s, 3D over (+0.80, +2.00] s and the line through +2.00 s. No time or amplitude alignment enters scores.
- Measure fixed-lead accuracy from the same reference histories across leads and models on the canonical clock as a diagnostic only. Examine direct-map fit, whole-shot deletion and transfer to R in the common 32 channels. These are privileged diagnostics. Exclude them from the reported forecasts and latency.
- On the same CPU host time three warm evaluations per shot for JEPA and direct with setup, temporal interpolation and full requested readouts. Time a fresh 1,600-step FD run per shot interleaved with warm evaluations. Exclude compilation, loading, disk writes and training. Report speed only at achieved accuracy.

The deletion audit uses double-precision ridge algebra with the fixed POD basis. The starts change by lead so all methods predict the same six target blocks. Feature targets contain four frames and overlap the anchor by two frames at 80 ms. The decoded errors score only the two new frames per update. Offline resampling can use future observations in these diagnostics. We also record the cosine between directions from the recursive output to the teacher and to the shortcut in the 16 projected channels. This local geometric diagnostic cannot determine the sign of a parameter update.
