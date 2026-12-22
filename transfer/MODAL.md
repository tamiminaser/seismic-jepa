# A neural temporal-mode control

This control asks whether the known source and a summary of the material map suffice to predict the temporal modes at any desired set of locations. None of the four variants calls a wave solver at inference. All predict a whole shot given a planned wavelet. The representation evolves by phase rotations. Spatial coupling enters through the initial amplitudes, so this model cannot accept an arbitrary incident wavefield, update the medium mid-shot or simulate an unforeseen forcing.

## From geology and force to a latent state

At each requested point, [modal.py](src/modal.py) constructs 21 source-relative features. They include horizontal and vertical direction, range, depth, surface-image distance, frequency, density, anisotropy and straight-ray estimates of P and S times. Sixteen midpoint samples on the straight segment supply mean slownesses and material parameters. The phase priors use a softened range and approximate angular corrections. Ray bending, interface conditions, backscattering and the free surface are absent from the explicit propagator. Training trajectories contain these effects. Straight-path inputs leave the predictor blind to some off-path reflectors.

Three 96-wide hidden layers with SiLU activations produce complex amplitudes of five cylindrical tensor entries per frequency and per arrival prior. These are RR, RZ, TT, ZR and ZZ, where R and T denote horizontal radial and transverse axes. The network has 51,776 parameters. The output combines P and S phase factors, Ricker spectral weights and a density-dependent spreading term. The horizontal on-axis degeneracy is regularized by tapering the RR–TT difference and the cross terms. These tensor constraints cannot represent every response of a laterally varying basin. The network is linear in applied force for a fixed medium, source location and frequency.

A source moment uses the derivative of a translated Gaussian. Each nonzero tensor column contributes two displaced force predictions with opposite signs, separated by 80 m, scaled by 72/80. This is a source representation at inference. There are no field-grid difference updates. This approximation also differentiates how the ray samples the medium and can amplify errors near discontinuities. A general moment costs up to six force evaluations. The radial training example enters only via the sum of its six translated predictions.

## What evolves

At each site and component the initial state contains 16 complex coefficients. The shared recurrence multiplies mode $j$ by $\exp(2\pi i j\Delta t/2.8)$ for $j=1,\ldots,16$. The observation is the real part of the sum. The decoder compiles the repeated rotations into a matrix so that all requested times can be read in a batch. The 40 ms volume and 20 ms receiver samplings use the same modes. The highest frequency is 5.71 Hz, with no DC component.

Each rotation preserves norm. This fact offers no guarantee of phase accuracy or causality. The spectrum is periodic over 2.8 s and can produce pre-arrival leakage. Extrapolating beyond the window repeats the prediction. The state is compact along time only. Storing all coefficients for every point would require 32 real values per output component, and points can be processed in batches.

## Matched loss experiment

We train all four variants with the same initialization, minibatches, architecture, AdamW schedule, 2,400 steps and validation criterion. Five force shots provide 18,000 uniformly selected points each and 900 additional samples near the source. Every other update includes the radial training shot T3 with 48 samples from a fixed set of 14,000 points and a residual multiplier of two. Validation uses sampled points in V1 and V2 every 200 steps. An initial force-only version was evaluated during development before the six-shot design was frozen. X cases supply no training data or checkpoint choices.

- **modal_field** minimizes mean squared waveform error.
- **modal_ema** uses the frozen seed-29 moving-average target network from [representation.py](src/representation.py). Pretraining predicts embeddings of the next ten samples from the preceding ten. The downstream training loss combines equal weights of trace MSE and target-embedding MSE. This is a two-stage procedure. Only the first stage fits a teacher.
- **modal_future** uses the matching seed-29 encoder trained to predict future samples directly. The second-stage loss and sampling are identical to **modal_ema**.
- **modal_jepa** is a linear joint-embedding control. Regularized canonical correlation analysis of adjacent 12-frame windows learns past and future projections on the training set. The four most predictable target coordinates are normalized jointly by window energy. We add agreement on these future embeddings to the waveform loss. The learned canonical correlations are 0.986, 0.889, 0.644 and 0.308.

For both nonlinear targets each 70-sample training trace is split into seven non-overlapping 10-sample packets. A six-dimensional encoder $g$ compares the predicted packet $p$ to the fine packet $y$. Its loss is $s^2\lVert g(p/s)-g(y/s)\rVert^2/6$, with $s^2$ equal to the training target trace's mean square plus $10^{-4}$ times its batch mean. The radial and force batches compute this floor separately. We multiply the radial contribution by four in both losses, equivalent to doubling its residual. The scale and teachers are training-only. A nonlinear loss can still favor some field errors over others, so compare **modal_ema** to both **modal_field** and **modal_future**.

The linear CCA control has a useful exact equivalence. Write $d$ for a row of 70 prediction errors. Stack the sliding future-window projections into a matrix $E$ with 70 rows and $4W$ columns. There are $W=24$ target windows starting at indices 12, 14, …, 58. The loss per trace is

$$
\frac{1}{2}\frac{\lVert d\rVert^2}{70}
+\frac{1}{6}\frac{\lVert dE\rVert^2}{4W}
=\frac{1}{70}\lVert dL\rVert^2,\qquad
LL^\mathsf T=\tfrac12I+\frac{70}{24W}EE^\mathsf T .
$$

The implementation uses the Cholesky factor on the right. Thus even a favorable result for this learned temporal metric cannot distinguish the benefit of joint-embedding pretraining from applying exactly the same field-space weighting. This is a fixed-target control with no online adaptation or moving-average target network.

| Objective | V1 volume error | V2 volume error | Selected step |
| --- | ---: | ---: | ---: |
| Field | 31.73% | 29.06% | 1,400 |
| Nonlinear EMA target + field | 31.70% | 27.46% | 2,400 |
| Nonlinear direct-future target + field | 31.40% | 27.61% | 2,400 |
| Linear CCA embedding + field | 31.36% | 28.42% | 1,600 |

Values are full-volume relative L2 errors at the selected checkpoints. These two development shots do not establish a test advantage. Sampled validation curves are archived for the [original pair](results/modal.json), [EMA target](results/modal_ema.json) and [direct-future target](results/modal_future.json). Separate training jobs used the same seeds, minibatches and optimizer settings. Rerunning all methods in one invocation writes the combined history to `modal.json`.

## Reproduction

From the repository root, train with `python transfer/src/modal.py` once the six training and two validation volumes and [teacher weights](results/teachers.npz) exist. The optional `--method modal_ema` flag trains only the indicated variant. [representation.py](src/representation.py) reproduces the training-time teachers. Use `python transfer/src/modal.py --check` to verify the archived checkpoints, agreement of the 20 ms and 40 ms oscillator rotations, and the exact loss identity without reference data.

```sh
PYTHONPATH=transfer/src python - <<'PY'
import torch
import modal
torch.set_num_threads(1)
m = modal.load_model('modal_ema')
print(modal.predict(m, 'V1').shape)
print(modal.predict_line(m, 'V1').shape)
PY
```
