# Milestone 1D · How long can a latent model sustain an elastic wavefield?

[Experimental report](Long-Horizon.pdf) · [Offline viewer](Horizon-Explorer.html) · [Shot definitions](CASES.md) · [Decision record](PROTOCOL.md) · [Scores](results/scores.json) · [Timings](results/timing.json)

**Longer memory and multi-step training improved every test shot.** On eight new homogeneous isotropic shots, median 3D displacement error in the final 0.8 seconds fell from **28.43%** with Milestone 1C to **20.95%**. Direct prediction achieved **20.54%**. All eight 1D JEPA forecasts met the original short-record targets. None met the 3% late-wave requirement. We found no advantage specific to JEPA.

## Run a forecast

Use Python 3.12 at the repository root. The repository includes the fitted 1D weights and the required upstream models. Forecasting and replaying the evidence require only NumPy and SciPy. Choose a new output path for each run.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==2.3.5 scipy==1.16.2
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python horizon/forecast.py --case Q7 --out q7.npz
python horizon/forecast.py --case Q7 --arm direct --out q7-direct.npz
sh horizon/check.sh
```

Select Q1 through Q8 or replace `--case Q7` with `--input custom.npz` following the [custom shot example](../exchange/USAGE.md#supply-a-custom-shot). Supply one isotropic material, a vector force, zero moment tensor and a Ricker pulse. The source width is fixed at 72 m. Use seeds 17, 43 or 83. The [nine model choices](PROTOCOL.md#locked-models) include `--arm frozen`, `--arm state` and `--arm fixed`. The default is JEPA, seed 17. The extrapolation warning is expected for the 100-frame benchmark. Use `--steps 70` to stop at +2.00 s.

Each output includes `u_xyz` with shape (100, 39, 48, 48, 3) ordered by time, depth, y, x and component, plus `uz` with shape (200, 96) for the vertical receiver line. Coordinates, times and the history delays are in the file. The 40 ms volumes and 20 ms traces are sampled outputs. The FD reference uses a 2.5 ms internal step and 32 m mesh.

To explore the results, download the raw [Horizon-Explorer.html](Horizon-Explorer.html) and open it locally. Select a shot and a model. Inspect the +2.80 s section, change the residual display gain and select a receiver in a gather. The viewer shows one seed, 17. The tables below use all three.

## Measuring late motion

The 52 B-series training runs stop at canonical +2.40 s. The eight Q shots use new locations, velocity ratios and combinations of force, frequency and rock properties. Each physical sample after +2.40 s lies beyond training for those inputs. P-series shots from 1C served as development data. A second, shorter FD simulation verified the shared prefix of each new reference byte for byte. The runs share a discretization, so this checks consistency only.

| Method | Full 3D | Late 3D | Late vertical line |
| --- | ---: | ---: | ---: |
| 1C JEPA replayed on Q1–Q8 | 2.73% | 28.43% | 39.16% |
| 1D JEPA | 2.24% | 20.95% | 25.82% |
| Direct prediction | 2.20% | 20.54% | 24.02% |
| Fixed POD messages | 2.18% | 20.60% | 26.83% |
| Frozen auxiliary teacher | 2.24% | 20.94% | 25.83% |
| No auxiliary embedding | 2.25% | 21.11% | 25.93% |
| No regional kinetic penalty | 2.24% | 20.90% | 25.91% |
| Short history | 2.35% | 22.55% | 27.31% |
| Multi-step state loss alone | 2.25% | 21.06% | 26.02% |
| One-step initializer | 2.49% | 24.28% | 29.64% |

Each error is the L2 norm of signed prediction minus FD divided by the FD norm over the same samples. No amplitude fitting or trace shifts enter the scores. We average over three seeds per shot, then take the median over shots. Full covers the entire record through +3.20 s. Late covers (+2.40, +3.20] s. The late volumes contain a median **0.325%** of the full sum of squared displacement. Early motion dominates the whole-record result.

The 1D JEPA model passed the original 3%, 5% and 3% limits on all eight shots with medians of 1.60% volume through +2.00 s, 2.71% volume over (+0.80, +2.00] s and 0.93% receiver error through +2.00 s. The full volume and receiver errors were each below 3% in every shot. Median volume error climbed to 22.79% over (+2.60, +3.20] s. The worst of five nonoverlapping 160 ms tail windows reached a median 26.00%.

## What helped?

We compute one minus the ratio of candidate to control error within each shot and report the median. A positive gain favors the candidate. The [paired results](results/scores.json) include shot and seed detail for five intervals. The intervals below resample the eight shots with replacement 20,000 times, keeping their seeds together. They describe a small designed test set.

| Late 3D comparison | Median paired gain | Wins | 95% interval |
| --- | ---: | ---: | ---: |
| 1D JEPA over 1C JEPA | +27.26% | 8/8 | +23.04 to +35.73% |
| Multi-step state loss over one-step | +14.57% | 8/8 | +10.05 to +18.47% |
| Long over short history | +7.43% | 8/8 | +6.23 to +10.20% |
| With over without kinetic penalty | −0.10% | 1/8 | −0.27 to −0.03% |
| JEPA over no auxiliary embedding | +0.68% | 8/8 | +0.62 to +0.87% |
| JEPA over frozen target | −0.035% | 0/8 | −0.05 to −0.02% |
| JEPA over direct training | −0.13% | 3/8 | −1.82 to +0.77% |
| JEPA over fixed POD messages | −1.14% | 3/8 | −3.15 to +2.81% |

The overall revision also changes ridge fitting, sampling and stabilization. Gains from separate comparisons cannot be added. The longer history adds parameters. Both the one-step and multi-step state-only variants retain the earlier JEPA-trained messages. Direct and fixed remove JEPA at both stages. The frozen variant retains the upstream JEPA messages and freezes only the downstream teacher. The downstream target moved by 0.99–1.09% of its initial Frobenius norm across seeds, with a minimum singular value above 0.9996. The effect of moving that teacher was small and unfavorable. The [decision rule](PROTOCOL.md) required a 5% gain and seven wins against each of the last four controls.

## Method and diagnostics

The source and rock feed the same global 30-coordinate dynamic mode decomposition with control (DMDc) used in [1C](../exchange/README.md). It interpolates response maps from a compressed library. At canonical +1.60 s, a contraction of those maps and recent global codes initializes 512 spatial blocks. Each local state contains 224 coefficients of a four-frame patch. Up to 26 neighbors exchange learned features. History taps supply 96, 96, 80 and 64 earlier coefficients at delays of 80, 160, 240 and 320 ms. The local model advances two frames per update. It reads its own predictions throughout. We decode for output alone. Inference uses no PDE stencil, numerical wave solver, per-shot calibration or FD history. The time interpolation uses adjacent outputs on both sides, so this is an offline forecast.

[Training](learn.py) starts with ridge fitting and a synthetic perturbation penalty. We backpropagate through 10–15 updates to +2.40 s using the [explicit adjoint](trajectory.py). The last iterate after three passes is saved in half precision and evaluated in single precision. The teacher sees true future motion only during training. Its 96-dimensional projected target moves 20% toward the orthonormal online projection after each update. Loss coefficients are 0.4 for the feature objective and 0.3 for matching regional sums of squared temporal increments. The latter is a kinetic proxy within overlapping patches, with the deepest plane duplicated for packing. It omits strain energy and boundary flux.

**Motion and waveform shape.** Over the final 0.8 s, the median displacement norm ratio was 99.23% of FD. Normalizing both fields to unit norm left 20.95% error. The kinetic penalty reduced median absolute error in integrated squared displacement increments from 4.28% to 3.12%. We evaluated that proxy over the 19 increments between the 20 output volumes, without padding. The median absolute gather delay was 3.92 ms, from a common lag over all receivers estimated by interpolating the correlation peak within ±60 ms. This does not resolve individual event delays. No lag correction enters any score.

**Error accumulation.** A [retrospective experiment](diagnose_long.py) supplied each predictor with true FD histories for six target blocks over canonical (+2.40, +2.88] s. The same targets are used at every lead. This diagnostic uses offline resampling and privileged inputs. It is excluded from deployment metrics.

| Model | 80 ms | 160 ms | 320 ms | 640 ms | 800 ms | True history once at +1.60 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| One-step fit | 1.36% | 3.23% | 7.36% | 12.09% | 14.05% | 17.32% |
| Short history | 1.61% | 3.91% | 8.35% | 12.25% | 13.45% | 14.66% |
| JEPA with memory | 1.36% | 3.17% | 6.87% | 10.60% | 11.74% | 12.90% |

Reconstructing the same known targets in the POD basis gave 0.625% error. The multi-step fit and one-step initializer had similar 80 ms performance, then separated at longer leads. In a separate [random-history probe](results/growth.json), the JEPA norm reached up to 3.13 times its initial value before falling below 0.0034 by update 100 across three material settings and three seeds. A finite probe on one random history per setting cannot certify stability.

## Computational cost and scope

On one Apple silicon host, a complete JEPA shot took a median **1.061 s** and direct prediction **1.061 s**, using seed 17. The JEPA initializer accounted for 0.853 s and continuation plus readout for 0.211 s. Component medians are computed separately. Three warm timings per shot included the new shot conditioning, prediction and output in memory. The 32 m CPU FD driver ran once per shot with 1,600 steps. Its times varied from 11.92 to 15.88 s with median 14.06 s. FD ran after the warm trials. Host load and trial order limit timing precision. The median within-shot FD to JEPA ratio was **13.18× at the observed errors**. This excludes training, model loading and disk writes. It is neither an equal-accuracy speedup nor evidence of a JEPA-specific runtime benefit.

The evidence concerns a restricted family of homogeneous isotropic media. It does not validate new geological structures, anisotropy, moment tensors, longer durations or grid convergence. The next test should measure whether predicting motion jointly at multiple time scales reduces shape drift at fixed leads, with direct and frozen-target controls given the same inputs, capacity and training budget.

## Verify or reproduce

- `sh horizon/check.sh` verifies model and protocol hashes, replays the archived metrics, tests gradients, checks locality and source scaling, recalculates Q4 without reference inputs, and checks the timing and diagnostic summaries. It uses no raw simulations. [Observation data](results/observations.npz) store frame norms, signed residual norms, receiver traces, section samples and motion statistics. Recomputing a full-volume residual from scratch requires rebuilding the reference.
- `python horizon/viewer.py` rebuilds the explorer. To regenerate the report, install `reportlab==4.4.10 pillow==13.0.0` and run `python horizon/report.py`. Its discussion describes the archived run.
- In a **disposable clone**, run `sh horizon/reproduce.sh` to regenerate the 52 training shots, eight FD references and prefix checks, 27 fitted transitions, 120 earlier-model forecasts, 216 new forecasts, diagnostics and timings. This replaces outputs. It uses the frozen 1C basis, messages and earlier DMDc model. See [1C reproduction](../exchange/README.md) to retrain the upstream stages. Use C++17 and Apple Accelerate or OpenMP and OpenBLAS, the Python packages above, and several GB of scratch space. Numerical results can vary with compiler and linear algebra libraries.
- On the original platform, run `python horizon/references.py` followed by `python horizon/record_fd.py` to compare regenerated outputs against [the published digests](results/reference.json) without replacing them. The separate `--build` option records new digests.
