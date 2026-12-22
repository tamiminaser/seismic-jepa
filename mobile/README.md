# Milestone 1B · Source transfer in 3D elastic forward modeling

[Four-page experimental report](Moving-Sources.pdf) · [Run a forecast](USAGE.md) · [Test design](PROTOCOL.md) · [Six input models](CASES.md) · [Scores](results/accuracy.json) · [Timings](results/timing.json)

**Can a model predict the signed 3D wavefield when we move the source and vary the P and S velocities?** For six new homogeneous isotropic shots, the answer was yes through +2.00 s, within the specified numerical tolerances. A common spatial decoder gave nearly the same performance with three different ways of learning the time evolution. **We found no advantage specific to JEPA.**

## Run from the repository root

Use Python 3.12. The trained weights and basis functions are included. Choose an unused output path.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==2.3.5 scipy==1.16.2
python mobile/predict.py --case M6 --out m6.npz
sh mobile/check.sh
```

The forecast produces 70 three-component volumes and a 140-sample vertical gather at 96 receivers. [Custom shots and axes](USAGE.md) explains the input, output and options. The checks replay the saved results, test the force response and verify an isolated forecast without a solver or reference archive. The code targets one isotropic solid, a finite-width vector body force, a known Ricker pulse and this output geometry. It does not accept moment tensors, layers or anisotropy.

## What the experiment established

| Method on the same six shots | 3D error | Late 3D error | Vertical gather | Passed | Warm time |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Frozen Milestone 1A](results/legacy.json) | 43.084% | 68.782% | 46.578% | 0/6 | — |
| Recurrent JEPA | 1.577% | 2.670% | 0.809% | 6/6 | 0.700 s |
| Direct training | 1.553% | 2.650% | 0.801% | 6/6 | 0.698 s |
| Dynamic mode decomposition with control (DMDc) | 1.557% | 2.656% | 0.802% | 6/6 | 0.702 s |
| Homogeneous 32 m finite differences | Reference | Reference | Reference | — | 7.323 s |

We divide the L2 norm of the signed residual by the reference norm. Scores include all three components, without amplitude correction, lag alignment or a warm start. Each shot must stay within 3% over the volume, 5% after +0.80 s and 3% over the line. We average errors over three seeds within shot then take medians over shots. All 18 JEPA seed and shot combinations passed individually. The largest individual errors were 2.31%, 3.80% and 0.96%. The [mode diagnostics](../recurrent/arrivals.md) gave median direct-window errors of 2.46% for divergence and 1.53% for curl. The best lag on the 40 ms sampled grid was zero in all JEPA tests.

Five shots move horizontally and four change depth. M3 retains the nominal site, which is absent from this new training bank. Nearest training sites after symmetry augmentation are 32–120 m away. Each test velocity ratio is distinct from the three in training. This is interpolation within a known range. We used historical shots for development and made the [model and protocol snapshot](results/manifest.json) before scoring the new predictors. Six designed examples give limited evidence about the larger population of possible sources.

**The effect of the training objective was small and consistently unfavorable.** JEPA had 1.41% higher median paired relative volume error than direct training and 1.13% higher than DMDc. Both controls won all six shot comparisons. The paired statistic is the median of per-shot relative differences. The old-to-new comparison changes several things, including the number of training simulations, the duration of training data and the spatial decoder. It cannot identify a JEPA effect.

## How the model works

1. **Offline simulations.** The [source design](bank.py) uses a scrambled Halton sequence in a wedge of the source region. The [52 training runs](results/bank.json) include 28 forces at Vp = 3050 m/s and 12 each at 2800 and 3300 m/s. Vs is 1700 m/s and density is 2300 kg/m³. Each uses a 2.05 Hz Ricker pulse, 72 m Gaussian source width and 80 snapshots ending at +2.40 s. The [numerical setup](../recurrent/REFERENCE.md) includes a traction-free top and padded outgoing sides and base.
2. **Spatial approximation.** Fit the local radial form A(t,r) f + B(t,r) n (n·f) where n is the source-to-site unit vector. Estimate A and B by [spline regression](radial.py) at each speed. A radius and time taper limits the influence of later arrivals. Encode the residual with [20 Fourier bins and separable spatial modes](features.py). Store the line separately. The volume factors are quantized to 16-bit integers after initial half-precision compression. This is a compact library of simulated responses.
3. **Source conditioning.** Eight exact horizontal symmetry operations on the source coordinates and force produce 416 virtual source configurations. Grid resampling introduces some approximation. A [regularized kernel](kernel.py) interpolates the residuals and line. It uses angular P/S polarization correlations based on spherical Bessel functions of source separation, a velocity-ratio kernel and a spatial taper. These physical priors operate on pairs of source inputs. No spatial differential equation is solved at inference.
4. **Learning time evolution.** [Temporal analysis](temporal.py) estimates POD coordinates from spatial subsamples of the first 28 shots and a smoothed 1.4 Hz equivalent. There are two pulse trajectories. A pseudoinverse with cutoff 0.0007 leaves 31 effective spatial directions among 36 nominal coordinates. [JEPA training](../recurrent/fit.py) learns an orthonormal 36-to-30 encoder with a moving-average teacher for future embeddings. Its loss includes prediction from rest, forecasts at 1, 4, 12 and 24 steps and reconstruction. Direct training uses the same initialization, tied decoder and horizons with POD waveform targets. DMDc uses the first 30 fixed coordinates. All use the same inner ridge regression. Increasing the common ridge to 0.000001 resolved an unstable direct fit in development.
5. **Inference.** [The recurrence](decoder.py) advances a 30-dimensional vector from zero using four prescribed pulse samples per 40 ms step. A common speed scale c = Vs / 1700 sets canonical time c t, pulse frequency f / c, effective P speed Vp / c and amplitude multiplier 2300 / (density × c²). The state update is causal. The offline time interpolation uses neighboring states on both sides. The position, force direction and velocity ratio condition the readout. They do not alter the transition matrix. A spatial map is built once per shot. There is no numerical wave solver, decoded feedback, reference prefix or calibration at inference.

## What still fails

* Holding the decoder site at the nominal location raised JEPA median error to 91.21%. Holding the effective P speed at 3050 m/s raised it to 2.99%, with only three shots passing. These are [input perturbations](results/accuracy.json) of one frozen system.
* In a [retrospective projection](results/projection.json) we gave the decoder the optimal 30 coefficients at every time step using the actual FD field. The median attainable 3D error was 1.52%. A median 92.4% of the squared forecast residual lay outside that spatial span. The fit is only an evaluation diagnostic.
* M1 and M6 continued from rest to +3.20 s. Median JEPA error over (2.00, 3.20] s was 70.00%. The training bank extends to +2.40 s, with a residual taper after +2.16 s on the canonical clock. Over (2.40, 3.20] s, the error reached 102.33%. The late reference norms were 6.21% and 5.49% of their respective primary norms. Even reference-fitted spatial coefficients left 71.65% and 88.55% error. All seven recurrences remained stable. Stability alone says little about late-wave fidelity.

## Numerical sensitivity and runtime

After scoring we selected the shot with the largest 3D error, M6, and [repeated the simulation at 16 m and 1.25 ms](results/refined.json). Relative to that calculation, the 32 m FD solution differed by 1.09% over the volume. JEPA differed by 2.16% over the volume, 3.45% over late times and 1.08% on the receiver line. The finer-grid volume scores for direct training and DMDc were 2.15% each. This is one mesh-sensitivity check. Both numerical models share boundary and source assumptions.

On one Apple silicon CPU host, [timing.py](timing.py) measured three warm calls per shot and method at seed 17 with rotated method order. Each call rebuilds the map and returns the entire volume and gather. The [dedicated FD comparator](../recurrent/UNIFORM.md) was timed twice per shot, once during reference generation and once separately. We use within-shot medians and then the median of the six paired speed ratios. FD includes material setup and sampling. Its internal timer excludes output buffer allocation. Disk output, Python imports and offline training are excluded.

JEPA was **10.48× faster** on this comparison. Typical component times were 3.1 ms for kernel weights, 678.3 ms for the spatial map and 19.4 ms for recurrence plus output. The one-time library setup was 0.67 s. The training simulations took 564 s in total including disk writes. This alone is roughly 85 shots’ worth of warm savings, before packing, fitting and development. Comparable direct and DMDc times show why the speedup cannot be credited to JEPA.

## Reproduction and limitations

The quick checks read reference norms, residual norms, gathers and stored projections. They verify the arithmetic of the main scores. The P/S diagnostic fields in the small archive are stored summaries. Full recomputation requires the FD volumes. To rebuild everything, run the following in a **disposable clone** with Python 3.12, a C++17 compiler and Apple Accelerate or OpenMP with OpenBLAS. Allow at least 8 GB of scratch space. This replaces model weights, scores, timings, the manifest and the report in that clone. The report describes the published experiment. Check its text if a different host changes results.

```sh
python -m pip install -r transfer/requirements.txt
sh mobile/reproduce.sh
```

[The FD generator](reference.py) checks byte-level inputs, hashes and extension overlap. [The archive](archive.py) saves the spatial basis as well as its coefficients to preserve their relative signs across platforms. [The checks](check.py) measure training separation, zero response, linearity, x/y exchange and long-run decay. [The isolated test](standalone.py) uses only a fresh input and the forecast modules and weights, then compares a section and the receiver gather with the published prediction. Hardware, software and reduction order can change retrained weights.

**The next scientific question** is whether a model that exchanges information between local latent states can retain the late wavefield and beat matched direct and DMDc alternatives. A transition with spatial interaction and a shared local decoder would directly address the measured limitation of the present fixed span.
