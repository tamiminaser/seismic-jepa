# Can a learned latent model transfer to a new Earth?

A seismic forward model should respond to a changed fault, a different source position or a different mechanism without a calibration shot. We tested whether a Joint Embedding Predictive Architecture (JEPA) makes that possible at lower computational cost than competing methods.

**The strongest practical result comes from a reduced spatial solver.** It reaches 2.636% median volume error with ordinary waveform training. The matched JEPA objective reaches 2.643%. The solver-free oscillator predictor is fast, yet it fails badly outside its training distribution. These data do not establish a JEPA-specific speed or accuracy advantage.

[Main paper](../Seismic-JEPA.pdf) · [Technical report](Transfer-Study.pdf) · [Inspect the shots offline](Transfer-Explorer.html) · [View the scores](results/scores.csv) · [Supply your own model](CUSTOM.md)

## What was actually tested?

Six synthetic basins supply training shots, two more supply validation, and twelve new 3D VTI models test simultaneous changes in structure, material properties, source coordinates, mechanism and peak frequency. They include normal faults, a salt canopy and thrusts. Every test uses a new shot from rest. Reference fields are for evaluation only. No test-specific fitting, response library or recorded traces are required.

| Method | Median volume error | Median late error | Median seconds | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Direct 32 m elastic FD | Reference | Reference | 29.717 | 1.00× |
| Fixed reduced FD | 2.954% | 4.695% | 2.049 | 14.80× |
| Tuned reduced FD | 2.676% | 4.350% | 2.200 | 13.51× |
| Reduced, field supervision | 2.636% | 4.333% | 2.225 | 13.35× |
| Reduced, JEPA target | 2.643% | 4.348% | 2.331 | 12.59× |
| Tuned FD + temporal FNO | 2.659% | 4.385% | 3.468 | 8.57× |
| Solver-free, field supervision | 130.52% | 157.46% | 0.653 | 46.42× |
| Solver-free, JEPA target | 134.20% | 164.29% | 0.665 | 45.59× |

Errors are shot medians over 12 cases. An error of 100% is the result of predicting zero motion. The late window covers (0.8, 2.0] s. [Timing](results/bench.json) uses X01, X08 and X10 on one Apple Silicon CPU. Speedup is the median of three within-case time ratios, so it can differ from dividing two medians. Each learned method had two timed trials per shot, each direct solve one. The FNO includes a new coarse solve and predicts the sampled volume only. The training objective has no inference-time cost in either matched pair.

The two-stage method trains an encoder on 10-sample windows, predicting the representation of the next 10 samples using an exponential moving average target. A frozen teacher then defines a loss for the propagator. The neural teacher is absent at inference.

- **Solver-free** `modal_ema` uses geology, wavelet and forcing to predict site-specific complex amplitudes. Fixed phase rotations advance 16 modes per component. This compresses time over a specified 2.8 s record. Sites do not exchange waves after initialization. Only this model family avoids a spatial solver.
- **Reduced spatial** `jepa` advances a staggered lattice with a memory state and twelve fitted correction coefficients. It never reconstructs the reference mesh inside its time loop. It still runs a reduced spatial finite-difference solver.
- **Controls** include matching field and direct-future training, alternative temporal metrics, a no-memory fit, an inherited reduced operator and a spectral neural correction. The POD comparator is a packet projection in the loss. The FNO mixes time and local neighborhoods. Comparisons with a full spatial Galerkin scheme or a large 3D neural operator remain open.

## Run a forecast

Use Python 3.12 from the **repository root**. The Python-only modal route needs no compiler. Native projections and the FNO also use a C++17 compiler with Apple Accelerate on macOS or OpenMP and OpenBLAS on Linux. Measurements here are from macOS.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r transfer/requirements.txt
python transfer/src/predict.py --case X01 --method modal_ema --out modal.npz
python transfer/src/predict.py --case X01 --method field --out field.npz
python transfer/src/predict.py --case X01 --method jepa --out jepa.npz
```

To run your own case, follow the [six-array NPZ example](CUSTOM.md). Choose an unused output filename. The default setup uses fixed spatial dimensions, uniform 32 m geological sampling, a vertical symmetry axis and a smoothed Ricker load. Geologies and frequencies outside the tested support have no reliability guarantee.

```sh
python transfer/src/predict.py --input shot.npz --method field --out custom.npz
python transfer/src/predict.py --help
```

The output contains `u_xyz` with axes time, depth, Y, X and component, shape `(70,39,48,48,3)`. The vertical displacement line `uz` has 140 time samples at 96 receivers for methods offering it. Time is relative to peak wavelet amplitude and depth is positive downward. Each full forecast occupies about 76 MB.

## Inspect and reproduce

Download [Transfer-Explorer.html](Transfer-Explorer.html) using GitHub's raw download button and open it locally. It reads its own embedded data. The [paper](Transfer-Study.pdf) includes vertical sections from three shots. The small [measurement archive](results/observations.npz) retains component energies, receiver waveforms and selected sections. It supports rescoring without shipping the full simulation bank.

```sh
sh transfer/check.sh
python transfer/src/score.py --check
```

To regenerate the entire study use a disposable clone, allow at least 10 GB of working space and install pdfLaTeX with the packages in [the source](Transfer-Study.tex). The following script replaces model weights and result files, including benchmark timers. It runs the original reference bank, training, inference, auxiliary force and lens experiments, seed repeats, CPU timing, depth follow-up and fresh cases. Model selection can vary across hardware and PyTorch versions.

```sh
sh transfer/reproduce.sh
```

To rebuild the paper alone from the included measurements, use `sh transfer/paper.sh`. To regenerate the viewer use `python transfer/src/explorer.py`.

## Why the solver-free predictor fails

1. **A restriction on force response.** At three test positions, six auxiliary simulations complete three orthonormal force triplets. Projecting the numerical response onto the oscillator time span and five cylindrical channels gives an irreducible 11.33–13.23% pooled error. The bound applies across the three directions jointly. The fitted errors are much larger. See the [derivation and checks](CAPACITY.md).
2. **Missing geological context.** In three paired experiments a buried salt lens changes the recorded wavefield while the direct-ray encoder receives exactly the same inputs at every evaluated point. The [paired measurements](results/reflector.json) imply an unavoidable 5.63–8.64% late receiver error, even with unlimited training on those features.
3. **Training sensitivity.** Two more [seed pairs](results/replicates.json) favor the EMA target over waveform regression, reversing the primary result. Against a direct-future teacher their paired gains are +2.11% and −0.18%. These repeats reuse the test shots.

The main comparisons and decision rule appear in the [analysis plan](PROTOCOL.md). The [depth experiment](DEPTH.md) was designed after examining the original scores and uses separate checkpoints. Adding three deeper training shots reduced median solver-free EMA error from 134.20% to 58.98%. The expanded waveform control achieved 58.46%. The extra depth coverage and additional training examples changed together. On three [fresh channel models](results/depth/fresh.json) the expanded EMA error fell from 202.88% to 71.91% by median, while the expanded field control reached 68.75%. The field control had lower error on all three. See [case definitions](CASES.md), [oscillator design](MODAL.md), [spectral comparator](FNO.md) and [related work](PRIOR.md) for details.
