# Can JEPA improve a solver-free seismic forecast?

[Seven-page report](Solver-Free-JEPA.pdf) · [Decision rule](PROTOCOL.md) · [Replication plan](REPLICATION_PLAN.md) · [All paired scores](results/replication.json)

**The model can produce a complete 3D shot from geology and a prescribed source alone. The JEPA objective made little difference to its accuracy.** Across 16 new synthetic Earth models, the median paired reduction in error was 0.235% against direct waveform prediction and 0.008% against waveform-only training. Neither the first eight shots nor the eight-shot replication passed the 5% criterion.

## Run a forecast

Use Python 3.12 in the repository root. The trained weights are included. No C++ build, simulation archive, observed wavefield or fitting step is needed for a new shot.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r transfer/requirements.txt
python free/graph.py --case G4 --arm jepa --seed 17 --out forecast.npz
python free/graph.py --case G4 --arm direct --seed 17 --out direct.npz
```

Choose an unused output path. Available cases are [F1–F8](BANK.md) and [G1–G8](REPLICA.md). Choose a training seed from 17, 43 and 83. To run your own shot, create the six arrays in the [input example](../transfer/CUSTOM.md) and use the following command.

```sh
python free/graph.py --input shot.npz --out custom.npz
```

The 32 m input grid has 80 depth levels and 96 points on each horizontal axis. Each solid rock has vertical P and S speeds, density and three Thomsen parameters. The symmetry axis remains vertical (VTI). Source coordinates are in meters. The input also specifies a Ricker peak frequency, a force and a symmetric moment tensor.

```python
import numpy as np
with np.load("forecast.npz", allow_pickle=False) as shot:
    # Vertical displacement in a depth section at 0.80 s relative to the source peak
    print(shot["volume_time_s"][39], shot["u_xyz"][39, :, 24, :, 2].shape)
    print(shot["uz"].shape)
```

The volume contains 70 snapshots at 40 ms intervals, in the order time, depth, y, x, component (70 × 39 × 48 × 48 × 3). The components are x, y and z. The vertical receiver gather contains 140 times at 20 ms intervals and 96 receivers along x at y = 1,536 m and depth 160 m. Both data products include coordinate axes. Times are relative to the source peak. Output amplitudes use the project's simulation units.

## What runs at inference

The [neural operator](graph.py) takes samples of elastic properties along source-to-site links, around the link midpoints and through depth. It exchanges learned features within groups of eight nearby sites. Six channels predict delays and complex amplitudes, with four direct distances and two surface-image distances as geometric inputs. Source effects are linear in force and moment at fixed location, frequency and medium. A second exchange mixes the signed Cartesian signals. The network predicts 24 complex frequency coefficients per component, then a fixed sine and cosine readout synthesizes the record.

This is a **fixed-duration forward operator**. Its latent representation supports a whole recording interval. It has no tested ability to continue a wavefield indefinitely or to enforce exact arrivals or boundary conditions. It runs without a finite-difference update, numerical traveltime solve, reference response or feedback of decoded waveforms. The [earlier rotation model](../transport/README.md) retained an explicit elastic update.

## What the experiment isolates

Thirty-one historical shots supplied training data and four supplied validation data. Each of six objectives used the same 36,090-parameter inference graph, 4,000 optimizer updates per seed and validation selection among 16 checkpoints. Within a seed the initial graph and sampled batches match. The [training code](train.py) fits signed waveforms in every arm. A training-shot RMS factor scales the loss inputs. It never enters deployment.

JEPA adds a predictor that maps an encoded forecast to 16 features of the withheld reference. The target encoder receives no gradient and moves 2.5% toward the online encoder at each update. All auxiliary methods add 4,093 trainable parameters and the same covariance regularizer. The direct head predicts 70 samples and uses a different hidden width and normalization. The [frozen nonlinear control](fixed.py) changes only the target encoder update, making it the closest comparison. We added it after F and before scoring G.

| Training objective or benchmark | CLI arm | 3C error | Late 3C error | Line error | Paired JEPA gain | JEPA wins |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| JEPA with a moving target | `jepa` | 56.324% | 71.842% | 42.503% | — | — |
| Waveform only | `wave` | 56.294% | 72.459% | 43.773% | +0.008% | 8/16 |
| Direct waveform target | `direct` | 56.421% | 71.888% | 42.981% | +0.235% | 11/16 |
| Fixed principal directions | `pod` | 55.529% | 73.581% | 45.088% | +1.216% | 13/16 |
| Random orthonormal target | `random` | 56.768% | 72.185% | 44.748% | +0.554% | 14/16 |
| Frozen nonlinear target | `fixed` | 56.653% | 71.936% | 42.533% | +0.279% | 10/16 |
| Earlier reduced elastic solver | separate | 2.595% | 4.249% | 1.814% | — | — |

The primary error is the L2 norm of the signed displacement residual divided by the reference norm across **all** samples, sites and components. Predicting zero motion gives 100%. The late window starts just after 0.8 s and ends at 2.0 s. The references use 2.5 ms steps on a 32 m elastic mesh with a free surface and absorbing sides and base. Sampling screens are included in both case manifests. Grid convergence was not established for these 16 shots.

For the error columns we average errors over the three training seeds within each shot and then take the median over shots. For the paired gain we first compute `100 × (1 − JEPA error / control error)` per seed and shot, average over seeds, then take the shot median. The median of paired ratios can favor JEPA even when the separate medians favor POD. The solver has different training and inference costs and is an external accuracy benchmark.

The direct comparison gave +0.193% on F and +0.395% on G. One of the three pooled seed medians favored direct prediction. The two-sided sign-flip sensitivity analysis uses eight geological family means. The smallest p-value among the five contrasts was 0.0469 before adjustment and 0.2344 after Holm adjustment. This analysis assumes exchangeable signs and is exploratory. Each family contains two distinct Earth realizations, one with an oblique force and one with a double couple. Material geometry, location, orientation and frequency change together. The peaks are new within an overlapping band. Field data, new rock classes and frequency extrapolation remain untested.

## Where accuracy is lost

- **Scattering.** On three earlier paired salt-lens interventions, the error in the *change* in motion exceeded 100% in every case. The graph responds to geology, yet predicting zero change would have been more accurate. See the [diagnostics](results/audit.json).
- **Amplitude and timing.** On a sampled subset of F for seed 17, allowing independent packet coefficients fitted to the known answer reduced error from 57.33% to 12.73%. This retrospective [capacity check](span.py) relaxes source constraints. Flexible amplitudes can compensate for timing errors. The fit cannot be used for forecasting.
- **Representation.** A [separate test](PROBE.md) of the frozen encoders found 69.01% error for JEPA against 61.85% for direct prediction when both were given the same input and limited labels.
- **Cost.** On four timed F shots, median wall times were 0.599 s for JEPA, 0.576 s for direct and 1.687 s for the reduced solver. The [timing record](results/timing.json) covers in-memory prediction including output synthesis on one Apple silicon Mac. PyTorch used one thread and the native solver used its own timer. The neural methods share deployment operations. The results do not establish a JEPA speedup or a gain at equal accuracy.

A useful next test would train every arm on the signed difference between otherwise identical Earth models with and without buried structures. This would test the amplitude, polarity and timing of scattered energy separately from the stronger direct wave.

## Reproduce the evidence

From the repository root, with the environment active, these commands verify the archived split, models, scores and diagnostics, replay three forecasts, and rebuild the report.

```sh
sh free/check.sh
python free/paper.py
```

The [isolated deployment test](isolated.py) also runs G4 from a custom input in a temporary directory containing only four Python files and one inference checkpoint. It checks the output axes, a vertical section, volume energies and the receiver gather after the child process exits. The compact archives contain energies, selected sections and receiver traces. The checks reconstruct the metrics from those records and compare fresh predictions with archived samples and volume energies. Full residual recomputation requires the simulation bank.

For full regeneration use a **disposable clone** with the [native build dependencies](../transfer/README.md) and several GB of free space. The following script overwrites models and measurements. It generates offline elastic references, fits all 18 models, scores both suites and runs the checks. With a complete historical development bank in `.runs/transfer`, add `--existing` to reuse that bank. The F and G cases are still generated. Floating-point reductions and timings vary with hardware.

```sh
sh free/reproduce.sh
python free/paper.py
```

The [pilot model manifest](results/frozen.json), [frozen control manifest](results/fixed/manifest.json), [pilot results](results/summary.json) and [replication results](results/replication.json) preserve the fitted models and the scoring sequence. The decision records are internal study plans. Neither is an external preregistration.
