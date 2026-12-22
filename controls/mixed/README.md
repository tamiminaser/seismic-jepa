# What changes if the fit sees both elastic material regimes?

The primary recurrent fit learned from layered media with vertical transverse isotropy (VTI). Its isotropic test therefore combines a change in geologic structure with a change in elastic behavior. This sensitivity asks how much the same predictors change when the training set includes the corresponding layered isotropic materials. It also checks whether any benefit remains specific to JEPA.

[Recurrent experiment](../../model/train.py) · [Mixed fit and scoring](experiment.py) · [Replay](replay.py) · [Per-shot results](scores.csv) · [Tables](summary.json)

**What stays fixed.** Pairing 21 VTI shots with their isotropic twins gives 42 trajectories on the same 18 training grids. The number of transition samples is unchanged. This tests sensitivity to the elastic law. Measuring the effect of new geological examples requires a [separate learning curve](../../RESEARCH.md#testing-bandwidth-and-training-scale).

## What the rerun found

Adding matched isotropic records gave both objectives small improvements in isotropic volume error. The direct control benefited more. The median paired full-volume gain from mixed training was 0.41% for JEPA and 1.15% for direct on the isotropic shots. It was −0.33% and −0.60%, respectively, on VTI shots. The table shows the median of individual shot errors, so comparing its entries can differ from computing paired gains.

| Material | Training | Objective | 3D error | Late 3D | Line error | Late line | Time (s) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| VTI | Original | JEPA | 70.98% | 78.44% | 73.82% | 81.29% | 0.246 |
| VTI | Original | Direct | 70.52% | 76.85% | 72.23% | 81.96% | 0.245 |
| VTI | Mixed | JEPA | 71.57% | 79.89% | 74.59% | 83.34% | 0.242 |
| VTI | Mixed | Direct | 71.69% | 78.28% | 73.84% | 84.99% | 0.241 |
| Isotropic | Original | JEPA | 72.17% | 79.14% | 66.68% | 75.93% | 0.247 |
| Isotropic | Original | Direct | 71.39% | 78.37% | 61.87% | 74.66% | 0.243 |
| Isotropic | Mixed | JEPA | 70.98% | 79.03% | 66.76% | 75.37% | 0.242 |
| Isotropic | Mixed | Direct | 70.60% | 77.09% | 67.89% | 76.40% | 0.244 |

Within the mixed fit, JEPA reduced full-volume error on 8 of 49 VTI shots and 5 of 49 isotropic shots versus direct. Its full receiver-line error was lower on 33 and 32 shots, respectively. The two outputs therefore give different impressions of the same predictions.

For the P1 minus P2 vertical trace at 832 m depth, mixed JEPA reproduced only 0.43% of the FD difference norm in the VTI reflection window and 0.77% in the isotropic window. The corresponding signed residual errors were 100.37% and 100.49%. Adding isotropic training data left the buried-interface response poorly resolved.

## Matched design

| Quantity | Original training | Mixed training |
| --- | ---: | ---: |
| Layered VTI cases | 21 | 21 |
| Layered isotropic cases | 0 | 21 |
| Distinct lithology grids | 18 | 18 |
| Transition rows per case | 7,500 | 3,750 |
| Total transition rows | 157,500 | 157,500 |
| Sampled messages per direction | 60,000 | 60,000 |
| Neighbor directions | 6 | 6 |
| Seed in this analysis | 17 | 17 |
| Ridge coefficient | 0.06 | 0.06 |

The 21 base cases comprise T1–T12, D1–D3 and Z1–Z6. D1–D3 vary source depth on three existing grids. Each additional isotropic case uses the same depth-dependent lithology map, vertical P and S speeds, density, source position, force or moment tensor and peak frequency. The three anisotropy parameters vanish. All inputs have internal material boundaries. Each training target is a full 3D finite-difference solution sampled at the benchmark times.

The mixed fit uses a private instance of the primary trainer. We refit its common block basis and receiver readout on all 42 cases, sample a single shared transition design, then fit the JEPA and direct objectives using the same data, seed and penalty. Both objectives see the same sampled neighbors and future lags. The 60,000 pairs in each direction are sampled across the training bank. Every pair supplies targets one, two and four frames ahead. Only training changes. A forecast uses the recurrent latent graph and prescribed source and geology alone.

**Interpretation is limited.** The transition and edge sample counts stay fixed, while the mixed trial uses twice as many FD trajectories for the basis and readout. Changing the bank also changes the draws of time, block and trajectory indices. This is one retrospective seed. It assesses sensitivity to the available training data and does not isolate a causal effect of anisotropy, estimate seed uncertainty or replace the primary three-seed experiment.

## Evaluation

We rerun the saved primary seed-17 checkpoints alongside the two mixed checkpoints. The comparison includes 49 held-out VTI cases and 49 corresponding isotropic cases, each set spanning 43 distinct lithology grids. Identical layouts across media remain paired. No repeated training layout enters this test set. Four layered reflector probes P1, P2, P1i and P2i are scored separately. The P1 minus P2 traces use the same signed reflection windows as the [reflection study](../../reflections/), with a central borehole sample at 832 m depth and a line sample at 160 m. The raw time series for both probes, media and all four model variants are in [measurements.npz](measurements.npz).

For each shot, sum the squared signed residual over the chosen window, divide by the summed squared FD signal and take 100 times the square root. The volume uses all three displacement components. The line uses the vertical component only. The full window contains 70 volumes or 140 line samples from after −0.8 s through +2.0 s relative to the source peak. The late window contains the last 20 volumes or 40 line samples, after +1.2 s through +2.0 s. The test summaries report medians of shot errors.

The paired gain for each shot equals 100 times one minus the candidate error divided by its comparator error. Positive values favor the candidate. Each contrast reports the median paired gain, number of wins and median by grid after averaging gains over repeated sources on each grid.

| Contrast | Candidate | Comparator | Question |
| --- | --- | --- | --- |
| `training_jepa` | Mixed JEPA | Primary JEPA | Does changing the training bank help JEPA? |
| `training_direct` | Mixed direct | Primary direct | Does the direct control benefit too? |
| `jepa_primary` | Primary JEPA | Primary direct | How do the two objectives compare with VTI-only training? |
| `jepa_mixed` | Mixed JEPA | Mixed direct | How do the two objectives compare with paired training? |

The four model variants take turns going first in a cyclic order by roster index. Each is warmed once per process. A timed forecast includes construction of the source features, propagation, full volume reconstruction and receiver readout. File I/O, scoring and model loading fall outside this interval. The timings use a shared machine with other simulations active. Treat small timing differences as inconclusive. Training stage times and FD fingerprints are stored in the [training record](weights/training.json).

## Reproduction

From the repository root, use the same Python and NumPy environment as the main study. To verify the published tables, checkpoints and primary FD digests, run

```sh
python controls/mixed/test_mixed.py
python controls/mixed/replay.py --crosscheck
```

The replay reads compact per-frame squared norms. The cross-check also compares the primary FD hashes for all 42 training cases, all 102 evaluation inputs and the reference and residual norms of all 204 rerun primary forecasts with [the main archive](../../results/measurements.npz). Omit `--crosscheck` for the independent table replay.

To refit, prepare the [layered references](../../geology/simulate.py) and install the repository requirements including SciPy. The following command replaces only this sensitivity's weights and measurements.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python controls/mixed/experiment.py
```

Use `--reuse-weights` to run only forecasts from supplied weights. Use `--resume --wait 7200` to resume interrupted work while FD inputs arrive. Per-case scratch records stay under `controls/mixed/.runs/`. After fitting, `python controls/mixed/replay.py --scratch` prints the completed subset and identifies its size. Only complete runs write the published tables.
