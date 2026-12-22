# Fixed layered benchmark

The unit of assessment is a prescribed seismic shot in a three-dimensional elastic Earth. Every map contains vertical impedance changes. [Inventory and split](../geology/manifest.csv) · [Method](../model/README.md) · [Reproduce](../REPRODUCE.md)

**Scope of inference.** Computational cost limited this pilot to low-frequency shots and a small training bank. The 1.31–2.19 Hz test peaks and 18 training grids define the evidence for the primary fit. Neither the thousands of correlated local samples nor the three fits measure how accuracy scales with new geology. The [proposed learning curves](../RESEARCH.md#testing-bandwidth-and-training-scale) require separate experiments.

## Evaluation contract

Keep the 84 base configurations and both constitutive laws. The main experiment fits 21 layered VTI trajectories and selects one penalty on V1–V3. It evaluates 49 held-out VTI cases and the corresponding 49 layered isotropic cases. These 49 source and map combinations represent 43 distinct lithology maps. Source-only variants and buried perturbations are reported separately. The paired media are correlated. The benchmark is public and retrospective. Fresh generalization claims require new maps and a separate test set.

Run one forecast from zero states. Inputs are the prescribed force and tensor, source coordinates and frequency, 3D material labels and elastic properties. No measured boundary values, FD samples, solver steps, response calibration, amplitude fits or event alignment enter a forecast. All model types must use the same sampling and signs. Derive metrics on the original displacement samples before any viewer scaling.

### Signed products

| Product | Shape | Time window | Late |
| --- | --- | --- | --- |
| Volume | 70 × 39 × 48 × 48 × 3 | (−0.8, 2.0] s, every 40 ms | Last 20 volumes |
| Vertical line | 140 × 96 | (−0.8, 2.0] s, every 20 ms | Last 40 samples |

For each window, sum squared signed differences across all samples and divide by the sum of squared FD samples. Take the square root and multiply by 100. Both late windows begin strictly after 1.2 s. The score is a relative L2 error. A zero prediction scores 100%. A reversed waveform with correct amplitude scores 200%. Squared displacement is distinct from mechanical energy.

Average each error percentage over seeds 17, 43 and 83 within a shot. Then take the median across shots. Do not average predictions before scoring. The two after-fit interventions, diagnostic paths and browser replays use seed 17 only. Timing is collected on seed 17, once per query unless the timing panel states otherwise.

### Attribution

For each shot compare the matched direct, frozen or isolated arm to JEPA using 100 × (1 − JEPA error / alternative error). Positive values favor JEPA. For a second summary take the median within each exact lithology map, then across maps. Percentile intervals resample the resulting map medians 10,000 times with replacement using NumPy seed 241. The pooled contrast keeps both media on one map. These are descriptive intervals. They cannot account for geological family dependence or broad architecture selection. A difference of marginal medians can have the opposite sign from the median paired gain.

The two training targets differ in dimension and normalization. The frozen target arm uses a single eigensolve. Repeating that solve with a fixed teacher gives the same subspace. Within the packet comparison the matched arms use identical optimization budgets and different auxiliary targets. Between families the training cases and history parameterization differ. Exclude X and W from generalization comparisons to the packet model.

## Evidence and replay

| File | What it contains |
| --- | --- |
| [measurements.npz](../results/measurements.npz) | Per-frame sums for 2,352 primary forecasts and their reference metadata |
| [shots.csv](../results/shots.csv) | Full and late errors, runtime, role and FD provenance for all six arms and interventions |
| [groups.csv](../results/groups.csv) | Medians and volume spread by medium, source, geology and common holdout |
| [paired.csv](../results/paired.csv) | Matched gains, win counts and map resampling intervals |
| [drift.csv](../results/drift.csv) | Seven disjoint 0.4 s bins of volume error, FD squared-displacement fraction, norm ratio and cosine |
| [diagnostic.csv](../results/diagnostic.csv) | Projection, teacher-forced one-step and free predictions on each held-out case |
| [contrast.csv](../results/contrast.csv) | Signed effects of deep lenses and turning anisotropy on, including norm ratios and cosine |
| [anisotropy.csv](../results/anisotropy.csv) and [effects.csv](../results/effects.csv) | Exploratory three-seed target comparisons for VTI minus isotropic changes, with full and late windows |
| [validation.csv](../results/validation.csv) | Seven penalties and the three validation results for each, rounded to two decimals |
| [timing.csv](../results/timing.csv) | Regenerated reference comparisons and repeated forecasts on four examples, with [host information](../results/host.json) |
| [Reflection checks](../reflections/README.md) | Signed central and plane-averaged motion, including aperture sensitivity |
| [Other learned controls](../controls/README.md) | Matched fixed-record packet models and an [additional mixed training fit](../controls/mixed/README.md) |
| [Coarse elastic reference](../conventional/README.md) | Conventional positive control on 16 layered inputs |

In `measurements.npz`, for example, `X05__jepa_17_v` has shape (3,70). Its rows are FD squared norm, residual squared norm and prediction squared norm per volume frame. The `_l` suffix means the receiver line. `_sec` gives elapsed seconds for seed 17. `vol_hash` and `line_hash` identify the raw signed reference files. The tables mark unavailable original reference times as `nan`. There are three archival groups and a fresh simulation group. Historical and concurrent timings are unsuitable for a controlled speedup claim.

```sh
python -m benchmark.score
python -m benchmark.diagnose
python -m benchmark.contrast
python -m benchmark.anisotropy
python -m benchmark.host
python -m benchmark.verify
```

For example, check the late 3D X05 error directly.

```python
import numpy as np
with np.load("results/measurements.npz") as runs:
    u = runs["X05__jepa_17_v"][:, 50:]
    print(100 * np.sqrt(u[1].sum() / u[0].sum()))
```

The geophysical interventions use differences of signed fields before squaring. Their separate compact summaries reside in `contrast.npz`, `diagnostic.npz` and the [trace archive](../reflections/traces.npz). A blank cosine means one of the changes is identically zero. The signed reference at all sites cannot be recovered from squared norms. Regenerate those raw volumes with [the FD driver](../geology/simulate.py).
