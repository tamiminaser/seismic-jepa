# Fixed benchmark for 3D elastic propagation

Can a learned latent state carry the wavefield of a new source through a homogeneous isotropic solid? The [frozen manifest](manifest.json) specifies eight synthetic shots, their material and source inputs, sampling, the scoring windows, training seeds and reference digests. The shots were held out during fitting. Their scores are now public, so they serve as a fixed regression test. They cannot establish blind generalization to new geology.

**The late wavefield remains inaccurate.** These are errors against a numerical finite-difference (FD) reference. Both predictors start from rest and share the source model, handoff, readout and graph dimensions.

| Model | Full 3D | Late 3D | Full vertical line | Late vertical line | Warm time | Paired FD time / model time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Recurrent JEPA | 2.049% | 18.522% | 1.328% | 26.441% | 0.958 s | 14.02× |
| Direct supervision | 2.010% | 18.228% | 1.294% | 25.633% | 0.964 s | 13.94× |

The FD median was 13.908 s on the same Apple silicon host. Neither model met the internal 3% late target on any shot, for either product. Runtime ratios apply at the errors shown. Equal-accuracy acceleration and an advantage from the moving teacher remain unestablished.

## Verify the measurements

From the repository root, run the following commands with Python 3.12 and NumPy. The saved replay requires no solver, fitted model loading or new training.

```sh
python benchmark/score.py
python benchmark/test_score.py
```

[The scorer](score.py) checks the saved inputs against the manifest, recomputes all six windows per shot and seed from [squared norms](../engine/multiscale/results/observations.npz), verifies them against [the original scores](../engine/multiscale/results/scores.json), and checks the [raw timing trials](../engine/multiscale/results/timing.json). Use `python benchmark/score.py --write` to regenerate only the three derived files below. It leaves the frozen records untouched.

- [summary.json](summary.json) gives medians, pass counts and paired late-volume comparisons.
- [shots.csv](shots.csv) puts the errors, signal fractions and timing for each model and shot on the same row.
- [drift.csv](drift.csv) gives error within each 0.40 s interval, its share of the squared FD displacement and cumulative errors through its endpoint. These bins are descriptive diagnostics.

To recompute the residuals directly, regenerate the full FD outputs as described in the [reproduction guide](../REPRODUCE.md). Then run `python benchmark/replay_fields.py` to verify 168 forecasts across the seven training conditions, eight sources and three seeds.

## Read the scores

Times are physical seconds relative to the source peak. Each interval excludes its first endpoint and includes its last. The full record runs from −0.80 through +3.20 s. It contains 100 three-component volumes at 40 ms intervals and 200 vertical samples per receiver at 20 ms intervals. The late interval (+2.40, +3.20] s contains 20 volumes and 40 line samples. The training clock rescales time by Vs / 1700, with Vs in m/s. The FD and scored outputs use the physical clock.

For each signed field and window, divide the Euclidean norm of the residual by that of the FD field on the identical samples, then multiply by 100. No shifts or fitted gains enter the score. Average the three individual errors for seeds 17, 43 and 83 within each shot. Take the median over the eight shot means. Averaging predictions before evaluating them could conceal opposite errors.

Each window has its own denominator. JEPA volume error rises from 6.66% in (1.60, 2.00] s to 22.20% in (2.80, 3.20] s. At the median, the last 0.8 s holds 0.339% of the full FD squared displacement but 27.97% of the squared residual. These are sums of displacement squared, distinct from physical energy. The almost silent first interval contains only 6.49 × 10⁻⁹% of the vertical line's total FD sum of squares. Its very large relative error is especially sensitive to the small denominator. Keep that interval visible with its signal fraction. Rising relative errors alone cannot identify a unique cause such as phase drift or instability.

For paired gain, form 100 × (1 − JEPA error / direct error) within each shot, then take the median. The late-volume gain was −1.55%, with one win in eight shots and a descriptive 95% interval of −2.26% to −1.01%. The 20,000 resamples draw whole shots with all seeds together. The small, designed sample limits inference about other sources and rocks.

## Score a new forecast

Generate the raw FD references once for offline scoring. This requires SciPy, a C++17 compiler and Apple Accelerate on macOS or OpenMP and OpenBLAS on Linux. Allow about 1.6 GB for the reference bank, plus 216 MB per full double-precision forecast. The trained predictor can run independently of this step.

```sh
python engine/multiscale/references.py
python engine/multiscale/record_fd.py
python predict.py --case R4 --seed 17 --steps 100 --out R4_17.npz
python benchmark/evaluate.py R4_17.npz --shot R4 --seed 17
```

[The evaluator](evaluate.py) checks the shot metadata, coordinate axes, time samples, tensor shapes, finite values and raw FD digests. It reads `engine/.runs/multiscale/R4/long.vol` and `long.line` by default. Use `--fd PATH` for another parent directory holding R1 through R8. Exact digests can depend on compiler and platform. If they differ, report the new reference as a separate numerical run and keep the frozen manifest unchanged.

For a complete candidate, supply a directory of 24 NPZ files named `R1_17.npz` through `R8_83.npz` containing all combinations. Use the [forecast schema](../engine/multiscale/forecast.py) for the arrays and metadata. Give every file the same model identifier in `arm`. Report all seeds.

```sh
python benchmark/evaluate.py candidate/ > candidate-results.json
python benchmark/evaluate.py candidate/ --timing candidate-timing.json > candidate-with-time.json
```

The second form accepts fresh timing records in the [timing driver](../engine/multiscale/timing.py) format. Record the platform, seed 17, 100 volume frames, 200 line samples and a `runs` entry for each shot. Interleave one FD run with three warm evaluations of the candidate on the same host. Include shot setup, propagation, temporal interpolation and in-memory readout. Exclude training, compilation, loading and file writes. For each shot store the FD seconds in the one-item `fd` list and the three `initialize`, `forecast` and `seconds` measurements under the candidate identifier. The ratio uses that shot’s median warm trial before aggregating shots. Missing timings are labeled unmeasured. Never reuse the reported times for a new model.

## Controlled follow-up experiments

1. Keep R fixed for regression. Use separate development inputs for architecture selection, early stopping, window definitions and normalization. Save the training manifest, source list and checkpoint hashes before scoring. Report every failed case.
2. Hold the FD bank, source initialization, message dimensions, temporal history, decoder, optimizer updates, seed schedule and output grid constant. Compare a moving teacher with a frozen teacher, then remove the agreement term alone. A state-only control that inherits learned messages still contains prior JEPA training. A fully direct control removes it from both message learning and recurrent training.
3. Evaluate all methods from the prescribed source alone. True-state restarts and fitted gains may be reported separately as diagnostics. For attribution, compare shot-level gains against the matched controls and disclose training cost and readout cost. Keep short-window accuracy, late error and timing together.
4. Add layered isotropic, laterally heterogeneous and anisotropic cases in separately versioned suites. Hold out whole geological realizations and source families together. Keep R for comparability and reserve fresh unseen models for confirmatory claims. Check reference convergence and sampling before interpreting differences between objectives.
