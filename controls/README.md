# Matched whole-record controls on layered 3D media

The question here is whether predicting a learned representation during training improves the signed elastic displacement record. The two frozen packet models provide a separate comparison alongside the recurrent experiment. The packet models generate the whole time history in a single forecast. Their late-time errors measure waveform fidelity and cannot be attributed to accumulation of recurrent errors.

[Field and timing results](scores.csv) · [Summary and complete case lists](summary.json) · [Replay code](compare.py) · [Inference implementation](packet.py)

These comparisons share the low-frequency limits of the [feasibility study](../README.md). The model families saw different training data. Their results cannot tell us how the recurrent model would respond to a larger training set.

## Labeled comparison sets

Use `common_test_vti` and `common_test_iso` for comparisons against the recurrent method. Each set has 31 shots on 25 distinct lithology grids. N1–N3 and Y1–Y3 provide basin and channel cases. B1–B9 repeat three structures for three shots each. F1–F8 and G1–G8 cover eight further structural families. This comparison is retrospective. The packet study previously reported F and G. The two media versions of each shot share a structure and source, so they cannot count as independent realizations.

The packet weights came from [an earlier experiment](https://github.com/tamiminaser/seismic-jepa/tree/f32f028da38dbe39fc4e532fb08348e2e1060640/free). The control training set was larger and different from the recurrent training set. The recurrent experiment fitted T1–T12, D1–D3 and Z1–Z6 in their original VTI versions, leaving the corresponding isotropic simulations as a separate paired evaluation. The packet [training split](https://github.com/tamiminaser/seismic-jepa/blob/f32f028da38dbe39fc4e532fb08348e2e1060640/free/data.py) included **T1–T6, D1–D3, X01–X12, Z1–Z6 and W1, W2, W5, W6**. Packet model selection used V1, V2, W3 and W4. The original fits used materials with vertical transverse isotropy (VTI). Setting the anisotropy parameters to zero creates a layered isotropic counterpart with the same map.

- `recurrent_test_*` shows all recurrent test shots for coverage. These include X and W cases used in packet fitting or selection. Exclude these from packet generalization claims, including corresponding isotropic layouts.
- `common_test_*` excludes those previously seen structures. This controls evaluation membership. Different training data, decoder choices and architectures preclude attribution to JEPA across model families.
- `F_G_*` isolates the original 16 packet evaluation shots and their separate isotropic counterparts.
- `probes_*` covers controlled interventions. The X variants alter a training source or add a buried lens to a training layout. The P pair tests sensitivity to the depth of a buried contrast. See [reflection analysis](../reflections/).
- In `scores.csv` the `split` column is the recurrent partition. The `packet` column independently labels prior packet use, including shared training and validation maps for the isotropic variants.

## What is held fixed?

The deployed operator has 36,090 trainable parameters. It uses source position, frequency, vector force or moment tensor, material samples along the source-to-site segment, nearby off-path samples and depth summaries. Each group of eight sites exchanges local features, then Cartesian amplitudes. There is no communication across groups. Six wave packets use learned delays and amplitudes. Twenty-four positive frequencies carry two real coefficients per component and frequency. A fixed Fourier readout evaluates signed motion from these coefficients. The method consumes no observed prefix and runs no physical solver at inference.

A volume has 11,520 disjoint 2 × 2 × 2 groups with 92,160 slots including a repeated bottom plane. The decoded displacement field retains 89,856 distinct sites and three components. The line has its own query pass using 48 eight-site groups to extract 96 vertical receiver traces. The projection heads are training-only.

Both arms shared the graph, initialization by seed, training shots, sample order, waveform supervision and optimization budget. Each fit used 4,000 AdamW steps. The checkpoint with the lowest mean validation error was selected from evaluations every 250 steps. The JEPA auxiliary loss predicts 16 target-encoder features from a teacher updated with 2.5% of the online weights at every step. The direct arm uses an equal-parameter head to predict 70 waveform values. Their auxiliary output dimensions and normalization differ. This comparison measures the combined training choice and cannot isolate the teacher update alone. See the original [training code](https://github.com/tamiminaser/seismic-jepa/blob/f32f028da38dbe39fc4e532fb08348e2e1060640/free/train.py) and [protocol](https://github.com/tamiminaser/seismic-jepa/blob/f32f028da38dbe39fc4e532fb08348e2e1060640/free/PROTOCOL.md).

## Measurements

All errors are percentages. Subtract signed predictions and FD values before squaring, sum over the chosen samples, divide by the sum of squared FD displacement in that same window, then take the square root and multiply by 100. No fitted gain, time shift or restart enters the forecast. The volume and receiver line are scored separately.

| Window | Physical time relative to the pulse peak | Samples |
| --- | --- | --- |
| Full | (−0.8, 2.0] s | 70 volumes and 140 line samples |
| Late | (1.2, 2.0] s | 20 volumes and 40 line samples |
| Bins 1–7 | Seven consecutive 0.4 s intervals from −0.8 s to +2.0 s | 10 volumes per bin |

Average the individual percentages for seeds 17, 43 and 83 within each shot, then report the median over shots. The paired gain is 100 × (1 − JEPA error / direct error) computed on those per-shot seed means. A positive value favors JEPA. The original packet protocol averaged the three seed-specific gains. The replay uses a ratio of mean errors to match the recurrent comparison. `map_gain_pct` averages the paired gains over repeated shots of one lithology grid before taking a median over distinct grids. Similar structural families may still be correlated. These are descriptive summaries.

Timing uses one measured seed-17 forecast per case and arm, after a warm-up for each arm in each process. The execution order alternates by case index. We time feature generation, graph inference and in-memory reconstruction of both outputs. We exclude checkpoint loading, file writes, scoring and FD reference generation. The untimed additional seeds share precomputed volume input features. A single PyTorch compute thread ran on a shared CPU while other calculations were active. The times characterize this replay and do not support conclusions about small timing differences or equal-accuracy speedups.

## Reproduce

Run from the repository root. Reading the supplied [per-frame squared norms](observations.npz) and validating all six checkpoint digests requires only NumPy and Python 3.12.

```sh
python controls/compare.py
python controls/test_compare.py
```

To regenerate predictions, first prepare the [layered FD references](../geology/simulate.py). Install PyTorch 2.8.0 in the project environment. In a clean copy run

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python controls/compare.py --run --collect
```

The script stores per-shot results under `controls/.runs/` and saves the P traces for the reflection analysis as `matched.npz` under the corresponding FD case directories. `--collect` checks raw input agreement, medium, split and FD array hashes, then replaces the generated archive, summary and CSV. Use `--resume` to keep completed cases after interruption and `--wait 7200` to wait up to two hours for pending FD results. Run `python controls/compare.py --collect --partial` for a provisional table. An incomplete summary names every outstanding case in `pending`. Never compare a partial subset with the full benchmark.

Run `python controls/shared.py` after both analyses are complete. It matches the FD volume and receiver file digests, checks every frame's FD norm across both operators, both arms and all seeds, then tabulates the common test shots. The `--scratch` option prints a provisional comparison from the intersection of completed local predictions.

The six [checkpoint digests](weights.json) are extracted from the pinned [manifest](https://github.com/tamiminaser/seismic-jepa/blob/f32f028da38dbe39fc4e532fb08348e2e1060640/free/results/frozen.json). The [prior full-record ratios](replication_reference.json) come from the original [replication record](https://github.com/tamiminaser/seismic-jepa/blob/f32f028da38dbe39fc4e532fb08348e2e1060640/free/results/replication.json). They check numerical reproduction of F and G with the same weights and data. Compare only the full-record errors to that file. All late scores here are recomputed on the final 0.8 s.
