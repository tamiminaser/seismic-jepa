# Spatial reconstruction without time prediction

For each FD snapshot, project each 4 × 4 × 4 block of three-component displacement onto the fixed 48-vector training basis and immediately expand it. Remove the repeated depth plane before scoring. This isolates the 192 → 48 → 192 round trip. The 12-component JEPA messages and receiver-line decoder are outside this path.

[Paired measurements](pairs.csv) · [Family, source and grid summaries](summary.csv) · [Paper, Appendix A](../Seismic-JEPA.pdf)

## Findings

![Full-volume reconstruction error by matched shot and source type](paired.png)

The median relative error is 2.40% for isotropic elasticity and 2.18% for VTI. The 90th percentiles are 4.30% and 4.12%. Across 49 pairs, 46 have a higher isotropic error and the median paired difference is 0.157 percentage points. The fixed basis was fitted to VTI shots. Repeated sources share grids, and the 49 pairs represent 43 distinct maps. Taking a median per grid before the overall median gives the same rounded values.

Radial sources have the largest median errors (5.02% isotropic, 4.54% VTI) but only four pairs. In the salt model B1 the isotropic force shots B1i and B4i give 1.63% and 2.10%, while radial shot B7i gives 5.03%. Position also changes. This comparison cannot separate source type from acquisition geometry. Each family has only two to four pairs. The benchmark spans peak frequencies of 1.31–2.19 Hz. These results do not establish performance at higher frequencies or resolve errors in individual weak arrivals.

## Reproduce the analysis

From the repository root with NumPy 2.3.5, run

```sh
python reconstruction/analyze.py --check
```

Omit the flag to regenerate both CSVs. This reanalysis uses the original per-frame squared norms from results/diagnostic.npz, calculated by benchmark/diagnose.py. It checks all 98 projection scores and late scores against results/diagnostic.csv and matches source coordinates, type, frequency and geological hash using geology/manifest.csv. No forecasts or refitting are needed.

Each score is 100 times the square root of total squared residual divided by total squared FD displacement. Sum over 89,856 output sites, three components and 70 frames, or the last 20 frames for late scores. Each shot contributes one score per medium. Percentiles use linear interpolation. In pairs.csv the VTI key is pair and the isotropic key appends i. Positive differences mean greater isotropic error. In summary.csv p0 and p100 are extrema, p50 is the median, and ISO_higher counts positive differences.

## Optional replay from raw wavefields

Use the repository build dependencies and the following commands to regenerate a pair and compare directly with the archive. Supply any held-out case IDs to both commands for a larger replay. The last three columns give the relative errors of each displacement component. The replay checks the total against the archived value within 0.005 percentage points.

```sh
sh geology/build.sh
python geology/simulate.py B1 B1i
python -m reconstruction.replay B1 B1i
```

## Publication verification

On December 23, 2026, all 98 retained finite-difference displacement volumes were independently read from the local simulation archive and projected and expanded using the original fitted basis. The recomputed full-volume and late-time relative errors matched the archived projection scores (maximum full-volume difference: 0.0 percentage points). This checks the round trip from the saved wavefields; it is not a new finite-difference simulation or a new predictor experiment.
