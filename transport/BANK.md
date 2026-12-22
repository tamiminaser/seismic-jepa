# Six unseen synthetic Earth models

The W cases were defined before scoring the new models. Their [generator](bank.py) builds the Earth and source from a case ID without reading a wavefield. The [manifest](bank/design.json) records source vectors, moment tensors, per-case material checks and a digest of each lithology map plus rounded material table. Each structure has two distinct realizations, one oblique unit force and one symmetric double couple with unit Frobenius norm. Coordinates are in meters and depth is positive down.

| Case | Geological structure | x | y | Depth | Peak (Hz) | Mechanism |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| W1 | Buried karst | 1632 | 1952 | 576 | 1.69 | Force |
| W2 | Buried karst | 1088 | 1568 | 1248 | 1.31 | Double couple |
| W3 | Ring-fault caldera | 2016 | 1696 | 1312 | 2.19 | Force |
| W4 | Ring-fault caldera | 1376 | 864 | 448 | 1.73 | Double couple |
| W5 | Prograding clinoforms | 832 | 1312 | 832 | 1.58 | Force |
| W6 | Prograding clinoforms | 1728 | 2048 | 992 | 1.91 | Double couple |

- In W1 and W2, lower-speed sediment fills irregular depressions in a limestone layer and the overlying strata sag. All cells contain solid material.
- In W3 and W4, two curving ring faults displace a fast basement with a central uplift. Sediment fills the depression. This idealized structure tests steep lateral contrasts.
- W5 and W6 have five overlapping sigmoidal foresets with along-strike relief and tapering sand units.

The three synthetic families retain the [previous suite’s](../transfer/CASES.md) ten rock classes and vertical transverse isotropy. Layer geometry, orientation and elastic parameters change per model. Between 43.2% and 55.2% of the 737,280 lithology labels differ from the closest earlier T, V, X, Y or Z model, measured separately for each W case. All W source coordinates, normalized mechanisms up to sign and peak frequencies are distinct from those used in T, D, V, X, Y and Z. W2 and W3 extend the historical 1.36–2.13 Hz range. Their Ricker spectra still overlap earlier spectra. The two shots in a family differ in several variables, so these cases test joint transfer and cannot isolate the effect of just one change.

## Reference and frozen controls

Each [reference](../transfer/src/run.cpp) is a separate 3D elastic run from rest with a 32 m grid, 2.5 ms steps, a traction-free surface, and outgoing conditions on the sides and base. Across all W cases and each complete material table, the minimum spacing count at 2.78 times the peak frequency is 6.61 grid intervals per wavelength or higher. The maximum interior Courant indicator is below 0.835. These are screening criteria. They do not demonstrate convergence near interfaces.

[Control scores](bank/controls.json) use the [earlier metrics](../transfer/src/score.py) with no fitted time lag or gain. The volume score is the relative L2 error of all three displacement components over 70 frames at 39 × 48 × 48 spatial sites. The late window covers times strictly after 0.8 s through 2.0 s. The separate vertical receiver gather records 140 samples at each of 96 locations along y = 1536 m at 160 m depth. Methods come from frozen earlier experiments.

| Method codes | Forecast | Receiver output |
| --- | --- | --- |
| `fixed`, `field` | Fixed and waveform-trained [reduced solvers](../transfer/README.md) | Yes |
| `fno` | Tuned reduced solve with a [temporal Fourier correction](../transfer/src/fno.py) | No |
| `structured_initial`, `structured_field`, `structured_jepa` | [Structured elastic recurrence](../wave/README.md) before fitting and with waveform or JEPA objectives | Yes |
| `tokens_jepa`, `tokens_pod`, `tokens_jepa_mean` | [One-hop patch recurrence](../wave/tokens.py) with JEPA, POD or JEPA retaining component means | No |

The [observation archive](bank/observations.npz) contains global coordinate and time arrays. Per-case arrays include `W1_reference_energy` (70 × 3), `W1_ref` (140 × 96) and, for each method, `W1_METHOD_e` (3 × 70 × 3). The first axis contains squared reference, prediction and residual norms summed over space. The last axis is component x, y, z. The predicted gather is `W1_METHOD_line` where available. Substitute W2–W6 for the other cases. Timers from bank preparation may include concurrent workloads and should not be used for speed comparisons.

## Reproduction

Use the [transfer dependencies](../transfer/README.md) and run from the repository root. This check uses only saved observations and the input generators.

```sh
python transport/bank.py check
```

Regeneration replaces the saved bank and local W runs. To write only the six input packages use `python transport/bank.py inputs`. To recreate the entire bank in a separate checkout run the following commands.

```sh
export VECLIB_MAXIMUM_THREADS=1
sh transfer/build.sh
sh wave/build.sh
python transport/bank.py generate
python transport/bank.py controls
python transport/bank.py check
```

The input packages under `.runs/transfer/W1` through `.runs/transfer/W6` follow the [custom input format](../transfer/CUSTOM.md). Training code must not use the reference fields, receiver traces or archived controls from the W cases. The controls command runs forecasts on input-only copies, then loads the corresponding reference for scoring.
