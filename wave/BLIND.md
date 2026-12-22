# Six additional 3D elastic tests

The Z cohort tests transfer to three synthetic structures absent from the original [transfer split](../transfer/CASES.md). Each case changes both the source and the model. Each family includes one unit force and one unit Frobenius-norm double couple. All coordinates are in meters with positive depth. Ricker frequency is the spectral peak.

| Case | Structure | x | y | Depth | Peak (Hz) | Mechanism |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Z1 | Curved carbonate barrier and patch reefs | 1,248 | 2,048 | 416 | 1.86 | Oblique force |
| Z2 | Curved carbonate barrier and patch reefs | 1,984 | 1,024 | 1,184 | 1.55 | Double couple |
| Z3 | Angular unconformity above tilted strata | 928 | 1,792 | 1,344 | 2.13 | Oblique force |
| Z4 | Angular unconformity above tilted strata | 1,760 | 2,112 | 352 | 1.36 | Double couple |
| Z5 | Branching fast dikes and an undulating sill | 2,176 | 1,440 | 736 | 1.48 | Oblique force |
| Z6 | Branching fast dikes and an undulating sill | 1,024 | 992 | 992 | 2.03 | Double couple |

The [input generator](blind.py) fixes geometry, orientation and material perturbations independently of the new model. Each source position, frequency and orientation or moment tensor differs from all T, V, X, D and Y cases. The ten material rows use the same rock classes as the transfer study with fresh deterministic changes to vertical speeds, density and VTI parameters. The high-velocity intrusions use the fast basal solid as a proxy. These are synthetic tests of spatial contrast. No field data enter them.

The closest T or V lithology map differs at 54.6–70.4% of cells. The [design manifest](blind/design.json) includes force vectors, moment tensors, a hash of each lithology array and material table rounded to ten decimals, and Christoffel phase-speed screens. The reference mesh has at least 6.75 grid intervals per wavelength at 2.78 times the peak frequency. The interior Courant indicator stays below 0.84. Neither check ensures convergence near interfaces.

A separate 3D elastic finite-difference solve starts at rest for each shot. It uses the same 32 m mesh, 2.5 ms time step, traction-free surface, outgoing outer faces and smoothed loads as the [reference generator](../transfer/src/run.cpp). Scores compare sampled displacements with this numerical reference. These six cases share the same synthetic rock classes, grid and pulse family. The source spectra overlap earlier spectra even when the peaks differ. The cases assess joint transfer and cannot separate individual effects of depth, structure, frequency or mechanism. These tests are internal to this project.

## Replay the controls

Run from the repository root with the [transfer dependencies](../transfer/README.md). The first command checks the archived results without generating a reference. The remaining commands regenerate the input files, full simulations and control measurements. Use a disposable checkout for regeneration because the commands replace the corresponding local outputs.

```sh
python wave/blind.py check
sh transfer/build.sh
python wave/blind.py generate
python wave/blind.py controls
python wave/blind.py check
```

For input generation alone, use `python wave/blind.py inputs`. Each directory under `.runs/transfer/Z1` through `.runs/transfer/Z6` contains `input.npz` in the [custom format](../transfer/CUSTOM.md) plus the three native text and binary input files. The generate command adds `fine.vol`, `fine.line` and `fine.time`. Timers from these preparation jobs can include concurrent workloads and should be excluded from benchmark claims.

[Control scores](blind/controls.json) use relative norm errors as fractions. The earlier methods are fixed reduced FD (`fixed`), tuned reduced FD (`base`), the same twelve-parameter reduced update fitted to waveform or JEPA targets (`field`, `jepa`), and the tuned reduced update with temporal Fourier neural correction (`fno`). All weights are frozen. Each control receives only the Earth and shot for its forecast. The FNO includes its own coarse solve and returns only a volume.

The [compact archive](blind/observations.npz) stores one array per case and method named `Z1_field_e` and similarly for other pairs. Its axes are squared norm type (reference, prediction, residual), 70 time samples and three components. `Z1_ref` and `Z1_field_line` store vertical line gathers with 140 samples and 96 receivers. The [metric code](../transfer/src/score.py) sums each window before forming a ratio. The late window is (0.8, 2.0] s. All five controls share the same reference arrays.
