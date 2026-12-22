# Eight new shots for Milestone 1E

[Shot definitions](cases_multi.py) · [Reference driver](references.py) · [Numerical method](../recurrent/REFERENCE.md)

The R-series tests interpolation across source and material conditions and extrapolation in time. Each shot uses a homogeneous isotropic solid and a normalized oblique body force with a 72 m Gaussian spatial width, a Ricker pulse and no moment tensor. The 96 × 96 × 80 physical mesh has 32 m spacing, a traction-free surface and outgoing conditions on the padded sides and bottom. Coordinates use metres with depth positive downward.

| Shot | Source x, y, depth (m) | Vp (m/s) | Vs (m/s) | Density (kg/m³) | Peak (Hz) | Force before normalization | Nearest training site (m) |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| R1 | 1376, 1760, 864 | 3220 | 1715 | 2430 | 1.77 | −5, 2, 6 | 45.25 |
| R2 | 1600, 1664, 832 | 2960 | 1690 | 2300 | 1.94 | 1, −4, −5 | 45.25 |
| R3 | 1760, 1504, 800 | 3080 | 1705 | 2330 | 1.54 | 4, 1, −3 | 45.25 |
| R4 | 1600, 1600, 1056 | 3200 | 1740 | 2470 | 1.89 | 3, 6, 1 | 45.25 |
| R5 | 1600, 1312, 928 | 2980 | 1720 | 2250 | 1.66 | −2, 5, −6 | 55.43 |
| R6 | 1376, 1376, 1120 | 3110 | 1750 | 2390 | 1.52 | 4, −3, 2 | 45.25 |
| R7 | 1504, 1312, 992 | 3170 | 1695 | 2360 | 1.81 | −5, −4, 2 | 55.43 |
| R8 | 1632, 1504, 1088 | 3020 | 1735 | 2290 | 1.73 | 2, 1, 6 | 45.25 |

Milestone 1E uses the identifiers R1–R8 within `multiscale/`. Earlier studies also used R1 and R2 for different inputs. Here the [shot definitions](cases_multi.py) and [reference hashes](results/reference.json) identify the cases unambiguously.

## Scope of the holdout

Positions differ from the [52 training sources](../mobile/results/bank.json), from one another and from the earlier recurrent, M, P and Q shots under all eight horizontal symmetries about the mesh midpoint. Nearest training distances account for those symmetries. Positions were selected without using wavefields. The roster check replays the position draws. Sampling used NumPy's default generator with seed 551, drawing integer offsets of up to seven cells laterally and five in depth. Each selected point was at least 45 m from all preceding sites and at most 74 m from the closest training site. The velocity ratios also differ from the earlier shots and from all three training ratios.

The canonical time scale is c = Vs / 1700. For every shot the joint vector (x, y, depth, Vp / c) lies strictly inside the convex hull of the symmetry-augmented training bank. The [roster check](references.py) verifies this condition numerically. It does not imply interpolation in all source and rock attributes. The cases vary several inputs together and cannot isolate the effect of any one input.

Effective P speeds Vp / c span 2945–3192 m/s and effective frequencies f / c span 1.477–1.951 Hz. The shear wavelength at 2.78 times the peak frequency spans 9.79–12.94 mesh cells. The largest fourth-order stability indicator (7/6)√3 Vp Δt / Δx is 0.5083. These are numerical checks and do not establish grid convergence.

## Reference records

An independent FD run for each shot starts at rest at −0.80 s relative to the pulse peak. The homogeneous staggered-grid driver advances 1600 steps of 2.5 ms through +3.20 s. A separate 1120-step run to +2.00 s must agree byte for byte over the shared interval before either result is accepted. The two runs use the same discretization. All raw waveforms are little-endian float32.

| File in `.runs/multiscale/<shot>/` | Shape or content | Sampling |
| --- | --- | --- |
| `long.vol` | 100 × 39 × 48 × 48 × 3 | −0.76 to +3.20 s at 40 ms intervals. Axes are time, depth, y, x and displacement component (x, y, z). |
| `long.line` | 200 × 96 | −0.78 to +3.20 s at 20 ms intervals. Vertical displacement along x at y = 1536 m and depth 160 m. |
| `base.vol`, `base.line` | First 70 volumes and 140 line samples | Independent shorter runs on the same grid. |
| `info.json` | Driver and output digests, shapes and internal FD seconds | The `long_seconds` value measures the full interval. |

Volume coordinates span 0–3008 m horizontally and 64–2496 m in depth, all at 64 m intervals. The line spans x = 0–3040 m at 32 m intervals. The primary late interval (2.40, 3.20] s consists of 20 volumes and 40 line samples. Its first line sample maps to at least 2.42 × 1690 / 1700 ≈ 2.406 s on the canonical clock, beyond the +2.40 s training endpoint.

## Reproduction

From the repository root, with the project's Python environment, C++17 compiler and Apple Accelerate or OpenMP and OpenBLAS installed, run

```sh
python multiscale/references.py
python multiscale/references.py --check
python multiscale/record_fd.py
```

The first command compiles both drivers into `.runs/multiscale/`, verifies previous outputs and resumes any missing runs. The second checks input bytes, output sizes, shared prefixes, finite values and file hashes without running the simulator. The last command compares the raw hashes against the published reference records. Byte-level hashes can change with floating-point compilation settings and platform. Allow about 1.6 GB of working space.

The internal timer covers material setup, time stepping and in-memory sampling. It excludes compilation, output buffer allocation, validation and file writes. To measure performance without competing training jobs, execute `../uniform100 fine -` inside an R-series shot folder after generation. The dash suppresses file output and retains the full sampled calculation.
