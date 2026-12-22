# Eight new shots for the long-horizon test

[Shot definitions](cases_long.py) · [Reference driver](references.py) · [Numerical method](../recurrent/REFERENCE.md)

The Q-series tests interpolation across source and material conditions and extrapolation in time. Each shot uses a homogeneous isotropic solid and a normalized oblique body force with a 72 m Gaussian spatial width, a Ricker pulse and no moment tensor. The 96 × 96 × 80 physical mesh has 32 m spacing, a traction-free surface and outgoing conditions on the padded sides and bottom. Coordinates use metres with depth positive downward.

| Shot | Source x, y, depth (m) | Vp (m/s) | Vs (m/s) | Density (kg/m³) | Peak (Hz) | Force before normalization | Nearest training site (m) |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| Q1 | 1312, 1632, 1088 | 2870 | 1688 | 2220 | 1.72 | −3, 1, 5 | 45.25 |
| Q2 | 1472, 1504, 864 | 3290 | 1745 | 2490 | 1.51 | 2, −5, −4 | 71.55 |
| Q3 | 1696, 1568, 832 | 3120 | 1705 | 2350 | 1.96 | 5, 3, 1 | 45.25 |
| Q4 | 1632, 1344, 992 | 3040 | 1730 | 2320 | 1.86 | 1, 4, −2 | 45.25 |
| Q5 | 1408, 1472, 1120 | 3030 | 1695 | 2390 | 1.48 | −4, 3, −5 | 45.25 |
| Q6 | 1568, 1600, 800 | 3050 | 1750 | 2280 | 1.66 | 6, −2, 3 | 71.55 |
| Q7 | 1696, 1312, 1056 | 3160 | 1690 | 2470 | 1.85 | −2, −5, 4 | 71.55 |
| Q8 | 1408, 1728, 960 | 3080 | 1725 | 2300 | 1.61 | 3, 2, −6 | 45.25 |

Positions are disjoint from the [52 training sources](../mobile/results/bank.json), from one another and from the earlier recurrent, M-series and P-series cases under the eight horizontal symmetries about the center of the domain. Distances account for those symmetries. The new velocity ratios also differ from the three training ratios. These eight designed cases vary several inputs at once and cannot isolate a single material or source effect.

The canonical time scale is c = Vs / 1700. The corresponding P speeds Vp / c span 2890–3205 m/s and the effective frequencies f / c span 1.471–1.954 Hz. The shear wavelength at 2.78 times the peak frequency spans 9.78–12.99 mesh cells. The largest fourth-order stability indicator (7/6)√3 Vp Δt / Δx is 0.5194. These are numerical checks and do not establish grid convergence.

## Reference records

An independent FD run for each shot starts at rest at −0.80 s relative to the pulse peak. The homogeneous staggered-grid driver advances 1600 steps of 2.5 ms through +3.20 s. A separate 1120-step run to +2.00 s must agree byte for byte over the shared interval before either result is accepted. The two runs use the same discretization. All raw waveforms are little-endian float32.

| File in `.runs/horizon/<shot>/` | Shape or content | Sampling |
| --- | --- | --- |
| `long.vol` | 100 × 39 × 48 × 48 × 3 | −0.76 to +3.20 s at 40 ms intervals. Axes are time, depth, y, x and displacement component (x, y, z). |
| `long.line` | 200 × 96 | −0.78 to +3.20 s at 20 ms intervals. Vertical displacement along x at y = 1536 m and depth 160 m. |
| `base.vol`, `base.line` | First 70 volumes and 140 line samples | Independent shorter runs on the same grid. |
| `info.json` | Driver and output digests, shapes and internal FD seconds | The `long_seconds` value measures the full interval. |

Volume coordinates span 0–3008 m horizontally and 64–2496 m in depth, all at 64 m intervals. The line spans x = 0–3040 m at 32 m intervals. The primary late interval (2.40, 3.20] s consists of 20 volumes and 40 line samples. Its first line sample maps to at least 2.42 × 1688 / 1700 = 2.403 s on the canonical clock, beyond the +2.40 s training endpoint.

## Reproduction

From the repository root, with the project's Python environment, C++17 compiler and Apple Accelerate or OpenMP and OpenBLAS installed, run

```sh
python horizon/references.py
python horizon/references.py --check
```

The first command compiles both drivers into `.runs/horizon/`, verifies previous outputs and resumes any missing runs. The second checks input bytes, output sizes, shared prefixes, finite values and file hashes without running the simulator. Allow about 1.6 GB of working space.

The internal timer covers material setup, time stepping and in-memory sampling. It excludes compilation, output buffer allocation, validation and file writes. To measure performance without competing training jobs, execute `../uniform100 fine -` inside a Q-series shot folder after generation. The dash suppresses file output and retains the full sampled calculation.
