# Six new 3D elastic shots and their longer records

[Input definitions](cases_new.py) · [Reference generation](references.py) · [Numerical setup](../recurrent/REFERENCE.md) · [Homogeneous driver](../recurrent/homogeneous.cpp)

Each shot starts with a uniform isotropic solid at rest and a prescribed Ricker force with Gaussian spatial width 72 m. Each force vector in the table is normalized to unit length. There is no moment tensor. Positive depth points down. The physical domain is sampled on a 96 × 96 × 80 mesh with 32 m spacing. The top is traction free. Outgoing conditions on the padded sides and base approximate an open domain.

| Shot | Source x, y, z (m) | Vp (m/s) | Vs (m/s) | Density (kg/m³) | Peak (Hz) | Force direction | Nearest training site (m) |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| P1 | 1600, 1440, 800 | 2960 | 1740 | 2240 | 1.62 | 4, −1, 2 | 71.6 |
| P2 | 1344, 1664, 1024 | 3140 | 1690 | 2360 | 1.86 | −5, 2, 1 | 45.3 |
| P3 | 1760, 1408, 1088 | 3210 | 1710 | 2480 | 1.48 | 1, 3, −6 | 55.4 |
| P4 | 1408, 1344, 896 | 2990 | 1695 | 2290 | 1.95 | −2, −6, 3 | 64.0 |
| P5 | 1568, 1696, 1120 | 3180 | 1750 | 2440 | 1.79 | 3, 5, 2 | 32.0 |
| P6 | 1472, 1632, 960 | 3010 | 1720 | 2310 | 1.69 | −1, 2, 5 | 45.3 |

Distances use all eight horizontal symmetries of the [52 training sites](../mobile/results/bank.json) around grid coordinates (47.5, 47.5). The P sites are also distinct from one another and from the earlier recurrent and M-series sites under the same symmetries. All six Vp/Vs ratios differ from the three in the training bank. At the canonical shear speed of 1700 m/s, the equivalent P speeds are 2892–3191 m/s and source frequencies are 1.471–1.956 Hz. These six designed combinations test interpolation in this range. Varying several properties on each shot precludes isolating any single effect.

## Reference records

The driver advances continuously from −0.80 s to +3.20 s relative to the source peak in 1600 steps of 2.5 ms. It samples the same output positions as the previous benchmark. A separate 1120-step run ends at +2.00 s and provides the shorter benchmark cost. The scripts require bitwise equality of every byte in the shared time interval for both outputs. This tests consistency across run durations. A two-duration comparison does not measure grid convergence.

| File under `.runs/exchange/<key>/` | Shape | Sampling |
| --- | --- | --- |
| `long.vol` | 100 × 39 × 48 × 48 × 3 | −0.76 to +3.20 s, every 40 ms. Depth, y, x at 64 m spacing. Components x, y, z. |
| `long.line` | 200 × 96 | −0.78 to +3.20 s, every 20 ms. Vertical displacement at x = 0 to 3040 m, y = 1536 m and depth 160 m. |
| `base.vol`, `base.line` | First 70 frames and 140 line samples | Independent run through +2.00 s. |
| `info.json` | One per shot | Internal elapsed seconds, source-code hashes, full and prefix output hashes. |

All waveforms are contiguous little-endian float32. The volume axes span depths 64–2496 m and horizontal coordinates 0–3008 m. The interval (2.40, 3.20] s contains 20 volumes and 40 line samples. Even at the lowest test Vs, the first line sample in this interval maps to a canonical time of 2.42 × 1690 / 1700 = 2.406 s, beyond the previous +2.40 s training limit.

The shortest shear wavelength at 2.78 times the peak frequency spans 9.77–12.99 grid cells across these shots. The largest fourth-order stability indicator (7/6)√3 Vp Δt / Δx is 0.507.

## Reproduction

Use the repository's Python environment and C++17 toolchain. From the root, run

```sh
python exchange/references.py
python exchange/references.py --check
```

The first command builds the homogeneous driver and a copy with only its sample count and output lengths changed. Both executables live under `.runs/exchange/`. Files are staged separately and a completion marker is written last. Repeating the command verifies completed shots and resumes missing ones. The second command checks input bytes, wavefield size, finite values, exact prefixes and file hashes without running FD. Allow about 1.2 GB of working storage.

Each elapsed time covers material setup, time stepping and output sampling in memory. It excludes compilation, allocation of the final output arrays, finite-value checks and disk writes. The [driver documentation](../recurrent/UNIFORM.md) describes the timing convention. For additional timings, run `../uniform100 fine -` or `../uniform70 fine -` inside an individual shot folder.
