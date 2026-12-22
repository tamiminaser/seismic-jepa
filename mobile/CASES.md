# Six new tests in homogeneous isotropic solids

[Case definitions](cases_mobile.py) · [FD generation and validation](reference.py) · [Numerical method](../recurrent/REFERENCE.md)

The nominal source location is (1,536, 1,536, 960) m and the nominal P and S speeds are 3,000 and 1,700 m/s. M1 changes horizontal position at constant depth. M2 changes all three coordinates. M3 keeps the source site and S speed fixed and changes the P speed. M4–M6 change source position and both speeds. The source direction, density and peak frequency also vary, so the six comparisons do not individually isolate causal effects.

| Shot | Source x, y, z (m) | Vp (m/s) | Vs (m/s) | Vp/Vs | Density (kg/m³) | Peak (Hz) | Force direction |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| M1 | 1376, 1760, 960 | 3000 | 1700 | 1.7647 | 2340 | 1.53 | 2, −5, 3 |
| M2 | 1760, 1344, 1120 | 3000 | 1700 | 1.7647 | 2210 | 1.87 | −3, 4, 5 |
| M3 | 1536, 1536, 960 | 3100 | 1700 | 1.8235 | 2410 | 1.67 | 5, 2, −3 |
| M4 | 1312, 1440, 832 | 2860 | 1650 | 1.7333 | 2260 | 1.73 | 3, −4, −2 |
| M5 | 1664, 1696, 1056 | 3240 | 1740 | 1.8621 | 2490 | 1.49 | −4, 1, −5 |
| M6 | 1728, 1312, 800 | 3190 | 1770 | 1.8023 | 2390 | 1.92 | −2, −3, 4 |

Depth increases downward. Each oblique force is normalized to unit length, has a 72 m Gaussian spatial width and a Ricker time function, and is applied without any moment tensor. All sources sit on 32 m mesh nodes. Each domain is filled with one rock type with zero Thomsen parameters. The smallest shear wavelength at 2.78 times the peak frequency spans 10.22–13.13 grid cells across these shots. The largest fourth-order stability indicator (7/6)√3 Vp Δt / Δx is 0.512. These are sampling and stability screens.

## Reproducing the references

From the repository root, use the [same build environment](../recurrent/README.md) as the preceding recurrent study.

```sh
sh recurrent/build_uniform.sh
python mobile/reference.py
python mobile/reference.py --check
```

The first Python command builds missing executables and runs the [homogeneous FD kernel](../recurrent/homogeneous.cpp) on each of the six inputs. The model has a free surface and outgoing conditions on the padded sides and base. Each reference uses 1,120 steps of 2.5 ms from rest at −0.8 s to +2.0 s. All measurement times are relative to the source peak. Allow approximately 0.6 GB of working storage.

The two longer runs use the [general elastic FD kernel](../recurrent/refinement.cpp) from rest through +3.20 s. M1 tests continuation with a lateral shift and M6 adds a depth and velocity change. Only the added interval is retained. The original and extended runs use separate implementations of the same discretization. Their overlapping volume and receiver line must each agree within 0.01% relative L2 error before the extension is accepted. This checks numerical consistency at the reference resolution, without establishing grid convergence.

| File under `.runs/mobile/<shot>/` | Shape | Sampling |
| --- | --- | --- |
| `fine.vol` | 70 × 39 × 48 × 48 × 3 | −0.76 to +2.00 s at 40 ms. Depth, y and x sampled every 64 m. Components x, y, z. |
| `fine.line` | 140 × 96 | −0.78 to +2.00 s at 20 ms. Vertical displacement along x every 32 m at y = 1,536 m and depth 160 m. |
| `extension.vol` | 30 × 39 × 48 × 48 × 3 | M1 and M6 only, +2.04 through +3.20 s. |
| `extension.line` | 60 × 96 | M1 and M6 only, +2.02 through +3.20 s. |

Outputs are contiguous little-endian float32 arrays. The generator stages each run separately and writes its completion marker last. Run the same command to resume interrupted work. The check command verifies the original input bytes and the stored output digests without running a solver. Use a fresh working directory to regenerate the suite after changing the numerical code. The `.time` files are generation diagnostics. In particular, the extension timings include disk I/O, whereas the base timings are internal FD timings.

### Agreement of the two FD implementations

These overlap checks compare only the two numerical drivers on the baseline recording window. Relative errors use the homogeneous solver as the denominator. Both checks passed on the Apple silicon test machine.

| Extended shot | 3D displacement difference | Vertical line difference |
| --- | ---: | ---: |
| M1 | 0.000281% | 0.000315% |
| M6 | 0.000268% | 0.000240% |
