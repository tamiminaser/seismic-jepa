# Can a coarser elastic solver still resolve a buried return?

A conventional 3D elastic finite-difference calculation resolves nearly all of the signed return in the [three-layer reflector experiment](../reflections/README.md). The recurrent JEPA model misses nearly all of it on these same shots. The measurement is sensitive enough to distinguish the two interface depths even when the solver takes larger steps and uses half as many physical nodes in each horizontal direction.

| P1 − P2 diagnostic | VTI | Layered isotropic |
| --- | ---: | ---: |
| Central vertical trace at 832 m, relative error | 0.06281% | 0.09249% |
| Central vertical trace at 832 m, coarse / reference norm | 0.99992 | 0.99947 |
| Central vertical receiver at 160 m, relative error | 0.07321% | 0.09578% |
| Projected 960 m plane coefficient, coarse | −0.29374 | −0.30151 |
| Projected 960 m plane coefficient, reference | −0.29373 | −0.30150 |

Interpret these small errors in context. Horizontal interfaces retain the same depth samples, near-normal propagation depends strongly on the unchanged vertical stencil, and differencing cancels much of the common wavefield. Whole-volume errors for the four reflector shots are 2.47–2.68% over the full record and 6.13–6.18% in the late window.

## What changed in the calculation?

| Quantity | Reference FD | Coarse FD |
| --- | ---: | ---: |
| Physical samples before padding, x × y × z | 96 × 96 × 80 | 48 × 48 × 80 |
| Spatial step, x × y × z | 32 × 32 × 32 m | 64 × 64 × 32 m |
| Computational grid with padding | 128 × 128 × 96 | 69 × 69 × 96 |
| Time step | 2.5 ms | 4 ms |
| Steps from −0.8 to 2 s | 1,120 | 700 |

[The coarse solver](portable.hpp) uses centered second-order displacement stepping and staggered fourth-order interior derivatives with weights 9/8 and −1/24. Horizontal differences include the spacing ratio 32/64. A separable [¼, ½, ¼] horizontal filter averages the stiffnesses and density before decimation. Shear stiffnesses use harmonic means at staggered positions. There are no fitted coefficients, source corrections or learned weights. This is a separate conventional calculation. The JEPA model never receives its output.

Both calculations use the same source parameters and sample a 72 m Gaussian spatial profile on their respective staggered meshes. Both use a traction-free top and approximate outgoing conditions on the sides and bottom. Their horizontal padding and locations of the outgoing boundaries differ slightly. Both export the same observations. The coarse solver interpolates odd 32 m line positions and uses a staggered horizontal interpolation for the vector volume.

## How to read the results

- [Shot errors](shots.csv) cover 16 simulations. For each shot, the full displacement volume has 70 frames × 39 depths × 48 × 48 horizontal nodes × 3 signed components. The vertical receiver line has 140 frames × 96 traces at y = 1,536 m and z = 160 m. Frames end every 40 or 20 ms respectively. Late means 1.2 < t ≤ 2.0 s. Each entry is 100 times the Euclidean norm of the residual divided by that of the corresponding reference, pooled over all included samples.
- [Reflector results](reflection.csv) use P1 − P2 in each medium. The first interface moves from 1,456 to 2,096 m. The fixed gate at 832 m is ±120 ms around the expected 0.59345 s arrival. Six samples fall inside. The central line receiver uses ±100 ms around 0.83782 s. The 960 m plane coefficient projects the differential response onto the incident reference for diagnosis only. The [same analysis code](../reflections/analyze.py) defines both the learned and conventional tests.
- [Lens results](lens.csv) compare X01, X05 and X09 to the same rift, salt canopy and thrust wedge shots with a buried lens. Each has an isotropic companion marked `i`. The [case generator](../geology/roster.py) inserts lithology 9 in a clipped ellipsoid centered 672 m below the source, with semiaxes 992, 832 and 160 m. The differential is lens minus original, separately for each solver. Volume scores retain all times, horizontal locations and components from z = 64 m through the source depth inclusive. Line scores retain all times and receivers. The norm ratio is the size of the coarse change divided by that of the reference change. A ratio close to one says little about sign or phase by itself.

The VTI lens tests give 3.01%, 5.97% and 4.65% upper-volume differential errors for X01, X05 and X09 respectively. The corresponding line errors are 3.69%, 6.65% and 5.44%. The response combines reflection, scattering and other changes from inserting the lens.

## Cost at exploration bandwidths

This control tests a low-frequency numerical approximation. Extrapolating its timing to a wider survey band would require a new resolution study. Comparing total costs with a learned model would also require accounting for training data generation and fitting. See the [scaling plan](../RESEARCH.md#testing-bandwidth-and-training-scale).

## Limits

This control tests whether a known spatial propagator recovers the differential signals on a small, deliberately chosen subset. The two FD implementations share discretization choices and can share errors. The coarse grid offers only about 3.69–5.17 horizontal samples per short shear wavelength using the minimum active vertical shear speed divided by 64 m and 2.78 times the source frequency. High frequencies, oblique propagation, sharp contacts and late boundary returns warrant caution. Establishing absolute accuracy would require an independent convergence study.

The timing column records a single run per case under shared machine load from coarse solver construction through sampling. Output allocation, setup of the input files, validation and final disk writes are excluded. Reference provenance varies with the case. These timings do not support a controlled speed comparison. The physical state, step count and computational cost also differ substantially from those of the learned model.

## Reproduce

From the repository root, replay all three tables from [per-frame squared norms and signed probe traces](measurements.npz) with Python and NumPy.

```sh
python conventional/compare.py --check
```

For a complete rerun, use the dependencies of the main FD benchmark. Each solver writes its large outputs beneath `.runs/layers/`. Budget about 2.5 GB of scratch space for both sets of 16 outputs. Existing completed references are reused by the reference driver.

```sh
sh geology/build.sh
python geology/simulate.py P1 P2 P1i P2i X01 X01-lens X05 X05-lens X09 X09-lens X01i X01-lensi X05i X05-lensi X09i X09-lensi
sh conventional/build.sh
python conventional/compare.py --run --collect
python conventional/compare.py --check
```

`--run` generates all 16 coarse solutions independently of the fine fields. `--collect` requires all 16 references and matching hashes of the rock, material and source files. It replaces the local measurements and tables. `--preview` writes a provisional summary under `.runs/layers/coarse/` for the four completed P shots and any available lens pairs. Different compilers and hardware can change last digits and elapsed times.
