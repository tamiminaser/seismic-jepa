# Homogeneous 3D finite-difference reference

[Shot definitions](cases.py) · [Reference driver](reference.py) · [FD kernel](../scale/src/fd.hpp) · [Output and source implementation](../transfer/src/run.cpp) · [Numerical checks](results/reference.json)

The reference is the full three-component staggered-grid calculation in the earlier transfer study. The 3D kernel accepts vertically transversely isotropic elastic properties. Here each model contains a single solid with all three anisotropy parameters set to zero. Isotropy makes both shear polarizations propagate at the specified shear speed. The surface is traction free. Outgoing updates at the padded lateral and bottom edges approximate an open domain and can leave residual reflections.

## Space, time and source

The physical mesh has 96 × 96 × 80 nodes in x, y and depth at 32 m spacing. The FD mesh with 16 extra samples on each side and below has 128 × 128 × 96 nodes. The kernel uses fourth-order staggered differences in the interior and a second-order time update. Near the top, plane stress and modified differences close the stencil. The 2.5 ms step gives 1,120 updates from −0.8 to +2.0 s relative to the Ricker peak. The initial displacement and its previous value are both zero.

An axial or oblique unit vector gives the force direction. The smooth body load has a Gaussian envelope with 72 m standard deviation at each staggered location, truncated near 500 m. The time function is a Ricker pulse. The acceleration multiplier in project units is 10⁴ × 2,300 / density, applied before multiplying by the squared time step. The source is prescribed, with no amplitude fitting per shot.

For all 16 inputs, the ratio of the shear wavelength at 2.78 times the peak frequency to the grid spacing ranges from 8.69 to 13.65. The maximum value of (7/6)√3 Vp Δt / Δx is 0.4973. These checks address sampling and stability. They provide no bound on absolute waveform error.

| Output | Native saved shape | Sampling |
| --- | --- | --- |
| Displacement volume | 70 × 39 × 48 × 48 × 3 | Time −0.76 through +2.00 s every 40 ms. Depth 64–2,496 m. Horizontal axes 0–3,008 m. All spatial intervals 64 m. Components x, y and z. |
| Vertical gather | 140 × 96 | Time −0.78 through +2.00 s every 20 ms. Along x at 32 m spacing, y = 1,536 m, depth 160 m. |

Each displacement component is averaged over the two bracketing staggered nodes before sampling. Raw outputs are contiguous float32 arrays in the listed order. All primary errors include signed amplitudes. The [P and S diagnostics](arrivals.md) operate on these same samples.

## Reproduction

Use the activated Python environment from the repository root. The native build needs C++17 with Apple Accelerate on macOS or OpenMP and OpenBLAS on Linux. The raw files occupy about 1.4 GB in `.runs/recurrent/`.

```sh
sh transfer/build.sh
python recurrent/reference.py
python recurrent/reference.py --extend --half-dt --archive
python recurrent/reference.py --check
```

The first Python command generates all baseline shots. To regenerate a subset, append keys such as `T1 T2 T3`. The second command runs additional H1 checks, verifies the source and rock input bytes for every shot against the manifest, and records output digests. It regenerates the tracked summary. Use a separate checkout when preserving published timings and checksums. The final command checks the summary and source roster without raw volumes. Use `--check-files` to compare every raw baseline file with its archived digest on the original host. Roundoff and compiler differences can change digests across builds. The native generation times include system load and a host interruption during T4. Use the separate timing benchmark for the performance comparison.

## Numerical controls

- **Axis interchange.** Exchanging x and y coordinates and displacement components maps the T1 force onto T2 and the T4 force onto T5. The respective relative full-volume discrepancies are 2.79 × 10⁻⁶ and 2.76 × 10⁻⁶. This tests source orientation and output layout.
- **Extended record.** The [second driver](refinement.cpp) advances H1 from the same zero initial conditions to +3.2 s. The original 70 frames and 140 gather samples matched bit for bit. The driver writes only the new 30 frames and 60 gather samples to `H1/extension.vol` and `H1/extension.line`.
- **Time-step sensitivity.** With the mesh fixed at 32 m, the second driver halves the step to 1.25 ms for H1. Errors divide the norm of the difference by the corresponding smaller-step norm. Late scores use (0.8, 2.0] s. The 2.5 ms run differs from the 1.25 ms run by 0.0280% over the volume, 0.0420% over the late volume and 0.0152% over the receiver line. This is a time-step sensitivity check on one source. Spatial discretization, the finite domain and boundary closures remain potential errors.
- **Mesh refinement.** After the baseline run, `python recurrent/reference.py --refine --archive` runs H1 on a 16 m mesh with 1.25 ms steps using the same physical source, nominal padding and output coordinates. This substantially increases memory use and CPU time. A two-level comparison alone cannot establish the asymptotic rate of convergence.

The reported 16 m H1 run used the [homogeneous specialization](UNIFORM.md) via the regeneration script. Its 32 m results were checked against all four primary FD outputs. The independent, general driver above is also available for the same refinement.
