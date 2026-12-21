# Wavefield Lab · Refined basin

Open **Wavefield-Refined.html** in a modern desktop browser. All inputs, controls and results are local. Use **Wavefield** to switch methods without changing a shot. **Accuracy tests** opens a comparison of nine saved synthetic cases. Select a metric, then a score, to reproduce a run. Basin presets open with Galerkin 24³. Earlier experiments retain their original defaults.

## What changed

For the default salt shot, 96.0% of the original 20³ squared error is inside the retained basis. A control that advances the old reduced stiffness at 1 ms gave 29.81849% relative L2 error, essentially the same as 29.81852% using the fitted time law. Changing the stiffness calculation at the same rank and with the same time law gave 8.92025%. These tests isolate the combined effect of the old spatial approximations. They do not distinguish the material averaging error from the derivative correction error.

| Method | Default salt error | Median of 9 | Worst of 9 | State ratio | Default median time |
|---|---:|---:|---:|---:|---:|
| Numerical reference, 1 ms | Reference | – | – | 1.00× | 397 ms |
| Original 20³ | 29.82% | 55.64% | 67.22% | 14.71× | 419 ms |
| Galerkin 20³ | 8.92% | 19.66% | 42.16% | 14.71× | 2,093 ms |
| Original 24³ | 23.94% | 46.72% | 54.68% | 8.51× | – |
| Galerkin 24³ | 5.18% | 11.80% | 29.85% | 8.51× | 2,475 ms |
| Galerkin 36³ | 1.99% | 4.15% | 11.98% | 2.52× | 5,341 ms |
| Full P6 | 0.000357% | 0.000497% | 0.002835% | 1.00× | 360 ms |
| Full Stage 5 | 0.000193% | – | – | 1.00× | 1,038 ms |

Each of nine shots has equal weight in the median. Timings use one warmup and five rotating measurements in Node on one machine. They include initialization after handoff, forecasting and reconstruction. They exclude input generation, scoring, archiving and rendering. The ratio compares a single displacement state's scalar count. Galerkin still uses full-grid work arrays, and playback includes both full wavefields. The smaller state does not imply lower peak memory or faster execution.

### Compressed forecast

For orthonormal decoder D, encoder E = Dᵀ and full VTI stiffness K, the new operator is G = E K D. Each matrix-free product decodes the reduced vector, applies the original staggered elastic stencil with its native material contacts, then encodes the result. It preserves the quadratic form xᵀGx = (Dx)ᵀK(Dx). The two evolving displacements remain compressed. The temporal parameters and 20³ and 24³ encoder training covariances are unchanged. Higher ranks are derived from those same covariances. This is a physics-based revision to the existing linear latent model. No neural network was retrained.

For each retained basis, squared relative L2 = squared projection error + squared dynamics error. The reference projection sets a lower bound for any predictor using the same linear decoder. For the 16 Hz salt explosion, the 24³ projection alone loses 20.81%, and the revised total reaches 29.85%. A useful next experiment would train local or multiscale bases on separate fault, salt and short-wavelength examples, then score held-out structures, unseen sources and shear-sensitive observables. Reducing the time step alone cannot remove that projection loss.

### Full P6

This separate full-resolution numerical approximation retains every spatial degree of freedom. Its first 8 ms prediction comes from the fitted Stage 5 propagator. Subsequent outputs use u(t+8) = P6(K)u(t) − u(t−8), requiring six fine-grid stiffness applications per interval. The high-order polynomial coefficients approximate the discrete eight-step transfer 2 T₈(1 − x/2). The low-order terms match the fitted phase law in the low-frequency limit (P6′(0) = −64 w₀²) and at x = 0.016. The companion verification script reconstructs the polynomial and evaluates all real stationary points in the permitted interval. The polynomial is specific to the bundled temporal parameters.

Full P6 rejects a conservative spectral bound above 1.31. The bound uses the full Kelvin estimate or a tighter isotropic comparison when a single material dominates all the stiffness tensors in quadratic form. The harmonic shear means remain below this upper material's shear modulus. For its uniform staggered stencil the squared difference symbol is bounded by 12, giving an upper bound of 12 times its scaled P modulus. Zero displacement outside the box allows the same bound on the interior. The default salt model gives approximately 1.3068. If a changed rock table fails this check, select Stage 5 · Full. These comparisons test agreement with this discretization. Establishing physical accuracy would require independent grid-convergence tests, boundary studies and calibration against observations.

## Tests and data

All three basin geometries use three sources on the same 49³ grid. The positions below are zero-based grid indices with spacing 640/48 m.

| Source | X, Y, Z | Handoff | Last output |
|---|---|---:|---:|
| 12 Hz vertical force | 12, 30, 18 | 128 ms | 320 ms |
| 14 Hz X force | 24, 24, 12 | 112 ms | 320 ms |
| 16 Hz explosion | 24, 24, 18 | 96 ms | 320 ms |

The source position, type, frequency and handoff vary together between rows. Compare models within each case. These nine runs do not isolate a pure frequency or source effect. All predictions use the same two numerical input fields at H−1 and H plus the supplied medium. Each 8 ms output is scored after prediction. Future reference displacements never enter the propagator.

- **comparison.csv** contains 58 measured method and shot combinations. Values ending in pct are percentages. Time is populated only for combinations with repeated timing trials. Raw JSON errors are fractions.
- **Basin-Accuracy.png** uses the default salt shot. The line samples the vertical component along X at Y = 320 m and Z ≈ 253 m. Receiver maps use bilinear interpolation and a signed power of 0.69 for display. All residuals share the same peak normalization. The reference has its own normalization. Scores use original samples.
- The vector score pools all three staggered displacements. Contact scores restrict that calculation to interior nodes adjacent to a different rock along at least one of six directions. Gather scores use interpolated vertical displacements at the 47 receiver nodes. These two diagnostics use the float32 archive. The primary vector scores use float64.
- The nine shots are synthetic stress tests on three related structures. These are neither field-data accuracy estimates nor an independent benchmark of generalization to new basins.

## Explore the model

1. Start with the salt basin. Drag to rotate, use the wheel or +/- buttons to zoom and select a point on the block to move the receiver to the nearest interior node. The status line reports the rock under the pointer. Geometry and solver samples can differ at boundaries.
2. Change the top depth to peel away overburden. Cutaway removes the front corner while retaining salt. Block shows an uncut horizontal top. Isolate shows the salt, channel fill or reservoir sand. Solver grid displays nearest rock samples on the cut faces and clips all rocks equally. The active rendering choice has no effect on the simulated volume.
3. Adjust salt size, fault throw, fold relief or channel width. The structural controls regenerate the geological model and recompute the shot after release. Use the property selector to inspect Vp0, Vs0 or any Thomsen parameter. The Rock properties editor applies a change to every voxel with the specified rock ID.
4. Choose an inline, crossline or depth slice to relocate the receiver. The shot gather samples the interior nodes along X or Y through that point, including the same time samples and component as the receiver trace. A click in the gather changes time and receiver position together. Its dashed line indicates the end of the input interval. The gather CSV contains the reference, prediction and residual.
5. Compare 1 ms finite differences with the selectable Stage 6 compressed forecasts. Use Stage 5 full to evaluate the inherited time law on the unreduced operator. A saved comparison table reports errors at the original preset settings. Live scores reflect the current settings. Each baseline timing table is explicitly separate from the new basin examples.

## Structural and elastic assumptions

The domain is a synthetic 640 × 640 × 640 m cube with X and Y horizontal and Z positive downward. Its ten lithology classes use assigned vertical P and S speeds, epsilon, delta and gamma. This is a procedural example with no field calibration, assumed fluid distribution, poroelastic coupling or density contrast. The VTI symmetry axis stays vertical through the folds. All six displacement boundaries are fixed. Late reflections and numerical dispersion may be significant.

- A warped depositional coordinate produces folded and draped bedding. Sand thickness combines two lateral lobes with a zero-thickness cutoff. A shallower sinuous channel crosscuts the upper beds.
- The two dipping fault surfaces curve in different horizontal directions and displace the bedding below the shallow section. The throw control sets a scale in metres for a tapering spatial displacement. The second fault uses a fraction of that scale. Fold relief, salt size and channel width also set geometric scales. Local dimensions vary with position.
- The salt body combines a curved stem, an asymmetric cap, a lateral lobe and a widening root. Salt overrides the surrounding rocks. Rock contacts are discrete at solver nodes. The display adds fine bedding lines, shadows and directional shading for orientation. Those details add no elastic layers.
- The normal stiffness coefficients are evaluated per rock. Shear stiffness at edges is the harmonic average of the four adjacent samples. The Stage 6 reduced operator averages full stiffness arrays onto latent locations. Its derivative correction uses the marine shale as background. The 2 ms control requires a conservative stability check and can be unavailable for fast salt on a fine grid.
- The spatial and temporal parameters are frozen from Stage 6. The basin examples were excluded from training. Displacement archives use float32. Relative L₂ scores are computed in float64 before archival and pool all components, all voxels and all displayed forecast times. The simulator takes two successive full displacement fields at handoff and the supplied medium as input.

## Original baseline tests

The three examples use the same 49³ grid, a 12 Hz vertical force at (160, 400, 240) m, 1 ms reference steps, source handoff at 128 ms and 8 ms output spacing through 320 ms. The reference is the numerical solver. Relative errors are measured against that solver.

| Preset | Learned 20³ | Full Stage 5 |
|---|---:|---:|
| Salt basin | 29.82% | 0.000193% |
| Faulted basin | 28.29% | 0.000192% |
| Folded trap | 28.66% | 0.000188% |

On the salt basin the 16³ and 24³ fits gave 39.54% and 23.94% error. The fixed sine basis at 20³ gave 30.56%. The learned 20³ run split into 5.97% projection error and 29.22% in-basis dynamics error. The squared terms add. The low projection error alone cannot establish that the compressed operator transports waves accurately across sharp contrasts. Use the full reference for interpreting arrivals.

## Data

Export VTK writes binary structured points at either the current solver spacing or 5 m. The six point arrays are rock_id, Vp0_m_s, Vs0_m_s, epsilon, delta and gamma. Array order in the file is X fastest, then Y, then Z. Z increases down. The finer 129³ sampling is for geology and does not change the simulated resolution. The volume generator writes both grid resolutions, JSON parameters, a rock key and matching NumPy files. The NPZ arrays are indexed [z, y, x].

## Reproduce

The HTML works offline. To rebuild using the saved numerical results, use Python 3.10+ and a current Node.js version. The numerical checks below also use NumPy. The tests here used Python 3.12 and Node.js 24.

```sh
python3 build.py
node test-worker.js
node test-projection.js
python3 verify-polynomial.py
```

To regenerate the comparisons and timings from the supplied weights, run these commands sequentially. The timing measurements vary by machine.

```sh
node test-refined.js
node test-full.js
node measure.js
python3 export-results.py
node test-projection.js
python3 build.py
node test-worker.js
```

To produce all six VTK volumes and check each array against the configured rock table, install NumPy if needed, then run

```sh
node volumes.js volumes
python3 check_volumes.py volumes
```

The optional interface tests use simulated DOM controls and real canvas surfaces. The plot is generated from the same block and gather as the app. Browser layout, permissions and native file dialogs remain outside these checks.

```sh
npm install --no-save @napi-rs/canvas@0.1.100
node test-interface.js --plot
node accuracy.js
```

- solver.js and presets.js contain the generation of rock IDs and stiffness arrays, 3D elastic solver, numerical controls, VTK exporter and presets.
- earth.js, explorer.js and gather.js implement the volume renderer, controls, linked sections and survey. basin.html, basin.css, survey.html, index.html and interface.js supply the layout and other interactions. Use build.py to embed these parts into the single file.
- latent.js contains the forecast methods. The inherited spatial and temporal parameters are in basis.json and temporal.json. train.py and snapshots.js reproduce the spatial fit. Python with NumPy can regenerate the bases from covariance.json by running python3 train.py --cached.
- test-basin.js verifies the geological samples, reference symmetry, VTK outputs, forecast error decomposition and controls. It writes basin-results.json. test.js, benchmark.js, results.json and benchmark.json preserve the original Stage 6 comparisons. Rerunning a benchmark overwrites its saved timings.
