# Wavefield Lab · Basin studio

Open **Wavefield-Basin.html** in a modern desktop browser. It is a self-contained extension of the Stage 6 file. There are no network requests, and the original presets and benchmarks remain available under Elastic wavefield.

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

## Default tests

The three examples use the same 49³ grid, a 12 Hz vertical force at (160, 400, 240) m, 1 ms reference steps, source handoff at 128 ms and 8 ms output spacing through 320 ms. The reference is the numerical solver. Relative errors are measured against that solver.

| Preset | Learned 20³ | Full Stage 5 |
|---|---:|---:|
| Salt basin | 29.82% | 0.000193% |
| Faulted basin | 28.29% | 0.000192% |
| Folded trap | 28.66% | 0.000188% |

On the salt basin the 16³ and 24³ fits gave 39.54% and 23.94% error. The fixed sine basis at 20³ gave 30.56%. The learned 20³ run split into 5.97% projection error and 29.22% in-basis dynamics error. The squared terms add. The low projection error alone cannot establish that the compressed operator transports waves accurately across sharp contrasts. Use the full reference for interpreting arrivals.

## Data

Export VTK writes binary structured points at either the current solver spacing or 5 m. The six point arrays are rock_id, Vp0_m_s, Vs0_m_s, epsilon, delta and gamma. Array order in the file is X fastest, then Y, then Z. Z increases down. The finer 129³ sampling is for geology and does not change the simulated resolution. The companion archive includes both original grid resolutions, JSON parameters, a rock key and matching NumPy files. The NPZ arrays are indexed [z, y, x].

## Reproduce

The shipped HTML is ready to use. To rebuild and test the app from this directory with Python 3 and Node.js, run

```sh
node test-basin.js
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
```

- solver.js and presets.js contain the generation of rock IDs and stiffness arrays, 3D elastic solver, numerical controls, VTK exporter and presets.
- earth.js, explorer.js and gather.js implement the volume renderer, controls, linked sections and survey. basin.html, basin.css, survey.html, index.html and interface.js supply the layout and other interactions. Use build.py to embed these parts into the single file.
- latent.js contains the forecast methods. The inherited spatial and temporal parameters are in basis.json and temporal.json. train.py and snapshots.js reproduce the spatial fit. Python with NumPy can regenerate the bases from covariance.json by running python3 train.py --cached.
- test-basin.js verifies the geological samples, reference symmetry, VTK outputs, forecast error decomposition and controls. It writes basin-results.json. test.js, benchmark.js, results.json and benchmark.json preserve the original Stage 6 comparisons. Rerunning a benchmark overwrites its saved timings.
