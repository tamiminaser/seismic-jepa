# 3-D VTI wavefields with a free surface and absorbing boundaries

Open Wavefield-Guided.html in a modern desktop browser. It runs offline. The first shot starts automatically and can take tens of seconds. Check the progress near the title. The physical cube spans 640 m along each axis. Positive Z points down.

## Boundary diagnostics

1. Open **Inspect boundary tests**. The saved experiments include an explosion and an X-directed force in uniform rock and a vertical force in the salt basin. Select a face or a corner. The two curves show the displacement mismatches relative to a larger model. The orange line uses a reflecting wall control. The green line uses the standard sponge. All three runs share the same traction-free top.
2. Switch the plane-wave test between P and the two S polarizations. It compares the actual surface stencil with a symmetric image solution at normal incidence.
3. Choose any live geology and source. Select **Wider FD check** to test sensitivity to boundary placement. The left reference adds 32 undamped intervals on each artificial face before the same 16-cell sponge. The right simulation uses standard padding. Both run independently from rest. The physical grid and source are unchanged. This option can need over 1 GB of working memory.
4. Return to **Learned + detail** to compare against the standard reference. Direct FD is a numerical identity check against the same standard reference.

The five exterior strips extend the nearest rock in the outward direction. Each uses a cubic exponential sponge. No damping overlaps the physical grid. There is no sponge above the surface. The top sets normal traction to zero by eliminating vertical strain at the top stress nodes. Odd shear images double the vertical flux terms at the surface. Internal reflectors, surface returns and converted waves remain present. The absorber is finite and residuals depend on incidence angle, frequency, material properties and the source. This is an approximation to a half-space.

Every production path uses solver.js and the same 1 ms stepper. The reference, projection after each step, eight-step baseline, fixed corrections and fitted corrections all include exterior motion. A projection separates the physical POD modes and eight cosine modes per exterior interval. At the default resolution this gives a computational grid of 81 × 81 × 65 and a compressed state of 40 × 40 × 32 per field component. Each output only scores the physical 49³ cube. The state count excludes work arrays. The old closed-box mode rotations, averaged stiffness and sine controls do not implement the new boundary law and are not offered.

## Reproduction

Run from this directory with Python 3, NumPy and Node.js 24. The included data allow the short checks below. All outputs can be regenerated. Work in a copy. For a clean environment the only optional JavaScript dependency is @napi-rs/canvas for simulated interface tests and geological figure export.

```sh
python3 fit.py
python3 ../sensitivity.py
python3 summarize.py
python3 build.py
node test-boundaries.js
node test-closure.js
node test-worker.js
node test-wide.js
```

For the control test with real canvases and simulated form fields, install @napi-rs/canvas and run node test-interface.js --quick. The full test also runs another source, switches readouts and verifies direct continuation. Neither check substitutes for testing interactive performance on the target hardware.

### From scratch

These steps can take many minutes and use about 2.5 GB of temporary disk for training. No field data are required. The earlier saved 3-D models are historical runs with different boundaries.

```sh
python3 train.py
node sample.js cache
node gather-fit.js cache
python3 fit.py
python3 ../sensitivity.py
node ../stability.js 0
node ../stability.js 1
node ../stability.js 2
node ../boundary.js explosion
node ../boundary.js x
node ../boundary.js basin
node ../surface.js
node ../audit.js
node test-wide.js
python3 summarize.py
node measure-guided.js
python3 build.py
```

- train.py uses 12 preliminary shots per grid to estimate each spatial POD basis. The --cached option uses the existing covariances.
- shots.js defines 12 fitting, 3 validation and 3 reserved configurations. audit.js adds nine previously used configurations and four matched source runs, including the default shot a second time. N and R cases were inspected during development.
- statistics.json contains normalized Gram matrices. Only Z and V enter the fit. Each of 12 training shots contributes four 8 ms context–target pairs. The selected four terms have a relative ridge factor of 0.01, chosen by comparing full validation rollouts after observing late growth with weaker regularization.
- The shot IDs blind0 through blind2 correspond to N1 through N3. legacy0 through legacy8 correspond to R1 through R9. All were rerun. The retained file identifiers describe shot configurations.
- guided-scores.csv has six rows per shot, with percentage errors. guided-results.json uses fractions. The audit uses double precision. The viewer saves single-precision playback arrays to reduce browser memory. On-screen contact and gather scores may differ in their final digits.
- The wider-domain test stores floating-point traces and checks their relative mismatch below 1e-6 against archived traces. The algebraic tests use double precision and verify the learned correction, projection and identical forecast trajectories for the two learned readouts.
- Additional code outside this folder is part of the package. Keep the research directory intact so the scripts can locate each other.
