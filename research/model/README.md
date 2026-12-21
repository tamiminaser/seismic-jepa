# Wavefield Lab · Stage 4 — 3D acoustic scaling

Open **Wavefield-Stage4.html** in a browser. The simulator contains the fitted parameters, numerical solver, CPU renderer and saved benchmark results. No network access or installation is needed. The editable index.html template requires build.py.

## Start here

- Replay the default 18 Hz shot. The 640 m cube contains a faster material under a dome. Drag any volume to rotate all three. The cutaway omits the quadrant x ≥ source x and y ≤ source y from the display. It does not remove any voxels from the simulation. Switch to 3D volume to see the entire wave.
- Change the third panel to **Velocity model** to see the material contrast. The residual is forecast minus reference. Auto gain scales it by its own peak. Use 1× gain for absolute comparisons. Volume opacity varies with amplitude, and lines of sight can combine several depths. Inspect slices or exported pressures for quantitative work.
- Click an X–Z, Y–Z or X–Y section to place the receiver. The three planes intersect there. The star is the source and the triangle is the receiver. Volume markers are projections. A section only shows the source when that plane passes through it. The coordinate origin is at the top corner (0, 0, 0), with z increasing down.
- Select the full, basic half-resolution and corrected half-resolution forecast grids. Compare propagation time and error. The reference stays at the selected fine spacing. A half grid retains every other point on every axis, so a 65³ grid becomes 33³. The forecast state then uses about 7.64× fewer spatial nodes. Display buffers, material maps and scratch arrays still consume memory.
- The scaling table shows the included fixed benchmark. The Current run card shows one measurement on the current machine. Export CSV writes 31 receiver trace samples, model settings and per-frame field errors. Fractions in the CSV are unscaled. Blank errors are shared input frames.

## Results on the default dome

The measurements below are for the common post-source interval from 88 to 240 ms. Each method emits 19 full volumes. Runtime is median wall-clock time over five timed runs after two warm-ups, in separate Node 24.24.0 processes on macOS arm64. Peak RSS includes the process, JS runtime and shared context, excluding interactive playback archives. RSS is the maximum over each process's lifetime. Individual timings, setup times and buffer deltas are in benchmark.json. The runs measure this implementation on one CPU environment.

| Reference size | Path | Time (ms) | Peak RSS (MiB) | Relative L₂ |
|---|---|---:|---:|---:|
| 49³ | Finite difference | 27.4 | 63.6 | Reference |
| 49³ | Full forecast | 103.9 | 67.6 | 0.00133% |
| 49³ | Half basic | 19.9 | 65.4 | 56.36% |
| 49³ | Half corrected | 37.4 | 66.7 | 14.27% |
| 65³ | Finite difference | 65.9 | 70.8 | Reference |
| 65³ | Full forecast | 289.5 | 80.6 | 0.00133% |
| 65³ | Half basic | 41.0 | 74.2 | 37.52% |
| 65³ | Half corrected | 81.7 | 76.0 | 4.74% |
| 81³ | Finite difference | 132.9 | 85.1 | Reference |
| 81³ | Full forecast | 625.4 | 98.5 | 0.00133% |
| 81³ | Half basic | 82.9 | 88.2 | 24.54% |
| 81³ | Half corrected | 144.9 | 93.4 | 2.18% |

The basic coarse path was faster but inaccurate. The corrected path approached the reference runtime on the largest grid, with higher peak RSS. Neither corrected nor full-grid prediction established a speedup. More work on the learned component is needed to demonstrate added value. The exact discrete phase on the corrected 65³ case gives 4.7380% error versus 4.7378% with the Stage 4 fit. The spatial approximation dominates. On the same grid with the held-out ellipsoidal lens, corrected error was 4.67%. It reached 63.15% in a high-contrast point-source lens case at 24 Hz.

The benchmark includes copying the two starting states, predictor setup, any coarse restriction, post-source updates and full-grid reconstruction. It excludes the common input simulation, model generation, training, scoring, rendering and storage of historical volumes. A checksum consumes samples during the timed run. The browser additionally retains full 3D Float32 display data, sharing input frames between the two paths. The default archive and material mask use 52.64 MiB. The interactive metric does not measure total browser memory.

The domain and shot coordinates are fixed in meters across sizes. Grid spacing changes from 13.33 to 10 to 8 m. Each error uses that row's own finite-difference reference and is not a continuum error estimate. Timing differences do not establish performance on larger surveys or GPUs. No 3D anisotropy, shear waves, density variation, attenuation or absorbing boundaries are used.

## Numerical method

This stage uses a true 3D constant-density, isotropic acoustic equation. The aim is to isolate spatial scaling after Stage 3's 2D VTI study. A seven-point stencil updates pressure on a cubic mesh indexed in memory by x + w (y + w z), with w = n+1 nodes per axis. The 1 ms time step satisfies 3 max(c Δt/Δx)² < 1. All six outer faces have zero pressure and reflect with reversed polarity. The reference update is

    p(t+1) = 2 p(t) − p(t−1) − D² L p(t) + source(t)

where D = diag(c Δt/Δx) and L is the dimensionless positive negative-Laplacian stencil, six times the central sample minus the six neighboring samples. The model options are uniform, flat, dipping in both horizontal directions, domed or an ellipsoidal lens. Material B is below the interface or inside the lens. The depth parameter is 0.67 times domain width. See material() for the geometry functions.

A Ricker pulse peaks at t = 0, with either one source node or a normalized Gaussian of standard deviation 15 m, truncated at six standard deviations along each axis. It is injected as a discrete pressure increment. For H = 8 ceil(1500/f) ms, the model starts at rest at −H and stops the source after t = H−1. Display times are 0, 8, …, 240 ms. The prediction uses p(H−1), p(H) and the known speed model, with no later observations. Relative L₂ is the norm over all spatial points and displayed times strictly after H of the forecast error divided by the corresponding norm of the reference. Scores use Float64 values prior to archiving.

### What was trained

This is a small physics-structured joint-embedding predictive model. The 3D spatial operator comes from the known geology. The learned parameters govern the modal state and time evolution. With D L D = U diag(q²) Uᵀ, the pressure representation is P = Uᵀ D⁻¹ p. The modal embedding and rotation at a forecast lag l are

    x = P(t)
    y = ((P(t) − P(t−1))/q − h q x) (1 + b q² + d q⁴)
    θ = q (w₀ + w₁ q² + w₂ q⁴)
    predicted x = cos(lθ) x + sin(lθ) y
    predicted y = cos(lθ) y − sin(lθ) x

The six fitted parameters in model.json are [h,b,d,w₀,w₁,w₂]. They minimize the mean squared distance between a predicted embedding and the future embedding from an exponential moving-average target encoder. Pressure is an identity channel. The target uses 85% of the current encoder and 15% of its previous state. L-BFGS uses 60 outer iterations with shorter lags first and encoder updates starting at iteration five.

The training set contains 24 synthetic 13³-node shots, six for each of four geometries. Lens models are withheld. Samples use lags 1, 4, 8, 16, 48, 96 and 176 ms. Each lag uses 96 randomly selected modes with q < 0.62 above a context amplitude floor. Pairs are normalized by context magnitude. Shots occupy smaller physical domains and have different source settings from the evaluation runs. Higher modes can be outside the fit range.

The browser uses degree-18 Chebyshev expansions of matrix functions, computed at 64 quadrature nodes and dropping negligible leading terms below 5 × 10⁻¹⁴. The first 8 ms step applies the full encoding and prediction. The remaining updates use the rotation recurrence P(t+8) + P(t−8) = 2 cos(8θ) P(t). The exact control uses 2 asin(q/2), shear 1/2 and gain (1−q²/4)^−1/2. The Stage 2 control transfers the older weights to the same 3D operator. The very small full-grid errors reflect this physics prior and do not imply a learned solution to general seismic modeling.

The half-resolution paths restrict the two states by sampling every second node. Basic mode uses the same stencil at double spacing. Corrected mode averages squared slowness with separable weights [1,2,1]/4, then uses a wider axial stencil. It approximates the fine-grid symbol 8(1−√(1−v/4)) by v + v²/16 + v³/128 + 5v⁴/4096 for the positive one-dimensional difference v. The fused coefficients for center and offsets 1 through 4 on each axis are [10718,−5880,588,−72,5]/4096. The solver uses odd continuation at the walls and separable cubic interpolation back to the fine grid. Both spatial corrections are numerical, independent of training.

## Reproduce

The complete HTML works offline. To rebuild with shipped data and recheck the JS solver against the Python fixtures, run the following in the extracted directory.

```sh
python3 build.py
node test.js
```

To regenerate the training fit, fixtures and benchmark in a working copy, run the following. The saved fit used Python 3.12, NumPy 2.3.5 and PyTorch 2.15.0. Hardware, numerical libraries and background load can change results and timings. Keep the original benchmark if you need the saved measurements.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy torch
python train.py
python validate.py
node test.js
node benchmark.js
python build.py
```

The optional UI tests use simulated controls and an actual canvas library. They check the shipped rounded results. Layout in a live browser and the native download dialog are outside the component tests.

```sh
npm install --no-save @napi-rs/canvas@0.1.100
node test-interface.js --plot
```

- train.py, model.json and stage2-weights.json contain the synthetic training procedure and saved fits.
- validate.py and checks.json contain reference fixtures. Small grids use explicit dense eigendecomposition to verify the matrix-free prediction. Two 65³ shots check JavaScript against Python reference norms and traces.
- test.js writes results.json and checks the uniform-medium axis symmetry, CFL guard and exact rotation. benchmark.js writes benchmark.json.
- solver.js implements computation. render.js contains volume integration and section drawing. interface.js handles controls, trace and CSV. build.py embeds everything into the HTML from index.html.
