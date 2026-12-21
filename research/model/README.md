# Wavefield Lab · Stage 5

Open **Wavefield-Stage5.html** locally in a modern desktop browser. It contains the elastic solver, fitted weights, views and control results. There are no network requests or runtime dependencies. The editable index.html is a template. Run build.py to bundle it.

## Explore the experiment

1. Start with **VTI dome**. Press replay, then drag a cube. The white star marks the source and the gold triangle marks the receiver. The 3D cutaway hides one quadrant of the rendered volume. Switch to **3D volume** for the whole cube or use a section to inspect a single plane.
2. Select X, Y or Z displacement, magnitude, divergence or Curl Y. The first two maps share a frame-relative scale. Auto gain expands the forecast residual to its own peak. Switch to 1× gain to see its actual scale relative to the reference. The velocity view shows the material regions.
3. Click any linked section to place the receiver. The other two planes intersect that point. Click the receiver trace to seek. The shaded part is shared input. Compare numerical amplitudes using the axes, values or CSV, since each new shot rescales the plots. Displacement has arbitrary units and spatial derivatives use metres.
4. Try **P → S conversion**, then **No interface**. Compare Curl Y around 240 ms. The conversion preset uses isotropic materials so that the direct P pulse generates little rotation in the homogeneous control.
5. Compare **SH · γ = 0.24** with **SH · γ = 0**. The receiver lies along X, perpendicular to the Y force. In the phase speed table, move the angle to 90° to inspect horizontal speeds.
6. Try the ellipsoidal lens, which was excluded from training. Change either material or the source and compare the Stage 5 fit, transferred Stage 4 weights and exact rotation. Each uses the same full elastic spatial operator. The saved mode checks stay fixed. The live scores update after each simulation.

## What the tests measure

The reference is a simulation. The model knows the material map and both full displacement fields at handoff. It learns a time advance under a prescribed physical operator. These tests establish discrete solver agreement in a synthetic setting. Field observations, inversion from sparse receivers, open boundaries and speedups remain untested or outside this experiment.

The default 41³ dome uses 16 m spacing, a 14 Hz vertical force and handoff at 112 ms. Relative L₂ is √(Σ‖forecast − reference‖² / Σ‖reference‖²). The sums cover all three native components, all nodes and the 26 saved times from 120 through 320 ms. Calculations use float64 before float32 archival. CSV errors are fractions, and the UI shows percentages. Blank errors indicate input frames. The displayed fields, interpolated receiver traces and CSV amplitudes use archived samples.

| Default dome time advance | Relative L₂ error |
|---|---:|
| Stage 5 elastic fit | 0.000209% |
| Stage 4 acoustic fit on elastic operator | 0.001148% |
| Exact discrete rotation | below 10⁻⁸% |

One recorded run took 236 ms for the finite-difference forecast and 437 ms for the Stage 5 fit. These measurements include setup after handoff and exclude obtaining the shared input, scoring, archival, rendering and worker transfer. The polynomial evaluation makes multiple passes over the entire grid. There is no demonstrated speedup. Stage 5 uses full resolution throughout to retain the shorter shear wavelengths.

| Paired experiment | Geometric estimate | FD peak | Forecast peak |
|---|---:|---:|---:|
| Flat contrast, Curl Y | 220.9 ms | 240 ms | 240 ms |
| Y force, γ = 0.24 | 164.4 ms | 176 ms | 176 ms |
| Y force, γ = 0 | 200.0 ms | 216 ms | 216 ms |

Peaks are the largest absolute samples in a ±32 ms window about each geometric estimate. Sampling is every 8 ms. A first-break pick would identify the onset of an arrival and can precede the pulse peak. Finite bandwidth, grid dispersion, fixed walls and near-field contributions can shift the measurements. The P → S preset has only 4.17 intervals per vertical S wavelength in A at peak frequency. Inspect the dispersion warning when changing the model.

- The conversion comparison uses a 49³ grid, an 18 Hz explosion at (320, 320, 200) m and a receiver at (480, 320, 293.33) m. The flat interface is halfway between z indices 29 and 30 at about 393.33 m. P/S speeds are 2000/1000 m/s above and 3000/1600 m/s below. Minimize P-down plus S-up travel time along the interface. Within the same window the reference RMS of Curl Y is 0.005290 with the interface and 0.0001089 in uniform A, a ratio of 48.6. This is consistent with P-to-S conversion. Curl alone cannot uniquely attribute arrivals to a mode.
- The SH comparison uses the uniform upper dome material, a 14 Hz Y force at cube center and a receiver 240 m along X. Only γ changes. The horizontal SH phase speed is Vs0 √(1 + 2γ). The 40 ms advance is measured between sampled peaks.

## Numerical method

The nominal 640 m cube has 33³, 41³ or 49³ nodes. X and Y are horizontal, Z increases downward. Density is constant, the symmetry axis is vertical, and outer displacement samples are fixed on all six sides. Reflections and conversions from the box are possible. The model excludes attenuation and a free surface. Amplitudes are uncalibrated.

For the [VTI stiffness convention, see Li and Mallick, Appendix A, Eqs. A1–A5](https://doi.org/10.1093/gji/ggu445). Density-normalized moduli use the positive branch for C13 + C44.

    C33 = Vp0²                         C44 = Vs0²
    C11 = (1 + 2ε) C33                 C66 = (1 + 2γ) C44
    C12 = C11 − 2 C66
    C13 = √[(C33 − C44)(C33 − C44 + 2δ C33)] − C44

The code scales stiffness by (0.001 / dx)², checks positive definiteness and requires 12 times the maximum scaled Kelvin stiffness eigenvalue to be below four. This conservative bound guards the 1 ms step. Normal strains use backward differences of positive half-cell displacements. Engineering shear uses forward cross differences with harmonic averaging of four adjacent shear moduli at an edge. Six stresses yield the symmetric positive operator K = Bᵀ C B with strain operator B. The reference advances u(t+1) = 2u(t) − u(t−1) − K u(t) + force(t).

A unit-norm Gaussian force or its negative discrete gradient uses a 22 m width in the UI. A Ricker pulse peaks at t = 0. Its support runs from −H through H−1 ms with H = 8 ceil(1500 / (8 f)) and f in Hz. The solver initializes at rest. The predictor sees u(H−1), u(H) and K. All forecasts after H are autonomous. Receiver components are averaged onto material nodes. Divergence lives at the nodes, and Curl Y averages the four neighboring XZ edge values. Both diagnostics can include multiple modes in VTI.

## JEPA-style temporal predictor

This is a constrained six-parameter joint-embedding model. The spatial operator and rotation form supply most of the physics. A fixed displacement channel anchors the representation. For an eigenvalue q² of K and the corresponding modal displacement P, the encoder and predictor use

    x = P(t)
    y = ((P(t) − P(t−1))/q − h q x) (1 + b q² + d q⁴)
    θ = q (w0 + w1 q² + w2 q⁴)
    x̂ = cos(ℓθ) x + sin(ℓθ) y
    ŷ = cos(ℓθ) y − sin(ℓθ) x

train.py generates 24 synthetic shots with seed 505 on 9³ grids. Uniform, flat, dipping and dome media use four source types. Dense independent assembly and eigendecomposition produce modal pairs. For each shot and lag, 128 modes with q below 0.62 and state norm above 10⁻⁵ of the shot maximum are sampled. Each pair shares the context normalization. PyTorch fits squared embedding error at lags 1, 4, 8, 16, 48, 96 and 176 ms. The target encoder uses 85% current weights and 15% previous target weights per update with stopped gradients. Training uses 60 L-BFGS outer iterations, gradually extends the lag range and freezes the encoder for the first four iterations.

At inference, a Chebyshev expansion of degree at most 20 on the bounded spectrum applies the fitted law without forming an eigenbasis. The first prediction uses both handoff fields. Later steps use the identity P(t+8) + P(t−8) = 2 cos(8θ) P(t). The exact control substitutes θ = 2 asin(q/2), h = 1/2 and gain (1 − q²/4)^(−1/2). This control tests the matrix-free implementation against the same discrete time integrator.

## Reproduce

From the extracted directory, rebuild and verify the bundled worker using the shipped model and results.

```sh
python3 build.py
node test-worker.js
```

To refit and regenerate all numerical fixtures and results in a working copy, run the following commands. The saved run used Python 3.12, NumPy 2.3.5, PyTorch 2.15.0 and Node.js 24.24.0. Different numerical libraries can change fitted weights and timings.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy torch
export VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2
python train.py
python validate.py
node test.js
python build.py
node test-worker.js
```

Optional interface tests use simulated DOM controls and real canvas surfaces. They check the shipped rounded results, interactions and CSV data. The plot uses the reference renderer and measured trace arrays. A Node worker runs the app's embedded numerical payload and tests transferable buffers. These checks exclude live browser layout and the native file download dialog.

```sh
npm install --no-save @napi-rs/canvas@0.1.100
node test-interface.js --plot
```

- solver.js and presets.js implement the reference, predictor, field sampling and experiments. render.js and interface.js implement the interactive views.
- default.json, train.py, model.json and stage4-weights.json contain the training defaults, fit procedure, fitted weights, loss, shot configurations and previous coefficients.
- validate.py generates checks.json from a separate Python stress-divergence calculation, five small dense modal comparisons and a 41³ reference.
- test.js checks the fixtures, stiffness guard, operator symmetry, phase speeds, paired experiments and exact control. It writes results.json with unscaled errors, single-run timings and all receiver samples.
