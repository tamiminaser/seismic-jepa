# Wavefield Lab · Stage 2

Open **Wavefield-Stage2.html** in a browser. The file is self-contained. The editable template, index.html, needs build.py before use.

## What to try first

1. Replay the default shot from zero. A ring expands through material A at 1,800 m/s, reaches B near 104 ms, and splits into a reflected and a transmitted wave. The pulse travels faster in B at 2,800 m/s. At 184 ms both fronts are visible.
2. Select **Scattered pressure** and **Upper receiver**. At 224 ms, inspect the reflected pulse. The same uniform A shot is subtracted from both fields. Below the boundary this difference includes a timing change, so it is not purely reflected energy.
3. Select **Total pressure**, **Lower receiver** and **Ray path**. The oblique transmission bends from about 25.2° to 41.5° from the normal. The peak comes at 208 ms. Ray times are geometric estimates for the central flat interface, without outer-wall bounces.
4. Compare the 5 m grid with the two 10 m options. Change the fit, keeping the grid fixed. Exact rotation gives the analytic temporal law for the chosen discrete spatial operator. The residual is prediction minus reference. For comparison across runs use a fixed gain. Auto gain can make a tiny error appear as bright as a wavefront.
5. Choose a dipping, curved or lens geometry. Adjust both velocities, the source frequency and depth. Choose which marker to move and click any map. Equal speeds remove the physical contrast. Export CSV saves 91 time samples with the receiver trace, field errors and settings. Error ratios are fractions. Blank errors mark shared input.

## Model and scope

This is a physics-structured spectral JEPA-style experiment for isotropic, constant-density, 2D acoustic pressure. Only six coefficients are trained. The velocity field, wave operator, boundary conditions, two-channel rotation form and grid corrections are specified in code. The model does not infer the geology from the traces. No speed advantage or real-data validation is claimed.

The reference equation is p_tt = c(x,z)² ∇²p + s. The grid has 192 intervals of 5 m per axis. The three-level update uses a five-point spatial stencil, 1 ms time step and zero-pressure boundaries on every edge. Prescribed speeds give a Courant number of at most 0.6. All walls reflect with polarity reversal. The source is a Ricker wavelet added to the selected cell as a discrete pressure increment. It runs from −H through H−1 ms, with H = 4 ceil(1500 / f) ms, and peaks at time zero. The prediction uses only pressure at H−1 and H, the speed map and fitted parameters. No observations after H are fed back. Display and evaluation times are 4 ms apart, through 360 ms.

A discrete contrast is specified by a binary mask. The depth setting is in meters and denotes the first B row for horizontal layering, the centerline depth for a dip, the mean depth for the curved horizon or the center of the lens. For flat geometry the effective interface is halfway between A and B rows, 557.5 m for the default setting. Dashed curves are guides to the sampled geometry. Coordinates in model.json, checks.json and the shot settings in results.json are grid indices. CSV locations and the arrival table are in meters.

### Spectral training

Let D = diag(c Δt/Δx) and L denote the positive dimensionless negative Laplacian. The discrete operator D² L is similar to the symmetric matrix D L D. In training, write D L D = V diag(q²) Vᵀ and U = Vᵀ D⁻¹p. For each mode, the context embedding, angle and target prediction at lag l are

    u = U(t)
    v = [(U(t) − U(t−1))/q − h q u] (1 + b q² + d q⁴)
    θ = q (w₀ + w₁ q² + w₂ q⁴)
    û = cos(lθ) u + sin(lθ) v
    v̂ = cos(lθ) v − sin(lθ) u

The six values in model.json are [h, b, d, w₀, w₁, w₂]. Pressure is a fixed channel to prevent collapse. The loss is the mean squared distance between the predicted latent pair and the future pair encoded by an exponential moving average teacher. Teacher weights use 15% previous teacher and 85% current student. L-BFGS fits progressively longer lags, freezing the encoder for four outer iterations, with 60 iterations in total. Loss history spans different lag sets during warm-up.

The 24 training shots use 33 × 33 nodes with eight shots each for flat, dipping and curved boundaries. A random context after the source, with lags 1, 4, 16, 48, 96 and 176 ms, supplies 96 sampled modes per lag. Sampling excludes q ≥ 0.62 and near-zero context amplitudes, with per-mode normalization. Lens shots were withheld. The same basis construction is known for all geometries. Longer lags, higher modal frequencies and larger domains extend beyond the training set.

### Forecast implementation

On a large grid solver.js avoids a dense eigendecomposition. It computes the same modal update as a matrix function of D² L via degree-18 Chebyshev polynomials with 64 quadrature nodes. The first predicted frame uses û at l = 4. Subsequent frames use the rotation identity U(t+4) = 2 cos(4θ) U(t) − U(t−4). The exact control uses θ = 2 asin(q/2), h = 1/2 and gain 1/sqrt(1−q²/4). Its agreement to roundoff is expected for the full grid. The Stage 1 option uses only the earlier fitted coefficients, in the new operator. It does not reuse Stage 1's truncated sine basis.

Both 10 m grids sample alternate rows and columns of the two input pressures, giving 97² nodes instead of 193². Predictions return to 5 m spacing via separable cubic interpolation with odd continuation at the walls. This reduces the forecast state by about 3.96×. Total app memory includes the reference, stored frames and workspace.

The basic 10 m model uses a standard second-order spatial stencil and samples the speed at the retained nodes. The corrected version averages 1/c² over each interior coarse cell with separable weights [1,2,1]/4. It approximates the fine-grid spatial symbol on each axis using the coarse positive 1D difference operator v. For stride two the corresponding symbol is 8(1 − sqrt(1 − v/4)), approximated by v + v²/16 + v³/128 + 5v⁴/4096. This correction addresses numerical dispersion. It is not learned. Coarse sampling can still lose short wavelengths and shift interfaces. A wider stencil also costs more operations.

## Numerical checks and interpretation

All errors below use the L2 norm over space and every displayed time strictly after H, normalized by the reference norm on the same domain. Regional scores use each region's own norm. Stored display samples are Float32, while field errors use Float64 before rendering. The uniform baseline uses a fresh simulation entirely at speed A, from the same source. It measures the effect of ignoring the contrast. The two fitted laws and analytic control use identical heterogeneous operators at a given resolution.

| Default speeds and 22 Hz | 5 m, Stage 2 | 5 m, Stage 1 coefficients | 10 m basic, Stage 2 | 10 m corrected, Stage 2 |
|---|---:|---:|---:|---:|
| Flat | 0.00474% | 0.00228% | 40.83% | 1.94% |
| Dipping | 0.00473% | 0.00227% | 43.58% | 1.92% |
| Curved | 0.00467% | 0.00224% | 46.25% | 1.70% |
| Lens | 0.00457% | 0.00220% | 48.66% | 2.12% |

The Stage 1 coefficients gave smaller full-grid errors on all ten checks. Retraining did not improve these examples. The analytic control is more accurate still. For the corrected 10 m flat case, replacing the learned law with the analytic rotation changes 1.9418% to 1.9412%. The large improvement from the basic grid comes from spatial discretization. At 34 Hz with a 1,500 to 3,000 m/s lens contrast the corrected error still reached 31.83%. The simulations do not demonstrate that a learned model is necessary.

The receiver check finds the strongest absolute pressure sample within ±32 ms of the geometric ray time. It uses scattered pressure for reflection and total pressure for transmission. The default upper receiver at (605, 370) m gave peaks at 224 ms for both methods, compared with a 219.6 ms ray time. The lower receiver at (730, 740) m gave 208 ms for both versus 202.2 ms by ray tracing. The source wavelet, 2D response, dispersion and 4 ms sampling affect peak times. Equal sampled times do not imply sub-millisecond agreement.

## Reproduction

From this directory with Node 24 and Python 3.12, use the saved model and validation fixtures.

```sh
python3 build.py
node test.js
```

To regenerate the synthetic training data, fitted parameters and independent validation fixtures, run the following in a copy. The saved run used NumPy 2.3.5 and PyTorch 2.15.0. Last digits of the fit can vary by platform.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy torch
python train.py
python validate.py
python build.py
node test.js
```

The optional interface component tests use simulated controls with real canvas rendering. They do not exercise browser CSS or native download prompts.

```sh
npm install --no-save @napi-rs/canvas@0.1.100
node test-interface.js --plot
```

- train.py and model.json provide the training pipeline, training configurations, loss and fitted weights. stage1-weights.json contains the original six coefficients.
- validate.py builds checks.json using Python finite differences and dense direct spectral prediction on small grids. test.js compares those with JavaScript, checks the four full-grid reference fixtures and runs ten benchmarks. results.json contains full and coarse model comparisons and arrival measurements.
- solver.js runs the numerical paths. interface.js and index.html define the interactive display. build.py bundles the standalone HTML. test-interface.js covers playback, probes, changing models and grids, moving the source, reset and CSV data.
