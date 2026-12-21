# Wavefield Lab · Experiment 01

Open **Wavefield-Lab.html** in a modern desktop browser. It works offline and needs no Python installation. The source template is index.html. It needs the build step before use.

## First experiment

The initial view is a frame at 160 ms. Use the circular arrow to replay from 0 ms, or drag the time slider to step through the shot. The default pulse ends at 64 ms, and the first displayed prediction is at 68 ms. The reference and prediction are identical by construction in the shared input window. Forecast errors exclude that window.

- Click any map to move the receiver. The triangle marks its location. The star marks the source. Trace values appear in reference / prediction order, in arbitrary pressure units.
- Change **Latent modes** from 48 × 48 to 24 × 24. Compare the first arrival and the oscillations near the wavefront. Select 1× residual gain to compare actual error amplitudes on the same color scale.
- Change the source position to Shallow. The pressure reverses sign on reflection from the top edge. All four edges reflect.
- Try 1,500 m/s and 34 Hz. The 48-mode limit suppresses much of the source bandwidth. This is a useful failure case.
- Export CSV saves a receiver trace and frame-level errors, with all shot settings. Relative errors in CSV are fractions. Empty error fields mean the input window. Each row is a displayed time, at 4 ms intervals.

## What was learned

This is a deliberately small physics-structured joint-embedding predictive model. It uses a known spatial basis and a learned state transform and evolution law. It is not a pretrained vision JEPA or a general-purpose neural PDE solver.

The finite-difference (FD) solver uses a second-order centered time update, a five-point Laplacian, and zero pressure on the four outer edges. The 960 m square has 192 intervals per axis, a 5 m spacing, and a 1 ms step. The Courant number ranges from 0.30 to 0.60, below the 2D limit of 1/√2. A Ricker wavelet is added as a discrete source increment. Its peak is at 0 ms. The solver starts at rest at −H ms and applies the source for times −H through H−1, where H = 4 ceil(1500 / f) ms. The source is off for the entire forecast.

For spatial mode indices i, j = 1,…,K, let B[x,i] = √(2/192) sin(π x i / 192), for x = 1,…,191. The compressed pressure is U = Bᵀ p B. The dimensionless spatial frequency q is the Courant number times the square root of the negative grid Laplacian eigenvalue in grid units. The following operations act independently on each mode.

    q = (c Δt / Δx) √(4 sin²(π i/384) + 4 sin²(π j/384))
    u = U(H)
    v = ((U(H) − U(H−1))/q − h q u) (1 + b q² + d q⁴)
    θ = q (w₀ + w₁ q² + w₂ q⁴)
    û(H+L) = cos(L θ) u + sin(L θ) v
    v̂(H+L) = cos(L θ) v − sin(L θ) u
    p̂(H+L) = B û(H+L) Bᵀ

The six coefficients [h, b, d, w₀, w₁, w₂] in model.json were fitted from simulated data. The sine basis, truncation, q and rotation structure are specified by the modeler. The pressure channel is fixed, which prevents a constant embedding. The rotation preserves the latent pair norm. This does not guarantee exact physical energy or phase. Each prediction is made directly from the two input fields, without subsequent teacher forcing. The FD solver still runs in the UI solely to provide reference outputs after H.

The training loss is the mean squared distance between the predicted latent pair and the target encoder's pair at the corresponding future time. An exponential moving average updates the target encoder with 85% of the current encoder and 15% of the previous target each epoch. Training uses double-precision PyTorch L-BFGS, 60 outer iterations, shorter horizons first and the encoder frozen for the first four iterations. The loss history spans different horizon sets during warm-up.

Training used 36 synthetic shots, the Cartesian product of speeds [1500, 1750, 2250, 2500, 2750, 3000] m/s and frequencies [14, 18, 22, 26, 30, 34] Hz. For each shot one randomized source and one post-source context time were used. For each lag [1, 4, 16, 48, 96, 176] ms, 128 modes above an energy floor were sampled and normalized by context pair magnitude. Forecasts beyond 176 ms extrapolate in time. The default 2000 m/s and 24 Hz were excluded from training.

## Results and limitations

Relative L2 uses all interior points at all displayed times strictly after H through 360 ms. The denominator is the full reference norm. Projection onto the retained subspace is orthogonal, so squared compression error plus squared prediction error within the subspace equals squared total error. The instantaneous metric uses one frame. Map colors use the current reference maximum, with a nonlinear contrast curve. CSV trace samples come from Float32 display buffers. Errors are accumulated in Float64 before rendering.

| Centered source | K per axis | Forecast relative L2 |
|---|---:|---:|
| 2000 m/s, 24 Hz | 48 | 3.09454% |
| 2000 m/s, 24 Hz | 36 | 16.13430% |
| 2000 m/s, 24 Hz | 24 | 51.49520% |
| 1500 m/s, 34 Hz | 48 | 49.32127% |

The default 48-mode forecast has about 0.00224% relative error within retained modes, normalized by the full reference. Almost all of the total error comes from truncation. A rectangular spectral cutoff can cause axis-aligned ringing even in a homogeneous medium. In this specific setting the discrete equations also admit an exact spectral propagator. The demonstration establishes agreement with the FD simulator on selected synthetic shots. It does not demonstrate superiority over that analytical baseline, acceleration, real-data performance, or transfer to heterogeneous, anisotropic or 3D media. The compression ratio compares two 191² interior fields with two K² latent arrays, excluding static tables and rendering storage.

## Reproduction

Run these commands from the extracted source folder. Python 3.12, NumPy 2.3.5, PyTorch 2.15.0 and Node 24 were used here. The saved model already includes weights and reference tests. No training is required to build or run the interface.

```sh
python3 build.py
node test.js
```

To retrain, use a Python environment with NumPy and PyTorch. The following replaces model.json and the bundled HTML in the extracted folder.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy torch
python train.py
python build.py
node test.js
```

The optional interface unit test uses canvas surfaces and simulated controls. It does not check browser CSS or the native download dialog.

```sh
npm install --no-save @napi-rs/canvas@0.1.100
node test-interface.js --plot
```

- train.py generates the FD data, trains the coefficients and computes seven regression cases.
- model.json stores weights, loss history and those cases. Frame columns are time in ms, total, compression, retained prediction, predicted receiver pressure and reference receiver pressure. The test receiver is at (720,480) m.
- solver.js implements both numerical paths in the browser. interface.js handles plots and interactions.
- build.py inserts both scripts and the fitted coefficients into the template.
- test.js checks the browser numerical implementation against Python results. test-interface.js checks playback, seeking, receiver selection, parameter changes and CSV generation.
