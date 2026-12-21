# Wavefield Lab · Stage 6

Open **Wavefield-Stage6.html** in a desktop browser. The numerical solver, spatial bases, fitted temporal weights and example results are embedded. No account, external service or installation is needed to run it. The file index.html is a build template.

## Start with two experiments

1. Start on **VTI dome**. Compare Learned 16³, 20³ and 24³ under **Forecast method**. All three start from exactly the same two 41³ displacement fields. Drag a cube to rotate all three volumes. To judge residual size, select **1× gain** on the right. Auto gain scales the residual independently.
2. Select **Curved channel**. The source is offset, the force points along X, and the reference has 49³ samples. The channel geometry was withheld from training. Switch between Learned 20³ and Fixed sine 20³. Compare both with **FD · 2 ms**.
3. Click an orthogonal slice to place the receiver. Click the trace or the error chart to seek. The space bar starts and pauses playback, and the arrow keys step one displayed frame at a time. The star marks the source and the triangle marks the receiver. The cutaway only hides material in the rendering.
4. For **P → S conversion** and **No interface**, compare the Curl Y signals near 240 ms. Inspect **Wave mode checks** before interpreting the result. Reloading a preset resets the receiver and selects Learned 20³. Compare with the full Stage 5 forecast to see the compression artifact.
5. Export CSV includes all 41 time samples, flags for shared input versus forecast, paired three-component receiver signals and derivatives, full-volume errors, settings and the result of this single timing run. Error columns are fractions. Blank errors mark shared inputs. The reference and predicted volumes share the same frame-relative amplitude scale. The plots automatically rescale between shots.

## What was learned

The experiment reuses the six trained temporal parameters from the supplied Stage 5 file in temporal.json. The new training code fits a regularized linear spatial autoencoder by proper orthogonal decomposition (POD). The encoder, decoder and propagation code operate on all three displacement fields. The spatial training objective is reconstruction with a smoothness penalty. It is separate from Stage 5's joint-embedding temporal training objective. The material map and physical spatial operator are supplied.

For each reference size, train.py uses a deterministic seed 606 + n with n = 32, 40 or 48 intervals. It generates 12 shots on uniform, flat, dipping and dome models. Shots use randomized source locations, frequencies, velocities and Thomsen parameters. snapshots.js returns 20 post-source frames per shot. The fit uses all 720 volumes, with a separate covariance for each grid. Within each frame, pool line profiles along X, Y and Z across the three displacement components and normalize the resulting Gram matrix to unit trace. Average these matrices to get G. The PCA fit uses the leading r eigenvectors of G − 0.001 L with L the positive 1D Dirichlet difference Laplacian. The penalty was chosen in development, including runs on the dome and lens. The channel was introduced after the choice.

Rotate the learned basis by orthogonal Procrustes alignment to a truncated sine interpolant for spatial locality. Pad the endpoints with zeros to get the (n + 1) by r orthonormal matrix D. Apply Dᵀ along all three axes to encode each component, and D along each axis to decode. The equal-rank sine control uses the same alignment, reduced physics and time stepping with a fixed sine span. The size ratio (n + 1)³ / r³ counts stored displacement values including fixed reference faces. It excludes temporaries, the medium and output archives. Actual memory savings depend on what is retained.

## Propagation

- The reference is Stage 5's constant-density 3D elastic VTI solver. It advances three staggered displacements at 1 ms using six stresses, harmonic averaging of shear stiffness at edges, vertical symmetry and fixed outer samples. The box is 640 m per side. Z increases downward. The walls can reflect and convert waves. Amplitudes are arbitrary.
- A 22 m Gaussian body force or discrete gradient is driven by a Ricker pulse peaking at zero. With f in Hz the final shared time is H = 8 ceil(1500 / (8 f)) ms. Inputs are the fields at H−1 and H ms. No later reference fields feed the forecast. The 2 ms control uses two initial 1 ms steps to establish the pair at H and H+2, then multiplies the original stiffness action by four per step. A stability check rejects unsupported settings.
- Let B be the unit backward difference and X = (B D)ᵀ(B D). The reduced derivative is T = Dᵀ B D. In latent coordinates normal and shear terms use T and its adjoint, with consistent signs. Restore gradient energy with R = X − Tᵀ T and J = X − T Tᵀ weighted by material A. For a single uniform material the reduced operator agrees with direct orthogonal projection of the fine operator. The tests check this for every grid, rank and encoder.
- With heterogeneous material the solver averages the normal and edge shear stiffness fields onto latent locations with normalized triangular weights. This approximation and the material-A correction can distort interfaces. Compression can also introduce spurious rotational components.
- For stiffness eigenvalue x, Stage 5 fits a rotation phase θ(x) = √x (w₀ + w₁ x + w₂ x²). The first compressed forecast uses the Stage 5 encoder and rotation evaluated by Chebyshev expansion on the reduced operator. Each subsequent 8 ms jump implements z_next = P(K) z_now − z_prev. A cubic P approximates 2 cos(8 θ) with matched constant, initial slope and value at x = 0.012. The code checks the endpoints and stationary points on a conservative spectral interval. If the trial cubics are unsuitable, a Chebyshev approximation of the original rotation is used. This is a physics-constrained forecast with a learned spatial representation and inherited time law.
- Stage 5 full and exact rotation use the full reference grid. The latter uses the analytical discrete phase as a numerical control. All methods return three full-resolution displacement fields every 8 ms up to 320 ms. Step and score calculations use float64. UI playback arrays use float32.

## How to interpret the results

All vector errors pool the three native components, all grid samples and all displayed times strictly after H. For the reference sequence u, latent predictions z and orthonormal synthesis map D₃, the squared error splits into two parts.

    ‖u − D₃ z‖² = ‖u − D₃ D₃ᵀ u‖² + ‖D₃ᵀ u − z‖²

Divide by ‖u‖² and take square roots to get the three relative errors reported in the interface. The first term measures the representation limit. The second includes reduced stiffness and temporal evolution errors. Reference encodings used for this diagnostic are computed after each prediction and excluded from its timing.

| Forecast | Dome speed | Dome error | Channel speed | Channel error |
|---|---:|---:|---:|---:|
| Learned 16³ | 1.96× | 19.02% | 2.58× | 11.37% |
| Learned 20³ | 1.05× | 11.36% | 1.52× | 5.04% |
| Learned 24³ | 0.58× | 9.31% | 0.89× | 2.58% |
| Fixed sine 20³ | 1.01× | 11.78% | 1.59× | 4.74% |
| Full grid 2 ms FD | 1.98× | 0.864% | 2.04× | 0.662% |
| Stage 5 full | 0.49× | 0.000209% | 0.47× | 0.000191% |

The dome and channel are different experiments. They change geometry, source, frequency and resolution together. Avoid attributing differences between them solely to grid size. For the dome the 20³ forecast has 5.22% projection error and 10.09% dynamics error. The learned basis wins slightly over the sine basis on the dome and loses slightly on the channel. The 2 ms full-grid control is a better speed and accuracy choice than 20³ on both. These are solver comparisons on synthetic data. Field-data accuracy and generalization to larger surveys are unknown.

benchmark.js uses Node.js 24.24.0 on Linux x64, one warmup per method and shot, five timed trials with rotating order, and the ratio of median 1 ms reference time to median forecast time. Start timing at the shared handoff. Include method setup, encoding, reduced model construction, stepping and all full-field reconstructions. Exclude generation of the common fine material and inputs, loading the fitted models, storage of frames, error diagnostics and rendering. The 1 ms reference medians were 363.3 ms and 599.7 ms. The 20³ dome timing ranges overlap the reference range. Small speed differences should be treated cautiously. Browser timings can differ. The interactive comparison itself runs both methods.

The 20³ forecast matches the sampled SH peaks at 176 and 216 ms when γ = 0.24 and 0, respectively. The P → S preset has 38.95% vector error. Within ±32 ms of the 220.89 ms geometric estimate, the interface and uniform reference curl RMS ratio is 48.56×. The compressed prediction gives about 1.17× because it adds rotation even in the control. A correct peak time alone is insufficient to identify the converted wave. Use the full model for this check. The 49³ grid resolves the 18 Hz vertical S wavelength in material A with only 4.17 grid intervals, so numerical dispersion is also relevant.

## Rebuild and reproduce

Use the extracted directory. The build reads the saved coefficients and numerical reports. To rebuild the single file and check the bundled worker with only Python 3 and Node.js, run

```sh
python3 build.py
node test-worker.js
```

To regenerate the spatial fit and numerical reports, use a working copy. The experiment used NumPy 2.3.5. The temporal parameters are frozen from Stage 5. To refit just the bases using the saved covariance matrices, substitute python3 train.py --cached for the training command.

```sh
python3 -m pip install numpy
OPENBLAS_NUM_THREADS=1 python3 train.py
node test.js
node benchmark.js
python3 build.py
node test-worker.js
```

The optional UI component tests and figure use real 2D canvas surfaces with simulated controls. These test the bundled scripts, CSV content, playback, navigation and selection. They exclude native browser layout, file dialogs and browser-specific worker permissions.

```sh
npm install --no-save @napi-rs/canvas@0.1.100
node test-interface.js --plot
```

- solver.js and presets.js contain the reference and the six preset configurations.
- train.py and snapshots.js produce covariance.json and basis.json. default.json holds the starting training settings.
- latent.js implements the spatial transforms, reduced stiffness, comparators, propagators and scoring.
- index.html and interface.js contain the editable layout and controls. build.py produces the bundled application.
- test.js writes results.json. benchmark.js writes benchmark.json, including individual trials. plot.js uses the plotted fields and benchmark numbers.
