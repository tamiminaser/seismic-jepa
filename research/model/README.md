# Wavefield Lab · Stage 3 — vertical transverse isotropy

Open **Wavefield-Stage3.html** in a modern desktop browser. It contains the numerical code and fitted coefficients. No server or network is required. The file index.html is the editable template and needs the build step below.

## First experiments

1. Replay the uniform shot. Its vertical qP speed is 2,000 m/s, ε is 0.28 and δ is 0.06. The horizontal speed is about 2,498 m/s. Turn on **qP wavefront** to see the continuum group-velocity front at the selected time. The contour shows unreflected travel from the center of the source at its pulse peak. It does not track wall reflections.
2. Select **Horizontal**, **Oblique** and **Vertical** to sample 300 m from the source. The oblique offset uses 240 m horizontally and 180 m vertically. All angles are measured from vertical. For an off-center source the probes point toward the farther wall. In layered models a receiver can lie in another material.
3. With ε fixed, move δ between −0.06 and 0.28. The main change is at intermediate angles. **δ = ε** gives an elliptical qP front. **Isotropic** sets both coefficients to zero in both materials. The UI constrains δ ≤ ε, reducing δ automatically if necessary.
4. Compare the default Gaussian pulse with **Gaussian · qP only**. The inner star-shaped front in the default example is a slow branch of the pseudo-acoustic system. It should not be interpreted as a physical elastic shear wave. The qP-only projection is restricted to uniform media. Switching to a heterogeneous model restores the smooth source if necessary.
5. Switch to a flat, dipping or curved interface, or a buried lens. Region B is shaded. Change its vertical speed, ε and δ independently of A. The depth setting controls the first B row for flat layering, the dipping interface at the center, the mean depth for the curved interface, or the center of the lens. Grid spacing is 5 m and the faint grid lines are 240 m apart.
6. Compare the 5 m and two 10 m forecasts, then change the fit while keeping the grid fixed. Select **Residual · auto** to see small differences. The app reports the amplification. A fixed gain of 1 is useful for direct comparisons. Isotropic mismatch is a separate comparison that measures the effect of neglecting anisotropy.
7. Select which marker to move and click any map. Click the trace to seek. Export CSV saves the selected trace, shot configuration, field errors and controls. Values use arbitrary pressure units and ratios are fractions. Errors are blank in the shared input window.

## Physical model

The physical reference is the two-field, constant-density pseudo-acoustic VTI system in x and z. The symmetry axis is vertical and z increases downward. Let A = 1 + 2ε, b = √(1 + 2δ) and V₀ be the vertical qP speed. The horizontal and vertical normal pressure components are h and v. The displayed variable is v.

    h_tt = V₀² (A h_xx + b v_zz) + s_h
    v_tt = V₀² (b h_xx + v_zz) + s_v

The centered finite-difference solver uses 193 × 193 nodes and 1 ms steps on a 960 m square. Both components vanish at all four outer boundaries. The walls reflect. Density, attenuation, tilt and physical shear waves are outside this model. The boundary treatment is an idealized numerical choice.

For 1 + 2δ > 0 and ε ≥ δ the material matrix is positive semidefinite. The solver enforces max[(V₀ Δt/Δx)²(A+1)] < 1 as a sufficient time-step bound. The isotropic limit h = v recovers the scalar Stage 2 equation with the same pulse. The isotropic control preserves the local V₀ map. It is recomputed separately from the first source sample.

The Ricker pulse peaks at t = 0. It is injected from −H through H−1 ms with H = 4 ceil(1500 / f) ms, where f is in Hz. Its value is added as a discrete pressure increment. The default footprint g is a Gaussian with standard deviation 10 m normalized over interior nodes. The point source uses one node. The vertical injection is g, horizontal injection is g(A+b)/(1+b), multiplied by the same temporal pulse. This choice gives equal injections in the isotropic case and is compatible with the rank-one material matrix at ε = δ.

For the optional uniform qP source the code separately projects every discrete sine-mode pair onto the fast branch. For a mode with positive directional differences X and Z, the unscaled matrix is K = [[A X,b Z],[b X,Z]]. The projector is (K − λ₋ I)/(λ₊ − λ₋). Projection is spatially nonlocal and changes the source footprint. The isotropic comparison uses the original Gaussian. The coarse predictor can reintroduce slow-mode content after restriction.

For a phase normal θ from vertical, u = sin²θ and T = 1 + 2εu. The squared qP phase speed divided by V₀² is [T + √(T² − 8(ε−δ)u(1−u))]/2. The group vector is the phase speed times the unit normal plus its angular derivative times the unit tangent. The app solves for the phase normal pointing the group vector at the receiver. Group travel time and the peak of a sampled, finite-bandwidth pulse need not coincide.

Physical background

- [Geophysical Journal International, Appendix A, VTI equations](https://academic.oup.com/gji/article/192/2/613/581589)
- [Xu and Liu, Earthquake Science (2018), pseudo-acoustic artifacts](https://doi.org/10.29382/eqs-2018-0083-5)

## What the JEPA-style predictor learns

The medium and spatial operator are supplied. Six learned coefficients transform a two-time context into paired latent coordinates and predict their future rotation. This is a small, physics-structured joint-embedding experiment. It is not an end-to-end neural simulator or an inversion model.

For the dimensionless, discrete positive directional difference matrix L = diag(Lx,Lz), the operator H_op = M L uses the pointwise matrix M = (V₀ Δt/Δx)² [[A,b],[b,1]]. On the interior, L is positive definite. Write L^(1/2) M L^(1/2) = U diag(q²) Uᵀ. During training, P = Uᵀ L^(1/2) [h,v]ᵀ gives the modal amplitudes. For each mode,

    x = P(t)
    y = [(P(t) − P(t−1))/q − h₀ q x] (1 + b₀ q² + d₀ q⁴)
    θ = q (w₀ + w₁ q² + w₂ q⁴)
    predicted x = cos(lθ) x + sin(lθ) y
    predicted y = cos(lθ) y − sin(lθ) x

model.json stores [h₀,b₀,d₀,w₀,w₁,w₂]. The loss is squared distance between the predicted latent pair and the future state encoded by an exponential moving-average teacher. The first coordinate is fixed to avoid a constant representation. The teacher update is 15% previous teacher plus 85% student. The optimizer is double-precision PyTorch L-BFGS for 60 outer iterations. The encoder is frozen during the first four iterations as longer lags are introduced.

Training uses 24 synthetic 25 × 25 shots, six each for uniform, flat, dipping and curved media. Lens models are withheld. Each of the six lags (1, 4, 16, 48, 96, 176 ms) uses 128 samples selected from modes with 10⁻⁶ < q < 0.62 and amplitudes above a context-dependent floor. Samples are normalized by the context pair norm. The fitted law extrapolates to larger grids, longer horizons and some modal frequencies outside that interval.

At inference, two snapshots of both fields at H−1 and H are the only state observations. Degree-18 Chebyshev polynomials with 64 quadrature points evaluate the learned matrix functions without explicitly constructing the dense eigenbasis. After the first 4 ms step the recurrence uses the identity P(t+4)+P(t−4) = 2 cos(4θ) P(t). Stage 2 fit reuses that experiment's coefficients with the new VTI operator. Exact rotation uses the discrete time law 2 asin(q/2) with shear 1/2 and gain (1−q²/4)^−1/2. Near-roundoff agreement on the full grid is expected for this analytical control.

Both 10 m options retain every other node along each axis for both input fields and interpolate output via separable cubic interpolation with odd continuation at zero walls. There are 97² instead of 193² nodes per component. This factor of 3.96 concerns the spatial state only. The corrected option averages squared vertical slowness and the dimensionless coefficients A and b with separable weights [1,2,1]/4. For each positive 1D difference D it approximates the fine-grid symbol 8(1−√(1−D/4)) by D + D²/16 + D³/128 + 5 D⁴/4096. This is a prescribed spatial correction, independent of training. Neither state reduction nor larger output steps establish an end-to-end speedup.

## Results

Relative L₂ uses all interior points and all 4 ms display frames strictly after H through 360 ms. The scores use Float64 computations. Display traces use Float32. Test shot details and unrounded ratios are recorded in results.json.

| Default 22 Hz Gaussian | 5 m Stage 3 fit | 5 m Stage 2 fit | 10 m basic | 10 m corrected |
|---|---:|---:|---:|---:|
| Uniform | 0.00205% | 0.00469% | 28.59% | 0.56% |
| Flat | 0.00203% | 0.00470% | 23.47% | 2.22% |
| Dipping | 0.00203% | 0.00469% | 24.81% | 5.06% |
| Curved | 0.00207% | 0.00473% | 28.75% | 8.35% |
| Lens | 0.00209% | 0.00471% | 31.09% | 7.08% |

The small full-grid errors reflect a shared physical operator. The exact rotation control has lower error. In the default case, the 10 m correction gives 0.5581% with the learned law versus 0.5578% with exact time rotation. Spatial sampling is the main limitation in that comparison. The single-point uniform case gives 105.76% corrected error, and the high-contrast 34 Hz point-source lens case gives 150.89%. Large errors are possible when short wavelengths, including the slow branch, are poorly resolved.

At 300 m and fixed ε = 0.28, the horizontal and vertical pressure peaks stayed at 124 and 156 ms. For δ = −0.06, 0.06 and 0.28 the oblique peak was 148, 144 and 136 ms. All nine sampled peaks matched between the full-grid forecast and reference. Peaks are local maxima of absolute value in a ±28 ms window around the geometric arrival estimate. This tests a specified arrival window. It does not establish sub-sample timing accuracy.

## Reproduce

The bundled HTML needs no packages. Run the following in the extracted directory to rebuild it from the shipped model and check the numerical fixtures using Node 24 and Python 3.12.

```sh
python3 build.py
node test.js
```

For a fresh fit in a working copy, use the following commands. The included fit used NumPy 2.3.5 and PyTorch 2.15.0. Last digits can vary across platforms. The optional component tests expect the shipped rounded numbers.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy torch
python train.py
python validate.py
python build.py
node test.js
npm install --no-save @napi-rs/canvas@0.1.100
node test-interface.js --plot
```

- train.py generates synthetic data and fits the model. validate.py produces independent Python finite-difference fixtures and dense spectral predictions on small grids.
- solver.js implements the numerical reference, reduced grids, receiver geometry, fast-source projector and forecast. test.js checks Python agreement, the Stage 2 isotropic limit, the analytic control, the elliptic wavefront, projected source and receiver peaks.
- stage2-control.js is the previous solver retained solely for regression checks. stage2-weights.json stores the earlier fit.
- interface.js and index.html are bundled by build.py. test-interface.js uses simulated controls and real canvas surfaces. It checks playback, parameter changes, the coarse-grid warning, probe movement and CSV content. It does not exercise a browser layout or native download prompt.
