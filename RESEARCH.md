# Research plan for 3D elastic latent propagation

The current feasibility study deliberately limited source frequencies and training diversity to contain the cost of 3D elastic simulation. The primary fit used 21 shots on 18 grids. The observed loss of internal returns establishes a failure of this fitted model. Its sensitivity to training scale remains unknown.

## Standing scope

Use layered, heterogeneous three-dimensional models in every active experiment, diagnostic, example, test and UI default. Preserve physical internal contrasts in isotropic and anisotropic cases. No single-layer homogeneous fallback. Retain the original signed three-component FD outputs and the near-surface line as separate products. Report numerical sampling, open-boundary approximations, elapsed time, whole-record error and late error together.

The central question is whether a learned latent model can predict a physically useful change in an elastic record when the Earth changes. A positive result requires more than plausible motion and a low global loss. The model must respond at the right receivers with the right phase, polarity and amplitude.

## What to keep fixed

- Freeze the [168-input inventory](geology/manifest.csv), role boundaries, source wavelet, 3D output sites and time grid. Keep the 49 test designs paired across constitutive laws. Preserve historical results under a new revision when changing the method.
- Never fit to a test record, use per-shot FD prefixes or tune on a reflection test presented as a final holdout. The current cases are visible to model designers. Treat them as regression controls.
- Keep the two three-layer P pairs, six deep-lens comparisons and 49 anisotropy differences. Repeat each with signed common-scale changes. Include a conventional positive control. Keep any additional numerical solvers outside latent inference.
- For the next claim, generate an independently held-out family before inspecting predictions, reserve its source range and material tables, freeze the evaluation program and document any changes after results become visible.

## Testing bandwidth and training scale

Keep the current low-frequency suite as a regression benchmark. Give the application study its own version, acquisition design and held-out families. The proposed 2–16 Hz band is a candidate for that study. It was never tested here. Document the spectral amplitude threshold used to define band edges and measure the injected spectrum after spatial source smoothing. A Ricker peak alone does not define a band.

1. **Resolve the wavefield.** On representative layered, faulted and salt models, vary the mesh and time step. Check the slowest shear wavelength, stability, source width, sampling of saved fields and receivers, latent block size and update interval. Compare signed arrival times, amplitudes and late motion against a refined reference.
2. **Measure the value of data.** Before tuning, reserve whole geological families and a separate validation set. Train on nested subsets of the remaining grids. Vary shots per grid separately, including position, mechanism and frequency. Keep both members of a geological pair in the same split. Report learning curves and uncertainty by grid.
3. **Check convergence.** With the same training data, vary the number of teacher updates. Track validation error in free rollout and reflection windows across seeds. Select settings on validation data and evaluate the locked comparisons on the reserved families. Report the direct and frozen controls at the same budget.
4. **Count the full cost.** Record hardware, model construction, FD generation, storage, sample preparation, fitting and inference separately. At fixed domain and duration, halving all three spatial intervals and the time step yields roughly 16 times as many grid updates before padding. Measure wall time and memory on a pilot before budgeting the larger study.

## Next experiment

The projection and one-step diagnostics suggest prioritizing state evolution. Train the recurrent graph with several successive forecasts before computing the loss. Predict both the physical displacement and the future neighboring representation. Choose horizon, weights and stopping only on newly generated development grids. Explicitly distinguish an improved transition from an improved teacher.

Build layered training pairs with identical overburden and source, but different reflector position, contrast or dip. Learn the difference between entire signed wavefields as an additional target. A deep perturbation should not change pre-arrival records except for a measured wavelet tail and numerical uncertainty. Score that window, the first return and the later scattered coda separately. Use a held-out salt-flank or thrust family as a new test, then test tilted anisotropy only after an independent stiffness rotation and reference check.

| Question | Matched experiment | Evidence |
| --- | --- | --- |
| Can the basis preserve a weak arrival? | Encode and decode each member of a perturbed pair using exact FD states | Differential reconstruction error and signed norm ratio |
| Does the teacher help? | Learned, frozen and direct targets with identical graph, input streams, training pairs, budget and validation rules | Paired effects by geological family, sensitivity across at least three fits |
| Does information travel? | Compare a complete graph to a refit without edges, then suppress edges at inference | Receiver traces above a buried perturbation outside the direct paths |
| Does the clock dominate? | Keep rock and source, vary approximate path features or restrict forcing to the source neighborhood | Timing, pre-arrival leakage and reflected amplitude without an FD prefix |
| What is the role of extra data? | Cross paired training on or off with direct and JEPA targets | Report interaction and compute budget separately from teacher effect |
| Is a result practical? | Compare against a reduced grid, a projection-based predictor and a trained neural operator on the same outputs | Error versus elapsed time, memory, training cost, FD break-even count where accuracy overlaps |

## Physical validation before deployment claims

A sampling screen is only a first check. Repeat a stratified set at a smaller mesh and time step and vary the lateral and basal padding independently. Use layered planar cases to verify oblique PP and converted PS moveout and amplitudes, plus vertical and oblique shear behavior in VTI. Validate signed differences, quantify aperture sensitivity and identify which events the acquisition can resolve.

Report negative and unstable runs. Do not infer a gain from unequal training exposure, a difference between two unpaired medians, changes in error normalization or a faster low-accuracy evaluation. A claim specific to JEPA should require reproducible improvements over direct and fixed-target training in both the full and late record, with improved internal returns across independent unseen families.
