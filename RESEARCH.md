# Research question and experimental plan

**Can JEPA feasibly model 3D elastic seismic wave propagation in latent space?**

The current example establishes that a model trained with predictive embeddings can propagate compressed histories after a shared, source-driven start. Its useful time range is limited. It has no tested internal scattering capability. Every experiment below is prospective.

## Preserve one common benchmark

Keep [uniform-elastic-R-v1](benchmark/manifest.json) intact. Begin from the current DMDc initializer and recurrent graph. Keep all eight shots, seeds 17, 43 and 83, force width, physical clocks, output axes, 100 frames, 200 line samples and the independently normalized final 0.8 seconds. Keep the same primary and direct training controls. Use the [standalone scorer](benchmark/evaluate.py) for each candidate. Commit new results in a separate named directory with its model configuration, source inputs, code revision and hardware record.

The R results are now public. Use them to detect regressions, never as the only confirmation of a new claim. Tune on separate development cases. Freeze evaluation metrics and model weights before revealing new test references. Use one shot per analysis unit here. When several shots share a geology, resample whole geological realizations with their shots together. With few families report each result. Repeated seeds quantify fit variability, not geological diversity.

For each method report together

* Full and late 3D and line errors on signed motion, per shot and in aggregate, with the FD sum of squares for every 0.4 s bin.
* Error versus time from handoff, drift after the training horizon, signed waveform alignment, polarization and peak-amplitude ratios. Mark weak-signal intervals. Keep phase/gain corrections out of operational scores.
* Warm setup, continuation and readout time, identical output sampling, hardware and thread settings. Log training simulations, fit time, cold load, peak memory and archive bytes separately. Report unavailable measurements as missing.
* Every instability, unsupported input, and shot crossing the internal 3% late threshold. Assess accuracy and timing jointly. The goal is to learn where the method is useful.

## Separate the effects of representation learning

The current moving, frozen, no-agreement, unprojected and state-only conditions all inherit predictive directional messages. The overall direct control changes the message fit as well. A two-factor design can separate these effects.

| Directional training | State supervision | Direct auxiliary targets | Frozen teacher | Moving teacher |
| --- | --- | --- | --- | --- |
| Direct future coordinates | Run | Run | Run | Run |
| Predictive embedding | Run | Run | Run | Run |

Share the 52 training simulations, initialization within each message family, input geometry, POD basis, regional dimensions, history taps, readout, optimizer budget, seeds and sampled batches. Within a row, the frozen versus moving pair isolates target updating. Within a column, change only the directional fit. Repeat the moving and frozen fits with agreement weight zero. Include fixed POD messages, equal-width random projections and matched loss scaling as controls. Track gradient norms, target variance, effective rank and the accuracy of each auxiliary predictor from known histories on development data. Compare one-step errors and multi-step free rollouts separately.

Use the existing paired gain convention. A meaningful benefit requires at least 5% median relative reduction in late 3D error and wins on at least seven R shots against each targeted matched alternative. Inspect late line error and resource costs before attributing value. Confirm a positive effect independently. A failed teacher comparison is informative even if the combined application remains useful.

## Extend the physics in separate suites

| Suite | Vary | Test before adding complexity |
| --- | --- | --- |
| Uniform solid | Source, frequency and velocity ratio within and beyond the training support | Is divergence/curl phase preserved as propagation time increases? |
| One interface | Depth and impedance contrast, then dip | Use identical sources on paired models. Measure transmitted, reflected and converted energy and signed arrival residuals separately. |
| Heterogeneous isotropic | Smooth gradients, then faults, lenses and lateral contrasts | Hold out entire structural families. Change material outside the direct ray and test the difference between gathers. |
| Vertical transverse isotropy | Vertical speeds, density and independent anisotropy parameters | Check positive strain energy, directional phase speeds, angular arrival errors and shear polarizations. |
| Tilted or more general anisotropy | Tilt, azimuth and local stiffness structure | Rotate the stiffness tensor consistently. Hold out orientation ranges and test mode conversion and shear splitting. |

Retain the free top and outgoing lateral and basal boundaries where physically appropriate. Recheck the smallest wavelength, fastest directional velocity, stable time step and numerical dispersion. Refine mesh and time step and expand the padding on representative examples. Avoid interpreting a surrogate difference below the reference uncertainty as improved physics.

**Required architecture change.** A single scalar speed ratio and a uniform-medium response library cannot represent an unfamiliar 3D stiffness field. Add local density and stiffness encodings, directional interface messages and a source initializer that works without a response library specific to the test Earth. Keep the deployed update entirely latent. Test locality with compact perturbations and check how far a signal can travel per update. A second message pass only extends reach when it reads updated neighbors.

Start each new suite by varying one factor, then test joint shifts in geology, source location, mechanism and frequency. Add moment tensors only after a separately checked source representation. Use FD for offline training and held-out physical references. A known-history restart is a diagnostic and must be labeled separately. No model may calibrate itself from the test solution.
