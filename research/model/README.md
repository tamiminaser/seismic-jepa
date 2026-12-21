# Wavefield Lab · Physics-guided JEPA

Open **Wavefield-Guided.html** in a desktop browser. The application runs offline. It starts on the 12 Hz salt shot with **Learned + detail** selected. Use **JEPA results** to see five comparable forecasts. The selector changes the saved comparison. A bar loads that saved case and method. **Same shot** changes the method and keeps your current geometry, source and receiver. Open **Training and evaluation** to compare all twelve shots. The volume, contact and receiver errors below the controls are live.

## What was trained

The new predictor is a small physics-guided joint-embedding predictor with a frozen linear encoder and an eight-parameter learned residual. The forecast targets are future embeddings. No network was pretrained or fine-tuned in this stage. The POD encoder and its shared target copy remain fixed. This avoids a collapsed target but also limits what the two embeddings can capture. The Stage 5 temporal parameters are used by earlier comparison methods only.

Each prediction interval is 8 ms. Let E be the separable encoder and D = Eᵀ its orthonormal synthesis matrix, applied separately to each displacement component. A recurrent state is the concatenation of two embeddings

    z = E u(t)
    v = E [u(t) − u(t−1 ms)]

The source is already off at handoff. The initial pair, material model and weights are the only forecast inputs. During inference, subsequent states are the model's own predictions. E and D on a pair mean applying them to both elements. Let F be the supplied 3D VTI physics solver advancing a displacement and backward difference by eight source-free 1 ms steps. In block notation the reduced operator is

    P₀      = E F D
    ΔPθ     = E F Hθ
    Pθ      = P₀ + ΔPθ = E F (D + Hθ)

This equality uses linearity for a fixed medium. The code evaluates the combined expression once. The baseline here uses a different placement of projection from the earlier Galerkin predictor. Comparisons against P₀ and a fixed-weight variant isolate the effect of learning. The entire gain from the previous Galerkin model cannot be attributed to training.

### Geological correction

Let K be the positive elastic stiffness operator for a 1 ms step, Q = I − DE and M = 0.45 diag(K)⁻¹ on the interior, with zero boundary entries. Each input embedding x generates four displacement-shaped features

    h₁(x) = −Q M Q K D x
    hⱼ₊₁(x) = hⱼ(x) − Q M Q K hⱼ(x)
    Hθ(x) = sum over j = 1…4 of θⱼ hⱼ(x)

The first feature extracts the unresolved part of the elastic force. Subsequent features apply relaxation in the same subspace. All features depend on the local rock stiffnesses. The outer Q prevents them from changing the retained input coordinates. Four weights for z and four for v are shared across space, components, shots and time. Large coefficients can cancel across correlated features. The weights are coefficients in this basis. The material parameters remain fixed. The relaxation factor and ridge penalty are design choices.

### Training loss and splits

Each shot contributes four context and future pairs at offsets 0, 40, 80 and 120 ms after handoff. Targets are 8 ms later. Training minimizes the mean of

    0.5 [ ||ẑ − z*||² / ||z*||² + ||v̂ − v*||² / ||v*||² ]

plus a squared coefficient penalty. The asterisks denote the same frozen encoder applied to the future simulated fields. Ridge strength is 10⁻⁴ times the mean diagonal of the normalized feature Gram matrix. The one-step loss is quadratic in the weights, so the eight coefficients are fitted by a linear solve. The displayed one-step score is the square root of the mean unpenalized loss, expressed as a percentage. Rollout errors below measure displacement over the entire forecast.

- 12 training geometries supply 48 pairs. Three different validation geometries supply 12 pairs. Four terms gave the smallest one-step validation score among orders 1, 2, 3 and 4. The score fell from 2.786% with zero correction to 1.772%. Free-running validation results for zero, one, two and four terms are in validation.txt. The columns are validation shot, solver, total percentage, original projection percentage, in-basis percentage, final-frame percentage and approximate runtime in ms.
- Three new test geometries were fixed before fitting and excluded from training and model selection. Nine additional tests repeat the known benchmark. The nine previous Galerkin scores are reused from refined-results.json. Test outputs never enter model updates or the objective. Source type, frequency, geometry and position can change simultaneously. Only within-shot method comparisons isolate the choice of predictor.
- The synthetic shots share a procedural geology generator and a fixed table of ten rock properties. No new rock physics or field observations were used. The runs use 49³ nodes, a 640 m domain, fixed walls, constant density and vertical symmetry axes. Generalization to different discretizations, field recordings, longer forecasts and new material distributions is untested.

## Results

| Case | Previous Galerkin | No correction | Fixed | Learned | Learned + detail |
|---|---:|---:|---:|---:|---:|
| New salt, 13 Hz vertical | 11.22% | 9.94% | 9.24% | 8.17% | 6.62% |
| New folds, 11 Hz Y | 4.22% | 3.76% | 3.55% | 3.28% | 1.92% |
| New faults, 14 Hz explosion | 19.67% | 17.93% | 17.19% | 16.02% | 14.74% |
| Original salt, 12 Hz vertical | 5.18% | 4.46% | 4.13% | 3.73% | 2.60% |
| Original salt, 16 Hz explosion | 29.85% | 27.01% | 26.34% | 25.16% | 24.06% |
| Median of nine repeats | 11.80% | 10.72% | 10.03% | 8.68% | 7.11% |

All values are relative L2 displacement errors against the same 1 ms finite-difference reference, pooling all three components, all voxels and all 8 ms outputs strictly after handoff through 320 ms. Each case has equal weight in the median. **No correction** sets all weights to zero. **Fixed** sets them to one. **Learned** uses the fitted coefficients for propagation. All three share the linear output D. **Learned + detail** also applies the same fitted displacement lift Hθ at readout, with no extra trained parameters. The final two have identical latent states.

For a reference u*, the squared error of the enhanced output equals the sum of squared errors inside and outside the original basis. The inside error is ||z − E u*||² and the outside error is ||Hθ z − Q u*||². The old projection loss ||Q u*||² is a floor only for a decoder restricted to the original basis. For this reason the app reports it separately. The guided trajectory also yields the linear output results, using this orthogonal decomposition for exact volume scores and decoding separately for contact and gather scores.

- In the 12 cases, the learned operator with linear output improved volume error over the fixed correction 12 times, contact error 11 times, and receiver-line error nine times. The guided output improved all three scores over the earlier Galerkin method on all 12 shots. The sample size is small. The high errors on explosion cases limit interpretation of converted waves.
- The recurrent state ratio is (49/24)³ = 8.51. Each forecast still uses full-grid stencil applications and full-resolution temporary arrays. The visualization keeps full frames for playback. Compression in this report measures state values only.
- The default salt shot took 4.28 s for the learned forecast with detail, 4.38 s for the learned forecast with linear output, 4.40 s for the fixed correction, 0.90 s for no correction, 2.54 s for Galerkin and 0.44 s for reference FD. These are medians of three post-handoff runs per method after one warmup, including initialization and decoding. Small differences between learned variants can reflect timing variation. See guided-timings.json. The app also retains the prior five-run benchmark table, which was timed separately.
- The goal of less than 2% error across cases, at least eightfold compression and a speedup over the reference remains open. The next experiment should test a compact local approximation to the learned correction, trained over multiple rollout steps and evaluated on a new geology family. Monitor stability and receiver traces separately.

## Reproduction

All files are local. The source bundle includes the runnable HTML. Python 3.12 with NumPy and Node.js 24 were used. No Python or Node installation is needed to open the HTML.

The lightweight path refits the weights from saved normalized Gram matrices. The verification test independently recomputes a validation pair, tests the additive operator identity, checks out-of-basis projection and confirms that the readout cannot alter the next latent state.

```sh
python3 fit.py
python3 summarize.py
python3 build.py
node test-closure.js
node test-worker.js
```

To regenerate from model inputs, run these commands from the source directory. The intermediate cache needs about 680 MB. Keep the measured timing run separate from other heavy work.

```sh
node sample.js cache
node gather-fit.js cache
python3 fit.py
node validate.js gal24 block0 block1 block2 block4 > validation.txt
node test-guided.js
python3 summarize.py
node measure-guided.js
python3 build.py
node test-closure.js
node test-worker.js
```

- shots.js and splits.json list the training, validation and fresh test designs. Source coordinates are grid indices. closure.js defines the features, block evolution and reconstruction. latent.js applies the learned correction. solver.js contains the VTI solver and synthetic geology.
- statistics.json contains sufficient statistics per pair. Only the Z and V matrices enter the predictor fit. U, W and A are diagnostic matrices for reconstruction and projected acceleration. The separate force fit in heads.json is diagnostic and unused by the predictor. heads.json contains the coefficients for all four orders.
- guided-scores.csv contains the complete 60 method and shot combinations as percentages. guided-results.json uses fractions. Contact scores include interior nodes touching a different rock along any coordinate direction. The gather uses vertical displacement along X at Y = 320 m and Z ≈ 253 m. Those two diagnostics use archived float32 values. Vector scores use float64.
- To test simulated controls and real canvas rendering, install @napi-rs/canvas version 0.1.100 locally and run `node test-interface.js`. The tests omit native browser layout and file dialogs.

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
- The normal stiffness coefficients are evaluated per rock. Shear stiffness at edges is the harmonic average of the four adjacent samples. The original Stage 6 reduced operator averages full stiffness arrays onto latent locations. Its derivative correction uses the marine shale as background. The 2 ms control requires a conservative stability check and can be unavailable for fast salt on a fine grid.
- The earlier spatial basis remains frozen. The new correction was trained on separate synthetic basin shots. Displacement archives use float32. Relative L₂ scores are computed in float64 before archival and pool all components, all voxels and all displayed forecast times. The simulator takes two successive full displacement fields at handoff and the supplied medium as input.

