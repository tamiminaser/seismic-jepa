# Analysis plan for the joint transfer test

This is an internal analysis plan, written during development before reviewing X-series wavefield accuracy. It is not an independent preregistration. Reference generation can run concurrently with development. No X-series scores, initialization states or calibration shots enter fitting or validation. T1–T6 supply fitting trajectories, V1–V2 support development and X01–X12 are used once for the primary comparison. Report all twelve, including failures and weak traces. All observations are synthetic.

## Question and decision rule

Does predicting learned embeddings improve the accuracy of a transferable elastic propagator? The primary outcome is per-shot relative L2 error over all components, sites and 70 frames against the 32 m reference. We compare methods on the same individual shots, summarizing with medians and the median percentage reduction within pairs. The main causal contrast holds the projected update and its parameterization fixed and changes the objective from waveform error to embedding error. The second contrast addresses the same question inside the solver-free modal model.

To describe a material improvement in this study, require at least 5% median paired relative reduction, a win in every family by its median, and no increase in median late volume or receiver error against the matched field control. The 5% criterion is a judgment about practical value in this experiment. It is not a hypothesis test. To claim superiority to the other approaches, also require lower median volume error than the competing methods with comparable or better inference time. Any advantage from reusing a cheaper spatial update is separate. Failure of a control to fit does not imply a general advantage over its method family.

## Comparison set

- Conventional fixed and previously tuned coarse operators.
- Shared reduced dynamics fitted with raw waveform loss, a proper orthogonal decomposition of short packets, a future-waveform-trained teacher, a mean pullback metric, and nonlinear joint-embedding targets. Include a no-memory ablation.
- A Fourier neural operator correcting the same tuned coarse input, charged for that input. It operates on full histories and outputs the sampled volume.
- A separate solver-free model of oscillatory latent dynamics, including a matched waveform-trained version.

For each field, include the late interval (0.8, 2.0] s, components, receiver line when available, whole-trace phase and amplitude checks. Report group trends by structural family and mechanism. The three families are not 12 independent populations. Resampling paired shots within families will be labeled conditional on these families. Do not interpret sample counts as evidence for general geological coverage.

## Timing

Report execution on one machine under sequential load separately from concurrent data-generation timers. Use one test per family (X01, X08, X10), identical output sampling and known prepared inputs. Measure the cost of initialization, propagation and reconstruction into memory. Exclude serialization, file transfers, scoring, interpreter startup and checkpoint loading. Report repeated model timings and at least one direct solve per case. Report offline training effort separately. Benchmarks do not establish field-scale performance.

## Honesty about the latent state

The projected model advances a lattice of compressed coordinates using a physics kernel. That is a reduced spatial solve even though no fine state is decoded in its time loop. The modal model is the strict test of inference without a spatial solver. The paper will distinguish these two settings. Scores reflect agreement with one discretization. They do not establish accuracy against nature.

## Diagnostic addendum

Before inspecting any X-series accuracy outputs, add a basis-capacity check. Compare the exact temporal projection error on all twelve reference volumes to the observed solver-free errors. For the first rotated-force case in each family (X01, X05, X09), complete an orthonormal source basis with two additional reference solves each. In local radial, transverse and depth coordinates, measure the fraction of the Green tensor that the five-channel modal representation cannot express. Split temporal and structural restrictions by commuting projections. This addendum is diagnostic only. No extra reference is available to a predictor.
