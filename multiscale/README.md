# Milestone 1E · Can multi-timescale JEPA reduce waveform drift?

[Six-page report](Multiscale-JEPA.pdf) · [Offline explorer](Multiscale-Explorer.html) · [Run a shot](#run-a-forecast) · [Eight test sources](CASES.md) · [Decision record](PROTOCOL.md) · [Scores](results/scores.json)

**The revised model improved late 3D accuracy on all eight shots over the original 1D JEPA model. Additional training on state error alone achieved slightly lower median error.** Neither the prediction agreement term nor the moving teacher met the predefined improvement criterion. The full-record scores pass the 3% goal on all eight shots. The late scores pass on none.

## Measured results

We replayed 1D on the **same new R shots**. Its earlier 20.95% late-volume result came from a different suite. We did not use those earlier scores as the baseline here. There are 168 new forecasts and 144 replays from the previous milestone. The seven 1E variants use the same graph dimensions, inference steps and time samples.

| Model | Full 3D | Late 3D | Late vertical line |
| --- | ---: | ---: | ---: |
| 1D JEPA replay | 2.071% | 19.105% | 26.782% |
| 1E JEPA | 2.049% | 18.522% | 26.441% |
| No consistency penalty | 2.047% | 18.507% | 26.298% |
| Frozen teacher | 2.049% | 18.524% | 26.441% |
| Unprojected motion features | 2.048% | 18.546% | 26.359% |
| State loss only | 2.046% | 18.504% | 26.055% |
| Direct supervision | 2.010% | 18.228% | 25.633% |
| Fixed POD messages | 2.001% | 18.888% | 28.983% |

Errors divide the L2 norm of the signed residual by the FD norm over the same samples. We make no amplitude or time adjustments. Each cell is the median over eight shot means, each combining seeds 17, 43 and 83. Full covers the entire four-second simulation. Late covers physical (+2.40, +3.20] s. The final 20 volumes account for just 0.339% of the full squared displacement at the median. Strong early motion masks large late errors.

The 1E JEPA medians through +2.00 s were 1.59% on the full 3D record to that point, 2.63% on the volume over (+0.80, +2.00] s and 0.88% on the receiver line. All eight passed the original 3%, 5% and 3% bounds. Through +3.20 s, median receiver error was 1.33%. The final interval had a displacement norm ratio of 99.51% but 18.51% waveform error even after normalizing both fields to unit norm. A single gain factor cannot resolve this discrepancy.

### Did JEPA help?

| Late 3D comparison | Median paired gain | Wins | Descriptive 95% interval |
| --- | ---: | ---: | ---: |
| 1E JEPA over 1D JEPA | +2.271% | 8/8 | +1.807 to +3.204% |
| 1E JEPA over no consistency | −0.105% | 2/8 | −0.209 to +0.036% |
| 1E JEPA over frozen | +0.008% | 5/8 | −0.005 to +0.023% |
| 1E JEPA over unprojected | +0.022% | 6/8 | −0.022 to +0.096% |
| 1E JEPA over state only | −0.146% | 1/8 | −0.347 to −0.004% |
| 1E JEPA over direct | −1.547% | 1/8 | −2.265 to −1.014% |
| 1E JEPA over fixed POD | −1.326% | 3/8 | −4.709 to +2.075% |
| State only over its own 1D start | +3.320% | 8/8 | +2.609 to +4.213% |

Gain is one minus the candidate error divided by the control error per shot, followed by a median across shots. That statistic can differ in sign from a comparison of two separate medians, as it does for fixed POD. Intervals use 20,000 paired resamples with whole shots as units. They describe these eight designed shots. The [decision rule](PROTOCOL.md) required a 5% median gain and at least seven wins against each matched control for a JEPA-specific claim. The same rule separately tested the agreement term. Neither passed. Comparing 1E state alone to its own 1D start shows that further training can explain an improvement of this size.

## What limits the direct predictors?

The **direct jump maps** are four auxiliary predictors used during training. The **direct supervision baseline** is a separate recurrent model. The following limitation concerns the jump maps. It does not constrain the recurrent model or all possible JEPA architectures.

The [diagnostic](diagnose_e.py) gives the predictors true field histories to separate time stepping from source initialization. For the B data, we evaluated the ridge fit on the same sources and again after removing all eight anchors of one source at a time. A partitioned ridge identity computes those deletions in double precision. A direct refit on 51 sources verified the identity for one block. The shared 1C POD basis stays fixed. The matched-time R test uses the same +1.20 to +1.76 s canonical anchor times. The **late** R test holds six target blocks fixed and changes the starting history according to lead.

| Quantity | 80 ms | 160 ms | 320 ms | 640 ms |
| --- | ---: | ---: | ---: | ---: |
| Jump fit on training sources, 32 channels | 1.43% | 1.52% | 1.71% | 2.11% |
| Jump with one whole source omitted, 32 channels | 6.26% | 6.86% | 8.42% | 11.00% |
| Jump on new sources at matched times, 32 channels | 19.77% | 20.00% | 21.14% | 23.86% |
| Jump on late targets, 32 channels | 90.65% | 91.40% | 90.52% | 68.57% |
| Lowest attainable error in the jump output span, 32 channels | 86.99% | 85.08% | 79.32% | 52.12% |
| Recurrent 1E JEPA on the same late targets, 32 channels | 0.87% | 2.32% | 5.15% | 9.01% |
| Recurrent 1E JEPA, decoded new 3D frames | 1.42% | 3.22% | 6.65% | 10.30% |

The last five rows use the new shots. The common 32 channels contain four frames per block. At 80 ms they overlap the anchor by two frames. The final row scores only the two new frames per block, twelve frames over canonical (+2.40, +2.88] s. Longer jumps start earlier, and their regression targets extend later in the training interval. Both effects matter when reading across columns. Offline temporal resampling can use adjacent future samples. All of these tests use true histories and are excluded from operational scores.

### A constraint on the global output space

The large late errors motivated a [post hoc projection test](span.py). For a fixed lead, every direct output is a linear combination of the 416 rows of its training target matrix $Y_h$. Let $Q_h$ denote the orthogonal projector onto that row space. For a true target $y$, any combination $aY_h$ satisfies the standard orthogonal decomposition

$$
\|y-aY_h\|^2=\|(I-Q_h)y\|^2+\|Q_hy-aY_h\|^2.
$$

The first term gives a lower bound even if the predictor can see the future and choose an optimal coefficient vector separately for each token. [Double-precision QR](results/span.json) gives **52.12% minimum relative error at 640 ms** in the 32-channel representation. In the learned 16-channel representation we project the bank through the online head and compare to teacher targets. Its corresponding minimum is **50.23%**. The part outside the span accounts for a median 57.76% of squared jump error in 32 channels and 55.05% in 16 channels. The recurrent predictor produced 9.01% error on the same 32-channel targets because it can construct different spatial patterns. The bound explains a limitation of the global predictor. It does not prove that this limitation caused the training outcome.

The cosine between the feature-space direction toward the teacher and the direction toward the shortcut averaged within each shot and summarized by the median ranged from −0.080 to −0.022 across leads. This diagnostic describes weak alignment on late states. It does not measure the gradient of the trained parameters. The next useful test is a spatially local multi-step predictor with shared regional weights and lead-dependent reach. Check its best attainable error on held-out development sources before using its predictions to train the recurrent model.

## Runtime and stability

The warm JEPA path took **0.958 s** and the direct supervision baseline **0.964 s** per shot. FD took **13.91 s**, ranging from 12.89 to 14.79 s on one Apple silicon host. The median paired ratios were 14.02× and 13.94× respectively. These are ratios at the measured accuracy. They establish neither equal-accuracy acceleration nor a specific computational advantage from JEPA.

We interleaved a fresh FD run with three warm trials per learned model for every shot and used seed 17. Shot setup including the early output took a median 0.761 s for JEPA, followed by 0.196 s for continuation and readout. Medians are computed separately. All timings include output sampling in memory and exclude offline training, model loading, compilation and file writes. The training-only direct maps and projection heads are absent at inference. The [random history test](results/growth.json) found transient growth up to 3.12 times the initial JEPA state norm and a maximum ratio of 0.00273 at update 100. A finite probe cannot certify stability for arbitrary inputs or durations.

## Run a forecast

Use Python 3.12 from the repository root. The fitted weights and upstream library are included. No simulator, training data or calibration shot is needed for a new forecast. Choose unused output paths.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==2.3.5 scipy==1.16.2
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python multiscale/forecast.py --case R4 --out r4.npz
python multiscale/forecast.py --case R4 --arm direct --out r4-direct.npz
sh multiscale/check.sh
```

Choose R1 through R8 and seed 17, 43 or 83. For a custom shot, replace `--case R4` with `--input custom.npz` using the [six-array example](../exchange/USAGE.md#supply-a-custom-shot). Use one isotropic material, a vector body force, a zero moment tensor and a Ricker pulse. These R identifiers refer to the [1E cases](CASES.md) only. The position and effective P speed of each R shot lie inside the joint convex hull of the training inputs under horizontal symmetries. This is a test of spatial interpolation and temporal extrapolation within a restricted family of rocks and sources.

The default forecast is `--arm jepa --seed 17 --steps 100`. The extrapolation warning is expected. For a shorter record through +2.00 s use `--steps 70`. Output `u_xyz` has axes time, depth, y, x and displacement component, with shape (100, 39, 48, 48, 3) at 40 ms sampling. Output `uz` has shape (200, 96) and contains vertical displacement at 20 ms sampling along a receiver line at 160 m depth. The NPZ also includes coordinates, time axes and shot parameters. Source peak time is zero.

Download the raw [Multiscale-Explorer.html](Multiscale-Explorer.html) and open it locally. Select the shot, model and seed, then inspect the late time window or a receiver. The errors are unscaled. The residual display gain changes only the pictures. The table averages three fits within each shot, while the plots show one selected fit.

## How the propagator works

The [shared 1D path](../horizon/dynamics.py) begins at rest. Dynamic mode decomposition with control (DMDc) propagates 30 coordinates driven by the source. Compressed responses from the 52 training runs supply the spatial maps. The canonical clock multiplies physical time by Vs / 1700. At canonical +1.60 s the model transfers its own recent predictions to an 8 × 8 × 8 graph. Messages arrive from up to 26 neighboring blocks. Each block carries 224 proper orthogonal decomposition (POD) coordinates for four frames. Four local history taps extend the span to twelve sample times. Each recurrent advance produces two new frames. Only latent states feed the next update. The output interpolation is offline. The prefix, global-to-local transfer and output decoder are common to all models.

### Direct multi-timescale prediction

The [jump operators](jumps.py) use all 512 blocks from one time. We retain the first 32 POD channels per block and weight them by the positive square root of the identity plus 12 times the corresponding temporal-difference Gram matrix from [1D](../horizon/trajectory.py). This emphasizes motion without discarding static components. Denote this map by $C$. Each row of $X$ is one flattened, unit-normalized $C(z_t)$. Each row of $Y_h$ contains $C(z_{t+h})$ divided by the same context norm. We use eight context times per shot, indices 7 to 14, across 52 B trajectories. The direct predictor at lead $h$ is

$$
J_h(x)=xX^T(XX^T+0.002 I)^{-1}Y_h, \qquad h\in\{1,2,4,8\}.
$$

This is a fitted global linear operator in a 16,384-dimensional representation with rank at most 416. It takes no intermediate steps. We fix its regression coefficients during recurrent training. The early handoff, direct maps and recurrent transition all use information learned from the original B simulations. The direct branch therefore supplies a second learned prediction of the future without independent labels.

### Recurrent training and agreement

From a true initial training history, [training](train_e.py) advances freely for 11–16 updates through canonical +2.40 s. At a randomly selected **predicted** anchor, four direct predictions and the continued recurrent trajectory predict matching times. The direct branch sees one compressed global state. The recurrent branch retains delayed local states. Let $P_h$ be the learned online projection from 32 channels to 16 at lead $h$ and $T_h$ the corresponding stop-gradient teacher. Define

$$
p_h=C(\hat z_{t+h}) P_h, \qquad q_h=J_h(C(\hat z_t)) P_h, \qquad t_h=C(z_{t+h}) T_h.
$$

The formula applies the local projection after restoring the 512-block shape. In addition to relative state error at every step, we minimize a sum over four leads

$$
\mathcal L_{aux}=\sum_h \frac{0.75(32/d)}{2(\|C(z_{t+h})\|_F^2+10^{-10})}
\left(\|p_h-t_h\|_F^2+\|q_h-t_h\|_F^2+\gamma\|p_h-q_h\|_F^2\right).
$$

The projected models use $d=16$. Unprojected models set both projections to the identity and use $d=32$. The agreement coefficient $\gamma$ equals one except in the no-consistency control. Gradients pass through both paths, including the direct input, and back through the earlier updates. We keep just the recurrent graph for deployment. All controls receive 26 additional optimizer updates using the same shot batches and time draws within each seed. Their loss-dependent step lengths may differ. The 1E fine-tuning objective omits the separate 1D regional kinetic penalty.

| CLI arm | Starting checkpoint | Auxiliary supervision |
| --- | --- | --- |
| `jepa` | 1D state | Four learned projections, teachers move 20% toward the online projections per update |
| `free` | 1D state | Same teacher and future losses, zero path-agreement coefficient |
| `frozen` | 1D state | Same learned online projections with fixed target projections |
| `plain` | 1D state | All 32 motion channels with agreement |
| `state` | 1D state | Relative state loss alone, no direct predictions |
| `direct` | 1D direct | All 32 channels with agreement and non-JEPA messages learned by direct supervision |
| `fixed` | 1D fixed | All 32 channels with agreement and fixed POD messages |

The first five models share the JEPA directional encoders learned in 1C. Only the final two have no JEPA training at any stage. The comparisons to frozen and unprojected isolate downstream changes. The state control tests the whole auxiliary objective at the same optimization budget. The comparison with the old 1D JEPA model also changes the initialization, sampling schedule and losses.

## Evidence and reproducibility

We recorded the design in [PROTOCOL.md](PROTOCOL.md) and committed the fitted weights and code hashes before the 1E evaluation. This is an internal experiment. We used earlier P shots during development. The R reference and older-model runs were prepared independently before scoring the new models. The raw reference driver regenerates one long and one short record for each shot. Their overlapping samples agreed byte for byte. This checks the implementation at the same grid spacing. It does not establish grid convergence or absolute Earth fidelity.

The measured task starts at −0.80 s relative to the source peak and ends at +3.20 s. Each reference uses 1,600 steps of 2.5 ms on a 32 m physical mesh with 96 × 96 × 80 nodes, a traction-free top and outgoing treatment on the padded sides and base. All 20 late volumes and 40 late line samples lie beyond the +2.40 s canonical training endpoint. See [CASES.md](CASES.md) for positions, source parameters, numerical checks and output sampling.

- `sh multiscale/check.sh` checks the fitted model manifest, all projection heads, derivative tests, locality, signed force scaling, forecast prefixes and deployment without training maps or reference inputs. It compares a new R4 forecast with the saved receiver line and section. It replays the [1D baselines](results/prior.json), [1E scores](results/scores.json), [fixed-lead tests](results/diagnostic.json), [stability probes](results/growth.json) and [CPU timings](results/timing.json). The archived frame norms allow rebuilding the scores offline. To independently recompute the 3D residuals, generate the raw FD wavefields again.
- `python multiscale/viewer.py` regenerates the offline comparison. With Node.js 18 or newer, `node multiscale/test_viewer.cjs` checks all 168 shot, model and seed selections using a simulated browser document. For the paper install `reportlab==4.4.10 pillow==13.0.0` and run `python multiscale/report.py`. Its interpretation describes the published run.
- In a **disposable clone** only, run `sh multiscale/reproduce.sh` to rebuild training simulations, references, the six 1D baseline replays, the seven 1E variants and their evaluations. It replaces results and model files. Use C++17 with Apple Accelerate or OpenMP and OpenBLAS, the Python packages above and roughly 10 GB of free scratch space. The script keeps the frozen [1D models](../horizon/README.md) and [upstream dependencies](../exchange/README.md). Their separate instructions cover earlier training stages. Floating-point results and timings depend on the compiler, numerical libraries and host.
- To compare regenerated reference waveforms against the archived hashes on the same platform, use `python multiscale/references.py` and `python multiscale/record_fd.py` before replacing any archives. Default replay uses saved evidence. The `--build` and `--record` options replace artifacts.
