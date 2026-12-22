# Milestone 1C · Can spatial exchange sustain a 3D elastic wavefield?

[Five-page report](Spatial-Continuation.pdf) · [Forecast your own shot](USAGE.md) · [Six new test shots](CASES.md) · [Decision record](PROTOCOL.md) · [Scores](results/accuracy.json) · [Timings](results/timing.json)

**A graph of 512 local states retained substantially more late motion than the global model.** On six new homogeneous isotropic shots, median 3D error after the training window fell from 102.61% to 28.11%. With neighbor communication disabled and the transition refitted, error rose to 106.77%. The practical 3% continuation goal remains unmet.

**The improvement is shared with other training objectives.** JEPA beat fixed principal component messages on all six shots. Learning to predict a future embedding with a moving teacher gave slightly worse median late-volume accuracy than direct prediction, fixed whitening or freezing the teacher at initialization.

## Run it

From the repository root with Python 3.12, use an unused output path. Neither raw simulations nor a native compiler are needed to forecast or replay the saved evidence.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==2.3.5 scipy==1.16.2
python exchange/forecast.py --case P1 --out p1.npz
python exchange/forecast.py --case P1 --arm direct --out p1-direct.npz
sh exchange/check.sh
```

The output contains 100 three-component displacement volumes at 40 ms spacing and 200 vertical samples at 96 receivers at 20 ms spacing. The first snapshot is at −0.76 s and the last at +3.20 s relative to the source peak. See [input and output conventions](USAGE.md). A single isotropic material, a known Ricker pulse and an oblique vector force are supported. The time interpolation uses nearby states on both sides. This is an offline model.

## What the comparisons measure

The 32 m FD simulations start from rest. Each of the six new test cases has a distinct site after accounting for horizontal rotations and reflections, and a velocity ratio absent from training. These are tests of interpolation in a restricted family. The 52 training simulations end at +2.40 s. None of the P-series responses enters training. M1 and M6 from [Milestone 1B](../mobile/README.md) are development cases.

| Method | 3D through +2.00 s | 3D through +3.20 s | 3D after +2.40 s | Vertical line after +2.40 s |
| --- | ---: | ---: | ---: | ---: |
| Earlier global JEPA | 1.53% | 7.07% | 102.61% | 101.49% |
| Spatial JEPA | 1.66% | 2.68% | 28.11% | 39.35% |
| Direct prediction | 1.66% | 2.67% | 27.78% | 37.91% |
| Fixed whitened targets | 1.64% | 2.65% | 27.56% | 37.24% |
| Frozen teacher | 1.65% | 2.65% | 27.33% | 36.96% |
| Fixed POD messages | 1.71% | 2.81% | 29.87% | 45.99% |
| Refitted isolated regions | 7.56% | 13.10% | 106.77% | 98.09% |

The error is the L2 norm of the signed residual divided by the norm of the reference on the same samples. We averaged each shot's errors over three sampling seeds and took the median over shots. The 3D metric includes all components at all 89,856 output locations. We did not adjust the amplitude or arrival times. The [prior model replay](results/previous.json) uses the very same six references.

All six spatial JEPA shots met the original 3% volume, 5% late volume and 3% line criteria through +2.00 s. The corresponding medians were 1.66%, 2.82% and 0.84%. The earlier global model is slightly better in that window. Over the whole record, five shots have volume and gather errors under 3%. The entire final 0.8 s has only 5.78% of the earlier interval's displacement norm at the median. No shot met the 3% continuation criterion. The alternative interval (2.60, 3.20] s also showed a substantial improvement over the earlier model, from 105.55% to 30.51% median volume error.

### Is there a JEPA-specific advantage?

Each paired gain is one minus the ratio of JEPA error to control error on a shot. Positive values favor JEPA. The table gives the median gain for 3D motion after +2.40 s. This differs from computing a ratio of pooled medians. Bootstrap intervals enumerate all ordered resamples of the six shots, holding each shot’s seeds together. These are descriptive intervals on a small designed suite.

| Comparator | Paired gain | JEPA wins | 95% bootstrap interval |
| --- | ---: | ---: | ---: |
| Direct training | −0.86% | 2/6 | −4.1% to +1.3% |
| Whitened target | −1.79% | 2/6 | −3.4% to +2.1% |
| Frozen teacher | −2.27% | 1/6 | −4.8% to −0.6% |
| Fixed POD messages | +7.37% | 6/6 | +3.7% to +11.4% |
| Refitted isolated regions | +73.88% | 6/6 | +70.4% to +75.3% |

The [decision rule](PROTOCOL.md) required at least 5% median gain and five shot wins against every matched control. Only fixed POD passed that comparison among the matched models. The isolated control has fewer inputs. It measures the value of access to neighboring states. A secondary test of the vertical receiver line yielded a 2.44% median paired gain over direct training with four wins, with a wide interval from −12.1% to +13.9%.

## How the propagator works

1. The [common initializer](propagate.py) uses the earlier solver-free dynamic mode decomposition with control (DMDc) model. It starts with the source and material, builds a response map from compressed training factors and advances a 30-coordinate state to canonical +1.60 s. The canonical clock multiplies physical time by Vs / 1700. Four recent global codes and the map contract directly into local states. No FD state, per-shot fit or decoded wavefield is required for this transfer.
2. The [local dictionary](prep.py) uses proper orthogonal decomposition (POD) of sampled training blocks. The global field is partitioned into 8 × 8 × 8 regions. Each four-frame block has 5 × 6 × 6 sites and three components, reduced from 2160 samples to 224 coefficients. The deepest plane is repeated to pack 40 depth samples. Each update advances two frames. Only new samples are decoded for output after all updates.
3. The [encoder fit](train.py) masks a neighboring region and predicts its embedding at leads of 160, 320 and 480 ms. For one direction let X be the sender’s context, Y the withheld future of its neighbor, E the online encoder and T the target encoder. We fit a head for each lead to minimize the squared distance between X E H and Y T. Eliminating the linear heads by least squares gives an eigenproblem for the leading predictive directions under a regularized covariance constraint. Orthogonal alignment before updating T removes arbitrary sign and axis changes. The teacher moves 30% toward E at each of eight iterations. Final QR orthogonalization keeps the message subspace.
4. Direct prediction uses all future POD coefficients as targets. The whitened control scales those targets with a fixed inverse square root of the sender covariance. Frozen keeps the initial teacher fixed. Fixed POD sends the same leading coefficients for all directions. Every spatial arm except isolated sends 112 coordinates to face neighbors and 24 to edge or corner neighbors. Inference dimensions match, while pretraining costs differ.
5. The [learned transition](graph.py) combines each local state and up to 26 incoming messages. Known effective P speed also modulates the self and face features. Six sets of ridge-fitted weights distinguish the surface, interior and bottom, each with or without a lateral boundary. The graph applies no prescribed elastic derivative or FD update. Four rounds of synthetic perturbation penalties reduce sensitivity to unstable directions. Training uses different subsamples for seeds 17, 43 and 83. The archives store half-precision weights and the inference code uses single precision.
6. The [gather readout](gather.py) estimates vertical displacement along the receiver line at coincident volume times. It was fitted on the same 52 training runs. Temporal interpolation supplies the remaining samples.

## What still limits accuracy?

We ran [retrospective diagnostics](results/diagnostics.json) after evaluating the frozen models. These diagnostics deliberately access FD states. They are excluded from all inference and timing comparisons.

* Giving the graph the true history once at +1.60 s on the canonical clock lowered median physical tail error from 28.11% to 25.09%.
* Over the same twelve canonical frames in (2.40, 2.88] s, a single reference handoff yielded 22.53% error. Replacing the state with the true four-frame history before every 80 ms advance yielded 1.85%.
* Encoding and decoding four-frame blocks of the true tail lost 0.63% at the median. This checks spatial representation alone. It is not a forecast.

The gap points to accumulated prediction error or missing history in the state. It motivates comparing longer histories with training over uninterrupted rollouts. The [perturbation tests](results/growth.json) record natural logarithms of norm ratios for one Gaussian input at four speed settings. All 18 final models reduced the perturbation after 100 updates in those probes. This finite test cannot guarantee stability on arbitrary inputs.

## Compute and reproducibility

On one Apple silicon CPU host, a warm forecast took 0.912 s versus 11.558 s for the homogeneous FD code. The median of paired ratios was 12.67×. Initialization took 0.729 s and continuation with output took 0.186 s. These are separate medians. The [benchmark](timing.py) rebuilds all shot-specific state on every call, rotates method order over three repeats and measures one fresh full FD run per shot. Training, one-time model loading and output file writes are excluded. The late-wave accuracy differs substantially. The timing ratio cannot be interpreted as an equivalent-accuracy acceleration.

The quick checks validate the [snapshot](results/manifest.json), recompute scores from signed residual norms, replay timing arithmetic and test the state transfer, graph locality, linearity and a forecast with packaged weights. To regenerate the 1C experiment, use a **disposable clone** with at least 10 GB free, Python 3.12, C++17 and Apple Accelerate or OpenMP and OpenBLAS.

```sh
python -m pip install -r transfer/requirements.txt
sh exchange/reproduce.sh
```

The script retains the frozen 1B initializer, regenerates the training bank if needed and replaces all 1C weights and results. Hardware and numerical reductions can change fitted subspaces and timings. Review the published report text after retraining. The 32 m references are numerical comparators. Independent short and long runs had identical overlapping outputs. Grid convergence of late motion, heterogeneous media, anisotropy and general source mechanisms remain untested in this phase.
