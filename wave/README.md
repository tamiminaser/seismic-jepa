# Spatial latent propagation in 3D elastic media

[Research report](Spatial-Propagation.pdf) · [Structured comparison](results/comparison.pdf) · [Decision rule](PROTOCOL.md) · [New Earth models](BLIND.md)

We implemented two answers to the [original study's open question](https://github.com/tamiminaser/seismic-jepa/blob/b61e7a08956037aa0b417cd5b1d2f2668ada0689/Seismic-JEPA.pdf). Can a propagator forecast an unfamiliar shot by exchanging information between neighboring latent states? Does JEPA improve that forecast over matched alternatives?

**The empirical model runs entirely in latent space.** It reduced median paired error by **9.07%** when we enabled spatial exchange and compared against a refitted, isolated version using the same encoder. This is an exploratory ablation. Absolute error remained high. A second model with strong elastic constraints was much more accurate. Its recurrence retains reduced finite-difference structure.

## What the new experiments establish

Relative L2 displacement errors are medians over six new shots. The same 70 frames at 89,856 sites and all three components enter every volume score. Zero motion gives 100% error.

| Architecture | Representation or training target | Volume error |
| --- | --- | ---: |
| Independent blocks, refitted | JEPA | 99.39% |
| Interacting blocks | JEPA | 91.75% |
| Interacting blocks | POD | 91.69% |
| Interacting blocks | Direct future samples | 94.47% |
| Interacting blocks | JEPA with fixed component means | 90.38% |
| Structured, before rollout fitting | Band-limited filters | 2.257% |
| Structured | JEPA | 2.285% |
| Structured | Waveforms | 2.288% |
| Prior reduced solver | Waveforms | 2.306% |
| Prior tuned solver with temporal FNO | Waveforms | 2.479% |

The median of paired percentage reductions differs from a ratio of medians. JEPA improved the empirical model by 2.63% against direct-future training but lost 1.45% against POD by this measure. The matched structured comparison gave +0.008% against raw waveforms. Neither meets the 5% criterion. An inference speed difference between identically shaped models trained with different targets is timing variation.

An [error decomposition](results/tokens/projection.json) separates the effects of compression and propagation. Even with perfect coefficients, the fitted JEPA decoder has 10.29% median error. A different optimal linear basis for each test shot, with the deepest plane free, still leaves at least 5.34% for ten features. It takes at least 15 features to compete with 2.257% under this shared block readout. The forecast also misses motion it can represent. At the median, 98.67% of its squared error lies in the decoder span.

On three separate historical shots the median CPU times were 0.133 s for the learned volume, 2.377 s for the structured JEPA model and 1.653 s for the prior waveform solver. The latter two also returned receiver lines. The fast model missed too much of the wavefield for an accuracy-matched speedup claim.

## Run a shot without a reference

Use Python 3.12 from the repository root. The token model runs with NumPy alone. The full environment below supports training, checks and reports. The build adds the C++17 fast token mixer and the structured model. Use Apple Accelerate on macOS or install OpenMP and OpenBLAS on Linux.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r transfer/requirements.txt
sh wave/build.sh
python wave/model.py --case Z1 --architecture tokens --method jepa --out blocks.npz
python wave/model.py --case Z1 --architecture tokens --method pod --out pod.npz
python wave/model.py --case Z1 --architecture structured --method jepa --out structured.npz
python wave/model.py --case Z1 --architecture structured --method field --out supervised.npz
```

Use unused output paths. Replace `--case Z1` with `--input shot.npz` for the [six-array input format](../transfer/CUSTOM.md). The shared validator applies the earlier source and mesh limits. The two new models consume the medium and prescribed load. Neither executes the transfer simulator or fits weights to the input. Each prediction contains `u_xyz` of shape `(70,39,48,48,3)` ordered by time, depth, y, x, component. The time and coordinate vectors are included. Structured runs also output `uz` with 140 samples at 96 receivers. The patch model has no receiver head.

```python
import numpy as np
a = np.load("blocks.npz")
print(a["volume_time_s"][39], a["u_xyz"][39, :, 24, :, 2].shape)
```

The two methods differ substantially in their inductive biases.

- [Patch tokens](tokens.py) compress 24 samples to ten features. Each update uses the current and previous local states, all 26 neighbors, geometry-conditioned terms and a projected force or moment. A 430 × 10 matrix predicts the next state directly. The [native mixer](mix.cpp) accelerates the identical NumPy operation. The physical decoder runs once after all 70 updates. Boundary behavior is learned from examples. This model has no enforced free surface or absorbing boundary and is unsuitable for production seismograms.
- [Structured recurrence](network.cpp) uses 700 updates of filtered vector coefficients and two memory channels. It includes free-surface and outgoing closures. The source filter and output accumulator commute with linear evolution. The learned lateral kernels and material gates generalize an elastic stencil. A separate executable does not make the method solver-free.
- [Moment and force design](blind.py) supplies three new structural families, each with one force and one double couple. The training set has six original simulations and three deeper sources. Both validation cases are shallow. Earlier X and Y tests are retrospective. The six Z cases are an internal holdout for model selection. The isolated refit and subsequent [multi-step training attempt](refine.py) are exploratory.

## Check saved evidence

```sh
sh wave/check.sh
python wave/verify.py --smoke
python wave/paper.py
```

The first command replays the score archives, compact training statistics and selected parameters. The smoke test runs actual forecasts without the simulation bank. It compares the two token implementations, checks source superposition and extends one structured trajectory. The paper script typesets the archived experiment. Recreating the structured comparison plot alone uses `python wave/report.py`.

- [Empirical results](results/tokens/scores.json) include all cases, controls, seeds, late errors, RMS ratios and paired gains. [Validation](results/tokens/validation.json) records a sentinel of 100000 for rejected divergent candidates. [Refit history](results/tokens/refit.json) shows that no exploratory alternative displaced the original checkpoint. [Isolation code](interactions.py) refits after dropping spatial inputs.
- [Projection checks](projection.py) replay the block compression bounds using per-shot Gram matrices. Only this post hoc diagnostic fits ideal coefficients to the test volumes.
- [Structured scores](results/scores.csv), [paired comparisons](results/summary.json), [weights](results/models.json) and [timing trials](results/timing.json) include the earlier controls. Scores are fractions. Keys ending in `_pct` are percentage changes. Reference timings labeled `archived_fd` come from the earlier experiment. The new measurements include the output requested for each model, which differs by receiver availability.
- [Teacher training](teacher.py) uses two adjacent three-component sites at ten successive times. [Perturbation runs](probe.py) use the same 21 directions on all eleven development shots. [Fitting](fit.py) uses shared sensitivities for waveform, random, POD, direct-future and JEPA targets. Held-out forecasts run the entire selected recurrence.
- [Evaluation](evaluate.py) archives time/component energy triples, selected slices and line traces. The empirical lens score uses the volume above and including source depth. The structured score uses the vertical receiver line. The denominators differ.

## Full regeneration

Use a separate clone, sufficient working space for the earlier simulation bank plus several GB, and the [transfer build requirements](../transfer/README.md). These commands replace weights and records. Hardware and numerical libraries can change training and timings.

```sh
sh transfer/reproduce.sh
sh wave/reproduce.sh
```

The original experiment generated new references concurrently with development. The reproduction script runs the stages sequentially. It uses the previous study's saved inputs under `.runs/transfer`, including D, Y and lens cases. The test bank, along with the 242 shared development probes, can take considerable CPU time. Review the narrative and tables before republishing results from another run. No cloud computation is required.
