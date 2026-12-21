> **Historical 640 m experiment.** Use [the current study](../README.md) for the corrected sampling, wave solver and research paper. The original second-order mesh undersamples the high-frequency shear waves. Run the commands below from the `legacy/` directory unless you are cloning the repository.
>
> Shot labels such as R1 and N1 are local to each study. The sector study changes the geometry, material laws, source, receiver line, frequency, solver, forecast times and encoder. Compare errors only within the same study.

# Seismic JEPA

**Can a compressed 3D wavefield predict the next reflection?**

<img align="right" width="280" src="figures/salt.png" alt="Cutaway of the default synthetic basin showing folded layers around a salt body">

In **seismic forward modeling**, we specify a source and a subsurface model, then calculate what receivers would record. Imagine pausing the simulation just as a wave reaches the edge of a salt body. If we save a compressed snapshot and restart from it, how accurately can we predict the arrival time and strength of the reflection?

We use the learning objective of a **Joint Embedding Predictive Architecture (JEPA)**. The model predicts the next wavefield in a compact representation. During training, we compare that prediction with a full simulation encoded the same way. The elastic wave equation governs propagation. Eight learned weights estimate how motion lost in compression affects the next prediction.

[Run the viewer](#run-the-viewer) · [Try a shot in Node.js](#run-a-shot-in-nodejs) · [Reproduce the study](research/model/README.md) · [Read the paper](Seismic-JEPA.pdf)

## Why this matters

Seismic imaging and full-waveform inversion often require saving or recomputing large wavefields. A compressed snapshot can look accurate yet omit motion that changes a later reflection. Forecasting tests whether the information we kept is enough to continue the simulation.

We held the geology, solver, compression and output reconstruction fixed for each shot. Changing only the correction weights from fixed to learned **reduced wavefield error on all 12 synthetic shots**. This isolates an improvement in propagation. The prototype still runs more slowly than direct simulation.

## Run the viewer

**No installation needed.** On GitHub, open [Wavefield-Guided.html](research/model/Wavefield-Guided.html), click **Download raw file**, then open the downloaded file in a desktop browser. The solver, weights and saved results are bundled into this one offline file.

If you prefer to clone the repository, run these commands in Terminal on a Mac.

```sh
git clone https://github.com/tamiminaser/seismic-jepa.git
cd seismic-jepa/legacy
open research/model/Wavefield-Guided.html
```

### Your first experiment in the salt basin

The viewer starts with a 12 Hz vertical force in the salt basin (shot R1). The first calculation can take a minute or more. Click **JEPA results** to reach the controls. The bars show saved scores. The live result appears below **Same shot**.

1. **Find the start of the forecast.** Press play or drag the time slider. Both simulations share the input through 128 ms. From 136 to 320 ms, the compressed model advances on its own. Watch the reference, prediction and residual side by side.
2. **Test the learned correction.** Under **Same shot**, select **Fixed**, then **Learned**. Let each run finish and compare **Vector L₂ error**. Both use the same linear reconstruction.
3. **Test reconstruction.** Select **Learned + detail**. The predicted compressed states stay the same. Only the conversion back to a full wavefield changes.
4. **Check what a receiver sees.** Click a point in **Linked sections** to move the receiver. Compare arrival times and amplitudes in **Receiver trace**. The **Shot gather** panel shows the same event across a line of receivers.

| Same shot, same source | Vector L₂ error | What changes |
| --- | ---: | --- |
| No correction | 4.91% | Propagate the compressed state without a correction |
| Fixed | 4.53% | Add physics-based corrections with unit weights |
| Learned | 4.14% | Fit the eight weights from simulated examples |
| Learned + detail | **2.74%** | Also reconstruct fine-scale displacement at the output |

**Vector L₂ error** compares all three displacement components with the finite-difference reference across the entire volume and forecast interval. **Frame** scores one instant. **Shot gather** scores one component along a receiver line. For the default shot and receiver line, **Learned + detail** gives 2.74% volume error and 2.09% gather error.

For a harder case, open **JEPA results**, choose **Salt basin · 16 Hz · Explosion** and click **Run saved shot**. The learned forecast with detail reaches **26.30%** error. This shot changes the source location, mechanism and frequency together. [Table 5 in the paper](Seismic-JEPA.pdf) compares source types and frequencies at a common location.

## What JEPA learns

An *embedding* here is a compact list of numbers describing the wavefield. We use the same fixed spatial basis, built by proper orthogonal decomposition (POD), to represent the present and the future.

1. **Encode the present.** Store displacement and its change over the last millisecond. Together they describe where the rock is displaced and how it is moving.
2. **Predict 8 ms ahead.** The local elastic forces suggest corrections for motion the basis discarded. Four weights act on displacement and four on its change. The solver advances the corrected fields through eight 1 ms steps, then compresses them again.
3. **Learn from the future.** During training, compare that prediction with the encoding of the actual simulated state 8 ms later. Fit the weights using 48 pairs from 12 training shots. During forecasting, feed each predicted pair into the next step.

The encoder stays fixed while we fit the eight weights by ridge regression. This experiment tests one JEPA-inspired objective. Whether it outperforms training directly on wavefield samples remains an open question.

### What the results support

We reserved three geometries for evaluation and excluded them from both fitting and validation. Here is the median volume error across those shots.

| Reconstruction | Fixed weights | Learned weights |
| --- | ---: | ---: |
| Same linear reconstruction | 8.96% | **8.11%** |
| Both reconstruct fine detail | 8.31% | **6.48%** |

The study also evaluated nine earlier shots. All cases use synthetic geology and were inspected during development. Field performance remains untested. [Compare individual shots](research/paired-results.csv).

Between steps, the forecast stores **307,200 values** compared with 2,558,790 in the direct solver, an 8.33× reduction. It still needs full-grid work arrays and force calculations. In the [default-shot benchmark](research/model/guided-timings.json), the learned forecast with detail took 42.47 s versus 3.25 s for direct simulation. Peak memory savings remain unverified.

## Run a shot in Node.js

With Node.js 24, paste this block into a macOS or Linux terminal from the legacy directory. It runs three fresh forecasts with the supplied weights. No npm packages are needed.

```sh
node - <<'JS'
const preset = require('./research/model/presets')
const { simulate } = require('./research/model/latent')
const shot = preset('basin')
for (const method of ['physics', 'learned', 'guided']) {
  const run = simulate(shot, method)
  console.log(method, (100 * run.overall).toFixed(2) + '%')
}
JS
```

Expect `physics 4.53%`, `learned 4.14%` and `guided 2.74%`. These correspond to **Fixed**, **Learned** and **Learned + detail**. Change `'basin'` to `'rift'` or `'arch'` to try the faulted basin or folded trap.

## Verify or extend the experiment

From the legacy directory, use Python 3.10+ to verify the paper against the archived runs. This checks the saved numbers and regenerates three CSV tables without running a new simulation.

```sh
python3 research/report_tables.py
```

- [Refit the weights, rebuild the viewer or rerun training](research/model/README.md)
- [Inspect the elastic solver](research/model/solver.js), [physics-based correction](research/model/closure.js) and [forecast loop](research/model/latent.js)
- [Explore the six methods and 72 shot-level results](research/model/guided-scores.csv)
- [Edit the paper](Seismic-JEPA.tex) or [regenerate the figures](research/figures.py)

<details>
<summary>Earlier experiments and version tags</summary>

The Git history was reconstructed from the saved source packages. Each tag points to a complete snapshot. The numbered stages and earlier basin experiments live under `research/model/` in their respective snapshots.

| Version | Source snapshots |
| --- | --- |
| Wavefield Lab | [Stage 1](https://github.com/tamiminaser/seismic-jepa/tree/stage-1/research/model) · [Stage 2](https://github.com/tamiminaser/seismic-jepa/tree/stage-2/research/model) · [Stage 3](https://github.com/tamiminaser/seismic-jepa/tree/stage-3/research/model) |
| 3D models | [Stage 4](https://github.com/tamiminaser/seismic-jepa/tree/stage-4/research/model) · [Stage 5](https://github.com/tamiminaser/seismic-jepa/tree/stage-5/research/model) · [Stage 6](https://github.com/tamiminaser/seismic-jepa/tree/stage-6/research/model) |
| Complex geology | [Basin](https://github.com/tamiminaser/seismic-jepa/tree/basin/research/model) · [Refined](https://github.com/tamiminaser/seismic-jepa/tree/refined/research/model) · [Guided](https://github.com/tamiminaser/seismic-jepa/tree/guided/research/model) |
| Studies | [Original study](https://github.com/tamiminaser/seismic-jepa/tree/original-study) · [Revised study](https://github.com/tamiminaser/seismic-jepa/tree/free-surface) |

See [the current study](../README.md) for the active code and results. The tags above preserve earlier experiments and their original directory layouts.

</details>
