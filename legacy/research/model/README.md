# Reproduce the archived 640 m experiment

This folder preserves the earlier 640 m study and its undersampled high-frequency wavefields. The [current sector study](../../../README.md) has separate code, data and run instructions. The matching shot labels refer to different simulations.

[Project overview and viewer walkthrough](../../README.md) · [Paper](../../Seismic-JEPA.pdf) · [Per-shot results](../paired-results.csv)

The repository includes the fitted model, all six sets of forecast scores and the standalone [viewer](Wavefield-Guided.html). Choose the smallest run that answers your question.

| Goal | What runs | Requirements |
| --- | --- | --- |
| [Check the paper](#check-the-paper) | Recalculate tables from archived results | Python 3.10+ |
| [Test the predictor](#test-the-predictor) | Run the solver and compare a fresh shot with its saved score | Node.js 24 |
| [Refit the correction](#refit-the-correction) | Solve for the weights from saved training statistics and rebuild the viewer | Python 3.10+, NumPy and Node.js 24 |
| [Regenerate the study](#regenerate-the-study) | Generate wavefields, train, validate and score all cases | Same tools plus about 2.5 GB of temporary disk space |

Start each section in the **legacy** directory. From the repository root, run `cd legacy` first. If you are already in `legacy/research/model`, run `cd ../..` instead. Commands use macOS or Linux shell syntax. Keep the `research/` directory intact. Several scripts write results alongside their inputs, so use a separate clone for experiments that change the fitted model.

## Check the paper

```sh
python3 research/report_tables.py
```

The script checks the shot-level numbers in Tables 3 and 5 of the [manuscript](../../Seismic-JEPA.tex), verifies the error decomposition and selected regularization, and regenerates [paired-results.csv](../paired-results.csv), [matched-sources.csv](../matched-sources.csv) and [boundary-results.csv](../boundary-results.csv). It uses only the Python standard library.

## Test the predictor

```sh
cd research/model
node test-closure.js
node test-worker.js
```

The first test checks that the learned model can advance without reading another reference frame and that turning on detail reconstruction leaves the predicted embeddings unchanged. The second runs the solver embedded in the HTML for the 12 Hz salt shot. It checks the forecast error against the saved score and verifies that the worker returns 41 playback frames, including the source interval. Expect `Worker and buffer transfer passed` after the simulation finishes.

For optional interface checks, install `@napi-rs/canvas` with `npm install --no-save @napi-rs/canvas` in this directory. Run `node test-interface.js --quick` to test the salt shot and plots with simulated controls and real canvases. Omit `--quick` to exercise a second shot and switch forecast methods.

## Refit the correction

To fit the weights without generating the 3D training wavefields again, start with [statistics.json](statistics.json). It contains the sums of products needed for the least-squares fit. Only the displacement and displacement-change terms (`Z` and `V`) enter the eight-weight predictor.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy
cd research/model
python fit.py
python build.py
node test-closure.js
```

Look for the row beginning with `4 train %`. With the supplied statistics, the validation error for predicting **one 8 ms step** is about **1.87%**. The default viewer score of **2.74%** measures a different task, a sequence of 24 forecasts evaluated in the full physical volume.

- [fit.py](fit.py) writes `heads.json` and `penalties.json`. Entry `"4"` in [heads.json](heads.json) holds the four displacement weights (`u`) and four change weights (`v`). Numerical libraries can differ in the final digits.
- [build.py](build.py) bundles the current weights, solver and saved scores into `Wavefield-Guided.html`. Reopen that file after building. The unbundled `index.html` is a template.
- If you change the fit, the live solver will use your new weights. The archived comparison bars still show the old evaluation until you rerun `node ../audit.js`, `python summarize.py` and `python build.py` from this directory. Regenerate the other study outputs below if you change the training data, basis or physics.

## Regenerate the study

For a full run, start with a fresh clone and run the following blocks **in order in the same terminal**. Allow time for dozens of 3D simulations. The examples use synthetic sources and a 3D elastic model with vertical transverse isotropy (VTI). All scored runs use a 49³ physical grid, a traction-free top and absorbing sides and base.

### 1. Build the spatial encoder and training pairs

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy
cd research/model
python train.py
node sample.js cache
node gather-fit.js cache
```

[train.py](train.py) uses 12 preliminary simulations per grid to estimate spatial modes. [sample.js](sample.js) generates four pairs per shot, each separated by 8 ms. [gather-fit.js](gather-fit.js) reduces these examples to the statistics used for fitting. The [shot definitions](shots.js) separate 12 fitting shots, 3 validation shots and 3 reserved shots.

### 2. Fit and check stability

```sh
python fit.py
python ../sensitivity.py
node ../stability.js 0
node ../stability.js 1
node ../stability.js 2
```

The one-step objective alone can favor a fit that drifts over many steps. The study compared three ridge penalties over complete validation forecasts and selected 0.01. The sensitivity analysis also refits after omitting each training shot in turn.

### 3. Evaluate and rebuild

```sh
node ../audit.js
python summarize.py
node ../boundary.js explosion
node ../boundary.js x
node ../boundary.js basin
node ../surface.js
node test-wide.js
node measure-guided.js
python build.py
python ../report_tables.py
```

The audit evaluates the three reserved shots (N1–N3), nine earlier shots (R1–R9) and four matched source comparisons. It writes [audit.json](../audit.json) and [guided-results.json](guided-results.json). The final table check targets the published experiment. A deliberate change to the model can cause a mismatch with the paper.

| Output | How to interpret it |
| --- | --- |
| [guided-scores.csv](guided-scores.csv) | Six rows per shot. Values are percentages. The JSON results use fractions. |
| [paired-results.csv](../paired-results.csv) | One row per shot. IDs `blind0`–`blind2` map to N1–N3. IDs `legacy0`–`legacy8` map to R1–R9. |
| [matched-sources.csv](../matched-sources.csv) | Compare the source type and frequency at the same location and forecast duration. |
| [guided-timings.json](guided-timings.json) | Three timed runs per method after warmup, excluding the initial source simulation. Timings depend on the computer. |

The wider-domain check can require over 1 GB of working memory. The viewer offers the same diagnostic under **Wider FD check**. For a basic grid check across nine presets and three resolutions, run `node test-boundaries.js` from `research/model`.

## Regenerate the paper

The [PDF](../../Seismic-JEPA.pdf), [LaTeX source](../../Seismic-JEPA.tex) and [figures](../../figures/) are supplied. To redraw the plots from archived results, start in the `legacy` directory with the Python environment from the fitting step and a LaTeX installation.

```sh
source .venv/bin/activate
python -m pip install pillow reportlab
python research/figures.py
pdflatex -halt-on-error Seismic-JEPA.tex
pdflatex -halt-on-error Seismic-JEPA.tex
```

The second pass resolves cross-references. Alternatively, use `tectonic -X compile Seismic-JEPA.tex`. To recreate the geological illustration and section data, install `@napi-rs/canvas` in `legacy/` and run `node research/geometry.js` there before plotting. The manuscript contains static numerical tables. Rerunning a simulation does not rewrite the paper.
