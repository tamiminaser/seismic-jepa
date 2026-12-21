# Learning a correction for compressed 3-D elastic wavefields

Research manuscript, 21 December 2026. This archive accompanies the paper and includes a standalone simulator. The study concerns a synthetic 3-D elastic displacement forecast in known VTI media. The frozen POD representation and eight fitted coefficients implement a JEPA-inspired predictor. No field survey data or pretrained neural network are needed.

## Reading and editing

- Open Seismic-JEPA.pdf to read the 18-page manuscript. Sections 1–3 introduce the problem and terminology. Sections 4–8 develop the method. Sections 9–14 report the experiments and limitations. The appendices give solver and fitting details.
- Edit Seismic-JEPA.tex with the figures folder beside it. The manuscript is anonymous. Insert the author list, institutional affiliations and any required disclosures before submission.
- Open research/model/Wavefield-Guided.html in a browser for the earlier interactive model. The additional fixed-weight detail control, matched source experiment and 1 ms Galerkin control are separate scripts in this archive.
- Inspect research/paired-results.csv and research/matched-sources.csv for the data underlying Tables 3 and 5. All error columns in those two files use percent. Rows N1–N3 are the three new test configurations. R1–R9 are previously examined configurations. The first matched-source run duplicates R1.

The compiled figures are included. For a local build, use a full TeX Live installation (tested with 2026). From the extracted folder run

```sh
pdflatex -interaction=nonstopmode -halt-on-error Seismic-JEPA.tex
pdflatex -interaction=nonstopmode -halt-on-error Seismic-JEPA.tex
```

## Checking the results without rerunning simulations

Use a working copy. Scripts regenerate the corresponding output files. The table checker uses the Python standard library. The sensitivity analysis needs NumPy. The solver and its numerical tests use Node.js with no third-party modules. Versions used here were Python 3.12, NumPy 2.3.5 and Node.js 24.24.0.

```sh
python3 research/report_tables.py
python3 research/sensitivity.py
node research/model/test-closure.js
```

The checker reconstructs the two shot-by-shot result tables from the saved simulations and compares every displayed case value to the LaTeX. It verifies orthogonal error decomposition, handoff times, improvement counts and agreement of the shared methods to 1e-9 absolute or 1e-8 relative tolerance in fractional error. The sensitivity script refits the weights from per-pair sufficient statistics, changes the penalty and drops one training shot at a time. The JavaScript test recomputes an embedding pair and checks the additive operator, projection and autonomous rollout.

## Repeating the paper experiments

The archived model already has its frozen basis and trained weights. Run from this folder. The audit solves 28 trajectories and may take several minutes. It writes partial results as it progresses. Let it finish before rebuilding figures or checking the tables.

```sh
node research/audit.js
node research/galerkin-control.js
python3 research/sensitivity.py
python3 research/report_tables.py
```

For a fresh training run, first follow the Reproduction section in research/model/README.md from inside research/model. To rebuild the initial POD basis as well, run python3 train.py before those steps. The option --cached reuses the saved covariances. Return here and repeat the paper experiments. A full regeneration may differ at floating-point precision across platforms. Rerun timing in isolation. The benchmark records the host and excludes shared input generation, scoring and rendering. The compression factor compares two recurrent arrays and does not measure peak memory.

## Figures

To regenerate the plots from the stored arrays, use Python with NumPy, ReportLab and Pillow. To regenerate the geological volume and section arrays, also install the optional canvas dependency. The plotting script uses Arial when available on macOS and otherwise uses Helvetica.

```sh
python3 -m pip install numpy==2.3.5 reportlab==4.4.10 pillow==13.0.0
npm install --no-save @napi-rs/canvas@0.1.100
node research/geometry.js
python3 research/figures.py
```

Run the two LaTeX passes again after changing the figures.

## Data map

- research/model/guided-results.json contains the five original methods with case parameters, overall error, final frame, rock contacts and receiver diagnostics. The corresponding timings are in guided-timings.json. Results named physics and learned use the linear readout. Guided uses the fitted correction with detail.
- research/audit.json stores 12 fixed (F) and 12 learned (L) trajectories plus four matched-source runs. The two readouts share a trajectory within each record. Error values in this JSON file are fractions. Each errors row contains time in ms, linear error, error with detail, retained error, omitted error before reconstruction and remaining omitted error after reconstruction. The lines arrays for R1 and R7 store reference displacement and two signed prediction residuals, first linear and then with detail. Receiver index varies fastest.
- research/galerkin-control.json compares the original Galerkin update with eight 1 ms central differences. The delta_points field uses percentage points. research/sensitivity.json reports validation scores in percent.
- research/model/splits.json, covariance.json, basis.json, statistics.json and heads.json preserve the training record. Frozen geometry and solver logic are in presets.js and solver.js. The corrective responses and forecast loop are in closure.js and latent.js.

The paper measures agreement with a particular discrete reference. It gives no assurance of continuum accuracy, stability at longer horizons, field performance or acceleration. The manuscript and analysis code were prepared with AI assistance and require author review before submission.
