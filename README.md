# Seismic JEPA

**Seismic forward modeling** predicts how waves from a known source travel through the subsurface and what receivers record. This experiment asks how accurately a compressed 3D wavefield can predict reflections from faults, folded layers, and salt bodies.

**How JEPA is applied.** We use the learning objective of a Joint Embedding Predictive Architecture (JEPA). A fixed encoder compresses the current and future wavefields into a shared representation. The model learns a correction to the physics-based propagator by predicting the future representation from the current one.

[Read the paper](Seismic-JEPA.pdf) · [Browse the simulator](research/model/) · [Reproduce the experiments](research/model/README.md) · [View the scores](research/model/guided-scores.csv)

## Run the simulator

Clone this repository or download and extract the source archive from GitHub. Open **research/model/Wavefield-Guided.html** in a desktop browser. It is self-contained and works offline. The first run computes a reference and a learned forecast. The 640 m cube contains the physical geology. Additional cells extend it on both X and both Y sides and below the base. All output and error calculations exclude those layers.

- **Inspect boundary tests** shows the five artificial faces and two corner receivers, the free-surface pulse tests and an example of sensitivity to domain size.
- **Wider FD check** reruns the selected source in two finite-difference domains with the same free surface, grid interval and physical rock model. The larger domain moves the start of damping 32 intervals farther away. Allow extra time and over 1 GB of working memory.
- **Learned + detail** returns to a forecast against the standard, 16-cell padded reference. The training, reduced forecast and direct paths share the boundary rules.

## What to look for

The traction-free surface and internal rock contacts produce physical returns. The five exterior sponges reduce artificial returns but some energy can still come back. Near the bottom of the salt basin, the residual relative to a wider grid was 17.99% of the corresponding fixed-wall residual over 144–320 ms. That ratio is a comparison between traces, not a physical reflection coefficient.

For the default salt shot, the learned forecast differed from standard FD by 2.74% and from wider FD by 6.12%. Standard FD differed from wider FD by 5.46%. Each result is a relative displacement norm over the physical volume from 136 to 320 ms with the second field as denominator. The wider solution is also finite. Check sensitivity to domain size before interpreting small late arrivals.

## Reproduce the experiments

Keep the folder structure intact. See [the model guide](research/model/README.md) for the training order, tests, controls and software requirements. The numerical sources, model parameters and saved results are included. The offline page can be rebuilt with Python 3.

```sh
cd research/model
python3 build.py
node test-boundaries.js
```

The boundary tests and all 12 evaluation shots were rerun with these conditions. Use **research/model/guided-scores.csv** for all six methods, **research/boundary-results.csv** for receiver checks and **research/wide-check.json** for the three volume comparisons by time. Earlier modeling stages are historical versions and should be kept separate.

## Paper and figures

The 18-page **Seismic-JEPA.pdf** accompanies the editable **Seismic-JEPA.tex**. Sections 5–10 explain how the predictor is trained and distinguish forecast accuracy from reconstruction quality. The work uses fixed spatial encoders and a fitted correction. Results describe synthetic wavefields.

From the package root, run the following commands to verify the numerical tables, regenerate the five plotted figures and typeset the manuscript. Python 3.10+, NumPy, Pillow, ReportLab and Tectonic with its TeX bundle are used. The verification command itself requires only Python.

```sh
python3 research/report_tables.py
python3 research/figures.py
tectonic -X compile Seismic-JEPA.tex
```

The script checks the case rows of Tables 3 and 5, the surface image tests, the selected penalty and the enlarged-domain errors. The timing trials behind Table 6 are stored in **research/model/guided-timings.json**. Timings depend on hardware and software. Repeating the benchmark does not rewrite the manuscript.

The geological illustration and rock sections are supplied. To regenerate these inputs before plotting, install @napi-rs/canvas in the package root and run `node research/geometry.js`. Work in a copy to preserve the archived results.

## Earlier experiments

The Git history was reconstructed from the saved source packages. Each tag points to a complete snapshot. The numbered stages and earlier basin experiments live under `research/model/` in their respective snapshots.

| Version | Source snapshots |
| --- | --- |
| Wavefield Lab | [Stage 1](https://github.com/tamiminaser/seismic-jepa/tree/stage-1/research/model) · [Stage 2](https://github.com/tamiminaser/seismic-jepa/tree/stage-2/research/model) · [Stage 3](https://github.com/tamiminaser/seismic-jepa/tree/stage-3/research/model) |
| 3D models | [Stage 4](https://github.com/tamiminaser/seismic-jepa/tree/stage-4/research/model) · [Stage 5](https://github.com/tamiminaser/seismic-jepa/tree/stage-5/research/model) · [Stage 6](https://github.com/tamiminaser/seismic-jepa/tree/stage-6/research/model) |
| Complex geology | [Basin](https://github.com/tamiminaser/seismic-jepa/tree/basin/research/model) · [Refined](https://github.com/tamiminaser/seismic-jepa/tree/refined/research/model) · [Guided](https://github.com/tamiminaser/seismic-jepa/tree/guided/research/model) |
| Studies | [Original study](https://github.com/tamiminaser/seismic-jepa/tree/original-study) · [Free surface and absorbing boundaries](https://github.com/tamiminaser/seismic-jepa/tree/free-surface) |

Use `main` for the current physics and results. Earlier studies used different boundary conditions. Their scores are unsuitable for a direct comparison with the revised model.
