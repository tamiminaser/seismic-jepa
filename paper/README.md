# Manuscript and geological atlas

[Main paper](../Seismic-JEPA.pdf) · [LaTeX](../Seismic-JEPA.tex) · [Atlas of 69 distinct layered grids](Geology-Atlas.pdf) · [Benchmark](../benchmark/README.md)

The main paper is a self-contained assessment of joint embedding prediction in 3D elastic seismic modeling. It includes the FD sampling, constitutive law, source, graph, target learning, matched objectives, timing protocols, storage and rollout diagnostics, and targeted reflection tests. The atlas shows one cut through a source and one plan slice at its depth per map. A suffix `i` preserves geometry and selects the isotropic twin.

The paper by Naser Tamimi reports a low-frequency feasibility study. Section 2.2 distinguishes the peak of a source wavelet from its bandwidth. The [full-page training diagram](JEPA_Training.png) on page 7 follows two neighboring blocks from a finite-difference simulation to the prediction of future embeddings. Section 3.3 explains how the fits reuse samples from each independent shot. Sections 7.2 and 8 separate the measured cost of a forecast from the unmeasured cost of scaling up.

## Typeset the paper

To rebuild the single-column PDF with the existing tables and figures, run these commands from the repository root using a standard TeX Live installation with pdfLaTeX and Latin Modern. No simulations or Python packages are needed for this step.

```sh
mkdir -p .runs/paper/pdf
pdflatex -halt-on-error -output-directory=.runs/paper/pdf Seismic-JEPA.tex
pdflatex -halt-on-error -output-directory=.runs/paper/pdf Seismic-JEPA.tex
```

The second pass resolves cross-references. The finished file is `.runs/paper/pdf/Seismic-JEPA.pdf`. Keep the training diagram at `paper/JEPA_Training.png` when copying the sources. The bibliography is part of the main LaTeX file.

## Regenerate the tables, figures and atlas

Use Python 3.12 and pdfLaTeX. From the repository root run

```sh
python -m pip install -r paper/requirements.txt
sh paper/build.sh
```

The build verifies compact numerical archives, regenerates tables, draws the atlas, signed panels, reflection and error figures, and runs pdfLaTeX twice. It stops on overfull boxes and unresolved citations. It does not need raw training volumes, PyTorch, a GPU or fresh simulations. Temporary output goes to `.runs/paper/pdf/`.

## Evidence behind the figures

- [Geological sections](atlas.py) use the physical 3D rock-label arrays. The front face passes through the displayed source. The map at right shows the same grid at source depth.
- [Wavefield figures](figures.py) use [unscaled vertical displacement](sections.npz). For each row the color limit equals the largest absolute value across reference, prediction and residual. Bilinear interpolation only affects rendering.
- [Tables and numerical fields](tables.py) use [the test records](../results/) and [comparison archives](../controls/). The paired comparison uses the same ordering for full and late windows. Time-window errors use their own FD denominator.
- [Reflection figure](../reflections/returns.pdf) uses the [signed probe traces](../reflections/traces.npz) and their fixed gates. The [lead-time experiment](../reflections/histories.csv) isolates loss of the return across successive graph steps.

The manuscript describes the experiments in this repository. If an experiment is changed, verify the numerical interpretation in the text and captions as well as regenerating the tables. The [archive](../archive/README.md) links to older papers and software with incompatible domains or evaluation settings.
