# Manuscript and geological atlas

[Main paper](../Seismic-JEPA.pdf) · [LaTeX](../Seismic-JEPA.tex) · [Atlas of 69 distinct layered grids](Geology-Atlas.pdf) · [Benchmark](../benchmark/README.md)

**3D elastic seismic forward modeling in latent space with a joint-embedding predictive architecture** by Naser Tamimi examines wavefield extrapolation in heterogeneous isotropic and VTI media. The [training diagram](JEPA_Training.png) on page 7 shows how a context encoder and three predictors learn from an adjacent block's future representations. Section 3.3 distinguishes this self-supervised objective from the regression that estimates the time-extrapolation operator.

The paper reports a low-frequency feasibility study. Section 2.2 describes the source spectrum and finite-difference sampling. Sections 5 and 6 compare displacement snapshots, common-shot gathers and difference seismograms. Sections 7.2 and 8 distinguish inference time from the cost of generating additional simulations and training the model. The atlas shows a vertical section through the source and a horizontal section at source depth for each of 69 lithologic models.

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
