# Reproducing the sector experiment

Run the commands below from the repository root. The [paper](../Seismic-JEPA.pdf) explains the method and [the main README](../README.md) gives a short viewer walkthrough.

## Environment

The solver uses C++17. On macOS it uses Clang, Grand Central Dispatch and Accelerate. On Linux the build script selects OpenMP, CBLAS and OpenBLAS. The recorded runs used macOS, Python 3.12 and NumPy 2.3.5. The Linux build path is untested. Floating-point results may vary across compilers and BLAS libraries.

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r scale/requirements.txt
python3 scale/src/verify.py
```

The audit needs only NumPy. It checks material properties, nested grid coordinates, the analytic dispersion calculation, orthogonality of the three spatial bases, the refitted coefficients and the saved scores. It also recomputes relative errors from the gathers and the volume refinement sums. The archived per-frame error curves and reference energies reproduce the pooled volume scores within the rounding precision of those curves. Recomputing every voxel requires the solver.

## One new 3D simulation

```sh
sh scale/build.sh
python3 scale/src/custom.py --model R1 --source z --hz 1.6
open .runs/Custom.html
```

This command runs the direct simulation and three reduced trajectories. It uses the supplied basis and weights. It builds two output reconstructions for fixed and learned weights. Temporary 3D fields are removed when the command finishes. Each custom run replaces the local Custom.html file. On Linux use your browser to open that file.

Use `python3 scale/src/custom.py --help` for the arguments. The width control sets a scale in the salt radius function. The resulting width varies with depth. Set it to zero for a sector without salt. Positions are in metres and must fall on 32 m nodes. The source choices are X, Y, Z forces or a radial gradient (e). The supported peak frequencies are 1.6, 1.7 and 1.8 Hz. The middle value interpolates between the two training frequencies. Other source bands call for redesigning the grid and retraining the predictor.

```sh
python3 scale/src/custom.py --model R2 --throw 250 --fold 160 --channel 560 \
  --x 1312 --y 1600 --z 384 --source x --hz 1.8
```

## Export an earth model without propagating waves

```sh
python3 scale/src/earth.py R1 --spacing 16
python3 - <<'PY'
import numpy as np
with np.load(".runs/R1-16m.npz") as m:
    print(m.files)
    print(m["vp0_ms"].shape, m["x_m"][-1], m["z_m"][-1])
    print(m["names"][m["lithology"][40, 48, 48]])
PY
```

The arrays use **Z, Y, X** order and exclude absorbing layers. The archive contains integer lithology IDs, names, vertical P and S speeds in m/s, density in kg/m³, dimensionless epsilon, delta and gamma, and coordinates in metres. Use `--spacing 32` for the training mesh. The footprint is half-open, so 96 cells at 32 m occupy 3,072 m and the last integer coordinate is 3,040 m.

## Full training, evaluation and paper

Use a fresh checkout or keep a copy of prior results. The workflow writes results, plots and the offline viewer into the checkout. It needs a C++ toolchain, the Python packages above, at least 16 GB of free disk space for temporary files and a full TeX Live installation for the PDF. This is a CPU computation. The finer sector alone has 12,582,912 padded cells per field and 2,240 time steps. Reproduction can take tens of minutes or longer.

```sh
bash scale/reproduce.sh
```

[reproduce.sh](reproduce.sh) is the complete sequence. It runs the following stages in order.

| Stage | Source | What it does |
| --- | --- | --- |
| Earth model | [earth.py](src/earth.py) | Defines all 27 configurations, ten rocks and coordinates. Generates categorical grids from the same physical surfaces at either spacing. |
| Sampling | [sampling.py](src/sampling.py) | Computes the VTI phase-speed envelope and the axial dispersion relation at the source peak and at 2.78 times the peak. |
| Direct reference | [fd.hpp](src/fd.hpp), [output.hpp](src/output.hpp) | Advances three displacements with variable density and VTI elasticity. Writes staggered native fields and collocated observations. |
| Encoder | [basis.py](src/basis.py) | Builds three orthogonal line bases from T1–T4. |
| Training | [jepa.hpp](src/jepa.hpp), [fit.py](src/fit.py) | Fits eight responses using four pairs per shot from T1–T12. Targets are encoded 40 ms into the future. |
| Evaluation | [eval.hpp](src/eval.hpp), [summarize.py](src/summarize.py) | Scores 30 autonomous predictions for V1–V3 and three trajectories each for N1–N3 and R1–R9. |
| Spatial and temporal checks | [run.py](src/run.py), [patch.py](src/patch.py) | Compares 32 and 16 m grids in R1, an extra time-step control and 8 versus 4 m local high-frequency simulations. |
| Outputs | [viewer.py](src/viewer.py), [figures.py](src/figures.py) | Builds the viewer plus paper plots and tables. The manuscript text describes the recorded experiment. Revisit interpretations after changing inputs. |

The comparison IDs R1–R3 use vertical forces, R4–R6 horizontal forces and R7–R9 explosions. Within each triplet the structures are salt, faulted and folded. N1–N3 contain additional structures withheld from fitting. V1–V3 have fitted predictions only. The shared structural formulas, restricted frequency band and review during development limit generalization claims.

### Rerun the direct grid checks separately

```sh
sh scale/build.sh
python3 scale/src/run.py ref R1
python3 scale/src/run.py learned R1
python3 scale/src/run.py time R1
python3 scale/src/run.py ref R1+
python3 scale/src/patch.py
PYTHONPATH=scale/src python3 -c 'from summarize import collect_grids; collect_grids()'
```

The suffix `+` selects the 16 m direct solver. The `time` mode uses 32 m and halves the time step to 1.25 ms, adjusting damping per step. Both use the same source, output cadence and padding width as R1. The local check runs independently on a shallow window above the salt. The 8 m control is intentionally below the six-interval sampling target. The code rejects other production meshes below the design threshold for the supplied materials. New materials require another angular phase-speed check.

### Rebuild selected outputs

After the full computation, supply any evaluation IDs to choose which wavefields the viewer embeds. The default uses four shots to keep the HTML portable. Building it requires the raw simulation files.

```sh
python3 scale/src/viewer.py R1 R2 R3 R7 N1 N2 N3
```

To rebuild just the paper from the committed results, install the Python requirements and TeX Live and run the following commands. The generated tables take their numbers from the saved JSON. The receiver figures use the original floating-point gathers.

```sh
python3 scale/src/figures.py
pdflatex -halt-on-error Seismic-JEPA.tex
pdflatex -halt-on-error Seismic-JEPA.tex
```

## Reading the records

- [scores.csv](results/scores.csv) gives errors in **percent**. [scores.json](results/scores.json) uses **fractions** and includes each output frame. Each volume error pools squared residuals before normalization. Exterior samples are excluded.
- [lines.npz](results/lines.npz) stores time by receiver arrays, including `R1_reference` and `R1_learned_detail`. Keys ending in `_energy` store the full-volume reference squared norm for each output.
- [grid.json](results/grid.json) compares the direct solutions and forecast. Each metric divides by the second argument. In [grid.npz](results/grid.npz), `line` contains the base, fine, fitted with detail and half-time-step gathers. The eight rows of `sums` pool per-frame squared norms of base minus fine, base minus fitted, fitted minus fine, base, fine, base minus half step, half step and half step minus fine.
- [patch.npz](results/patch.npz) contains two 61 by 48 receiver gathers per frequency. `coarse16` and `fine16` use 8 and 4 m spacing. The 12 Hz keys follow the same convention.
- [sampling.json](results/sampling.json) gives phase and group errors in **percent**. Cases marked `matched` are analytic design examples at the original minimum shear speed. Only the documented sector, refinement and local experiments were propagated for this revision.
- [gram.npy](results/gram.npy) contains 12 × 4 augmented 9 × 9 Gram matrices. [fit.json](results/fit.json) records the normalized training errors and ridge penalty. [basis.bin](results/basis.bin) stores consecutive little-endian float32 X, Y and Z factors with shapes 128 × 48, 128 × 48 and 96 × 36 in C order.

## Additional tests

After creating the R1 reference, run `(cd .runs/R1 && ../check ../../scale/results/basis.bin)`. The native checks cover the damping footprint, free top row, mass-weighted reciprocity, the encoder round trip and the actual interior shear-wave stencil. The optional `node scale/ui/test.js` test uses Node.js 24 and the `@napi-rs/canvas` package to exercise the embedded viewer offline. Neither is needed to open the HTML file.
