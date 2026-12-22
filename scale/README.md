# Reproducing the sector experiment

Run the commands below from the repository root. The [compressed-restart paper](Compressed-Restart.pdf) explains the method and [the main README](../README.md) gives a short viewer walkthrough.

## Environment

The solver uses C++17. On macOS it uses Clang, Grand Central Dispatch and Accelerate. On Linux the build script selects OpenMP, CBLAS and OpenBLAS. The recorded runs used macOS, Python 3.12 and NumPy 2.3.5. The Linux build path is untested. Floating-point results may vary across compilers and BLAS libraries.

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r scale/requirements.txt
python3 scale/src/verify.py
```

The audit needs only NumPy and the files already in the repository. Use a normal Python session with assertions enabled. It checks material properties, nested grid coordinates, the analytic dispersion calculation, orthogonality of the three spatial bases, the refitted coefficients and the saved scores. It also recomputes relative errors from the gathers and the volume refinement sums. The archived per-frame error curves and reference energies reproduce the pooled volume scores within the rounding precision of those curves. It also checks the domain extension, axis exchange, individual traces, training controls and the numerical section of the main README. Recomputing every voxel requires the solver.

## One new 3D simulation

```sh
sh scale/build.sh
python3 scale/src/custom.py --model R1 --source z --hz 1.6
open .runs/Custom.html
```

This command runs the direct simulation and three reduced trajectories. It uses the supplied basis and weights. It builds two output reconstructions for fixed and learned weights. Temporary 3D fields are removed when the command finishes. By default a new custom run replaces the local Custom.html file. Add `--output .runs/Alternate.html` to keep a separate viewer. On Linux use your browser to open that file.

Use `python3 scale/src/custom.py --help` for the arguments. The width control sets a scale in the salt radius function. The resulting width varies with depth. Set it to zero for a sector without salt. Positions are in metres and must fall on 32 m nodes. The source choices are X, Y, Z forces or a radial body force (`e`) proportional to the negative gradient of a Gaussian. Its positive pulse is outward. It has no calibrated explosive yield. The supported peak frequencies are 1.6, 1.7 and 1.8 Hz. The middle value interpolates between the two training frequencies. Other source bands call for redesigning the grid and retraining the predictor.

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

The arrays use **Z, Y, X** order and exclude the exterior padding. The archive contains integer lithology IDs, names, vertical P and S speeds in m/s, density in kg/m³, dimensionless epsilon, delta and gamma, and coordinates in metres. Use `--spacing 32` for the training mesh. The footprint is half-open, so 96 cells at 32 m occupy 3,072 m and the last integer coordinate is 3,040 m.

## Full training, evaluation and paper

Use a fresh checkout or keep a copy of prior results. The workflow writes results, plots, the numerical section of the README and the offline viewer into the checkout. Run one reproduction at a time. The native executables and intermediate wavefields share `.runs/`. It needs a C++ toolchain, the Python packages above, about 20 GB of free disk space for temporary files and a full TeX Live installation for the PDF. This is a CPU computation. The finer sector alone has 12,582,912 padded cells per field and 2,240 time steps. Reproduction can take tens of minutes or longer.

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
| Exterior controls | [domain.cpp](src/domain.cpp), [domain.py](src/domain.py) | Repeats R1 with an extra 1,536 m of exterior material on each lateral side and at the base. Compares the production one-way treatment and a historical absorbing strip. |
| Symmetry | [axis_test.py](src/axis_test.py) | Swaps the horizontal coordinates of R1 and its vertical source. Compares forecasts using the original and exchanged horizontal bases after reversing the coordinate and vector permutation. |
| Learning controls | [ablations.py](src/ablations.py), [traces.py](src/traces.py) | Refits constrained predictors by shot, measures geological overlap and reports matched changes on shots and traces. |
| Publication checks | [report.py](src/report.py), [verify.py](src/verify.py) | Updates README numbers and verifies the archived results. |
| Outputs | [viewer.py](src/viewer.py), [figures.py](src/figures.py) | Builds the viewer plus paper plots and tables. The manuscript text describes the recorded experiment. Revisit interpretations after changing inputs. |

The comparison IDs R1–R3 use vertical forces, R4–R6 horizontal forces and R7–R9 outward radial sources. Within each triplet the structures are salt, faulted and folded. N1–N3 contain additional structures withheld from fitting. V1–V3 have fitted predictions only. The shared structural formulas, restricted frequency band and review during development limit generalization claims. The extra XY run is a symmetry test. The two 128 × 48 horizontal bases are different. A coordinate relabeling must exchange those matrices and the horizontal components as well as the material coordinates. The second XY forecast does this without refitting. It is excluded from group scores.

### What is trained

A training pair holds a current and previous displacement volume at the context and 40 ms later. The native calculation uses their difference as the second input field. Only contexts from T1–T4 enter the frozen spatial basis. T1–T12 supply the regression inputs and future targets. V1–V3 are diagnostics and N1–N3 plus R1–R9 form the comparison set. No model selects weights from the evaluation scores.

The training scripts reject duplicate IDs and non-training IDs. The basis file and fit have [a metadata record](results/basis.json). Each temporary `gram.inputs.json` ties one set of cached statistics to its shot description, material grid and basis. If you change the solver, source, labels or geometry, run the full sequence again. These checks cannot detect every change in a native binary.

We train for one step and apply the same weights 30 times. The companion analysis compares zero and unit weights, one shared gain, four shared coefficients, four displacement-only coefficients and eight separate coefficients. The held-shot folds always retain T1–T4 to avoid encoding a test shot. The alternative parameterizations and penalties are evaluated for one step only.

### Rerun the direct grid checks separately

```sh
sh scale/build.sh
python3 scale/src/run.py ref R1
python3 scale/src/run.py learned R1
python3 scale/src/run.py time R1
python3 scale/src/run.py ref R1+
python3 scale/src/patch.py
PYTHONPATH=scale/src python3 -c 'from summarize import collect_grids; collect_grids()'
python3 scale/src/domain.py
python3 scale/src/axis_test.py
```

The suffix `+` selects the 16 m direct solver. The `time` mode uses 32 m and halves the time step to 1.25 ms, recomputing the one-way coefficients for that step. Both use the same source, output cadence and padding width as R1. The local check runs independently on a shallow window away from the salt body. The 8 m control is intentionally below the six-interval sampling target. The code rejects other production meshes below the design threshold for the supplied materials. New materials require another angular phase-speed check.

The two domain runs share the same physical R1 sample locations and extend the nearest rock into the exterior. The standard case uses 512 m of padding. The wide case uses 2,048 m. The 32 m direct and 16 m direct comparison uses a shared sampling lattice at 64 m intervals. Averaging adjacent staggered values at X or Y equal to zero uses one exterior sample. None of these tests gives an exact half-space solution.

### Rebuild selected outputs

To change the interface without regenerating wavefields, reuse the data in the committed viewer. This keeps the original geometry, recordings and scale factors together.

```sh
python3 scale/src/viewer.py --repack --output Viewer-test.html
```

After the full computation, supply any evaluation IDs to choose which wavefields the viewer embeds. The default uses four shots to keep the HTML portable. Building it requires the raw simulation files.

```sh
python3 scale/src/viewer.py R1 R2 R3 R7 N1 N2 N3
```

To rebuild just the paper from the committed results, install the Python requirements and TeX Live and run the following commands. The generated tables take their numbers from the saved JSON. The receiver figures use the original floating-point gathers.

```sh
python3 scale/src/ablations.py
python3 scale/src/traces.py
python3 scale/src/report.py --check
python3 scale/src/verify.py
python3 scale/src/figures.py
pdflatex -halt-on-error -output-directory=scale scale/Compressed-Restart.tex
pdflatex -halt-on-error -output-directory=scale scale/Compressed-Restart.tex
```

## Reading the records

- [scores.csv](results/scores.csv) gives errors in **percent**. [scores.json](results/scores.json) uses **fractions** and includes each output frame. Each volume error pools squared residuals before normalization. Exterior samples are excluded.
- [lines.npz](results/lines.npz) stores time by receiver arrays, including `R1_reference` and `R1_learned_detail`. Keys ending in `_energy` store the full-volume reference squared norm for each output.
- [grid.json](results/grid.json) compares the direct solutions and forecast. Each metric divides by the second argument. In [grid.npz](results/grid.npz), `line` contains the base, fine, fitted with detail and half-time-step gathers. The eight rows of `sums` pool per-frame squared norms of base minus fine, base minus fitted, fitted minus fine, base, fine, base minus half step, half step and half step minus fine. The two `sample_sums` rows store signed sums of the direct samples at 32 and 16 m to verify the pooled correlation.
- [patch.npz](results/patch.npz) contains two 61 by 48 receiver gathers per frequency. `coarse16` and `fine16` use 8 and 4 m spacing. The 12 Hz keys follow the same convention. [patch.json](results/patch.json) gives full and late relative differences as fractions.
- [sampling.json](results/sampling.json) gives phase and group errors in **percent**. Cases marked `matched` are analytic design examples at the original minimum shear speed. Only the documented sector, refinement and local experiments were propagated for this revision.
- [gram.npy](results/gram.npy) contains 12 × 4 augmented 9 × 9 Gram matrices. [fit.json](results/fit.json) records the normalized training errors and ridge penalty. [basis.bin](results/basis.bin) stores consecutive little-endian float32 X, Y and Z factors with shapes 128 × 48, 128 × 48 and 96 × 36 in C order.

- [consistency.npy](results/consistency.npy) is a 12 × 4 × 2 × 3 array from [consistency.py](src/consistency.py). It records the actual predictor applied to each training pair independently of Gram fitting. For displacement and backward difference, the last axis stores the squared embedding error, squared omitted target norm and squared decoded error, each divided by the corresponding squared embedding target norm. The first two terms sum to the third up to rounding. The audit compares these replays with the Gram predictions.
- [domain.json](results/domain.json) lists the four direct run IDs and paired comparisons. [domain.npz](results/domain.npz) contains their 30-frame gathers, per-frame squared norms and squared differences in the order defined by `PAIRS` in [domain.py](src/domain.py).
- [axis.json](results/axis.json) records relative differences on common nodes after the horizontal interchange, plus scores against the exchanged model’s own native solution. [axis.npz](results/axis.npz) contains pairs of per-frame residual and original energies for the direct field (`fd`), original basis (`fitted`) and exchanged basis (`aligned`). Its gathers and native scores refer to the original basis in the transposed experiment. The receiver line itself changes under an axis swap, so the symmetry test compares volume samples.
- [receivers.json](results/receivers.json) gives per-trace statistics in fractions. Each of 1,152 traces has 30 samples. [ablations.json](results/ablations.json) uses explicit percent and percentage-point fields. A median paired change can differ from a change computed from the two medians.
- [values.tex](results/values.tex) and the table fragments supply measured values to the manuscript. `python3 scale/src/report.py` rewrites only the numerical region between the two HTML markers in the main README.

## Additional tests

After creating the indicated references, test all four source types.

```sh
for id in R1 R4 R7 N2; do
    (cd ".runs/$id" && ../check ../../scale/results/basis.bin) || break
done
```

The native checks cover source orientation and density scaling, free-surface stress and rigid rotation, the one-way edge update, mass-weighted reciprocity of the raw stiffness operator, the encoder round trip, and axial and oblique VTI plane waves. The outgoing update itself is dissipative. The raw stiffness test alone cannot establish adjoint consistency of a full shot.

The optional `node scale/ui/test.js` test uses Node.js 24 and the `@napi-rs/canvas` package to exercise the embedded viewer offline. No Node.js installation is needed to open the HTML file.
