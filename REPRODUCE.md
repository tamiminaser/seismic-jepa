# Reproduce the layered-wave experiment

[Quick start](README.md) · [Geology](geology/README.md) · [Graph](model/README.md) · [Scoring](benchmark/README.md) · [Manuscript](paper/README.md)

This guide reproduces a low-frequency feasibility study. The primary fit used 21 VTI shots on 18 grids to limit simulation and training cost. Training Ricker peaks were 1.36–2.13 Hz and test peaks were 1.31–2.19 Hz. The full set of 168 records includes paired checks, validation, tests and probes.

To investigate a broader bandwidth, follow the [separate study design](RESEARCH.md#testing-bandwidth-and-training-scale). Changing the input frequency alone leaves the mesh, time step, spatial source width, output sampling, latent graph and fitted weights tied to the original experiment.

## Choose the work you need

| Goal | Required inputs | Entry point |
| --- | --- | --- |
| Explore the measured records | Downloaded `explorer/` directory | [Browser instructions](explorer/README.md) |
| Forecast a named or custom shot | NumPy, input generator and fitted matrices | `python predict.py --case G3i --out G3i.npz` |
| Audit the recorded results | Base Python dependencies and tracked files | `sh check.sh` |
| Generate fresh references | C++17, macOS Accelerate or Linux OpenMP + OpenBLAS | `sh geology/build.sh` then `python geology/simulate.py` |
| Refit the recurrent models | Training references, NumPy, SciPy | `python -m model.train` |
| Re-evaluate the whole-record controls | All reference records and PyTorch | [Packet control instructions](controls/README.md) |
| Regenerate tables, atlas and PDF | Tracked results plus Python figure dependencies and TeX | `sh paper/build.sh` |

Use a clean checkout for a full rerun. Commands below assume the repository root. Generated results replace tracked tables, checkpoint files and figures in that checkout. The raw fields, binaries, per-case predictions, cached UI samples and scratch files stay under ignored `.runs` directories. Reserve about 25 GB of free working space for a complete run. Reference generation takes most of the time. CPU speed and load matter.

```sh
git clone --depth 1 https://github.com/tamiminaser/seismic-jepa.git
cd seismic-jepa
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sh check.sh
```

The audit reads compact observations, checks model arrays and graph adjacency, regenerates the input roster, compares the objectives, matches FD digests between architectures and checks the explorer against the score archive. It reruns selected predictions, including the four reflection records. No training volumes, C++ compiler, graphics hardware or PyTorch installation are needed for this audit. Run Python with assertions enabled.

### Numerical precision across platforms

The audit is strict. In a Linux replay with Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0 (the project pins SciPy 1.16.2), two checks failed. We kept the original inputs, tolerances and results unchanged. We ran the other checks separately, including the archived scores and all 168 explorer records.

- **Input hashes.** All 69 map hashes and all listed physical inputs matched. The full input hashes for X03, X07 and their isotropic twins differed. Changing only the affected force components by one or two floating-point increments recovered the archived hashes. See [source construction](geology/cases3d.py). Check the source and material arrays before attributing any new mismatch to rounding.
- **Reflection traces.** The [recurrent replay](reflections/repeat.py) exceeded its pointwise tolerance. An independent comparison of all 36 rows in [the saved gate measurements](reflections/seeds.csv) found a maximum change in relative waveform error below 0.0006 percentage points. At 160 m the seed-43 VTI JEPA difference had about 0.0016% of the FD norm in the gate. Its largest absolute sample moved from 0.74 to 0.88 s and changed sign. Peak time and polarity are unreliable for such a weak difference.

## Make a solver-free forecast

```sh
python predict.py --case X05 --out X05.npz
python predict.py --case X05i --out X05i.npz
python predict.py --case X05 --arm direct --seed 17 --out direct.npz
```

Use a new filename per call. The output contains `u_xyz` with shape (70,39,48,48,3), `uz` with shape (140,96), coordinate and clock arrays, model inputs, objective, seed and elapsed seconds. The axes are time, depth, y, x, component for the volume and time, station for the line. The receiver line is separately decoded at y = 1,536 m, depth 160 m. Signs are preserved in project amplitude units. This surrogate often misses reflected waves. Do not interpret its output as calibrated seismic data.

### Supply your own 3D input

A source-only change can be made while keeping real contacts in one of the supplied synthetic grids. The example uses a fresh force direction.

```sh
python - <<'PY'
import numpy as np
from geology import roster
q = roster.shot("G3")
v = np.array([1., -2., 3.])
np.savez("custom.npz", ids=q.ids, materials=q.table,
         xyz_m=np.array([1536, 1248, 576]), hz=np.array(1.75),
         f=v/np.linalg.norm(v), M=np.zeros((3,3)))
PY
python predict.py --input custom.npz --out custom-forecast.npz
```

The input must have exactly these six arrays. Numeric data are loaded without pickle.

| Key | Shape | Meaning |
| --- | --- | --- |
| `ids` | (80,96,96) | uint8 rock indices 0–9 in depth, y, x order, with vertical material changes |
| `materials` | (10,6) | Vp0, Vs0, density in SI plus dimensionless ε, δ, γ for each material |
| `xyz_m` | (3,) | Source coordinates on the 32 m lattice, x then y then positive depth |
| `hz` | scalar | Ricker peak. Accepted 1.30–2.35 Hz subject to numerical checks. The test range is narrower. |
| `f` | (3,) | Force weights in x, y, z |
| `M` | (3,3) | Symmetric moment weights multiplying Gaussian offsets divided by 72 m |

The code requires a nonzero source, positive stiffness, a supported sampling interval and real internal contrasts. The model is linear in the source for fixed material and geometry. A file passing numerical checks can still be outside the training distribution.

## Regenerate references and rerun the experiment

Install Clang and Accelerate on macOS, or a C++17 compiler with OpenMP and OpenBLAS headers on Linux. The measured study used macOS on Apple silicon. Linux builds are provided for portability and were not benchmarked here. If needed, set `OMP_NUM_THREADS` explicitly for your CPU before running the FD solver. Set BLAS threads as above. The packet implementation manages its own thread setting.

```sh
python -m pip install -r paper/requirements.txt
python -m pip install torch==2.8.0
sh geology/build.sh
python -m geology.audit
python geology/simulate.py
```

A new checkout computes all 168 records independently. Supplying case IDs limits generation. The original run retained 75 existing VTI references after verifying the input design, material grid, source and product shapes. It generated 84 new isotropic records and nine VTI references (T7–T12, V3, P1 and P2). The numerical archives preserve provenance and timing gaps. The timing panel separately repeats four references and compares signed arrays against the study cache.

In `.runs/layers/CASE`, `rock.bin`, `case.txt` and `force.txt` are solver inputs. `fine.vol` and `fine.line` are little-endian float32 arrays with the shapes documented above. `complete.json` records an input digest, origin and time if available. The driver skips completed references with a matching input digest. To change the code or physics without reusing stale caches, use a fresh worktree. Leave an existing run intact until you have verified the replacement.

### Fit or reuse the supplied recurrent matrices

The following two commands are optional for a replay. The validation sweep fits seed 17 at seven penalties, using the three VTI validation shots. Its output includes runtime and a final-state diagnostic alongside the scores. The selected multiplier is 0.06. Repeating the fit overwrites the 12 local model files. Numerical libraries can rotate or flip a basis. Compare signed predictions, with tolerances, when crossing platforms.

```sh
python -m model.validate
python -m model.train
```

### Compare all models, probes and timing

```sh
python run_study.py --collect
python -m benchmark.score --write
python -m benchmark.diagnose --extract
python -m benchmark.contrast --extract
python -m benchmark.anisotropy --extract
python controls/compare.py --run --collect
python controls/shared.py
python controls/mixed/experiment.py
python controls/mixed/replay.py --crosscheck
sh conventional/build.sh
python conventional/compare.py --run --collect
python reflections/analyze.py --extract --packets
python reflections/repeat.py --write
python reflections/states.py --extract
python reflections/figure.py
python -m benchmark.host --run
```

Expect 2,352 primary arm and intervention evaluations. The full suite also runs six archived packet fits per record, mixed-training sensitivity tests, 16 conventional coarse solutions, two diagnostic paths, perturbation tests and repeated timing. The packet controls use saved weights. Their original training procedure and exposure are linked in the [control guide](controls/README.md). They are compared only on compatible test cases. The renderer and score scripts have no effect on training.

For an interrupted study `python run_study.py --resume --collect` skips existing per-shot summaries. Use this only for an unchanged revision, set of weights and benchmark. For a short physics-only exercise follow the [P1/P2 guide](reflections/README.md).

### Rebuild the educational material

```sh
python -m paper.figures --extract
python explorer/build.py
python explorer/check.py
python explorer/portable.py
sh paper/build.sh
sh check.sh
```

The explorer export uses quantized snapshots for display and unquantized norms for scoring. The portable single file goes to `.runs/standalone/Seismic-Explorer.html`. The PDF build needs pdfLaTeX as described in the [paper guide](paper/README.md). Its generated tables use the CSVs. Narrative statements describe the original run. After any scientific changes, independently check the article and README against your new values before reporting them.
