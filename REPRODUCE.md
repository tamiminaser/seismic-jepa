# Reproducing the latent propagation experiment

The [fixed benchmark](benchmark/README.md) is the reference for reported performance. A prediction reads learned weights and the stored training-response library. It never requests an FD wavefield. The raw references enter the scoring and visualization tools separately.

## 1. Set up the forecast environment

From the repository root, with Python 3.12 and an unused destination for each forecast, run

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python predict.py --case R3 --out R3.npz
sh check.sh
python benchmark/test_score.py
```

The check verifies the frozen parameter chain, message routing, delayed inputs, gradient calculations, absence of FD inputs during prediction, one regenerated shot, the parameter inventory and the archived evaluation. It requires no compiler. [Model dimensions](method/architecture.md) and the [measured scores](benchmark/summary.json) are machine-readable.

Use `--arm jepa` or `--arm direct` for the two main conditions. `--arm frozen`, `--arm free`, `--arm plain`, `--arm state` and `--arm fixed` are ablations. In particular, `free` means that the path-agreement coefficient is zero. Predictions for all arms run without a conventional wave solver. Use `--seed 17`, `43` or `83` and `--steps 70` or `100`. The common benchmark uses 100.

## 2. Supply an independent source

The input uses six arrays. It requires a single isotropic material ID everywhere, a nonzero vector force, a zero moment tensor and a known Ricker pulse. Coordinates use metres, positive depth downward, on the 32 m mesh. The ten-row table preserves the FD input format. Only the indexed row is active. The following example is a forecast with no measured accuracy.

```sh
python - <<'PY'
import numpy as np
force = np.array([2., -1., 3.])
with open("example-source.npz", "xb") as stream:
    np.savez(stream, ids=np.zeros((80,96,96),dtype=np.uint8),
             materials=np.tile([3075.,1710.,2310.,0.,0.,0.],(10,1)),
             xyz_m=[1536,1440,960], hz=1.72,
             f=force/np.linalg.norm(force), M=np.zeros((3,3)))
PY
python predict.py --input example-source.npz --out example-wavefield.npz
```

The first three table entries are Vp and Vs in m/s and density in kg/m³. The remaining three are zero Thomsen parameters. Frequency support is narrow. The axis-aligned support warnings do not certify interpolation inside the joint training hull. The benchmark generator performs that stronger check on R1–R8. Beyond +2.40 s canonical time expect drift. The offline temporal resampling uses adjacent states on both sides of a requested instant.

| Output | Dimensions and interpretation |
| --- | --- |
| `u_xyz` | 100 × 39 × 48 × 48 × 3 for time, depth, y, x, component. Signed numerical displacement. |
| `uz` | 200 × 96 vertical-component samples at the receiver line. |
| `volume_time_s`, `receiver_time_s` | Physical times relative to the peak, sampled at 40 and 20 ms. |
| `x_m`, `y_m`, `z_m` | Sampled volume axes in metres. Receiver coordinates are provided separately. |
| `handoff_time_s`, `handoff_canonical_s` | End of the DMDc prefix on each clock. |
| `history_lags_s`, `history_widths` | Physical lag times and retained widths for the four delay taps. |

## 3. Regenerate physical references and verify all predictions

The FD driver requires macOS with Apple Clang and Accelerate, or a C++17 compiler with OpenMP and OpenBLAS on Linux. Allow approximately 1.6 GB for the eight reference runs and their shorter prefix checks. The driver stages output under `engine/.runs/multiscale/`.

```sh
python engine/multiscale/references.py
python engine/multiscale/references.py --check
python engine/multiscale/record_fd.py
python benchmark/replay_fields.py
python benchmark/evaluate.py R3.npz --shot R3 --seed 17
```

The first command simulates each case from rest and verifies that the first 70 frames match a shorter run. The second checks the raw arrays and inputs. The third checks the frozen FD digests. The fourth reruns seven conditions × eight shots × three seeds and compares frame-level squared norms, sections and gathers. The evaluator scores signed predictions with no gain or lag correction. The published digests matched the regeneration on the original host. If another build differs, preserve the original evidence and report the platform-specific difference.

The archived CPU trial is separate from this numerical replay. `python engine/multiscale/timing.py` replays its arithmetic. To measure new times use a disposable checkout with regenerated references and `python engine/multiscale/timing.py --build`. This replaces the local timing file. Record the new host and compare the errors alongside timing. Never substitute the old timings for a new method.

## 4. Refit in isolation

The [refit script](engine/refit.sh) creates a separate workspace under `.runs/refit.*`, compiles the bank generator, simulates the 52 training shots, rebuilds the POD and response representations, fits messages and trajectories, and exports a 24-forecast JEPA candidate. It uses the archived fitting implementations. Rebuilding these representations can change numerical bases and scores. The copy contains reference ledgers for provenance only. Score the resulting candidate files independently.

```sh
python -m pip install torch==2.8.0
sh engine/refit.sh
```

Allow substantial CPU time and more than 10 GB of scratch space. Use the candidate directory printed by the script with [the candidate evaluator](benchmark/README.md#score-a-new-forecast). No new fit is required for the paper or explorer. The reorganization was checked by running the frozen fitted models and regenerating FD, independently of a new end-to-end fit.

[Build the paper](paper/README.md) · [Explore the wavefields](explorer/README.md) · [Design a follow-up](RESEARCH.md)
