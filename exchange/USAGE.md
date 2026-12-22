# Forecast a 3D elastic shot with spatial continuation

Run the following commands from the repository root with Python 3.12. The repository includes all weights. Inference needs no reference simulation or per-shot fit.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==2.3.5 scipy==1.16.2
python exchange/forecast.py --case P1 --out p1.npz
python exchange/forecast.py --case P1 --arm direct --out p1-direct.npz
python exchange/forecast.py --case P1 --arm isolated --steps 70 --out p1-isolated.npz
```

Each output needs a new path. Select any of [P1 to P6](CASES.md). The default forecast uses JEPA, seed 17 and 100 frames through +3.20 s relative to the Ricker peak. Use `--steps 70` to stop at +2.00 s. Every model supports seeds 17, 43 and 83.

## What varies between the models

All methods start from rest with the same global dynamic mode decomposition with control (DMDc) model. At **+1.60 s on the canonical clock**, the model transfers the recent global state to 512 regions. The selected local model continues the forecast. Only this second phase varies with `--arm` and `--seed`.

| Option | How regions exchange information |
| --- | --- |
| `jepa` | Learns messages by predicting future embeddings from a moving-average teacher. |
| `direct` | Learns messages by predicting future patch coordinates directly. |
| `white` | Learns messages using whitened target coordinates. |
| `frozen` | Keeps the initial teacher fixed. |
| `fixed` | Transmits a fixed subset of the local coordinates. |
| `isolated` | Advances each region independently without neighbor messages. |

For shear speed Vs in m/s, the canonical time equals physical time multiplied by Vs / 1700. The transition occurs at physical time 1.60 × 1700 / Vs seconds, and the training window ends at 2.40 × 1700 / Vs seconds. A warning about extending beyond training is expected on the long benchmark runs. The offline time interpolation uses neighboring samples, so values close to the transition can combine both phases.

## Supply a custom shot

Use the [six-array input format](../transfer/CUSTOM.md) with one rock ID throughout the grid. The rock must be isotropic with zero Thomsen parameters. Supply a nonzero vector force, a zero moment tensor, a Ricker peak frequency and a source position in metres on the 32 m grid. Depth increases downward. The Gaussian source width is fixed at 72 m.

```sh
python - <<'PY'
import numpy as np
np.savez("custom.npz", ids=np.zeros((80,96,96),np.uint8),
         materials=np.tile([3060.,1720.,2280.,0.,0.,0.],(10,1)),
         xyz_m=[1440,1600,992], hz=1.72, f=[0.,0.8,0.6], M=np.zeros((3,3)))
PY
python exchange/forecast.py --input custom.npz --out custom-forecast.npz
```

The program warns about source locations or velocity ratios outside the training ranges and speed-adjusted frequencies outside 1.40–2.05 Hz. Remain close to the benchmark conditions. Passing the input checks cannot guarantee waveform accuracy.

## Read the results

```python
import numpy as np
with np.load("p1.npz") as s:
    u = s["u_xyz"]       # time, depth, y, x, component (x, y, z)
    gather = s["uz"]     # time, receiver along x
    print(u.shape, gather.shape)   # (100, 39, 48, 48, 3) and (200, 96)
    print(s["handoff_time_s"])     # physical time relative to the pulse peak
    section = u[89, :, 24, :, 2]   # vertical motion at +2.80 s, y = 1536 m
```

The archive includes spatial coordinates in metres (`x_m`, `y_m`, `z_m`, `receiver_x_m`, `receiver_y_m`, `receiver_z_m`) and times in seconds (`volume_time_s`, `receiver_time_s`). The first volume is at −0.76 s and the first receiver sample at −0.78 s. Samples are 40 ms and 20 ms apart respectively. Receivers lie at y = 1536 m and depth 160 m. The archive also records the source, material, continuation method, seed, prefix and both transition times.
