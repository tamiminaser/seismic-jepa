# Can JEPA model 3D elastic waves in latent space?

[Read the paper](Seismic-JEPA.pdf) · [Download the offline explorer](https://github.com/tamiminaser/seismic-jepa/raw/refs/heads/main/explorer/Seismic-Explorer.html) · [Reproduce a forecast](#run-a-forecast) · [Inspect the benchmark](benchmark/README.md) · [Research plan](RESEARCH.md)

**Yes, within a restricted experiment.** A prescribed force launches a three-component wavefield in a homogeneous isotropic solid. A source-driven linear model starts the motion. A recurrent graph then advances compressed histories of 512 neighboring regions. Finite differences (FD) supply the training data and physical reference solutions. A new forecast requires no FD time stepping, test-shot calibration or observed wavefield.

**The main limitation is late motion.** Every held-out shot passes a 3% whole-volume tolerance. Every shot fails the same test in the final 0.8 seconds. The model has no representation of internal geological interfaces or anisotropy. An advantage from learning the target representation remains unproven.

## What the model achieved

Eight held-out synthetic shots, one solid per shot. Full covers 4 seconds. Late covers (+2.40, +3.20] s relative to the force peak. Lower error is better.

| Forecast | Full 3D error | Late 3D error | Full line error | Late line error | Warm CPU time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Recurrent JEPA | **2.05%** | **18.52%** | 1.33% | **26.44%** | **0.958 s** |
| Matched direct training | 2.01% | 18.23% | 1.29% | 25.63% | 0.964 s |
| FD reference | — | — | — | — | 13.908 s |

Errors compare signed displacement against the FD reference. Each entry is a median across shots after averaging the errors of three training seeds. The timing experiment used seed 17 on one Apple silicon CPU, with three warm forecasts and one FD run per shot. It included setup and in-memory outputs and excluded offline training, model loading and disk writes. These are different levels of accuracy. The FD reference has its own discretization and boundary errors.

![Actual R3 vertical displacement at three times, showing finite differences, the latent forecast and their signed difference](paper/sections.png)

*R3, seed 17. The first row shows the source-driven prefix. The next two show the recurrent graph. Color limits are shared across each row and change with time. The right column has no display gain.*

Why can the overall error be so small? The last 20 of 100 volumes contain a median **0.34% of the reference squared displacement** and **27.97% of the squared residual**. In consecutive 0.4 s windows, 3D error rises from 3.03% over 1.2–1.6 s to 22.20% over 2.8–3.2 s. [View the error by time window](benchmark/drift.csv) or [compare individual shots](benchmark/shots.csv).

## Explore the experiment

Download [Seismic-Explorer.html](explorer/Seismic-Explorer.html) with **Download raw file** and open it locally. The self-contained file includes signed sections, gathers, time-resolved errors and a view of latent communication for all eight shots. It needs no Python installation or server. In a checkout, you can also serve the folder locally.

```sh
python3 -m http.server 8779 --bind 127.0.0.1 --directory explorer
```

Open [the local explorer](http://127.0.0.1:8779/Seismic-Explorer.html). Start with R3 and follow the source from the global state to the graph. Then examine R1 after 2.40 s. Compare the receiver trace with FD and check how changing the residual display gain affects the picture. Display gain never changes the scores.

## Run a forecast

Use Python 3.12. The trained model and response bank are included. The output path must be unused.

```sh
git clone https://github.com/tamiminaser/seismic-jepa.git
cd seismic-jepa
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python predict.py --case R3 --seed 17 --out R3.npz
```

The extrapolation warning is expected. The training bank stops at +2.40 s on the speed-adjusted clock. Use `--steps 70` to stop at +2.00 s or `--arm direct` for the matched control. The output contains actual sampled 3D vectors, including both horizontal components.

```python
import numpy as np

with np.load("R3.npz", allow_pickle=False) as shot:
    print(shot["u_xyz"].shape)  # (100, 39, 48, 48, 3) in time, depth, y, x, component order
    print(shot["uz"].shape)     # (200, 96) vertical receiver gather
    print(shot["handoff_time_s"])
    plane = shot["u_xyz"][89, :, 24, :, 2]  # vertical motion at 2.80 s, y = 1536 m
```

## What JEPA learns

A joint embedding predictive architecture (JEPA) predicts features of a withheld observation. Here each node learns which features of its motion predict its neighbor's future. The graph also learns to predict representations at 80, 160, 320 and 640 ms while fitting simulated states. The teacher sees FD data during training. At inference only the recurrent transition and its learned messages continue the source-driven solution.

The nominal domain is 3.072 × 3.072 × 2.560 km. The FD grid has 32 m spacing and 2.5 ms time steps, a traction-free top and padded outgoing sides and base. The model reports 89,856 sites every 40 ms on a 64 m lattice. Each of 512 spatial blocks encodes four frames in 224 coordinates. Up to 26 neighbors exchange messages every 80 ms of canonical time. The graph stores 3,763,200 learned coefficients. A separate source library and readout are essential. [See the parameter and state inventory](method/architecture.md).

## Reproduce and extend

| Goal | Start here |
| --- | --- |
| Check stored scores without simulation | `python benchmark/score.py` and [benchmark specification](benchmark/README.md) |
| Test model files, locality, training derivatives and deployment | `sh check.sh` |
| Supply a custom source or regenerate FD and replay all 168 forecasts | [Reproduction guide](REPRODUCE.md) |
| Understand equations, assumptions and limitations | [Manuscript](Seismic-JEPA.pdf) · [LaTeX source](Seismic-JEPA.tex) · [Build guide](paper/README.md) |
| Design a controlled experiment or a new geological suite | [Research plan](RESEARCH.md) |
| Find earlier studies, papers and viewers | [Historical archive](archive/README.md) |

The frozen R cases are the common regression test for future changes. New claims about transfer require fresh geological models and sources held out from development.
