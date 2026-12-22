# Forecast a single 3D shot

Run these commands from the repository root with Python 3.12. The archived spatial and temporal weights are included. A forecast needs no reference simulation.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==2.3.5 scipy==1.16.2
python mobile/predict.py --case M1 --out m1.npz
python mobile/predict.py --case M1 --arm direct --seed 43 --out direct.npz
python mobile/predict.py --case M1 --arm dmd --out dmd.npz
python mobile/predict.py --case M6 --steps 100 --out longer.npz
```

Choose a fresh output path for each call. [M1 through M6](CASES.md) each specify one solid and one force. JEPA is the default. Both JEPA and direct training have seeds 17 (default), 43 and 83. DMD with control has a single deterministic fit stored under 17.

## Supply your own shot

Use the [six-array format](../transfer/CUSTOM.md). Fill the entire domain with one material ID and give every table row physically valid properties. The active row must be isotropic. The source is a vector force with 72 m Gaussian width, zero moment tensor and a Ricker pulse. Specify x, y and positive depth in metres on the 32 m grid.

```sh
python - <<'PY'
import numpy as np
np.savez("shot.npz", ids=np.zeros((80,96,96),np.uint8),
         materials=np.tile([3060.,1700.,2280.,0.,0.,0.],(10,1)),
         xyz_m=[1440,1600,992], hz=1.72, f=[0.,0.8,0.6], M=np.zeros((3,3)))
PY
python mobile/predict.py --input shot.npz --out forecast.npz
```

The CLI warns when the position or Vp/Vs lies outside the marginal training ranges or the speed-adjusted peak frequency lies outside 1.40–2.05 Hz. These checks cannot establish accuracy at a new combination. The 70-frame evaluation ends at +2.00 s relative to the source peak. The 100-frame example ends at +3.20 s and tests extrapolation. The time interval covered by training scales with shear speed.

## Read the output

```python
import numpy as np
with np.load("m1.npz") as shot:
    u = shot["u_xyz"]   # time, depth, y, x, component (x, y, z)
    gather = shot["uz"]  # time, receiver along x
    print(u.shape, gather.shape)   # (70, 39, 48, 48, 3) and (140, 96)
    print(shot["volume_time_s"][39])  # +0.80 s
    vertical_section = u[39, :, 24, :, 2]  # at y = 1,536 m
```

The NPZ contains spatial axes in metres (`x_m`, `y_m`, `z_m`, `receiver_x_m`, `receiver_y_m`, `receiver_z_m`) and time axes in seconds (`volume_time_s`, `receiver_time_s`). The first 3D displacement snapshot is at −0.76 s and the first vertical receiver sample at −0.78 s. Samples are 40 ms and 20 ms apart respectively. The receiver line is at y = 1,536 m and depth 160 m. Source, material and checkpoint metadata accompany both arrays.
