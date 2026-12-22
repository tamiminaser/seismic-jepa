# Forecast a new shot

The pretrained models accept an Earth model and a source in one numeric NPZ archive. No recorded waveforms, calibration responses or data-generation scripts are needed. The grid, time window and VTI symmetry axis are fixed.

## Example

From the repository root, create a dipping interface and a force with a 1.7 Hz Ricker wavelet. The example uses two rock types and fills the remaining eight unused table rows with copies of the second rock.

```sh
python - <<'PY'
import numpy as np
z, y, x = np.ogrid[:80, :96, :96]
top = 25 + 0.12*x + 2*np.sin(0.1*y)
ids = (z >= top).astype(np.uint8)
shale = [2750, 1410, 2290, 0.18, 0.07, 0.16]
limestone = [4370, 2410, 2650, 0.04, 0.02, 0.03]
np.savez("shot.npz", ids=ids, materials=[shale] + [limestone]*9,
         xyz_m=[1536, 1600, 416], hz=1.7, f=[0.6, 0., 0.8], M=np.zeros((3,3)))
PY
python transfer/src/predict.py --input shot.npz --method modal_ema --out modal.npz
python transfer/src/predict.py --input shot.npz --method jepa --out spatial.npz
```

The first method advances temporal modes with no spatial solver. The second uses the learned reduced spatial update. The latter requires the C++ build tools described in the [run guide](README.md). Use one of `--input` and `--case`. Supply a distinct output path for each prediction. An existing output file is overwritten.

## Input convention

Include exactly six real, finite arrays with the following names. The loader disables pickle.

| Name | Shape | Definition |
| --- | --- | --- |
| `ids` | 80 × 96 × 96 | Unsigned 8-bit rock indices from 0 to 9, in **Z, Y, X** order on the 32 m grid |
| `materials` | 10 × 6 | One row per rock in the order Vp0 (m/s), Vs0 (m/s), density (kg/m³), epsilon, delta, gamma. All rows must be valid even when unused. |
| `xyz_m` | 3 | Source **X, Y, Z** coordinates in meters, measured from the low-X, low-Y surface corner with depth positive downward |
| `hz` | scalar | Ricker peak in Hz, supported input range 1.3–2.35 |
| `f` | 3 | Cartesian force vector in simulation units |
| `M` | 3 × 3 | Symmetric source moment in simulation units, both axes ordered X, Y, Z |

The spatial load is proportional to $(f+M r/72)\exp(-\lVert r\rVert^2/(2\cdot72^2))$ for a displacement $r$ in meters from the shot. A radial source uses zero force and the identity matrix. A normalized XY double couple uses zero force and only $M_{xy}=M_{yx}=1/\sqrt{2}$. See the [source conventions](CASES.md#source-specification).

Place the source on a 32 m node inside X and Y from 0 to 3,040 m and Z from 0 to 2,528 m. Allow 40 m on each side along axes with nonzero moment columns because the modal predictor translates the force twice per active column. Near boundaries the numerical source can be truncated.

The loader checks VTI stiffness, directional phase speeds, reference sampling and the reference Courant indicator. The reduced solvers also apply their own checks. These screens do not establish accuracy within the tested frequency range or beyond it. [The joint evaluation](CASES.md) covers synthetic structures and peaks from 1.4 to 2.1 Hz. Real surveys, strongly contrasting rocks and different anisotropy classes require further validation.

## Output

Open the forecast with `np.load("modal.npz", allow_pickle=False)`. The `u_xyz` array has shape (70, 39, 48, 48, 3) ordered time, depth, Y, X, component. Components are X, Y and Z. Axes are `volume_time_s`, `z_m`, `y_m` and `x_m`. The `uz` vertical receiver line has shape (140, 96) and uses `receiver_time_s`, `receiver_x_m`, `receiver_y_m` and `receiver_z_m`. The FNO produces only the volume. Times are relative to the source peak. Save the input file alongside the output. The metadata records source parameters and the input filename, while the rock array and material table remain in the input file.
