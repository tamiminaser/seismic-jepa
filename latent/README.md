# Computing 3D elastic wavefields with a small predictive state

[Paper](Latent-Propagation.pdf) · [Offline viewer](Latent-Wavefield.html) · [Waveform scores](results/scores.csv) · [Timing samples](results/timings.json) · [Reduced solver](PORTABLE.md)

**Can we advance a seismic wavefield without evaluating the spatial derivatives at each step?** For a known source position, force distribution and Earth model, we can predict the response to a different source wavelet by evolving a vector of 36 numbers. A full 3D elastic simulation supplies one calibration pulse at that site. No finite-difference steps or decoded wavefields enter subsequent updates.

The JEPA-inspired part is the learning task. Given an embedding of one response window, predict the embedding of the next. The [implementation](src/transition.py) uses linear algebra, a fixed basis after fitting and a least-squares transition. It has no neural encoder. For linear elastic waves, convolution offers a particularly strong way to reuse the very same calibration. We tested both.

## What the experiment found

The times below are R1 medians on one Apple Silicon computer. Every method returns the same 96 traces and 70 sampled three-component volumes. Errors are median relative L2 errors over 12 shots against independent 32 m finite-difference (FD) runs. The timings and errors describe different populations.

| Method | R1 time per signature | Receiver error | Volume error | Required at the current site |
| --- | ---: | ---: | ---: | --- |
| Direct FD | 30.08 s | Reference | Reference | Material map and force |
| Reduced FD with fitted stencil | 1.52 s | 0.726% | 2.279% | Material map and force |
| Full pulse convolution | 8.87 ms | 0.00063% | 0.00076% | Calibrated response |
| Rank-36 POD convolution | 4.35 ms | 0.0065% | 0.0155% | Compressed calibrated response |
| 36-state learned recurrence | 4.55 ms | 0.0282% | 0.0690% | Fitted transition and decoders |

One R1 calibration including the recurrence fit took about **38.98 s**. For one wavelet, direct FD is cheaper. The second wavelet at the same site recovers the setup cost under these measurements. All three reuse methods need a calibration for a changed source location, spatial distribution, orientation or material model. Proper orthogonal decomposition (POD) followed by convolution was slightly faster and more accurate than the learned recurrence. We found no unique JEPA speedup.

For a **new shot**, the separate [reduced solver](PORTABLE.md) made the R1 run about 19.8 times as fast as direct FD. It uses fewer cells and time steps. Three parameters fitted on T1 and T2 improved receiver and volume errors on all 12 evaluation shots compared with the same coarse grid with fixed coefficients. The two coarse-grid timing ranges overlap.

All times exclude plots, scoring and saving results. Reuse timings assume resident arrays and include forming the source coefficients and decoding. The R1 volume decoder alone occupies 37 MiB. The native timers include solver setup from the prepared material map. See [timings.json](results/timings.json) for the dedicated benchmark. The probe times in the training archive record separate runs.

## Inspect the results

On GitHub, select **Download raw file** for [Latent-Wavefield.html](Latent-Wavefield.html), then open the file locally in a browser. On macOS, run `open latent/Latent-Wavefield.html` from the repository root. Choose a shot, play the vertical cross-section and compare a receiver trace or export its CSV. The residual has a separate gain. The viewer contains the 12 reference and latent comparisons and runs offline.

## Run a new wavelet

Use Python 3.10 or later from the repository root. The prediction and archive checks only require NumPy. The following installs the plotting dependencies as well.

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r scale/requirements.txt
python3 latent/src/predict.py --case R1 --hz 1.7 --delay-ms 37 \
  --second -0.55 1.8 217 --volume --out .runs/latent/prediction.npz
```

This reproduces the two-pulse example in the paper. The second pulse has relative amplitude −0.55, frequency 1.8 Hz and delay 217 ms. Omit `--second` and its three values for a single pulse. The model accepts planned Ricker signatures from 1.6 to 1.8 Hz with delays from 0 to 250 ms. It uses up to 0.48 s of the known source history ahead of each output time. Long delays increase truncation risk. This is an offline calculation.

All 12 cases include receiver decoders. Use `--case N2`, for example, without `--volume`. Only R1 ships with its full volume decoder. Regenerating the study creates the remaining decoders locally.

## Change the source position or geology

Use the transferable solver for this task. Build with a C++17 compiler and Accelerate on macOS, or OpenMP and OpenBLAS development libraries on Linux. This example changes the fault throw, source coordinates, force direction and peak frequency.

```sh
sh latent/build.sh portable
python3 latent/src/newshot.py --model R1 --x 1216 --y 1440 --z 320 \
  --throw 200 --source y --hz 1.7 --out .runs/latent/newshot.npz
python3 latent/src/newshot.py --help
```

All lengths are in meters. The material generator exposes salt width, fault throw, fold relief and channel width. Coordinates must be multiples of 32 m. The program uses the bundled coefficients without a fine-grid simulation. New combinations have no automatic error guarantee.

Both examples write NumPy archives with vertical receiver motion `uz[time,x]` of shape (140,96). The line is at Y = 1,536 m and depth 160 m. Volumes use `u_xyz[time,z,y,x,component]` of shape (70,39,48,48,3) with X, Y and Z components. Time zero is the nominal undelayed source peak. Receiver samples start at −0.78 s and volume samples at −0.76 s. Both end at 2 s. Spatial coordinates and times are included.

```sh
python3 - <<'PY'
import numpy as np
with np.load('.runs/latent/prediction.npz') as d:
    print('3D samples', d['u_xyz'].shape)
    i = np.argmax(np.abs(d['uz'][:, 48]))
    print('Peak time at X =', d['x_m'][48], 'm is', d['time_s'][i], 's')
PY
```

## Verify or regenerate the experiments

These checks read the bundled data without any new simulations.

```sh
python3 latent/src/verify.py
python3 latent/src/portable.py --check
python3 latent/src/diagnostics.py --check
```

Rebuild the interactive file with `python3 latent/src/viewer.py`. The optional UI smoke test uses Node.js with `@napi-rs/canvas` installed and runs with `node latent/ui/test.js latent/Latent-Wavefield.html`. Rebuild the figures and tables with `python3 latent/src/paper.py`. With a full TeX Live installation including pdfLaTeX, the same command builds the PDF.

For a fresh experiment, run `bash latent/reproduce.sh` from a clean checkout. Allow at least 15 GB of free space for intermediate results and tens of minutes on a comparable computer. This regenerates the tracked models, numeric results, timing samples and reports. Run one instance at a time on an otherwise idle machine. Intermediate files live under `.runs/latent/`. Standalone timing and plotting scripts rely on the preceding stages.

The three V cases guide rank selection. The 12 N and R cases cover six synthetic structures in one geological family. Each fixed-site case has its own Gaussian calibration and a separate Ricker test. A new signature does not test transfer to a different basin. In [scores.csv](results/scores.csv), norm errors are fractions. The paper converts them to percentages. Small residuals indicate agreement with the numerical solver. They do not bound uncertainty due to mesh spacing, outer boundaries or the Earth model. See the [original mesh study](../Seismic-JEPA.pdf) for those sensitivities.
