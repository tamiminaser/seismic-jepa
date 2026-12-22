# Computing 3D elastic wavefields with a small predictive state

[Paper](Latent-Propagation.pdf) · [3D and 2D explorer](#explore-the-wavefield) · [Component errors](results/components.csv) · [Section errors](results/planes.csv) · [Waveform scores](results/scores.csv) · [Timing samples](results/timings.json) · [Reduced solver](PORTABLE.md)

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

## Explore the wavefield

**Quick preview.** Select **Download raw file** for [Spatial-Explorer.html](Spatial-Explorer.html) and open it in a browser. It includes an R1 time-lapse with 11 original three-component frames from 0 to 2 s, spaced 200 ms apart. You can rotate the block, cut through it and export samples. All 12 vertical receiver gathers are available offline. The headline errors always refer to the complete experiment. The offline R1 trace and section statistics marked **Preview** use the 11 frames only.

**Full resolution in time.** From the repository root, use Python 3.10 or later and a C++17 compiler. On macOS use Xcode Command Line Tools with Accelerate. On Linux use a compiler with OpenMP and OpenBLAS development libraries. The launcher opens the page in your browser and serves data only on the local machine.

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r scale/requirements.txt
python3 latent/src/explore.py
```

Keep the process running while viewing. Stop it with Ctrl+C. Use `--no-open` to print the URL without opening a browser or `--port 8767` to change the port. A first visit to a shot can take minutes because it generates missing reference and calibration data. R1 ships with a decoder. The others use a Gaussian pulse and their stored temporal basis. Further visits reuse the cache in `.runs/latent/`. Reserve about 2 GB for all 12 shots and their working files. Each shot transfers about 144 MiB locally, with no lossy compression. Viewer preparation and transfer times are separate from the prediction timings above.

### Follow the figures on pages 6–7

1. **3D propagation.** Start at R1, Uz, 0.60 s. Drag to rotate, zoom and choose a cutaway axis. Use **Reverse cut** to inspect the other side. The gold diamond shows the source. The mint line marks receivers. Adjust geology to see the numerical sediment layers and salt contacts. For Figure 3, select **Isosurface**, threshold 10%, geology 0% and leave per-frame scaling and residual amplification enabled. The software fallback supports volume rendering without isosurfaces.
2. **2D sections.** Choose **Near source** and switch between X–Z, Y–Z and X–Y for Figure 4. The section slider moves along the remaining axis. Pick a point to align all three planes and see its trace. Compare frame error, full-section error and direct RMS. Set geology to zero for an amplitude-only display. The section and trace CSV files contain physical coordinates, times and unamplified samples.
3. **Receivers.** Pick a point in the gather to select a receiver and time. The vertical traces retain 20 ms sampling at 96 stations, 32 m apart, at Y = 1,536 m and depth 160 m. Returning to a volume snaps time to its nearest available frame. On narrow displays switch between **Direct**, **Latent**, **Residual** or **All three**.

Full volumes cover 70 frames from −0.76 through 2.00 s. Each has 48 × 48 × 39 collocated samples at 64 m spacing, starting at depth 64 m. The **Field** menu selects Ux, Uy, Uz, displacement magnitude, divergence or curl magnitude. Centered spatial derivatives are defined on interior nodes only. Blank derivative cells and CSV fields indicate unavailable values. Divergence and curl are diagnostics for compressional and rotational motion. In anisotropic heterogeneous rock they do not isolate individual wave modes.

The residual subtracts the direct field from the prediction **after** computing the selected quantity. For magnitudes this gives a signed difference of magnitudes. Amplification affects only display. Disable **Scale per frame** to compare amplitudes across time. Colors and opacity in 3D emphasize structure. Use the section readouts for quantitative work.

**Try a weak section.** In the full viewer choose N2, Uz, X–Z and **Near source**. At Y = 1,280 m the section error over the record is 0.474%. The full Uz volume error is 0.0588%. The reference RMS on that section is just 10.7% of the volume RMS. See [planes.csv](results/planes.csv) for all 1,620 section comparisons and [components.csv](results/components.csv) for 12 full and late records. CSV errors are fractions.

For full playback without the server, run `python3 latent/src/explore.py --export R1`, open the downloaded explorer and choose **Open R1.bin**. Use the matching shot name for other exports. Each `.runs/latent/SHOT.bin` contains two little-endian float32 arrays in reference, prediction order. Each array has C-order shape (70,39,48,48,3) with axes time, depth, Y, X, component. The [original compact viewer](Latent-Wavefield.html) still provides 70-frame vertical sections for all 12 shots without a local solver.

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
python3 latent/src/spatial_paper.py --check
```

Rebuild the explorer with `python3 latent/src/spatial_viewer.py`. It can generate the R1 reference if missing. Test the actual data service with `python3 latent/src/test_explore.py --shots R1 R2 R3`. This may run simulations. Run `python3 latent/src/spatial_paper.py` without `--check` only after generating the full 12-shot arrays with the reproduction workflow.

The optional UI tests use Node.js with `@napi-rs/canvas` installed. Run `node latent/ui/test-explorer.js` for the new viewer and `node latent/ui/test.js latent/Latent-Wavefield.html` for the compact viewer. The latter rebuilds with `python3 latent/src/viewer.py`.

Rebuild the paper figures and tables from the bundled numeric archives with `python3 latent/src/paper.py`. With a full TeX Live installation including pdfLaTeX, the same command builds the PDF.

For a fresh experiment, run `bash latent/reproduce.sh` from a clean checkout. Allow at least 15 GB of free space for intermediate results and tens of minutes on a comparable computer. This regenerates the tracked models, numeric results, timing samples and reports. Run one instance at a time on an otherwise idle machine. Intermediate files live under `.runs/latent/`. Standalone timing and plotting scripts rely on the preceding stages.

The three V cases guide rank selection. The 12 N and R cases cover six synthetic structures in one geological family. Each fixed-site case has its own Gaussian calibration and a separate Ricker test. A new signature does not test transfer to a different basin. In [scores.csv](results/scores.csv), norm errors are fractions. The paper converts them to percentages. Small residuals indicate agreement with the numerical solver. They do not bound uncertainty due to mesh spacing, outer boundaries or the Earth model. See the [original mesh study](../scale/Compressed-Restart.pdf) for those sensitivities.
