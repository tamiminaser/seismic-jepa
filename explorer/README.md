# Explore elastic waves in a layered 3D Earth

This viewer illustrates a feasibility study. To limit computation, the primary model trained on 21 simulated shots across 18 grids. Test wavelets peaked at 1.31–2.19 Hz. Inspect internal returns and late drift before interpreting the timing figures. The [broader exploration study](../RESEARCH.md#testing-bandwidth-and-training-scale) remains future work.

Open **Seismic-Explorer.html** from a local checkout in a recent browser. Keep the `traces-*.js` files beside it. Each bundle holds less than 10 MB and loads when you select one of its shots. The viewer uses local files, needs no model installation and makes no external requests. If your browser restricts local scripts, run this from the repository root and open [the viewer](http://127.0.0.1:8779/Seismic-Explorer.html).

```sh
python3 -m http.server 8779 --bind 127.0.0.1 --directory explorer
```

**What is measured?** The viewer replays the JEPA-trained model at seed 17 for synthetic layered media. The benchmark covers 69 distinct rock maps and 84 source and geology configurations. Each has vertical transverse isotropy (VTI) and isotropic versions, giving 168 forecasts. Only VTI training cases were used for the fit. Isotropic counterparts of training inputs are labeled **Train geometry**. Several configurations share geology or source parameters. Do not interpret all 168 records as independent tests.

## Save an offline lesson

To package just the salt canopy and reflection pairs, run this from the repository root. It uses the included recordings and the Python standard library.

```sh
python3 explorer/portable.py --cases X05 X05i P1 P2 P1i P2i
```

The copy in `.runs/selection/Seismic-Explorer.html` is self-contained. Use `python3 explorer/portable.py` without a case list for all shots in `.runs/standalone/Seismic-Explorer.html`. Include both P1 and P2 for the reflection view, or P1i and P2i for its isotropic counterpart.

## A guided experiment

1. Start with [X05, the salt canopy](http://127.0.0.1:8779/Seismic-Explorer.html?shot=X05#source). Rotate the block. Select **Vertical P impedance**, move the crosshair and switch between X–Z, Y–Z and X–Y. The property readout uses the actual rock at that grid point. Choose **At source** to bring the shot into the plane. Change the medium to **Isotropic** to zero the Thomsen parameters while preserving the layering, vertical velocities and density. **Browse models** filters center sections by family and role. Select **One shot per rock map** to group repeat sources using the complete 3D lithology grids.
2. On **Latent graph**, select an interior block and then a corner. Six or three neighbors send 12 values each. The colors show a sample of the model’s changing state, summarized by the root mean square of its 48 coordinates in decoder units. The link readout describes the sender at the preceding step. It cannot tell you how much information crossed that link. Every block is also driven by source features that use approximate direct and surface-mirrored travel times.
3. Select **See this block in the 3D wavefield**. The probe follows the block in all three dimensions. Play the wave and drag to rotate all three volumes together. Compare FD, reconstruction and model minus FD at 1× gain. Select **Crossing slices** and vary the probe depth. Change y to see motion away from the receiver line. Choose **FD record peak** to preserve amplitude decay. The default frame scale makes late motion easier to see but changes between frames.
4. Switch to **X–Z section** to inspect the denser vertical displacement plane at y = 1,536 m. Toggle **Interfaces** and see where the geology changes. Click a sample or use the arrow keys to change the trace. In **Receiver gather** the 96 stations run along x at 32 m spacing and 160 m depth. The vertical gather is sampled every 20 ms. Its cursor follows the 40 ms volume clock. Residual gain changes only the third image.
5. Open [Reflections](http://127.0.0.1:8779/Seismic-Explorer.html?shot=P1#reflections). This view uses the fixed P1 and P2 pair independently of the previous shot. The top of the limestone is at 1,456 m in P1 and 2,096 m in P2. The source and probe share x = y = 1,536 m at depths of 448 m and 832 m respectively. Dashed markers show nominal vertical P–P times. Compare pulse timing, amplitude and polarity in the two difference traces. The model barely responds to this change. The difference isolates sensitivity to the interface but may contain multiple arrivals and mode conversions.
6. On **Error & cost**, compare a late interval with its share of squared FD displacement. Open that interval in the wavefield. Compare the matched direct and JEPA targets, then examine the fixed-teacher and communication controls. A single case at one seed cannot demonstrate a JEPA advantage. Consult the [paper](../Seismic-JEPA.pdf) for the broader analysis.

## Sampling and interpretation

The nominal interior is 3.072 × 3.072 × 2.560 km. Rock IDs occupy 96 × 96 × 80 grid points at 32 m spacing. The FD time step is 2.5 ms. The surface is traction free. A 16-cell sponge and outgoing edges attenuate returns on the four sides and bottom.

Each 3D score includes all three signed displacement components on 48 × 48 × 39 sites at 64 m spacing. Depths range from 64 to 2,496 m. The 70 volume frames cover (−0.8, +2.0] s relative to the Ricker peak. The late window is (+1.2, +2.0] s. Each relative error is 100 times the residual L² norm divided by the FD norm over the same samples. The receiver scores use vertical displacement only. Times are individual observations at the reported accuracy and exclude offline training. Some FD runs were archived. A dash indicates an unavailable measurement.

**What the 3D display can resolve.** The viewer uses vertical displacement from every fourth output site along x, y and depth. This gives 12 × 12 × 10 measured values per time step and method. Their 256 m spacing covers x and y from 0 to 2,816 m and depths from 64 to 2,368 m. The first sample in each graph block is included. Short wavelengths can alias. The 64 m X–Z view retains the original output lattice in its plane.

The volume renderer casts parallel rays through the samples with trilinear interpolation. The sign controls hue. Absolute amplitude above the cutoff controls opacity. Foreground waves can obscure weaker motion. The residual is calculated sample by sample before rendering. The crossing-slice view uses the nearest of the three selected planes along each ray. Pick a location on a plot, use the probe sliders, or focus a plot and use arrow keys for x and y, Page Up and Page Down for depth. The dark marker is the selected sample and the orange ring is the source.

Signed images use 8-bit square-root companding. Each 3D time step shares one storage scale between FD and forecast. Sections and gathers use an independent scale for each image. Their display scales always follow the FD peak, apart from optional residual gain. Each case reports the relative compression error over the displayed samples. Weak samples can quantize to zero. Graph magnitudes use 8-bit square-root quantization over the record. The reflection pair preserves the original trace samples. All benchmark scores come from uncompressed waveforms.

## Verify and rebuild

Run `python explorer/check.py` with NumPy installed to validate the recordings without regenerating the simulations. The checker reads the input hashes in [manifest.csv](../geology/manifest.csv), decodes the wavefields, compares their overlapping planes within quantization bounds and checks the score tables against `results/measurements.npz` when present. For an exported subset, use `python explorer/check.py --subset .runs/selection/Seismic-Explorer.html`.

After generating the per-case results with [run_study.py](../run_study.py) as described in [the reproduction guide](../REPRODUCE.md), run from the repository root.

```sh
python explorer/build.py
```

The builder reads `.runs/layers/<shot>/ui.npz`, `scored.npz` and `fine.vol`. It replays the learned predictor at seed 17, checks the full-volume FD and residual norms and compares both vertical sections before decimation. It verifies source and geology metadata, receiver scores, dimensions, finite samples and compression bounds. Verified 3D data are cached by archive and model fingerprints under `explorer/.runs/cubes`. Remove that generated cache to force a fresh replay. A missing controls file is reported and leaves that shot’s comparison panel hidden.

For a local rebuild of just one shot, use `python explorer/build.py --single --cases X05`. The result is written to `.runs/selection/Seismic-Explorer.html`, separate from the included viewer.
