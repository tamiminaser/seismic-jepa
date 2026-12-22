# Exploring a latent wave forecast

[Download the self-contained explorer](https://github.com/tamiminaser/seismic-jepa/raw/refs/heads/main/explorer/Seismic-Explorer.html) and open it locally. It requires no installation or connection. From a checkout, you can also run the command below, then open [the local viewer](http://127.0.0.1:8779/Seismic-Explorer.html#source).

```sh
python3 -m http.server 8779 --bind 127.0.0.1 --directory explorer
```

## A guided experiment

1. Choose **R3** in **Earth & source**. Rotate the model. Locate the point force relative to the receiver line. One material fills the entire volume. Changing shots changes the prescribed source and rock properties.
2. Go to **Latent graph**. Select an interior block, then a corner. Count 26 versus seven incoming messages. Hover, focus or click a link to see the root mean square (RMS) of its projected coordinates. Advance a step to see the states change. The values are recorded from the model and have no direct interpretation as elastic energy.
3. Select **See this step in the wavefield**. The time cursor moves to the nearest output and follows the block in x and depth. The X–Z slice stays at y = 1,536 m, even if the selected block is outside it. Choose **1×** residual gain to put all three images on one amplitude scale. Switch between the frame and record scales to see the effect of decay. Pick a point to compare signed traces.
4. Switch to the **Receiver gather**. The 96 traces have 20 ms sampling. The time cursor follows the volume clock in 40 ms increments. The map uses the record peak. Residual gain affects only the residual image.
5. In **Error & cost**, select a late time interval and compare its error with its share of squared reference displacement. Return to the corresponding field. Repeat with **R1**. How much of the full score comes from the small late arrivals?

The explorer replays seed 17 for all eight held-out shots. The comparison table alone aggregates the three training seeds. The plotted sections show vertical motion. The 3D score uses all three components at all 89,856 sampled sites. The full vectors can be generated with [predict.py](../predict.py). The interactive viewer contains recorded samples, not a live solver.

## Rebuild and verify

From the repository root with the [forecast environment](../REPRODUCE.md) installed, run `python explorer/build.py`. The builder checks the axes, selected wavefield planes, gather residuals and graph dimensions against the saved evidence before embedding the data, styles and script into one HTML file.

To regenerate both display archives, first regenerate and check the [raw FD references](../REPRODUCE.md#3-regenerate-physical-references-and-verify-all-predictions). Then run

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python explorer/extract_sections.py
python explorer/extract_latent.py
python explorer/build.py
```

[Section extraction](extract_sections.py) checks full-field residual norms before saving the signed x–depth plane as float32. [Latent extraction](extract_latent.py) checks incoming messages against actual transition inputs at handoff. For display, state and message RMS values use 16-bit square-root quantization relative to separate shot peaks. The signed full-precision benchmark scores are computed independently of all display choices.
