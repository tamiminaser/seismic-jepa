# Can JEPA predict 3D elastic waves in a layered Earth?

[Read the paper](Seismic-JEPA.pdf) · [See how JEPA trains](paper/JEPA_Training.png) · [See all 69 geological grids](paper/Geology-Atlas.pdf) · [Open the explorer](explorer/README.md) · [Run a forecast](#run-a-forecast) · [Inspect the evidence](benchmark/README.md)

This **feasibility study** asks whether a joint embedding predictive architecture (JEPA) can carry a seismic wave through a layered 3D Earth in latent space. A recurrent graph learns what each of 1,440 blocks should tell its neighbors about future motion. Finite differences (FD) provide the training wavefields and the physical reference.

**Scope.** To keep computing costs manageable, we used low-frequency sources and trained the primary model on **21 simulated shots across 18 geological grids**. Test Ricker wavelets peaked at **1.31–2.19 Hz**. The experiment leaves open how well the method would work across a broader exploration bandwidth or with substantially more training data.

**Can the graph recover what comes back from a buried layer?** In this experiment it loses almost the entire reflected signal. The graph produces three-component records without an FD solver during prediction, but the results are too inaccurate for reflection interpretation. The controlled comparisons show no consistent advantage attributable to JEPA.

![Eight actual three-dimensional rock grids cut through the source, including a salt body, rift, canopy, wedge, karst, folds, boudins and tablemounts](paper/geology.png)

Each red marker locates a source. The study covers **69 distinct heterogeneous synthetic grids**, 84 source and geology configurations and **168 records**. Every configuration runs with vertical transverse isotropy (VTI) and with isotropic elasticity. Each pair keeps exactly the same lithological layers, density, vertical speeds and source. These are compact geological scenarios, without site calibration.

## Held-out results

The primary model trains on 21 layered VTI shots, selects a ridge penalty on three VTI shots and tests 49 shots per medium on 43 other grids. Repeated sources and paired media are dependent. Earlier research used some of the same model families. The [case inventory](geology/manifest.csv) identifies training, validation, tests, paired training geometries and probes.

| Test medium | Training objective | Full 3D | Late 3D | Receiver line | Late line | Seconds |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| VTI | JEPA | 70.75% | 78.29% | 73.21% | 79.70% | 0.237 |
| VTI | Direct | 70.67% | 76.67% | 72.10% | 82.05% | 0.241 |
| Layered isotropic | JEPA | 72.13% | 79.33% | 67.11% | 75.28% | 0.209 |
| Layered isotropic | Direct | 71.33% | 78.29% | 62.25% | 74.49% | 0.261 |

Signed relative L2 errors are averaged over three fits per shot, then summarized by the median over 49 shots per medium. Full covers (−0.8, 2.0] s relative to the source peak. Late covers (1.2, 2.0] s. The line measures vertical displacement at 96 receivers. A zero field gives 100% error. The table times include source features, all latent updates and decoding for one seed-17 call per case under concurrent CPU load.

On a separate [four-shot timing panel](results/timing.csv) the median of warm JEPA medians was **0.129 s**, versus **27.60 s** for one new FD run per shot. JEPA gave **68.62%** median full 3D error and **80.73%** late error on this panel. Some runs overlapped with explorer generation. Weight loading, training and writing outputs are excluded. These timings describe the cost of an inaccurate approximation. They do not establish a speedup at equal accuracy.

JEPA improved full 3D error over matched direct training in **7 of 49 VTI cases** and **19 of 49 isotropic cases**. The [paired comparison](results/paired.csv) compares the same shots, which can give a different ranking from comparing two marginal medians. [Additional fits](controls/mixed/README.md) include both elastic laws in training. A separate [whole-record neural predictor](controls/README.md) is compared on the 31 shots per medium that both model families held out.

**A narrower, exploratory result** emerged when we subtracted each isotropic record from its VTI twin. For this change in the receiver line, JEPA reduced relative error against direct training by a median **12.25%** and won 43 of 49 pairs. Median relative error on the line difference was still 86.03%. The paired gain for the change in the 3D field was only 0.20%. The full-line gain against a frozen teacher was smaller and its map interval crossed zero. This follow-up used the same test maps and needs independent replication. [See all eight comparisons](results/effects.csv).

## Wavefield reconstruction without prediction

Across 49 matched shots on 43 held-out grids, immediate reconstruction from 48 coefficients per block gives median full-volume errors of **2.40% in isotropic media** and **2.18% in VTI media**. The largest errors reach 5.03% and 4.60%. [Appendix A](Seismic-JEPA.pdf) and the [reconstruction analysis](reconstruction/README.md) break down all 19 geological families and three source types. These values measure the spatial projection alone.

## The internal reflection test

Move the top of a limestone layer from 1,456 to 2,096 m. Keep the overburden, source and receiver fixed. Subtract the signed traces. The common direct wave largely cancels. At depth 832 m the shallow PP return is expected at 0.593 s.

![Signed response to a 640 m change in the top of a limestone layer](paper/reflection.png)

At the probe, a conventional grid with coarser horizontal spacing reproduces the signed difference to within 0.1% in both media. The recurrent JEPA model retains only **0.97–2.77% of its norm** across three fits evaluated in both media. Even a correct full-wave FD reference cannot guarantee that a surrogate learns the arrivals.

| How the latent states are obtained | VTI return error | Isotropic return error |
| --- | ---: | ---: |
| Encode and decode the correct FD field | 0.74% | 0.83% |
| Predict 40 ms from correct histories | 47.11% | 36.33% |
| Predict 160 ms from correct histories | 112.99% | 98.71% |
| Run freely from rest | 101.28% | 100.76% |

The first three paths require known FD states and are diagnostic only. The projected field retains the reflection. Most of the loss occurs during learned evolution. See the [physical verification and horizon tests](reflections/README.md), [coarse FD control](conventional/README.md) and [deep lens and anisotropy responses](results/contrast.csv).

## Explore the experiment

Download the [repository ZIP](https://github.com/tamiminaser/seismic-jepa/archive/refs/heads/main.zip) or clone it. Keep `explorer/Seismic-Explorer.html` with its neighboring `traces-*.js` files. Open it locally or start a server from the repository root.

```sh
python3 -m http.server 8779 --bind 127.0.0.1 --directory explorer
```

1. [Start with a salt canopy](http://127.0.0.1:8779/Seismic-Explorer.html?shot=X05#source). Rotate the volume, select impedance, inspect the source and switch to the paired isotropic model.
2. [Watch the 3D playback](http://127.0.0.1:8779/Seismic-Explorer.html?shot=X05#wavefield). Compare FD, JEPA and model minus FD on the same clock. Rotate the three views together or move to 2D sections, vertical receiver gathers and signed traces.
3. Inspect the latent state and neighboring blocks. The graph view summarizes latent magnitudes. Arrows show possible exchange, without attributing any particular event to a link.
4. [Test the buried reflector](http://127.0.0.1:8779/Seismic-Explorer.html?shot=P1#reflections). Then inspect time-resolved error and the effect of muting messages.

The explorer replays seed 17. Its 3D visualization shows vertical displacement sampled every 256 m. The X–Z section uses the denser 64 m output sampling. Scores are computed before display quantization and include all three components at all 89,856 output locations. [Export a standalone lesson](explorer/README.md#save-an-offline-lesson) or inspect the full numerical fields in Python.

## Run a forecast

```sh
git clone --depth 1 https://github.com/tamiminaser/seismic-jepa.git
cd seismic-jepa
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python predict.py --case X05 --out X05.npz
python predict.py --case X05i --out X05i.npz
```

```python
import numpy as np
with np.load("X05.npz", allow_pickle=False) as shot:
    print(shot["u_xyz"].shape)  # (70, 39, 48, 48, 3)
    print(shot["uz"].shape)     # (140, 96)
    section = shot["u_xyz"][39, :, 24, :, 2]  # +0.80 s, y = 1,536 m
```

Run `sh check.sh` to replay the measurements, verify inputs, test the graph and check the UI data. Use [REPRODUCE.md](REPRODUCE.md) for custom inputs, fresh FD references, training, comparison and PDF builds. The [research plan](RESEARCH.md) keeps heterogeneous layered data as the standard for future work. Older studies are in the [archive](archive/README.md).

## What would it take to scale up?

A survey with higher frequencies needs finer sampling to resolve shorter wavelengths. A larger training set also requires more geological models and source configurations. Both changes would substantially increase the cost of generating and storing reference wavefields, preparing samples and training the model. The timing panel measures individual runs and excludes these development costs.

Thousands of [samples per shot](model/README.md#how-often-does-one-shot-enter-training) share the same geology and source. We have yet to measure whether adding independent grids, adding shots per grid or changing the fitting procedure improves predictions. The [research plan](RESEARCH.md#testing-bandwidth-and-training-scale) separates those questions.

## Physical and computational scope

The nominal 3.072 × 3.072 × 2.560 km domain has 32 m FD spacing, 2.5 ms steps, a traction-free surface and padded outgoing sides and base. Training peaks span 1.36–2.13 Hz. Peak frequency locates the maximum of the source spectrum and does not specify its bandwidth. The solver advances coupled elastic displacement. Velocity and density contrasts produce internal returns. These are finite numerical references with residual boundary and discretization error.

The [recurrent graph](model/README.md) has 48 coordinates per block, two frames of memory, 7,872 directed links and 36,096 fitted entries. Approximate straight-path and surface-image features drive every block. The physical field is decoded for output. No observed prefix, shot-specific calibration or conventional solver is used at inference. Autonomous wave propagation, accurate converted phases and field-scale generalization remain open.

The reference bank includes 93 newly generated and 75 verified archived records. All recurrent fits were trained for this benchmark. The whole-record control uses archived learned weights with newly evaluated outputs. Each signed reference can be regenerated from the [physical inputs](geology/README.md).
