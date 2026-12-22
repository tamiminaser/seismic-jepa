# JEPA for 3D elastic seismic forward modeling

[**Read the 29-page paper through Milestone 1E**](Seismic-JEPA.pdf) · [Manuscript source](Seismic-JEPA.tex) · [Reproduce the evidence](paper/README.md) · [Run a new shot](transfer/CUSTOM.md)

**Can a model trained to predict wavefield features simulate a new shot in an unfamiliar Earth faster than a conventional solver at the same accuracy?**

Seismic forward modeling predicts ground motion from a subsurface model and a source. A Joint Embedding Predictive Architecture (JEPA) learns to predict features of a withheld observation. During training, a target encoder sees simulated wavefields. We test whether predicting their features helps a learned model advance the wavefield from the source alone at inference.

The paper follows the experiments from calibrated responses to spatially interacting latent states. On unfamiliar heterogeneous geology, the best accurate methods still use a reduced numerical solver. In homogeneous solids, spatial exchange and longer memory improved the late wavefield. Matched training controls have yet to show an advantage specific to JEPA.

For the signed wavefield comparison, see page 22. Page 23 explains how **2.05% whole-record error** can coexist with **18.52% late error**. Page 26 reports CPU time at the accuracy each method actually achieved.

[**Background literature review**](review/JEPA-Seismic-Review.pdf) · [Source index and spatial reach check](review/README.md)

## Milestone 1E · Does multi-timescale training reduce waveform drift?

[**Six-page report**](multiscale/Multiscale-JEPA.pdf) · [Run a forecast](multiscale/README.md#run-a-forecast) · [Offline explorer](multiscale/Multiscale-Explorer.html) · [Projection test](multiscale/README.md#a-constraint-on-the-global-output-space)

We trained a local recurrent model to agree with direct predictions at 80, 160, 320 and 640 ms. On the same eight new homogeneous isotropic shots, median late 3D error fell from **19.11% with 1D to 18.52% with 1E**. State-only fine-tuning reached 18.50% and direct supervision reached 18.23%. No shot passed the 3% late target. The matched controls show no measurable advantage specific to JEPA or to enforcing agreement.

A warm 1E forecast took **0.958 s** against **13.91 s** for the CPU finite-difference reference. At a 640 ms lead from a known history, even the best linear combination of the direct predictor's training targets left **52.12%** error in the 32 motion channels. The recurrent graph reached **9.01%** on the same features. This identifies a limitation of the global predictors used during training. The deployed model uses only the recurrent path.

## Milestone 1D · Can a latent model sustain late arrivals?

[**Read the report**](horizon/Long-Horizon.pdf) · [Run a shot](horizon/README.md#run-a-forecast) · [Download the offline explorer](horizon/Horizon-Explorer.html) · [Compare nine models](horizon/README.md#what-helped)

On eight new homogeneous isotropic shots, longer memory and multi-step training helped every shot. The revised JEPA model lowered median 3D displacement error in the final 0.8 seconds from **28.43% to 20.95%**. Its whole-record error was only **2.24%** because the much stronger early motion dominates that metric. None of the eight shots met the 3% requirement for the late wavefield.

Direct prediction reached **20.54%** late error. Both methods took about **1.06 s** per warm forecast compared with **14.06 s** for the 32 m CPU finite-difference reference on this host. The result supports longer training trajectories and a longer local history. A JEPA-specific improvement and agreement with FD throughout the record remain open goals.

## Milestone 1C · Spatial propagation beyond the training window

[**Read the 1C report**](exchange/Spatial-Continuation.pdf) · [Run a 3D forecast](exchange/USAGE.md) · [Methods and controls](exchange/README.md) · [Paired results](exchange/results/accuracy.json)

On six new homogeneous isotropic shots, **spatial exchange reduced median 3D error after +2.40 s from 102.61% with the earlier global JEPA model to 28.11%**. A common solver-free DMDc model handles the source and early wavefield. At +1.60 s on the canonical clock, 512 local states take over. The spatial model met the original accuracy targets through +2.00 s on all six shots. None met the 3% target over the final 0.80 s.

The **12.67×** median CPU speed ratio for a full record comes with lower late-wave accuracy than FD. JEPA improved on fixed principal component messages in every shot, but direct training and a frozen target encoder achieved slightly lower median late-volume errors. The evidence supports learned communication between regions. An advantage specific to JEPA remains unproven.

## Milestone 1B · Moving sources and changing P and S speeds

[**Read the 1B report**](mobile/Moving-Sources.pdf) · [Run a 3D forecast](mobile/USAGE.md) · [Reproduce the study](mobile/README.md) · [Shot-level evidence](mobile/results/accuracy.json)

On six new homogeneous isotropic shots, the model with a source-dependent decoder reduced median 3D error from **43.08% to 1.58%** against the 32 m finite-difference reference. All six passed the volume, late-time and receiver criteria through +2.00 s. A warm forecast took **0.70 s** versus **7.32 s** for the dedicated FD solver, a median paired speedup of **10.48×** on one CPU host.

**The benefit came from the shared reduced model.** Direct training and DMD with control each slightly outperformed JEPA on every shot. The two longer runs had **102.33%** median error beyond +2.40 s. Even fitting the best coefficients to each reference frame left at least 71% error in that interval. A new spatial representation is needed for reliable continuation.

## Milestone 1A · Recurrent propagation in homogeneous 3D solids

[**Read the experimental report**](recurrent/Recurrent-JEPA.pdf) · [Run the trained recurrence](recurrent/README.md) · [Inspect the errors](recurrent/results/accuracy.json) · [CPU timings](recurrent/results/timing.json)

A 30-coordinate recurrent model starts from rest, takes the prescribed force pulse as input and advances without a numerical wave solver. On four held-out isotropic shots at **one source site and one P-to-S velocity ratio**, median three-component volume error was **0.157%** against the 32 m finite-difference reference. A warm forecast took **15.8 ms** versus **9.82 s** for the homogeneous FD implementation on one CPU host. Direct waveform training and dynamic mode decomposition with control were equally fast and more accurate.

The other four shots failed the transfer criteria. Moving the source raised median error to **34.68%** and changing the velocity ratio raised it to **8.83%**. Accuracy also deteriorated beyond the training horizon. This is a restricted success for reduced dynamics. The broader transfer problem and a benefit specific to JEPA remain open.

## Solver-free JEPA on 16 unseen Earth models

[**Experimental report**](free/Solver-Free-JEPA.pdf) · [Run a solver-free forecast](free/README.md) · [Paired results](free/results/replication.json) · [Earlier rotation experiment](transport/README.md)

The earlier neural operator predicts a complete three-component seismic record using only the Earth model and the source. It learns the arrival delays and amplitudes of six wave packets, exchanges information between nearby sites and reads out the wavefield from a latent frequency representation. It needs no reference simulation or calibration for a new shot. Its recording interval is fixed.

**We found no reliable advantage specific to JEPA.** Across two sets of eight held-out shots and three training seeds, JEPA reduced error by a median paired **0.235%** against direct waveform prediction and **0.008%** against waveform-only training. Both fell short of the 5% target. The solver-free JEPA model had **56.32%** median volume error, compared with **2.595%** for the reduced elastic solver. The faster neural forecast remains too inaccurate to replace that solver.

## Spatial latent propagation on six new Earth models

[**Spatial propagation report**](wave/Spatial-Propagation.pdf) · [Run the models](wave/README.md) · [Paired results](wave/results/comparison.pdf) · [Six new shots](wave/BLIND.md)

The first spatial experiment tested whether neighboring blocks could carry information beyond a direct source-to-receiver path. The fully learned model advances ten features per block and decodes the 3D field only after 70 updates. Removing neighborhood exchange and refitting the model increased error. Restoring those connections reduced error by **9.07%** in the median paired comparison. The resulting JEPA forecasts still had **91.75%** median volume error, close to **91.69%** with POD.

An elastic recurrence with learned filters achieved **2.285%** with JEPA and **2.288%** with waveform training. Its initial filters already achieved **2.257%**. This model retains a reduced numerical stencil. Its accuracy does not demonstrate a solver-free JEPA advantage.

## Why the original sitewise model fails

**The original study quantified several limits on transfer.** In three paired simulations, inserting a buried salt lens changed the receiver waveforms. The sitewise latent model predicted zero change because its geological inputs were identical along the direct paths. Even perfect coefficients in its temporal basis would leave **2.920%** median volume error across the twelve primary shots, above the **2.636%** measured for a waveform-trained spatial solver.

In that earlier study, the useful speedup came from reducing the spatial solve. Those experiments found no consistent advantage specific to JEPA.

## Can it predict a shot in an unfamiliar Earth model?

The [transfer study](transfer/README.md) changes geology, position, source mechanism and frequency together across twelve held-out 3D elastic models. You can [supply a new VTI model and shot](transfer/CUSTOM.md) without generating reference wavefields.

| Method | Median volume error across 12 shots | Median speedup on 3 timed shots |
| --- | ---: | ---: |
| Conventional fixed reduced grid | 2.954% | 14.80× |
| Spatial update trained on waveforms | 2.636% | 13.35× |
| Spatial update trained with JEPA | 2.643% | 12.59× |
| Tuned grid with temporal Fourier neural correction | 2.659% | 8.57× |
| Independent oscillators trained on waveforms | 130.52% | 46.42× |
| Independent oscillators trained with JEPA | 134.20% | 45.59× |

Errors and speedups use the 32 m elastic simulation as reference. Predicting zero motion gives 100% error. Adding three deep training shots reduced modal JEPA error to **58.98%** in a follow-up. Waveform training with the same additional shots reached **58.46%**.

[Transfer technical report](transfer/Transfer-Study.pdf) · [Download the offline explorer](transfer/Transfer-Explorer.html) · [Inspect the 156 scores](transfer/results/scores.csv)

## Can a latent predictor save computation?

The [companion study](latent/README.md) tests a predictor that advances 36 numbers every 20 ms. It reconstructs receiver traces or 3D volumes only when requested. A new source wavelet at the same site in the same Earth model takes **4.55 ms** to evaluate after **38.98 s** of calibration on the salt example R1. A fresh 3D elastic simulation takes **30.08 s**. Conventional convolution with the same compression rank takes **4.35 ms** and has lower median errors. These results show the value of reusing a response. The experiment found no speed advantage specific to JEPA.

For a new source position or changed geology, a separate reduced-grid solver takes **1.52 s** on R1 without a new calibration. Its median receiver error is **0.726%** across 12 synthetic shots. The coarser mesh saves computation, while fitting the stencil improves accuracy.

[Read the computational study](latent/Latent-Propagation.pdf) · [Open the 3D and 2D explorer](latent/README.md#explore-the-wavefield) · [Run either model](latent/README.md#run-a-new-wavelet)

### See the 3D wavefield

Download [Spatial-Explorer.html](latent/Spatial-Explorer.html) as a raw file and open it locally to play a time-lapse of the R1 salt model. For all 12 shots, follow the [setup instructions](latent/README.md#explore-the-wavefield) and run `python3 latent/src/explore.py` at the repository root.

Rotate the reference, latent prediction and residual together. Use **2D sections** to move through X–Z, Y–Z or horizontal slices and inspect a point’s waveform. **Receivers** shows vertical gathers. Pages 6–7 of the [paper](latent/Latent-Propagation.pdf) explain how a section with weak motion can give a misleading estimate of the overall error.

## What survives a compressed restart?

This experiment borrows a learning objective from **Joint Embedding Predictive Architectures (JEPA)**. The same fixed spatial basis encodes a wavefield now and 40 ms later. A 3D elastic solver advances the state. Eight fitted weights estimate the influence of motion lost during compression. After a single restart, the model predicts 30 intervals without seeing another reference frame.

We compare the predicted state and its reconstructed wavefield separately. The main finding is a trade-off. The learned correction improves the reconstructed volume much more consistently than it improves the signal at the receivers.

[Read the paper](scale/Compressed-Restart.pdf) · [Open the offline viewer file](Wavefield-Guided.html) · [Compare all shots](scale/results/scores.csv) · [Reproduce the study](scale/README.md)

![Three equal-scale vertical sections through salt, faulted and folded structures](figures/sectors.png)

*Each panel is 3.072 km wide and 2.560 km deep. From left to right the same source illuminates a salt structure, faulted beds and folded beds. Salt is white, channel sandstone is turquoise and reservoir sandstone is orange.*

## Explore the results

On GitHub, open [Wavefield-Guided.html](Wavefield-Guided.html), select **Download raw file** and open the downloaded file in a current desktop browser. It contains slices, receiver gathers and scores from four computed 3D experiments, plus nine numerical comparisons. No server or installation is required. On a Mac you can also run the following commands.

```sh
git clone https://github.com/tamiminaser/seismic-jepa.git
cd seismic-jepa
open Wavefield-Guided.html
```

1. Start with **R1**, the vertical force in the salt sector. Rotate the block and move **Top cut** to about 1,024 m. Switch from rock type to P speed, S speed or density.
2. Press **Play**. The direct solver gives the predictor its initial pair at 0.80 s. The next 30 frames show the autonomous forecast from 0.84 to 2.00 s. The residual has its own annotated gain.
3. In **What does learning change?**, choose **Fixed** and **Fitted** in the linear row. Then choose the fitted value in the detail row. Only the last choice changes how the same predicted coefficients are displayed.
4. Switch to **Receiver gather**, move the receiver along X and export the traces. The line is at Y = 1,536 m and depth 160 m. The line score and the three-component volume score answer different questions.
5. Keep **Lock scales across forecasts** on to compare methods fairly. Choose **No residual gain** to see the error at the wavefield scale. The grid panel includes R1 mesh, time, domain and forecast comparisons, plus two direct high-frequency tests. These controls stay fixed when you change shots.

## What the experiment found

<!-- measured-results:start -->

The fitted correction lowered the three-component volume error on **7 of 12 shots** when both methods used the same linear reconstruction. The median paired error reduction was **0.32%**. With detail restored it was **15.26%**. The clearest gain comes when fitting changes both prediction and reconstruction.

| Median error across 12 shots | No correction | Fixed weights | Fitted weights |
| --- | ---: | ---: | ---: |
| Predicted displacement coefficients | 0.528% | 0.473% | 0.478% |
| Volume with linear reconstruction | 0.570% | 0.534% | 0.538% |
| Volume with detail | — | 0.422% | 0.362% |
| Vertical receiver gather with linear reconstruction | 0.352% | 0.319% | 0.331% |
| Vertical receiver gather with detail | — | 0.309% | 0.323% |

Each error is a relative L2 norm pooled over 30 forecast frames against the **same 32 m direct simulation**. The paired reduction compares fixed and fitted errors within each shot before taking the median. The table takes a separate median for each method. That is why a small positive paired gain can coexist with a higher group median for the linear output.

With detail enabled, fitting lowered volume error on **12 of 12 shots** and gather error on **2 of 12**. The median paired gather error **rose by 4.54%**. At individual receivers the fitted reconstruction with detail improved 595 of 1,152 traces. Its worst trace error was 1.203%.

The pooled error gives strong arrivals more weight. For the fitted field with detail, the median error at 2.00 s was 1.563%. The largest single-frame error was 2.090% on R4 at 2.00 s. The 1.2 s forecast covers roughly two periods at the peak frequency.

In a separate [one-step test](scale/results/ablations.json), we withheld each of T5–T12 in turn, including all four of its time pairs. Fixed weights gave 0.531% joint prediction error, four displacement-only weights gave 0.413% and eight weights gave 0.410%. T1–T4 always stayed in training because they supplied the encoder. This test measures a single 40 ms step.

**Horizontal orientation matters.** We exchanged the X and Y axes of R1, then compared the fields after undoing the exchange. The direct simulator changed by 0.00049%. The fitted forecast with detail changed by 0.155% with the original encoder and just 0.00033% when we exchanged its two horizontal factors too. The weights stayed fixed. Keep the basis aligned with the coordinate convention of your data.

## How accurate is the simulation itself?

On R1, the fitted field with detail differs from its direct reference by **0.248%** on a common 64 m lattice. Compare that with the changes below. Each row uses the second direct simulation as the denominator.

| R1 direct-solver comparison | Three-component volume subset | Vertical receiver line |
| --- | ---: | ---: |
| 2.50 vs 1.25 ms at 32 m | 0.042% | 0.027% |
| 32 vs 16 m at 1.25 ms | 2.969% | 2.750% |
| 32 m, 2.50 ms vs 16 m, 1.25 ms | 2.995% | 2.773% |
| Standard vs extended domain at 32 m | 10.084% | 3.655% |

The extent test moves the artificial sides and base 1,536 m farther out. The change reflects sensitivity to the finite domain. A wider run can still have reflected energy. The mesh and domain changes both exceed the prediction discrepancy. Low error against this solver alone cannot establish field accuracy.

In a separate shallow window, 8 m and 4 m direct simulations differ by 1.72% at 12 Hz and 2.56% at 16 Hz on the receiver gather. These tests cover the direct solver only.

<!-- measured-results:end -->

## How far can we generalize?

The 12 evaluation shots cover **six synthetic structures**. Their closest training volumes differ at only **1.22–8.80%** of material sites. A changed site can have a large effect at a salt interface. The [geology comparison](scale/results/ablation_geology.tex) measures overlap, not wavefield similarity. The cases were inspected during development and provide limited evidence about unfamiliar basins or field data.

The encoder uses frozen orthogonal modes. With the same padding, target normalization and penalty, its embedding loss and a full-field loss after linear decoding have the **same minimizer**. The experiment tests a learned correction to a physics-based predictor. It cannot establish an advantage over equivalent full-field regression. The [paper](scale/Compressed-Restart.pdf) derives this result and reports an independent horizontal axis interchange check.

## Why the mesh and frequency both changed

The old 640 m example had about 4.22 intervals per shortest **peak** shear wavelength at 16 Hz. The revised code checks the high-frequency part of the Ricker pulse as well. Its design frequency is 2.78 times the peak, where the ideal spectrum has about 0.92% of its peak amplitude. We target at least six grid intervals per shortest bulk S wavelength at that frequency, following the [fourth-order staggered-grid dispersion analysis of Moczo, Kristek and Halada](https://www.nuquake.eu/Publications/Moczo_etal_BSSA_2000.pdf).

| Calculation | Extent | Cell size | Time step | Peak frequency | Intervals per shortest design S wavelength |
| --- | --- | ---: | ---: | ---: | ---: |
| Full JEPA and direct solver | 3.072 × 3.072 × 2.560 km | 32 m | 2.50 ms | 1.6–1.8 Hz | 7.99–8.99 |
| R1 time control | Same sector | 32 m | 1.25 ms | 1.6 Hz | 8.99 |
| R1 spatial refinement | Same sector | 16 m | 1.25 ms | 1.6 Hz | 17.99 |
| Direct solver in channel window | 384 × 384 × 640 m | 4 m | 0.3125 ms | 12 and 16 Hz | 9.59 and 7.19 |

The **32 m mesh is for low frequencies**. Even a well-sampled wave can be too long to separate thin beds. The channel sandstone has a median nonzero thickness of 128 m in R1, four cells. Its vertical P wavelength at 1.6 Hz is about 1.62 km. Distinct top and base reflections are unlikely at that bandwidth.

### Geological assumptions

This is an independently generated **solid onshore sector**. [SEG SEAM Phase I](https://seg.org/SEAM/open-data/) and [Li et al. (2023)](https://doi.org/10.3389/feart.2023.1164975) provide external comparisons for scale. The study uses no SEAM cells or field observations. R1 has a 640 m salt crest, a maximum sampled east–west salt span of 1.344 km and reservoir sandstone at 0.8–1.6 km depth. [Gulf salt measurements](https://uh.edu/nsm/earth-atmospheric/news-events/past-events/research-day/2015/SRD_abstracts_2015.pdf#page=65) inform the assigned salt values.

The ten [material assignments](scale/src/earth.py) span 2,400–5,100 m/s vertical P velocity, 1,280–2,920 m/s vertical S velocity and 2,140–2,720 kg/m³ density. The model uses vertical transverse isotropy, a traction-free surface and approximate one-way absorbing conditions at the sides and base. The fast basal unit represents a stiff lower rock package. Its depth does not locate crystalline basement. A soft near-surface layer would require a new sampling check. At 600 m/s the current mesh would supply only 3.75 intervals per 5 Hz wavelength.

## Run a fresh shot

Use Python 3.10 or later and a C++17 compiler. On macOS install the Xcode Command Line Tools if needed. Linux builds require OpenMP and OpenBLAS development headers.

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r scale/requirements.txt
python3 scale/src/verify.py
sh scale/build.sh
python3 scale/src/custom.py --model R1 --source z --hz 1.6
open .runs/Custom.html
```

On Linux, open the resulting HTML in a browser. The viewer plays saved data. The command above runs three new predictions against a fresh direct reference and writes an offline comparison. **Run a new shot** in the viewer generates the command for the current model. Use `python3 scale/src/earth.py R1 --spacing 16` to export lithology, velocities, density and anisotropy without propagating any waves.

To rerun all training, diagnostic and evaluation cases, follow the [reproduction guide](scale/README.md) and run `bash scale/reproduce.sh`. For a lightweight check of the committed results, run only `python3 scale/src/verify.py` after installing the requirements.

## How the predictor works

1. **Encode the present.** Proper orthogonal decomposition (POD) builds the spatial basis from training simulations. We encode displacement and its change over the previous 2.5 ms.
2. **Predict the next 40 ms.** Compute four unresolved elastic responses for each field, add their weighted contributions, propagate for sixteen native steps and encode again.
3. **Learn from the future.** During training, compare the predicted pair to the encoded direct simulation. Fit eight weights by ridge regression using 48 pairs from 12 training shots. After restart, only the predictions feed the next interval.

The encoder is frozen. This is a JEPA-inspired reduced-order experiment with a linear learned correction. The padded state stored between steps falls from 9,437,184 to 497,664 values, an **18.96× reduction**. Full-grid work arrays and stencil evaluations are still required. This ratio measures storage per restart. It establishes no speedup or peak memory saving.

[Reproduction guide and file formats](scale/README.md) · [Editable restart manuscript](scale/Compressed-Restart.tex) · [Earlier 640 m prototype and stage history](legacy/README.md)
