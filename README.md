# Seismic JEPA

**Can we restart a 3D seismic simulation from a compressed wavefield and still predict the next reflection?**

Seismic forward modeling starts with a source and a subsurface model. The elastic wave equation tells us how the rocks move and what a receiver would record. Imaging and inversion often need to revisit this motion. Saving less of it is useful only if we can recover the arrivals we care about.

This experiment applies the prediction objective of a **Joint Embedding Predictive Architecture (JEPA)**. A fixed spatial basis encodes the present and future wavefields in the same coordinates. The elastic solver advances the prediction. Eight fitted weights estimate how the motion discarded by compression affects the next step.

[Read the paper](Seismic-JEPA.pdf) · [Open the offline viewer file](Wavefield-Guided.html) · [Compare all shots](scale/results/scores.csv) · [Reproduce the study](scale/README.md)

![Three equal-scale vertical sections through salt, faulted and folded structures](figures/sectors.png)

*Each panel is 3.072 km wide and 2.560 km deep. From left to right the same source illuminates a salt structure, faulted beds and folded beds. Salt is white, channel sandstone is turquoise and reservoir sandstone is orange.*

## Explore the results

On GitHub, open [Wavefield-Guided.html](Wavefield-Guided.html), select **Download raw file** and open the downloaded file in a current desktop browser. It contains four computed 3D experiments and the grid tests. No server or installation is required. On a Mac you can also run the following commands.

```sh
git clone https://github.com/tamiminaser/seismic-jepa.git
cd seismic-jepa
open Wavefield-Guided.html
```

1. Start with **R1**, the vertical force in the salt sector. Rotate the block and move **Top cut** to about 1,024 m. Switch from rock type to P speed, S speed or density.
2. Press **Play**. The direct solver gives the predictor its initial pair at 0.80 s. The next 30 frames show the autonomous forecast from 0.84 to 2.00 s. The residual has its own annotated gain.
3. In **What does learning change?**, choose **Fixed** and **Fitted** in the linear row. Then choose the fitted value in the detail row. Only the last choice changes how the same predicted coefficients are displayed.
4. Switch to **Receiver gather**, move the receiver along X and export the traces. The line is at Y = 1,536 m and depth 160 m. The line score and the three-component volume score answer different questions.
5. Under **What changes on a finer grid?**, choose the full-sector spacing and time checks or the separate high-frequency window. Both sides of these comparisons come from direct elastic simulations.

## What the experiment found

The fitted correction reduced volume error on **all 12 evaluation shots** with the same linear output rule. The size of that improvement matters. Restoring fine detail contributes much of the apparent gain in the displayed wavefield.

| Median relative error over 12 shots | No correction | Fixed weights | Fitted weights |
| --- | ---: | ---: | ---: |
| Predicted displacement coefficients | 0.159% | 0.101% | 0.057% |
| Three-component volume with linear output | 0.430% | 0.410% | 0.400% |
| Three-component volume with detail restored | — | 0.276% | 0.136% |
| Vertical receiver gather with detail restored | — | 0.139% | 0.104% |

These are differences from the **32 m finite-difference reference**. For R1, the fitted forecast with detail differs from that reference by **0.093%** on a common sampling lattice. Refining the direct simulation to 16 m changes the sampled field by **3.982%**. That larger discrepancy limits what we can infer about physical accuracy from a low forecast error. The study uses synthetic data and covers 1.2 s after restart. It does not establish accuracy on field data.

## Why the mesh and frequency both changed

The old 640 m example had about 4.22 intervals per shortest **peak** shear wavelength at 16 Hz. The revised code checks the high-frequency part of the Ricker pulse as well. Its design frequency is 2.78 times the peak, where the ideal spectrum has about 0.92% of its peak amplitude. We target at least six grid intervals per shortest bulk S wavelength at that frequency, following the [fourth-order staggered-grid dispersion analysis of Moczo, Kristek and Halada](https://www.nuquake.eu/Publications/Moczo_etal_BSSA_2000.pdf).

| Calculation | Extent | Cell size | Time step | Peak frequency | Intervals per shortest design S wavelength |
| --- | --- | ---: | ---: | ---: | ---: |
| Full JEPA and direct solver | 3.072 × 3.072 × 2.560 km | 32 m | 2.50 ms | 1.6–1.8 Hz | 7.99–8.99 |
| R1 time control | Same sector | 32 m | 1.25 ms | 1.6 Hz | 8.99 |
| R1 spatial refinement | Same sector | 16 m | 1.25 ms | 1.6 Hz | 17.99 |
| Direct solver in channel window | 384 × 384 × 640 m | 4 m | 0.3125 ms | 12 and 16 Hz | 9.59 and 7.19 |

The **32 m mesh is for low frequencies**. A separate 8 m control and the 4 m simulations differ by 2.01% and 2.59% on the 12 and 16 Hz receiver gathers. Neither high-frequency experiment tests JEPA through the full salt structure. The three R1 measurements isolate changes in spatial and temporal sampling.

| R1 refinement | Three-component volume subset | Receiver line |
| --- | ---: | ---: |
| Halve time step only at 32 m | 0.040% | 0.026% |
| Halve spacing only at 1.25 ms | 3.961% | 2.680% |
| Halve both | 3.982% | 2.702% |

Each percentage divides the norm of the difference by the norm of the finer simulation. For the volume test, all three components are averaged to common nodes on a 64 m lattice. At a fixed 1.25 ms step, the spatial difference grows from 2.35% in the first ten outputs to 6.34% in the last ten. Two resolutions cannot establish convergence.

### Geological assumptions

This is an independently generated **solid onshore sector**. [SEG SEAM Phase I](https://seg.org/SEAM/open-data/) and [Li et al. (2023)](https://doi.org/10.3389/feart.2023.1164975) provide external comparisons for scale. The study uses no SEAM cells or field observations. R1 has a 640 m salt crest, a maximum sampled east–west salt span of 1.344 km and reservoir sandstone at 0.8–1.6 km depth. [Gulf salt measurements](https://uh.edu/nsm/earth-atmospheric/news-events/past-events/research-day/2015/SRD_abstracts_2015.pdf#page=65) inform the assigned salt values.

The ten [material assignments](scale/src/earth.py) span 2,400–5,100 m/s vertical P velocity, 1,280–2,920 m/s vertical S velocity and 2,140–2,720 kg/m³ density. The model uses vertical transverse isotropy, a traction-free surface and absorbing sides and base. A soft near-surface layer would require a new sampling check. At 600 m/s the current mesh would supply only 3.75 intervals per 5 Hz wavelength.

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

The viewer plays saved data. The command above runs three new predictions against a fresh direct reference and writes an offline comparison. **Run a new shot** in the viewer generates the command for the current model. Use `python3 scale/src/earth.py R1 --spacing 16` to export lithology, velocities, density and anisotropy without propagating any waves.

## How the predictor works

1. **Encode the present.** Proper orthogonal decomposition (POD) builds the spatial basis from training simulations. We encode displacement and its change over the previous 2.5 ms.
2. **Predict the next 40 ms.** Compute four unresolved elastic responses for each field, add their weighted contributions, propagate for sixteen native steps and encode again.
3. **Learn from the future.** During training, compare the predicted pair to the encoded direct simulation. Fit eight weights by ridge regression using 48 pairs from 12 training shots. After restart, only the predictions feed the next interval.

The encoder is frozen. This is a JEPA-inspired reduced-order experiment with a linear learned correction. The padded state stored between steps falls from 9,437,184 to 497,664 values, an **18.96× reduction**. Full-grid work arrays and stencil evaluations are still required. This ratio measures storage per restart. It establishes no speedup or peak memory saving.

[Reproduction guide and file formats](scale/README.md) · [Editable manuscript](Seismic-JEPA.tex) · [Earlier 640 m prototype and stage history](legacy/README.md)
