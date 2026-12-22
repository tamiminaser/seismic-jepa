# Eight held-out shots on four synthetic geological structures

The [generator](bank.py) creates a 3D solid Earth and a source for each shot. The grid has 96 × 96 × 80 nodes in x, y and depth with 32 m spacing. Coordinates are in meters, depth is positive down, and the frequency is the spectral peak of the Ricker source. Each family has two distinct Earth realizations. One uses an oblique unit force and the other uses a symmetric double couple with unit Frobenius norm.

| Shot | Structure | x | y | Depth | Peak (Hz) | Load |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| F1 | Interfering folds | 1536 | 1920 | 704 | 1.64 | Force |
| F2 | Interfering folds | 1856 | 1120 | 1056 | 1.93 | Double couple |
| F3 | Buried valleys | 992 | 1696 | 1248 | 2.07 | Force |
| F4 | Buried valleys | 2016 | 1984 | 512 | 1.46 | Double couple |
| F5 | Bedded evaporites | 1920 | 1344 | 992 | 1.34 | Force |
| F6 | Bedded evaporites | 1120 | 2016 | 1280 | 1.84 | Double couple |
| F7 | Collapse pipes | 1216 | 1216 | 416 | 1.77 | Force |
| F8 | Collapse pipes | 1728 | 1664 | 800 | 2.16 | Double couple |

## Scope and sampling

- Two sets of interfering folds bend the first family's beds in different directions. The modeled VTI symmetry axis remains vertical even in dipping layers.
- A buried valley network cuts into faster rock in F3 and F4. Mud and basal sand fill the main incision and two tributaries.
- In F5 and F6, three tapering salt beds alternate with shale across a broad sag.
- In F7 and F8, five nearly vertical collapse pipes cross layered strata. Slower solid rock represents brecciated fill. These cases contain no fluid or open cavities.

The [design manifest](bank/design.json) records source tensors, peak frequencies, speed screens and a digest of each material label volume plus its material table rounded to ten decimal places. Compared with the closest T, V, X, Y, Z or W model, 49.3–71.6% of lithology labels change across the eight tests. D repeats training lithologies with deeper sources. Case coordinates, Ricker peaks and normalized source vectors or tensors up to sign differ from earlier T1–T6, V1–V2, X, D, Y, Z and W shots. The generator also checks the extra force orientations at X01, X05 and X09.

All cases use the same nominal rock classes with perturbed density, vertical velocities and Thomsen parameters. The synthetic structures and loading vary together. The experiment tests joint transfer within a shared physical setting. All eight frequencies fall inside the earlier combined 1.31–2.19 Hz range and the Ricker spectra overlap. A shift of spectral band, a controlled mechanism swap or validation on field data would require separate experiments. Aggregate with families as clusters.

## Numerical reference and reduced control

Each [offline elastic reference](../transfer/src/run.cpp) starts at rest with a 2.5 ms time step, a free surface and outgoing conditions on the sides and base. Using the speed screen over ten material rows, the minimum grid count per wavelength is 6.66 at 2.78 times the source peak frequency. The highest interior Courant indicator is 0.843. These checks do not establish grid convergence near interfaces.

The [control](bank/controls.json) uses the previously fitted, [waveform-trained reduced elastic solver](../transfer/results/parameters.json). It is a numerical comparator with its own earlier training budget. It supplies no inputs to a learned forecast. Errors are dimensionless fractions except for phase, in degrees. The [measurement archive](bank/observations.npz) includes a 140-sample vertical line at 96 receivers at 160 m depth and the 3 × 70 × 3 array of squared reference, prediction and residual norms by time and component for each case. [Scoring](../transfer/src/score.py) uses all 39 × 48 × 48 spatial samples. The late window includes times strictly after 0.8 s through 2 s.

## Reproduction

From the project root with the [transfer dependencies](../transfer/requirements.txt), verify all designs and saved control scores offline.

```sh
python free/bank.py check
```

For the inputs alone, call `bank.shot("F1")` from the module or use `python free/bank.py inputs` to create all eight [custom input files](../transfer/CUSTOM.md) at `.runs/transfer/F1/input.npz` through F8. Neither route requires simulated reference motion.

To regenerate the offline references and the archived comparator, run the following in a separate checkout. These commands replace the saved results. The generated reference volumes and gathers are only for scoring frozen models.

```sh
sh transfer/build.sh
python free/bank.py generate
python free/bank.py controls
python free/bank.py check
```
