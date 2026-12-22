# Independent replication on eight new VTI cases

The G suite uses four new analytic geometries, independent of the [initial holdout](BANK.md). Each family has one oblique unit force and one double couple with unit Frobenius norm. Both source and Earth change within each pair. Positions are in meters, with depth positive down. Peaks are Ricker frequencies.

| Shot | Family | x | y | Depth | Peak (Hz) | Mechanism |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| G1 | Stacked fans | 1312 | 1760 | 800 | 1.54 | Force |
| G2 | Stacked fans | 1664 | 1216 | 1152 | 1.96 | Double couple |
| G3 | Boudinage | 1728 | 1824 | 416 | 1.75 | Force |
| G4 | Boudinage | 1152 | 1504 | 1216 | 1.42 | Double couple |
| G5 | Slump blocks | 2048 | 1248 | 1088 | 2.11 | Force |
| G6 | Slump blocks | 1280 | 2112 | 608 | 1.68 | Double couple |
| G7 | Buried tablemounts | 1024 | 1088 | 480 | 1.81 | Force |
| G8 | Buried tablemounts | 1504 | 2080 | 928 | 2.01 | Double couple |

## What changes

- **Fans.** Three offset fan sectors widen laterally and thin outward. Two sandstone classes distinguish the inner and outer deposits in a shale-rich stack.
- **Boudinage.** A stretched limestone layer separates into five rounded ribbons with varying width, relief and strike, leaving narrow shale gaps.
- **Slump blocks.** A mud-rich mass flow encloses tilted rafts composed of limestone and siltstone. The geometric tilt rotates contacts. Material symmetry remains vertical throughout.
- **Tablemounts.** Three flat-topped volcanic edifices rise from a deeper fast unit. We approximate their properties with the fast basal solid from the existing rock table. The surface and overburden are solid.

The [generator](replica.py) uses the same 96 × 96 × 80 grid, ten rock classes and source family as earlier stages. Each realization perturbs velocities, densities and Thomsen parameters independently of the student models. The [manifest](replica/design.json) lists the source tensors, peak frequencies, VTI wave-speed screens and a digest of each label volume plus rounded material table. For each G case, its nearest earlier T, V, X, Y, Z, W or F structure differs at 45.9–60.2% of its 737,280 lithology labels. D uses T structures at different source depths. Input checks establish distinct source locations, frequencies and mechanisms up to sign, including prior F and W cases.

This is an internal replication with unseen synthetic structures and shots. All G frequencies lie inside the previous combined range of 1.31–2.19 Hz and have overlapping spectra. Treat the two cases within a family as a cluster. The test measures joint transfer and cannot separate the effects of geology, mechanism and frequency.

## Reference and comparator

Each offline [reference](../transfer/src/run.cpp) uses 32 m spacing, a 2.5 ms time step, a traction-free surface and outgoing sides and base. Across the eight cases, the lowest sampling count at 2.78 times peak frequency is 6.82 grid intervals per wavelength and the maximum interior Courant indicator is 0.8381 or less. These are numerical screens. Contact and thin-bed convergence remain unverified.

The existing waveform-trained [reduced elastic solver](../transfer/results/parameters.json) runs in an input-only directory as a numerical comparator. The [control scores](replica/controls.json) use [relative errors](../transfer/src/score.py) on all 70 three-component displacement frames and the 140 × 96 vertical receiver gather, without gain or time alignment. Relative errors are fractions. Receiver phase RMS is in degrees. The [compact archive](replica/observations.npz) contains coordinates, receiver gathers and squared norms of the reference, forecast and residual by time and component.

## Reproduction

With [project dependencies](../transfer/requirements.txt), use the repository root. The first command replays the input checks and archived control scores. The second creates [input-only packages](../transfer/CUSTOM.md) at `.runs/transfer/G1/input.npz` through G8. The Python API `free.replica.shot("G1")` generates an Earth and source without simulation data.

```sh
python free/replica.py check
python free/replica.py inputs
```

Regenerate the numerical references and control measurements in a separate checkout. These commands replace the G bank records.

```sh
sh transfer/build.sh
python free/replica.py generate
python free/replica.py controls
python free/replica.py check
```
