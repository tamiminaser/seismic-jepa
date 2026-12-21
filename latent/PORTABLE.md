# A reduced elastic solver for a new shot

Can a single set of fitted coefficients help when the source and geology change? This comparator uses the known 3D material map and an analytic Ricker source. It starts from rest for every shot. The fitted operator needs no calibration simulation at a new site. It **still uses an elastic finite-difference stencil**, so any throughput gain over the 32 m calculation must be interpreted separately from the grid-free model.

## Physical reduction

The reference propagates three staggered displacement components on a 32 m grid with a 2.5 ms step. [The reduced solver](src/portable.hpp) doubles the horizontal spacing to 64 m, retains 32 m vertical spacing and advances 700 steps of 4 ms over the same 2.8 s from −0.8 to +2.0 s. Both use the same source peak, orientation, 72 m Gaussian width, density scaling and physical coordinates. The 69 × 69 × 96 padded array includes enough guard nodes for the composed stencil. The active 48 × 48 × 80 physical region has one quarter as many sites as the reference.

We filter stiffnesses and densities in each horizontal plane using the tensor product of [¼, ½, ¼] centered on even material nodes. The outer material continues by clamping. Face mass densities use the arithmetic mean of adjacent values. The baseline uses harmonic means of the four adjacent shear stiffnesses. The flat surface imposes plane stress, while one-way outgoing updates use the appropriate axial speeds and edge distances. The first outgoing row lies at X or Y = −384 m on the low faces and 3,456 m on the high faces. The latter location is 32 m farther out than in the reference. The first bottom row is unchanged. These small differences contribute to the measured errors.

## Three calibrated operator parameters

The [training script](src/portable.py) runs only T1 and T2 during fitting. Each contributes a baseline simulation and three one-sided perturbations. The parameter vector is shared by all shots and starts at zero.

| Parameter | Meaning | Fitting bounds | Probe |
| --- | --- | --- | --- |
| Horizontal dispersion | Set the outer derivative coefficient to 1/24 + 0.008 times this parameter, preserving the first moment | −1 to 1 | 1 |
| Material averaging | Interpolate from the horizontal filter toward the central 32 m material value | 0 to 1 | 0.5 |
| Shear interpolation | Interpolate from the harmonic to the arithmetic mean at each shear location | 0 to 1 | 0.5 |

The horizontal derivative uses coefficients (1 + 3b, −b) on one- and three-interval staggered differences, each divided by 64 m. Its reverse uses the negative transpose. The baseline b = 1/24 is fourth order. A learned deviation trades formal order for finite-band dispersion. The vertical derivative is unchanged.

We form the residual at zero and divide each change in output by the parameter perturbation. A bounded ridge fit minimizes their linearized squared residuals. Each shot, output type and time window gets equal weight after division by the corresponding reference energy. The windows overlap intentionally to give later arrivals additional weight. The penalty multiplier is 0.01 times the average diagonal of the three-parameter normal matrix. We solve the three-variable quadratic by considering all faces of its constraint box. The two fitted training shots are then rerun to check the actual nonlinear predictions. The entire calibration uses ten reduced runs. No test shot chooses a coefficient.

## Measurements

The vertical receiver line has 96 stations at X = 0 to 3,040 m, Y = 1,536 m and depth 160 m. Odd X indices use cubic interpolation between neighboring coarse stations. For the volume we use the same 48 × 48 × 39 locations and three components as the reference. A four-point horizontal displacement readout matches the second moment of the reference average at ±16 m using reduced samples at ±32 m and ±96 m. Vertical components use the same average of adjacent staggered values as the reference.

Each error is a relative L2 norm, with equal weight for every sample within a shot. The full interval is (−0.8, 2.0] s. The late interval is (0.8, 2.0] s. Neither run restarts from the reference at 0.8 s. Gathers use 20 ms intervals and volumes 40 ms. A gain is measured against the same reduced-grid implementation with zero coefficients. [The report](results/portable.json) gives per-shot fractions, separate medians and paired changes for the 12 cases N1–N3 and R1–R9.

At the highest design frequency (2.78 × 1.8 Hz), the slowest bulk shear wavelength has only four horizontal intervals on this reduced mesh. This is below the six-interval screen used for the direct reference. This is a deliberately approximate comparator. Evaluate this reduction against the intended frequency band, offsets and geology before relying on weak events or late arrivals.

## Recorded results

The fitted vector is (0.171525, 0.941414, 0). The combined model leaves the shear interpolation harmonic, gives 94.14% weight to the central material before adding the remaining 5.86% of the filtered value and changes the horizontal derivative coefficient b from 0.041667 to 0.043039. The same vector is used for every shot.

| Error against the fine direct simulation | Baseline median | Fitted median | Median paired reduction | Shots improved |
| --- | ---: | ---: | ---: | ---: |
| Full receiver gather | 0.835% | 0.726% | 7.30% | 12/12 |
| Full volume observations | 2.505% | 2.279% | 7.74% | 12/12 |
| Late receiver gather | 3.051% | 2.826% | 6.46% | 12/12 |
| Late volume observations | 4.067% | 3.668% | 5.87% | 12/12 |

A paired reduction is one minus the fitted error divided by the baseline error on the same shot. Reported medians are computed before rounding. The twelve evaluation shots share six structures in the same synthetic family. These paired improvements measure the effect of the three-variable operator calibration within this family. They cannot establish that a learned latent representation would generalize to a new basin. The baseline and fitted solver both evaluate the same number of spatial stencils and substeps.

## Reproduction

To predict an R1 shot **without a reference simulation**, use the existing material generator, fitted weights and C++ executable. The two binary outputs are little-endian float32 arrays with shapes (140, 96) and (70, 39, 48, 48, 3) in C order. The command writes to a separate local directory.

```sh
sh latent/build.sh portable
PYTHONPATH=latent/src python3 - <<'PY'
from cases import WORK, OUT, prepare
import subprocess
folder = WORK/'portable-demo'
prepare(folder, 'R1')
weights = (OUT/'portable.txt').read_text().split()
subprocess.run([WORK/'portable', 'prediction', *weights], cwd=folder, check=True)
PY
```

From the repository root, the archived checks require NumPy and no new simulations.

```sh
python3 latent/src/portable.py --check
```

The following sequence regenerates the subset of reference shots needed here and refits all three coefficients. Skip the reference command if those cases are already present from the main experiment.

```sh
sh latent/build.sh reference portable
python3 latent/src/cases.py T1 T2 N1 N2 N3 R1 R2 R3 R4 R5 R6 R7 R8 R9
python3 latent/src/portable.py
```

[The audit archive](results/portable.npz) stores normalized training Gram matrices, all reference and prediction receiver samples and per-frame squared reference and residual norms for the three-component volume. These suffice to replay the coefficient fit and recompute the reported errors. Regenerating the individual volume samples requires rerunning the solver.
