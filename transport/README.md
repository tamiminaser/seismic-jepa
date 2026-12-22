# Can a 3D elastic propagator use what JEPA learns?

[Decision rules](PROTOCOL.md) · [Test geology](BANK.md) · [All scores](results/summary.json) · [Timing](TIMING.md) · [Literature review](../review/JEPA-Seismic-Review.pdf)

**The pilot found no measurable JEPA advantage.** Adding a Joint Embedding Predictive Architecture (JEPA) feature loss to the same physics-guided model reduced median paired error by 0.0037%, well below the 5% target. The separate, fully learned spatial update still had 83.12% median error. These two experiments answer different questions.

## Run a shot from rest

Use Python 3.12 from the repository root. The circuit requires a C++17 compiler with Apple Dispatch on macOS or OpenMP on Linux. The empirical update runs in Python.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r transfer/requirements.txt
sh transport/build.sh
python transport/operator3d.py --case W1 --model B --out circuit-B.npz
python transport/operator3d.py --case W1 --model D --out circuit-D.npz
python transport/empirical.py --case W1 --radius 2 --out empirical.npz
```

Choose unused output filenames. Substitute `--input shot.npz` for `--case W1` to use a [custom Earth and source](../transfer/CUSTOM.md). The circuit rejects material and time-step combinations outside its rotation limits, even if they pass the reference grid checks. Neither forecast needs a reference run, an observed prefix or per-source fitting.

All outputs contain `u_xyz` ordered by time, depth, y, x and component, with shape `(70,39,48,48,3)`. The circuit also returns `uz` with 140 vertical samples at 96 receivers. For example, compare the vertical displacement in the central section at 0.8 s.

```python
import numpy as np
with np.load("circuit-B.npz") as b, np.load("circuit-D.npz") as d:
    section = np.s_[39, :, 24, :, 2]
    difference = d["u_xyz"][section] - b["u_xyz"][section]
    print(d["volume_time_s"][39], difference.shape)
```

## What propagated the wavefield?

The [empirical update](EMPIRICAL.md) advances 12 coefficients per block, applies learned spatial interactions and decodes only after 70 steps. This solver-free branch uses no JEPA supervision. Extending its axial reach improved all six shots, from 87.00% to 83.12% median error. Parameter count also increased. Six validation runs exceeded the [stability limit](empirical/selection.json). The [reach check](SUPPORT.md) and 0.294% validation [reconstruction error](CODEC.md) show why passing a spatial support or compression test alone cannot establish predictive accuracy.

The [rotation circuit](circuit.cpp) advances three mass-scaled displacement coordinates and six memory channels on a 64 m grid. Two bands of material-dependent rotations transport normal and shear information in four updates per 40 ms. The staggered links and stiffness-dependent angles implement a coarse numerical approximation of elasticity. This branch tests a training objective on a physics-guided integrator.

## Isolating the training objective

Nine training shots and two validation shots supplied [187 full trajectories](probes.py) for a single bounded Gauss–Newton step on 16 shared parameters. Each arm used 2,048 sampled site pairs per shot, the same signed waveform loss and six penalty candidates. Alignment matches normalized increments of decoded motion. [Predictive teachers](TEACHERS.md) trained on two context packets and three future packets, with matched parameter counts and three seeds. Their frozen encoders supply a feature loss during fitting. Each auxiliary loss receives weight 0.5 after normalization by its initial value. This tests feature supervision, leaving end-to-end latent prediction open.

After [freezing the fits](results/frozen.json), we evaluated six synthetic VTI shots in karst, caldera and clinoform models. Each family has an oblique force and a double couple on different realizations. The 32 m elastic reference is a numerical comparator. Geological structure, location, mechanism and frequency varied together.

| Objective or control | 3C volume | After 0.8 s | Receiver line |
| --- | ---: | ---: | ---: |
| Unfitted circuit | 10.574% | 17.113% | 7.862% |
| A · Signed waveforms | 9.679% | 15.423% | 6.859% |
| B · A plus alignment | 9.740% | 15.462% | 6.974% |
| C · A plus JEPA | 9.709% | 15.429% | 6.927% |
| D · B plus JEPA | 9.726% | 15.450% | 7.000% |
| B plus direct-future features | 9.725% | 15.446% | 7.003% |
| B plus POD features | 9.732% | 15.458% | 6.990% |
| B plus random features | 9.730% | 15.455% | 6.990% |
| Waveform-trained reduced solver | 2.584% | 4.027% | 1.772% |

Entries are shot medians of relative L2 error. The primary test computes `100 × (1 − error_D / error_B)` per shot before taking the median. D improved four shots. Enumerating all 27 family bootstrap resamples gave a descriptive 95% interval of −0.0172% to +0.0955%. Two of three seed gains were negative, as was the clinoform family gain. C lost 0.353% against A. Three families provide little support for wider generalization.

On three timed shots D took 0.908 s, B took 0.894 s and the waveform-trained reduced solver took 2.223 s. The circuit traded accuracy for speed. Both B and D execute the same operations.

## Why changing the loss may have little effect

In a [post hoc analysis](attribution.py), we projected each training waveform gradient onto the span of the 16 waveform sensitivities at initialization. We scaled each shot by its initial waveform residual norm. For the stacked sensitivity matrix J, the projector is P = J(JᵀJ)⁻¹Jᵀ. The retained fraction is ‖Pg‖² / ‖g‖² for gradient g.

| Sensitivity perturbation | JEPA fraction retained | JEPA vs direct gradient cosine after projection |
| --- | ---: | ---: |
| +0.20, used for fitting | 0.1263% | 0.99589 |
| −0.05, independent check | 0.1261% | 0.99582 |

The [unprojected cosine](results/projection.json) was 0.8629. A [second calculation](results/sensitivity.json) using 144 additional training rollouts confirms that the accessible changes were almost parallel. This local result depends on the normalization, parameterization and starting point. It cannot establish a general limitation of JEPA.

## Verify and regenerate

```sh
sh transport/check.sh
python transport/verify.py --live
python transport/empirical.py --smoke
```

The first command replays archived evidence without a simulation bank. The others test superposition from source inputs. The live circuit check also inspects its unforced squared state norm, a numerical stability diagnostic distinct from mechanical energy.

For full regeneration use a separate checkout. These scripts replace results and require substantial CPU time and disk space. The first two build the earlier simulation banks. Run the final benchmark on an idle host.

```sh
sh transfer/reproduce.sh
sh wave/reproduce.sh
sh transport/reproduce.sh
```
