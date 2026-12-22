# Milestone 1 · Recurrent JEPA in homogeneous 3D elastic media

[Five-page experimental report](Recurrent-JEPA.pdf) · [Test criteria](PROTOCOL.md) · [Shot definitions](cases.py) · [All scores](results/accuracy.json) · [CPU timings](results/timing.json)

We tested a recurrent model that starts from zero displacement and advances from source samples alone. All four held-out shots at the original location and P-to-S velocity ratio passed the accuracy thresholds. **All four transfer tests failed.** The same pattern occurred with two non-JEPA controls. The strongest result is a fast, accurate reduced model within a narrow family of sources and media.

## Run one shot

Use Python 3.12 in the repository root. Only NumPy is needed for the forecast. The weights and spatial bases are included.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==2.3.5
python recurrent/model.py --case H1 --out h1.npz
python recurrent/model.py --case H1 --model dmd30_17 --out h1_dmd.npz
python recurrent/model.py --case H1 --steps 100 --out longer.npz
```

Choose a new output path each time. Use `jepa30_17` (default), `direct30_17` or `dmd30_17`. The learned objectives also have seeds 43 and 83. The first two commands create 70 snapshots at 40 ms intervals and 140 vertical receiver samples at 20 ms intervals. The third continues the state to +3.2 seconds. Treat that extra interval as an extrapolation test.

```python
import numpy as np
with np.load("h1.npz") as s:
    print(s["u_xyz"].shape)    # (70, 39, 48, 48, 3) in time, depth, y, x, component order
    print(s["uz"].shape)       # (140, 96) in time, receiver order
    print(s["volume_time_s"][39])  # 0.80 s relative to the source peak
```

For a custom case, use the [six-array input convention](../transfer/CUSTOM.md). This experiment accepts a single material ID, a solid isotropic rock, a nonzero force and zero moment. Here is an input with a new direction and peak frequency.

```sh
python - <<'PY'
import numpy as np
np.savez("force.npz", ids=np.zeros((80,96,96),np.uint8),
         materials=np.tile([3000.,1700.,2300.,0.,0.,0.],(10,1)),
         xyz_m=[1536,1536,960], hz=1.83, f=[0.,0.8,0.6], M=np.zeros((3,3)))
PY
python recurrent/model.py --input force.npz --out prediction.npz
```

Use the training source site (1,536, 1,536, 960 m) and Vp/Vs = 3,000/1,700 for interpolation. Changing the site translates the decoder. For incompatible speed ratios the model uses Vs alone and prints a warning. Both options are deliberately limited stress tests. The new model has no independent P-speed conditioning.

## What we measured

All scores use relative L2 error against the signed finite-difference (FD) output with no fitted lag or amplitude. The primary volume includes all three components at 89,856 spatial sites. Late scores cover (0.8, 2.0] s. The gather is vertical displacement along x at y = 1,536 m and depth 160 m. The [FD reference](REFERENCE.md) uses 32 m cells, 2.5 ms steps, a free surface and outgoing conditions on the four sides and base.

| H1–H4 | Volume | Late volume | Receiver line | Median wall time |
| --- | ---: | ---: | ---: | ---: |
| JEPA | 0.157% | 0.158% | 0.097% | 15.77 ms |
| Direct waveform loss | 0.076% | 0.092% | 0.058% | 15.76 ms |
| Dynamic mode decomposition with control | 0.054% | 0.064% | 0.044% | 15.77 ms |
| Homogeneous FD | Reference | Reference | Reference | 9.82 s |

The 3%, 5% and 3% thresholds apply per shot after averaging errors across three initializations. The table takes the median of the four shot means. DMD with control (DMDc) is deterministic. H1 and H2 share the original wave speeds. H3 and H4 scale both speeds by 0.90 and 1.05. Densities, force directions and Ricker peaks are held out. All directions are combinations of the three training axes. These tests measure interpolation, source superposition and a prescribed similarity transformation. They do not test independent changes of both velocities.

The [homogeneous FD implementation](UNIFORM.md) uses the same discrete equations as the general solver. The largest relative disagreement on any timed line or volume was below 0.001%. All four trials included in-memory sampling. Each FD run used a fresh executable and the native clock. Each reduced model used the median of 12 warm calls per shot with seed 17. The median of paired FD-to-JEPA time ratios was **632×** on one Apple silicon CPU host. The ratio of separately reported time medians differs slightly. Model loading, file export and training are excluded. Timing on four shots is hardware-specific.

This comparison favors reuse. The spatial bases occupy about 58 MB on disk and require six offline FD shots, and the model also requires fitting. A conventional reduced method reuses the same bases and achieves essentially the same speed with lower errors. These timings do not show a JEPA-specific speedup or a benefit for a new survey requiring retraining.

### Did the reference grid matter?

On H1, halving the 2.5 ms time step at 32 m changed the FD volume by 0.0280%. With both the spacing and time step halved, the standard 32 m FD solution differed from the 16 m solution by **0.7743%**. The JEPA forecasts differed from that same finer reference by **0.7804%** on average. The two solutions therefore agree closely in this limited comparison. A [single refinement](results/sensitivity.json) cannot establish continuum accuracy or convergence across the full test set.

## What did not transfer

| JEPA test | Volume error | Late volume error | Receiver line error |
| --- | ---: | ---: | ---: |
| O1 · Horizontal source shift | 12.56% | 21.61% | 7.32% |
| O2 · Horizontal and depth shift | 56.81% | 89.93% | 64.66% |
| R1 · Changed P speed | 7.67% | 9.17% | 8.30% |
| R2 · Changed S speed | 9.98% | 11.92% | 10.25% |
| All eight tests, median | 3.93% | 4.73% | 3.72% |

Continuing H1 through 3.2 s yielded **43.79%** mean volume error over the extra 1.2 s alone. The extra interval had 12% of the original reference norm. The spectral radius was below one for every transition matrix, and each rollout stayed bounded through 1,000 steps. Numerical stability does not establish waveform fidelity.

The [decoder diagnostic](results/diagnostics.json) fits the best possible coefficients to each known reference frame. Even with this information, seed 17 has a minimum error of 12.04% on O1, 45.13% on O2 and 40.70% on the H1 extension. This retrospective fit never enters inference. A future propagator needs spatial features that adapt to the source, boundaries and separate P and S speeds. Improving the recurrent update alone cannot get this decoder below the target.

## How JEPA enters the calculation

1. [Basis construction](basis.py) stacks three axial 3D force responses into each snapshot. At two frequencies (1.4 and 2.2 Hz) this yields 140 snapshots. Each includes two samples per receiver weighted by six before compression. POD supplies 36 shared features. Spatial modes are stored in float16 and loaded as float32.
2. [Training](fit.py) learns a 36-to-30 orthonormal encoder. A moving-average teacher encodes future target snapshots without gradients. Its weights move 15% toward the online encoder after each step. A differentiable ridge fit estimates a dense state transition and a force projection. Gradients flow through this fit into the encoder.
3. The objective combines prediction from rest, multi-step prediction across 1, 4, 12 and 24 steps, and an instantaneous reconstruction penalty. The direct model uses the same encoder initialization and predicts the projected waveform with a tied decoder. DMDc uses the leading 30 fixed POD features and the same one-step ridge fit. Linear, orthogonal embeddings make these close competitors.
4. [Inference](model.py) advances a 30-number row vector by `z_next = z @ A + pulse @ B`. The four pulse inputs sample the current 40 ms interval. The recurrent update is causal and contains no solver, reference prefix, teacher or decoded feedback. The decoder combines spatial bases by force orientation. For a common speed factor c = Vs/1,700 we evaluate the canonical model at frequency f/c, time ct and amplitude factor 2,300/(density × c²). This known scaling rule is an inductive bias. Time interpolation for scaled outputs uses nearby latent states on both sides. The offline readout has lookahead.
5. On O1 and O2 the decoder uses translated coordinates with constant extension beyond the training footprint. The shifted line is reconstructed from the volume. This approximation also moves the surface response and cannot model the change in free-surface geometry correctly.

## Verify and reproduce

```sh
python -m pip install -r transfer/requirements.txt
sh recurrent/check.sh
python recurrent/report.py
```

The checks recompute error summaries from compact evidence, validate timing arithmetic, verify hashes, compare serial and parallel recurrences, and test H3 with only NumPy, the inference module, spatial bases and three learned matrices. The [P/S diagnostics](arrivals.md) measure divergence and curl independently. Full recomputation of residuals, wave-mode errors and projection bounds requires the FD volumes.

Run `sh recurrent/reproduce.sh` in a **disposable clone** to regenerate the references, retrain, score and time the models and rebuild the report. This replaces tracked results. The script requires a C++17 toolchain, Apple Accelerate or OpenMP and OpenBLAS, and several GB of free space. Use `--existing` only with the complete raw bank including the continuation, half-step and 16 m refinement. Floating-point reductions can change the learned basis on other hosts.
