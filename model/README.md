# What the graph learns

[Article](../Seismic-JEPA.pdf) · [Inference](graph.py) · [Fit procedure](train.py) · [Training roster](weights/training.json)

The deployed recurrent graph is a conditional linear system with fixed straight-path travel-time features. The coefficients are learned from finite-difference displacement. No solver, observed waveform, precomputed response to a new shot or test-time fit enters a prediction. The source acts on every block throughout the forecast. This is a hybrid with physical input features and latent state evolution.

## A single time step

1. Form phase-speed proxies for quasi-P, quasi-SV and SH polarization. Average slowness over 16 points on each of two paths to eight sublocations within every block. One path comes from a mirrored source. Apply approximate spreading, finite source width, a Ricker or derivative-like pulse and force or moment projection. This produces 144 known numbers per block and time. Mirror paths do not solve the free-surface conversion problem.
2. Read two 48-dimensional states per block. For each incoming face, transform the neighbor's previous state through one of six learned 48 × 12 matrices. Boundaries use zero messages. No periodic links exist. Concatenate 72 messages, their 72 products with signed rock contrasts, and 72 products of the local rock vector with the first 12 state coordinates.
3. Form the next state using the shared 456 × 48 matrix. Neither measured nor reconstructed displacement is fed back. Repeat 70 times at 40 ms, starting with zeros. A decoded field can be requested after the recurrence.
4. Multiply codes by 5 and decode through the transpose of the 192 × 48 basis. Remove the duplicate depth plane. For the receiver line, use the current and previous unscaled code along a shallow row, with a separate 96 × 16 linear map.

The six rock properties have fixed centers (3300, 1750, 2350, 0.09, 0.04, 0.08) and scales (1000, 650, 350, 0.10, 0.06, 0.08). The first three use SI units. Average each standardized property over an 8 × 8 × 8 tile of the material grid. Tile boundaries are index aligned from the model origin. Output samples begin at depth 64 m, so material and output tile centers have a small depth offset. Local features clip to ±1.5. Edge contrasts use a clipped difference of 0.65 times standardized vertical P speed plus 0.35 times standardized density. The model never computes a physical reflection coefficient.

## Stored coefficients and state

| Array or state | Shape | Scalars |
| --- | --- | ---: |
| Directional encoders | 6 × 48 × 12 | 3,456 |
| Transition | 456 × 48 | 21,888 |
| Local projection | 192 × 48 | 9,216 |
| Line readout | 96 × 16 | 1,536 |
| Total fitted entries | One deployed fit | 36,096 |
| Single latent frame | 10 × 12 × 12 × 48 | 69,120 |
| Recurrent history | Two frames | 138,240 |
| Sampled field | 39 × 48 × 48 × 3 | 269,568 |

The fixed scalar 5 is stored separately. Orthonormal bases have fewer independent degrees of freedom than entries. A forecast also allocates the source features, code history, messages, decoder work and output arrays. State counts alone do not measure peak memory or speed. There are 7,872 directed edges at 40 ms cadence. The edge encoders depend on direction. The same coefficients are reused in every region.

## The JEPA part

Each training example contains one sender now and a neighboring receiver 40, 80 and 160 ms later. Only the sender is input to this auxiliary predictor. A linear teacher encodes each withheld future. The rank-12 sender subspace maximizes total squared cross-covariance with these learned targets after regularized whitening. A Procrustes alignment and a moving average update the teacher over eight solves. The teacher remains fixed during each solve. The method is a linear adaptation of joint embedding prediction with connections to reduced-rank regression, followed by supervised one-step operator inference. Its decoder and transition are learned from simulated displacement. The teacher is absent at deployment.

Direct training uses all future coefficients as targets. Frozen training keeps the original teacher. Both transmit the same 12 coordinates per face as the adaptive teacher. The isolated arm refits with no communication. Two seed-17 interventions turn off messages or the two rock interactions after training. The second intervention still sees the geology along the source paths.

## How often does one shot enter training?

The primary model uses 21 low-frequency VTI shots from 18 distinct grids. We limited that set to control simulation cost. One shot supplies a time series of 3D fields. Many local examples can come from that single realization.

| Stage | Draws per fit | Reuse |
| --- | ---: | --- |
| JEPA message learning | 360,000 | 60,000 draws for each of six directions. Each draw has three future targets. Eight solves reuse the same statistics per direction. |
| Recurrent transition | 157,500 | Each shot supplies 7,500 block and time pairs sampled with replacement for one pooled ridge fit. |

The [per-shot counts](training-exposure.csv) reconstruct the sampling schedule from [train.py](train.py) and the [saved roster](weights/training.json) using the pinned NumPy version. For each direction d from 0 through 5, use the first 60,000 uniform integer draws over the roster from a new default generator seeded with seed + 19d. Sum counts across directions. Across seeds 17, 43 and 83 the per-shot totals range from 16,833 to 17,452. These are correlated draws and may repeat. The eight solves are teacher updates on fixed statistics, so they cannot be interpreted as eight epochs of end-to-end waveform training.

The study did not vary the number of training grids or teacher iterations systematically. How additional training affects transfer remains an [open question](../RESEARCH.md#testing-bandwidth-and-training-scale).

## Limits on inference

Sparsely sampled paths cannot model all ray bending, scattering and conversion. One-step fitting uses accurate previous states and has no stability guarantee for longer rollouts. Block averaging can lose the position of an interface. A direct arrival may be generated by the prescribed features even if spatial messages carry almost no reflected signal. The [geological interventions](../reflections/README.md) test precisely that failure.
