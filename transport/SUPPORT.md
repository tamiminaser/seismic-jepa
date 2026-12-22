# Can a perturbation reach a receiver in time?

[Check the results](support.py) · [Summary](support/summary.json) · [All 240 rays](support/directions.csv) · [Original design review](../review/README.md)

A controlled state intervention exposes a hard limitation of the previous token model. In a homogeneous material, the analytic horizontal P pulse reaches two samples with amplitudes 0.945 and 0.994 at 200 ms. The [old JEPA update](../wave/tokens.py) gives exactly zero at both. Its graph has no path to the destination in time. Two sequential exchanges per 40 ms remove this particular restriction on all sampled rays. The tests do not establish the accuracy of a two-exchange model.

## What was measured

All tests use 128 m between token centers, a 40 ms output interval, and the actual 20 × 24 × 24 lattice with 26 immediate neighbors. The graph is clamped at its edges. Computation of homogeneous wave speeds uses the ten original [material rows](../scale/src/earth.py). The checks use no simulated wavefields or new test geology.

| Sequential exchanges per frame | Maximum axial reach | First possible response eight blocks away | Late qP | Late qSV | Late SH |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3.2 km/s | 320 ms | 14/80 | 0/80 | 0/80 |
| 2 | 6.4 km/s | 160 ms | 0/80 | 0/80 | 0/80 |
| 3 | 9.6 km/s | 120 ms | 0/80 | 0/80 | 0/80 |

**Support check.** Launch both signs of a point perturbation and apply one shared 27-entry averaging kernel, including the center. Every weight is positive. Every reachable token receives some signal without cancellation in that channel. Repeat the same kernel one, two or three times **in sequence** within each frame. Check every frame until the whole grid is reached. The first frame with a nonzero response at offset `(i,j,k)` equals

```text
ceil(max(abs(i), abs(j), abs(k)) / exchanges_per_frame)
```

Each exchange advances at most one site on each axis. Moving one step towards the target in each remaining coordinate attains the bound. The three schedules share 27 fixed coefficients and have different operation counts. This averaging test measures the earliest possible dependency. Its amplitudes are arbitrary. Edge weights, cancellation or a slower wave in a learned model can delay an actual arrival.

**Travel-time check.** For each rock and each wave branch, evaluate the density-normalized Christoffel matrix for a VTI medium with vertical symmetry axis. For phase-normal angle θ from vertical, let s = sin θ and c = cos θ. The qP and qSV squared phase speeds are the larger and smaller eigenvalues of the radial/vertical matrix with diagonal entries a11 s² + a44 c² and a44 s² + a33 c², and off-diagonal entry (a13 + a44) sc. Here aij denotes Cij divided by density. The SH squared speed is a66 s² + a44 c². These are the same stiffness conventions as [the reference generator](../transfer/src/cases3d.py).

With phase speed v and its angular derivative v′, group velocity has radial and depth components (v s + v′ c, v c − v′ s). Invert its direction for each ray. The test checks monotonicity on a 16,385-point angular grid and stops if the sampled map admits multiple branches. It also checks the analytic group components against numerical derivatives of angular frequency using a separate eigensolver to within 0.0001 m/s, and verifies the isotropic salt limit.

The eight offsets are (8,0,0), (0,0,8), (8,8,0), (8,0,8), (8,8,8), (8,0,6), (6,0,8) and (8,4,4), in (x,y,z) blocks. Ray time equals physical distance divided by group speed. A dependency is late if its earliest response frame exceeds the first sample at or after that time. In the fast basal unit, the horizontal qP path over 1,024 m takes 196.885 ms. The first physical sample is frame 5. The graph first touches the receiver at frame 8, 4 or 3. Reaching a receiver early permits the model to delay a wave. Whether it does so correctly requires a forecasting test.

The 80 cases per branch are deterministic, equally weighted probes of timing. They do not estimate the fraction of energy, sources or model cells affected in real geology. qP, qSV and SH denote quasi-compressional, quasi-vertical shear and horizontal shear waves. The two shear branches coincide on the symmetry axis.

## Exact signed pulse and the frozen predictor

A second test eliminates any need to approximate the arrival time by a ray. Use a plane displacement with only an x component in the fast basal unit, with the x origin midway between the central block’s two samples. The exact right-traveling full-space solution is

```text
u_x(x,t) = ± f(x − v t)
v = Vp0 sqrt(1 + 2 epsilon) = 5,201.0 m/s
f(r) = cos²(pi r / 640 m) for |r| < 320 m, and zero outside.
```

For horizontal longitudinal motion the homogeneous equation reduces to the one-dimensional wave equation with speed v. The pulse is compact along x and constant across y and z. Encode its exact sampled histories at −40 and 0 ms using the archived JEPA checkpoint. Advance the original NumPy update freely with zero input and read the original block decoder. The receiver is centered at x = 1,024 m. The closest initially occupied column is six blocks away.

| x from origin | Exact positive at 200 ms | Exact negative at 200 ms | Frozen positive | Frozen negative |
| ---: | ---: | ---: | ---: | ---: |
| 992 m | 0.945057 | −0.945057 | 0 | 0 |
| 1,056 m | 0.993997 | −0.993997 | 0 | 0 |

The frozen destination token first changes at 240 ms. Its state was zero at all earlier steps, regardless of sign. This is an interior test of sampled histories with a compact pulse. The infinite-medium analytical comparison excludes reflections. The old predictor uses two prescribed nonzero frames here only as a diagnostic. The benchmark instead starts from rest with a smoothed three-dimensional load whose tails can extend beyond a single block. This experiment cannot assign a fraction of the historical volume error to inadequate reach or distinguish learning objectives.

## Reproduce

From the repository root with NumPy installed, run

```sh
python transport/support.py
```

The default checks all calculations and compares them with the compact archive. Add `--write` to regenerate that archive. The script checks this specific graph, including its block spacing and number of exchanges. For a new architecture, account for every dependency in the encoder, propagator and decoder before applying the same bound.
