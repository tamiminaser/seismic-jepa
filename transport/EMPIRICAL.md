# Empirical propagation with longer spatial connections

This comparison asks whether a compact overlapping readout and a wider spatial dependency are enough for a simple learned transition. It keeps source amplitude linear, conditions on the Earth, and starts every forecast from rest. All recurrent variables live on a 20 × 24 × 24 grid with 12 channels per block. The only decoding happens after 70 updates. The experiment uses no physical solve, source-specific fit or wavefield prefix at inference. It is a non-JEPA baseline.

## Design

Both updates use the [compact spatial lifting transform](CODEC.md) with 12 coefficients. The fixed input map applies it to the known three-component spatial load. The [original source adapter](../wave/tokens.py) supplies a prescribed Ricker pulse, rock properties and the top-plane flag.

| Transition | Shared inputs | Additional inputs | Fitted coefficients | Selected penalty | V1 | V2 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Radius 1 | 43 vectors | None | 6,192 | 0.01 | 75.71% | 77.83% |
| Radius 2 | 43 vectors | Six axial vectors | 7,056 | 0.03 | 74.45% | 79.74% |

Each input vector has 12 entries. The shared inputs consist of the current and previous codes, the 26 immediate neighbors, eight copies gated by local P speed, six copies gated by other material properties or the surface indicator, and one encoded load vector at the prescribed time. The second variant also reads the current state two blocks away in both directions on each axis. One fitted matrix maps these features directly to the next code.

The two variants reach at most 3.2 and 6.4 km/s respectively **along a latent axis**. The extension uses direct connections, with no second sequential exchange. Six axial taps do not provide every offset in a two-block cube. The encoder and decoder have additional fixed spatial support. Neighbor lookup clamps at the edges and the empirical transition learns from examples of free-surface and outgoing behavior. It has no hard boundary guarantees. The model with greater reach also has 864 extra coefficients. Any measured benefit could combine reach and capacity.

## Estimation and evidence

We fit one-step transitions to encoded reference states. We drew 12,000 uniform and 2,000 source-region examples per training shot with the earlier sampling scheme. Nine T/D shots give 126,000 examples. Both variants use the same examples, context rescaling and ridge grid. Each variant chooses the penalty minimizing mean full-volume relative L2 on free V1 and V2 rollouts with its predicted states fed back. A validation score of 100000 flags divergence. The mean validation errors are 76.77% and 77.10%. Despite accurate static reconstruction, the learned evolution already exhibits substantial errors on validation.

[Selection history](empirical/selection.json) and [training statistics and weights](empirical/fit.npz) are separate from [evaluation scores](empirical/scores.json) and [compact evidence](empirical/observations.npz). Both models were frozen before the six W comparisons. The latter archive records reference, prediction and residual squared energies by time and component, representative vertical slices, internal times and each frozen matrix digest. A positive paired reduction favors radius 2. Concurrent development jobs may affect the internal times. The empirical models have no receiver head. These comparisons cannot certify a receiver or throughput advantage.

## Standalone forecast

Use a fresh output path from the repository root. The [custom input contract](../transfer/CUSTOM.md) is shared with the other branches.

```sh
python transport/empirical.py --case V1 --radius 1 --out one.npz
python transport/empirical.py --case V1 --radius 2 --out two.npz
python transport/empirical.py --input shot.npz --radius 2 --out forecast.npz
```

The output contains `u_xyz` with shape (70, 39, 48, 48, 3), physical coordinates, sample times and metadata.

```sh
python transport/empirical.py
python transport/empirical.py --smoke
```

The first command verifies the saved statistics and choices without a simulation bank. The second checks direct superposition on a development Earth using only the model and source inputs. Relative errors were 3.38 × 10⁻⁶ and 3.23 × 10⁻⁶ on the development machine. To regenerate, build the T/D/V and W reference banks and run `python transport/empirical.py --train` followed by `python transport/empirical.py --evaluate` in a separate checkout. Those commands overwrite the fitted weights and measured evidence.
