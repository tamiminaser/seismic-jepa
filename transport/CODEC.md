# Can a compact spatial code recover the displacement?

The [previous rank bound](../wave/results/tokens/projection.json) applies to independent linear readouts on disjoint blocks. This test relaxes that assumption. It encodes an already known three-component displacement field and immediately decodes it, one frame at a time. These numbers measure reconstruction alone. A propagator must still learn the coordinates from the geology and the source.

## Result

At 12 channels per block, interpolation across neighboring blocks sharply reduces the error. The lifting transform has fixed coefficients, with no learned features. In this comparison it recovered each historical Z shot with less than 0.83% volume error.

| Spatial readout | Training T and D | Validation V | Historical Z |
| --- | ---: | ---: | ---: |
| Disjoint POD, 10 channels | 6.205% | 5.888% | 7.588% |
| Disjoint POD, 12 channels | 3.085% | 3.310% | 3.565% |
| Disjoint Haar, 12 channels | 3.495% | 3.569% | 3.747% |
| Compact lifting, 12 channels | 0.305% | 0.294% | 0.678% |
| Orthogonal overlapping filters, 12 channels | 0.249% | 0.235% | 0.586% |
| Orthogonal overlap then POD, 12 channels | 0.249% | 0.236% | 0.586% |

The metric is the median across shots of the Euclidean norm of the reconstruction error divided by the norm of all 70 × 39 × 48 × 48 displacement vectors. Each shot has its own denominator. The nine T/D, two V and six Z cases are all development or retrospective evidence. We explored filter orders on these data. The W set is excluded from this compression study. [Raw scores](codec/scores.json) include individual shots, POD rank sweeps, and late-window and individual-component errors for the three fixed 12-channel transforms.

## Transform

For each spatial axis, pair the samples and compute their orthonormal sum and difference. A final unpaired depth sample is retained with unit weight. Let A denote the matrix of sum rows and D the matrix of difference rows. Write a = A x and d = D x.

1. Interpolate a quartic polynomial from the five nearest pair sums, using one-sided neighborhoods at the boundaries. Account for the unit-weight singleton where present.
2. Predict each within-pair difference from that polynomial. The matrix P maps pair sums to predicted differences. Lifting stores a and the detail h = d − P a. Inversion first recovers d = h + P a. Each analysis or synthesis row uses at most five nearby pairs. The coarse averages survive even when details are dropped.
3. Apply the transform along depth, y and x. On a complete block retain the coarse band and the three bands with detail along one axis, with three displacement components each. Set the mixed-detail bands to zero. The final unpaired plane has no depth detail, so its last three slots are zero.
4. The **Haar control** sets P to zero. The **orthogonal variant** symmetrically normalizes the rows of D − P A and its orthogonal complement A + Pᵀ D separately. It uses the transpose for synthesis. The inverse square roots introduce nonlocal tails. The [empirical forecast](EMPIRICAL.md) uses compact lifting for finite spatial support.

In both POD comparisons the basis consists of the leading eigenvectors of uncentered training Gram matrices, with a separate basis for the final plane. The operator learning step sees only T1–T6 and D1–D3. The overlap-plus-POD test first changes coordinates using the full orthogonal transform. The residual sum of squares is the trace of the Gram matrix projected onto the discarded directions. The implementation checks that the orthogonal fixed readout has the same residual energy whether measured on decoded volumes or in coefficient space. The lifting transform is invertible at full rank but lacks the orthogonal energy identity. Its reported errors use actual round trips.

One frame has 269,568 raw displacement scalars versus 138,240 allocated latent slots, a 1.95× storage reduction including unused boundary slots. Two-frame history, temporary arrays, geometry caches and the receiver line are outside this count. No inference acceleration follows from the storage ratio alone.

## Use and verify

Run from the repository root with NumPy. The codec accepts a single frame or any number of leading dimensions with trailing axes in depth, y, x, component order.

```python
import numpy as np
from transport.codec import encode, decode

x = np.zeros((39, 48, 48, 3), dtype=np.float32)
z = encode(x, kind="lift", rank=12)
assert z.shape == (20, 24, 24, 12)
recovered = decode(z, kind="lift")
```

```sh
python transport/codec.py
```

The default command checks the construction, superposition, temporal isolation, full-rank round trip, orthogonal variants and archived errors using [compact statistics](codec/energies.npz). It requires no reference bank. Regeneration with `VECLIB_MAXIMUM_THREADS=1 python transport/codec.py --measure` overwrites the statistics and scores using the pre-existing T, D, V and Z reference volumes in `.runs/transfer`.
