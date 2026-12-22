"""Linear spatial analysis/readout diagnostic for 3-component elastic waves.

No temporal filtering, simulator or reference data in encode() or decode().
The command line replays compact statistics by default. Use --measure to
regenerate them from the T, D, V and historical Z simulation bank.
"""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).with_name('codec')
GROUPS = {
    'train': [f'T{i}' for i in range(1, 7)] + ['D1', 'D2', 'D3'],
    'validation': ['V1', 'V2'],
    'retrospective': [f'Z{i}' for i in range(1, 7)],
}
KEYS = sum(GROUPS.values(), [])
SHAPE = (70, 39, 48, 48, 3)
GRID = (20, 24, 24)
# Detail bands in (depth, y, x) order. A 1 denotes a residual.
BANDS = ((0, 0, 0), (0, 0, 1), (0, 1, 0), (1, 0, 0),
         (0, 1, 1), (1, 0, 1), (1, 1, 0), (1, 1, 1))
FIXED = ('haar', 'lift', 'ortho')
WIDTHS = (3, 12, 21, 24)
POD_WIDTHS = (3, 10, 12, 15, 16, 18, 20, 21, 24)


def polar(a):
    """Return (a a^T)^(-1/2) a for a full-row-rank matrix."""
    val, vec = np.linalg.eigh(a @ a.T)
    assert val.min() > 1.e-12
    return (vec * val**-.5) @ (vec.T @ a)


@lru_cache(maxsize=16)
def filters(n, kind):
    """Analysis and synthesis matrices. Edges are one-sided, never periodic."""
    if kind not in FIXED:
        raise ValueError(f'Choose one of {FIXED}.')
    eye = np.eye(n)
    m = n // 2
    # An unpaired final sample enters the low channel with unit weight.
    avg = eye[::2].copy()
    avg[:m] = (avg[:m] + eye[1::2]) / np.sqrt(2.)
    diff = (eye[1::2] - eye[:2*m:2]) / np.sqrt(2.)
    p = np.zeros((m, n-m))
    if kind != 'haar':
        # Fit one quartic polynomial to five averages. Predict the difference
        # of the two samples of the central pair from this interpolant.
        for i in range(m):
            ix = np.arange(5) + np.clip(i-2, 0, n-m-5)
            t = (np.arange(n) - 2*i - .5) / 5
            poly = np.vander(t, N=5, increasing=True)
            p[i, ix] = np.linalg.solve((avg[ix] @ poly).T, diff[i] @ poly)
    high = diff - p @ avg
    analysis = np.empty_like(eye)
    if kind == 'ortho':
        # Complement the detail rows, then normalize each family separately.
        analysis[::2] = polar(avg + p.T @ diff)
        analysis[1::2] = polar(high)
        synthesis = analysis.T
    else:
        analysis[::2] = avg
        analysis[1::2] = high
        # Recover the detail by adding P times the coarse inputs.
        synthesis = np.empty_like(eye)
        synthesis[:, ::2] = avg.T + diff.T @ p
        synthesis[:, 1::2] = diff.T
    return analysis, synthesis


def transform(v, kind, inverse=False):
    """Apply a separable transform. Each matrix acts on a spatial axis only."""
    for axis in (-4, -3, -2):
        n = v.shape[axis]
        kernel = filters(n, kind)[int(inverse)].astype(v.dtype, copy=False)
        u = np.moveaxis(v, axis, -1)
        v = np.moveaxis((u.reshape(-1, n) @ kernel.T).reshape(u.shape), -1, axis)
    return v


def _check(v, dims):
    if v.shape[-4:] != dims or v.dtype not in (np.float32, np.float64):
        raise ValueError(f'Expected float32 or float64 with shape (..., {dims}).')


def band_view(v, z, y, x):
    """Interleaved bands with 20 coarse planes and 19 depth-detail planes."""
    return v[..., z::2, y::2, x::2, :]


def encode(x, kind='lift', rank=12):
    """Input (..., 39, 48, 48, 3). Output (..., 20, 24, 24, rank)."""
    x = np.asarray(x)
    _check(x, SHAPE[1:])
    if rank not in WIDTHS:
        raise ValueError(f'Select complete subband groups {WIDTHS}.')
    v = transform(x, kind)
    result = np.zeros((*x.shape[:-4], *GRID, rank), dtype=x.dtype)
    for j, (z, y, w) in enumerate(BANDS[:rank//3]):
        result[..., :20-z, :, :, 3*j:3*j+3] = band_view(v, z, y, w)
    return result


def decode(z, kind='lift'):
    """Recover (..., 39, 48, 48, 3), using zero for missing detail bands."""
    z = np.asarray(z)
    if z.ndim < 4 or z.shape[-1] not in WIDTHS:
        raise ValueError(f'Select complete subband groups {WIDTHS}.')
    rank = z.shape[-1]
    _check(z, (*GRID, rank))
    v = np.zeros((*z.shape[:-4], *SHAPE[1:]), dtype=z.dtype)
    for j, (d, y, x) in enumerate(BANDS[:rank//3]):
        band_view(v, d, y, x)[...] = z[..., :20-d, :, :, 3*j:3*j+3]
    return np.ascontiguousarray(transform(v, kind, inverse=True))


def checks():
    """Construction, round trip and superposition tests without any wavefields."""
    rng = np.random.default_rng(3086)
    x, y = rng.normal(size=(2, *SHAPE[1:]))
    for kind in FIXED:
        for n in (39, 48):
            a, s = filters(n, kind)
            np.testing.assert_allclose(s @ a, np.eye(n), atol=1.e-12)
            if kind != 'lift':
                np.testing.assert_allclose(a @ a.T, np.eye(n), atol=1.e-12)
            else:
                assert np.max((abs(a) > 0).sum(axis=1)) <= 10
            if kind != 'haar':
                poly = np.vander(np.linspace(-1., 1., n), 5, increasing=True)
                np.testing.assert_allclose(a[1::2] @ poly, 0, atol=2.e-12)
        a, b = encode(x, kind), encode(y, kind)
        np.testing.assert_allclose(encode(2*x-.5*y, kind), 2*a-.5*b, atol=1.e-12)
        u, v = decode(a, kind), decode(b, kind)
        np.testing.assert_allclose(decode(2*a-.5*b, kind), 2*u-.5*v, atol=1.e-12)
        np.testing.assert_allclose(encode(u, kind), a, atol=1.e-12)
        np.testing.assert_allclose(decode(encode(x, kind, 24), kind), x, atol=1.e-12)
        if kind != 'lift':
            np.testing.assert_allclose(np.vdot(u, x-u), 0, atol=1.e-8)
            np.testing.assert_allclose(np.vdot(u, u), np.vdot(a, a), rtol=1.e-12)
        # Each time step is independent. Also exercise the inference dtype.
        z = np.stack((x, np.zeros_like(x))).astype('f')
        rec = decode(encode(z, kind, 24), kind)
        np.testing.assert_allclose(rec, z, atol=1.e-5)
        assert not rec[1].any()
    print('Verified spatial filters, round trip, linearity, time isolation and orthogonal variants.')


def load(key):
    if key not in KEYS:
        raise ValueError('This compression check only covers development and historical cases.')
    return np.memmap(ROOT/'.runs/transfer'/key/'fine.vol', dtype='<f4', mode='r', shape=SHAPE)


def chunks(x):
    """Complete blocks and unpadded last plane, in z/y/x/component order."""
    r = x[:, :38].reshape(-1, 19, 2, 24, 2, 24, 2, 3)
    b = x[:, 38].reshape(-1, 24, 2, 24, 2, 3)
    return (r.transpose(0, 1, 3, 5, 2, 4, 6, 7).reshape(-1, 24),
            b.transpose(0, 1, 3, 2, 4, 5).reshape(-1, 12))


def energies(x, y):
    """Reference, prediction and residual energy at each time and component."""
    ref, pred = x.astype(float), y.astype(float)
    return np.stack([np.einsum('tzyxc,tzyxc->tc', a, a)
                     for a in (ref, pred, ref-pred)])


def measure():
    """Keep small matrices and energy vectors in place of full wavefields."""
    archive = {}
    for key in KEYS:
        x = load(key)
        for name in ['pod', 'opod']:
            grams = [np.zeros((k, k)) for k in (24, 12)]
            for part in np.array_split(x, 7):
                v = part if name == 'pod' else transform(part.astype(float), 'ortho')
                for g, chunk in zip(grams, chunks(v)):
                    p = chunk.astype(float, copy=False)
                    g += p.T @ p
            for i, g in enumerate(grams):
                archive[f'{key}_{name}_{i}'] = g
        for kind in FIXED:
            e = []
            for part in np.array_split(x, 7):
                pred = decode(encode(part, kind, rank=12), kind)
                e.append(energies(part, pred))
            archive[f'{key}_{kind}'] = np.concatenate(e, axis=1)
        print('Measured', key, flush=True)
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/'energies.npz', **archive)


def norm_error(a):
    return float(np.sqrt(a[2].sum() / a[0].sum()))


def summarize():
    with np.load(OUT/'energies.npz') as ar:
        g = dict(ar)
    # Separate bases for interior blocks and the last (unpaired) depth.
    bases = {}
    for name in ('pod', 'opod'):
        for j in range(2):
            train = sum(g[f'{k}_{name}_{j}'] for k in GROUPS['train'])
            d = np.linalg.eigh(train)[1][:, ::-1]
            np.testing.assert_allclose(d.T @ d, np.eye(len(d)), atol=1.e-12)
            bases[name, j] = d
    results = {}
    for group, keys in GROUPS.items():
        rows = {}
        for k in keys:
            ref = g[k+'_lift'][0]
            row = {}
            for m in FIXED:
                e = g[f'{k}_{m}']
                assert e.shape == (3, 70, 3)
                np.testing.assert_array_equal(ref, e[0])
                row[m+'_12'] = norm_error(e)
                row[m+'_12_late'] = norm_error(e[:, 40:])
                for c, direction in enumerate('xyz'):
                    row[m+'_12_u'+direction] = norm_error(e[:, :, c])
            for name in ('pod', 'opod'):
                mats = [g[f'{k}_{name}_{j}'] for j in range(2)]
                total = sum(np.trace(a) for a in mats)
                np.testing.assert_allclose(total, ref.sum(), rtol=1.e-11)
                for r in POD_WIDTHS:
                    miss = 0.
                    for j, a in enumerate(mats):
                        tail = bases[name, j][:, r:]
                        miss += np.trace(tail.T @ a @ tail)
                    row[f'{name}_{r}'] = float(np.sqrt(miss/total))
                # Analytical check of the fixed 12 orthonormal coefficients,
                # including the last plane with only nine active channels.
                if name == 'opod':
                    miss = sum(np.diag(a)[np.repeat(np.array(
                        [bin(i).count('1') >= 2 for i in range(len(a)//3)]), 3)].sum()
                               for a in mats)
                    np.testing.assert_allclose(np.sqrt(miss/total), row['ortho_12'],
                                               rtol=5.e-5, atol=1.e-8)
            rows[k] = row
        medians = {name: float(np.median([rows[k][name] for k in keys]))
                   for name in rows[keys[0]]}
        results[group] = dict(rows=rows, medians=medians)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--measure', action='store_true', help='Regenerate archives from local simulations')
    args = parser.parse_args()
    checks()
    if args.measure:
        measure()
    scores = summarize()
    dest = OUT/'scores.json'
    if args.measure:
        dest.write_text(json.dumps(scores, indent=2, allow_nan=False)+'\n')
    saved = json.loads(dest.read_text())
    for group, value in scores.items():
        for pair in [value['medians'], *value['rows'].values()]:
            assert np.isfinite(list(pair.values())).all()
        for k in value['rows']:
            for m, v in value['rows'][k].items():
                np.testing.assert_allclose(saved[group]['rows'][k][m], v, rtol=1.e-7, atol=1.e-10)
        for m, v in value['medians'].items():
            np.testing.assert_allclose(saved[group]['medians'][m], v, rtol=1.e-7, atol=1.e-10)
        print(group, {m: round(value['medians'][m]*100, 4) for m in
                      ('pod_12', 'haar_12', 'lift_12', 'ortho_12', 'opod_12')}, '%')
