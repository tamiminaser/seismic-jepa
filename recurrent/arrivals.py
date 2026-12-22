"""Offline compressional and shear diagnostics for homogeneous elastic shots.

No derivative, reference data or arrival time from this file enters inference.
See arrivals.md for the sampling convention and limitations.
"""
from pathlib import Path
import json
import numpy as np


_SHAPE = (70, 39, 48, 48, 3)  # time, depth, y, x, component
_DX = 64.
_DT = .04
_MAX_SHIFT = 4
# A stride of three covers both parities of a 2x2x2 cell decomposition.
_INDEX = np.mgrid[2:37:3, 3:46:3, 3:46:3].reshape(3, -1)
_XYZ = (_INDEX[::-1].T + [0, 0, 1]) * _DX
_TIME = (np.arange(70) - 19) * _DT


def _modes(volume):
    """Calculate divergence and curl on a fixed lattice of interior sites."""
    if volume.shape != _SHAPE:
        raise ValueError(f'Expected {_SHAPE}, received {volume.shape}')

    def derivative(axis):
        # Each face of the output lattice has at least two samples in reserve.
        def sample(n):
            # Components run x, y, z while the array runs z, y, x.
            offsets = [0, 0, 0]
            offsets[2-axis] = n
            z, y, x = (slice(int(a[0])+k, int(a[-1])+k+1, 3)
                       for a, k in zip(_INDEX, offsets))
            return np.asarray(volume[:, z, y, x, :], dtype=np.float64).reshape(70, -1, 3)

        return (8*(sample(1)-sample(-1)) - (sample(2)-sample(-2))) / (12*_DX)

    dx, dy, dz = map(derivative, range(3))
    div = dx[..., 0] + dy[..., 1] + dz[..., 2]
    curl = np.stack([dy[..., 2] - dz[..., 1], dz[..., 0] - dx[..., 2],
                     dx[..., 1] - dy[..., 0]], axis=-1)
    if not np.isfinite(div).all() or not np.isfinite(curl).all():
        raise ValueError('Nonfinite mode estimate')
    return div[..., None], curl


def _norm(u):
    return float(np.sqrt(np.sum(u*u)))


def _window(pred, truth, r, speed, hz):
    """Summarize direct-wave neighborhoods. Keep the support fixed across lags."""
    t = r / speed
    half = .4 / hz
    keep = ((_XYZ[:, 2] >= 384) & (r >= 512) & (r <= 1920) &
            (t-half >= _TIME[_MAX_SHIFT]) & (t+half <= _TIME[-1-_MAX_SHIFT]))
    frame, site = np.nonzero(keep & (np.abs(_TIME[:, None] - t) <= half))
    a = truth[frame, site]
    original, full = _norm(a), _norm(truth)
    if original == 0 or full == 0:
        raise ValueError('No reference signal in the selected P or S samples')

    def cosine(shift):
        v = pred[frame + shift, site]
        scale = original * _norm(v)
        return float(np.clip(np.sum(a*v) / scale, -1, 1)) if scale else 0.

    lags = list(range(-_MAX_SHIFT, _MAX_SHIFT+1))
    scores = {lag: cosine(lag) for lag in lags}
    lag = max(lags, key=lambda j: (scores[j], -abs(j)))
    b = pred[frame, site]
    return dict(error=_norm(pred-truth)/full, direct_error=_norm(b-a)/original,
                direct_gain=_norm(b)/original, direct_sites=int(keep.sum()),
                cosine=scores[0], lag_ms=round(lag*_DT*1000),
                peak_cosine=scores[lag])


def metrics(case, volume, reference):
    """Evaluate signed 3C displacements against FD. All errors are fractions."""
    vp, vs = case.table[int(case.ids.flat[0]), :2]
    r = np.linalg.norm(_XYZ - np.asarray(case.xyz_m), axis=1)
    stats = {}
    for name, pred, target, speed in zip(('p', 's'), _modes(volume), _modes(reference),
                                         (vp, vs)):
        result = _window(pred, target, r, speed, case.hz)
        stats.update({name + '_' + k: v for k, v in result.items()})
    return stats


def self_test():
    """Check index order, component signs, time lag sign and amplitude scaling."""
    from cases import shot
    field = np.empty((1, *_SHAPE[1:]), np.float32)
    z, y, x = np.ogrid[1:40, :48, :48]
    # (x²+2z, 3x+y², 4y+z²), coordinates in grid units
    field[0, ..., 0] = x*x + 2*z
    field[0, ..., 1] = 3*x + y*y
    field[0, ..., 2] = 4*y + z*z
    divergence, curl = _modes(np.broadcast_to(field, _SHAPE))
    np.testing.assert_allclose(divergence[0, :, 0], 2*_XYZ.sum(axis=1)/_DX**2)
    np.testing.assert_allclose(curl[0], np.tile([4, 2, 3], (len(_XYZ), 1))/_DX)
    key = 'T1'
    case = shot(key)
    src = Path(__file__).resolve().parents[1]/'.runs'/'recurrent'/key/'fine.vol'
    reference = np.memmap(src, mode='r', dtype='<f4', shape=_SHAPE)
    identity = metrics(case, reference, reference)
    signed = metrics(case, -2*reference, reference)
    silent = metrics(case, np.broadcast_to(0., _SHAPE), reference)
    delayed = np.zeros_like(reference)
    delayed[1:] = 2*reference[:-1]
    shifted = metrics(case, delayed, reference)
    for mode in ('p_', 's_'):
        assert identity[mode+'error'] == identity[mode+'direct_error'] == 0
        assert identity[mode+'lag_ms'] == 0
        np.testing.assert_allclose([signed[mode+k] for k in
                                    ('error', 'direct_error', 'direct_gain', 'cosine')],
                                   [3, 3, 2, -1])
        np.testing.assert_allclose([silent[mode+k] for k in
                                    ('error', 'direct_error', 'direct_gain', 'cosine', 'lag_ms')],
                                   [1, 1, 0, 0, 0])
        assert shifted[mode+'lag_ms'] == 40
        np.testing.assert_allclose(shifted[mode+'peak_cosine'], 1, atol=1e-10)
    print(json.dumps(dict(identity=identity, delayed=shifted), allow_nan=False, indent=2))


if __name__ == '__main__':
    self_test()
