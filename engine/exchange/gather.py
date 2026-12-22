"""Read vertical displacement from a volume at the same 40 ms instants.

Each target uses a local 6 by 10 section of the vertical component. Only the
offline fit uses simulated data. No temporal interpolation or model fitting
is performed in vertical(). The line lies at y=1536 m and depth=160 m.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np

ARCHIVE = Path(__file__).resolve().parent / 'results' / 'gather.npz'
DEPTH, WIDTH = 6, 10
RIDGE = 1.e-6


def train():
    from blocks import BANK, raw
    gram = np.zeros((DEPTH*48, DEPTH*48))
    cross = np.zeros((DEPTH*48, 96))
    for i in range(52):
        u = raw(i)[:, :DEPTH, :, :, 2]
        # Both perpendicular lines in each training run use the same geometry.
        a = np.stack([u[:, :, 24, :], u[:, :, :, 24]], axis=1)
        a = a.reshape(-1, DEPTH*48).astype(float)
        line = np.fromfile(BANK/f'B{i:02d}/train.line', '<f4').reshape(160, 2, 96, 2)
        b = line[1::2, 1].transpose(0, 2, 1).reshape(-1, 96).astype(float)
        gram += a.T @ a
        cross += a.T @ b

    weights = np.zeros_like(cross)
    for j in range(96):
        start = np.clip(j//2 - WIDTH//2 + 1, 0, 48-WIDTH)
        selected = (np.arange(DEPTH)[:, None]*48 + start + np.arange(WIDTH)).ravel()
        g = gram[np.ix_(selected, selected)]
        g.flat[::len(g)+1] += RIDGE * g.diagonal().mean()
        weights[selected, j] = np.linalg.solve(g, cross[selected, j])
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ARCHIVE, weights=weights.astype('<f4'))
    _matrix.cache_clear()


@lru_cache(None)
def _matrix():
    with np.load(ARCHIVE, allow_pickle=False) as f:
        return f['weights']


def vertical(vol):
    """Return (n, 96) samples at the volume instants, matching line[1::2]."""
    if vol.ndim != 5 or vol.shape[1:] != (39, 48, 48, 3):
        raise ValueError('Expected time, depth, y, x, component volume')
    section = vol[:, :DEPTH, 24, :, 2].reshape(len(vol), DEPTH*48)
    return section @ _matrix()


def development_check():
    from blocks import BANK
    for shot in ('M1', 'M6'):
        errors, energies = [], []
        for stem, n in [('fine', 70), ('extension', 30)]:
            vol = np.memmap(BANK/shot/(stem+'.vol'), '<f4', 'r', shape=(n, 39, 48, 48, 3))
            y = np.fromfile(BANK/shot/(stem+'.line'), '<f4').reshape(2*n, 96)[1::2].astype(float)
            errors.extend(np.sum((vertical(vol)-y)**2, axis=1))
            energies.extend(np.sum(y*y, axis=1))
        def score(a, b):
            return 100*np.sqrt(sum(errors[a:b])/sum(energies[a:b]))
        print(shot, 'readout-only relative error (%) on base, full, extension, tail',
              *[round(score(a, b), 5) for a, b in ((0,70), (0,100), (70,100), (80,100))])


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build', action='store_true', help='Fit to B00 through B51 and save weights')
    p.add_argument('--check', action='store_true', help='Run readout diagnostics on M1 and M6 FD data')
    args = p.parse_args()
    if args.build:
        train()
    if args.check:
        development_check()
