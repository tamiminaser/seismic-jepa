"""Fit separable POD factors from training contexts and record their provenance."""
import json
import sys

import numpy as np
from earth import ROOT
from run import sha256, work

TRAIN_IDS = tuple(f'T{i}' for i in range(1, 13))
BASIS_IDS = TRAIN_IDS[:4]
SIZES = (128, 128, 96)
RANKS = (48, 48, 36)
STRIDE = 5
PENALTY = 1e-5
CONTEXT_MS = (800, 1040, 1280, 1520)
STATE_SHAPE = (len(CONTEXT_MS), 2, 2, 3, *reversed(SIZES))


def training_ids(keys, *, require_all=False):
    """Reject accidental test leakage before reading any state or opening outputs."""
    keys = list(keys)
    if not keys or len(set(keys)) != len(keys) or not set(keys) <= set(TRAIN_IDS):
        raise ValueError('Select distinct training shots T1 through T12 only.')
    if require_all and set(keys) != set(TRAIN_IDS):
        raise ValueError('The correction fit requires all 12 training shots exactly once.')
    return [k for k in TRAIN_IDS if k in keys]


def basis_record(keys, folder):
    return {
        'keys': training_ids(keys),
        'context_ms': list(CONTEXT_MS),
        'sizes_xyz': list(SIZES),
        'ranks_xyz': list(RANKS),
        'transverse_stride': STRIDE,
        'smoothness_penalty': PENALTY,
        'basis_sha256': sha256(folder / 'basis.bin'),
    }


def fit_record(keys, folder):
    return {
        'keys': training_ids(keys, require_all=True),
        'target_offset_ms': 40,
        'gram_sha256': sha256(folder / 'gram.npy'),
        'weights_sha256': sha256(folder / 'weights.txt'),
    }


def fit(keys):
    keys = training_ids(keys)
    gs = [np.zeros((n, n)) for n in SIZES]
    for key in keys:
        location = work / key
        state = location / 'state.bin'
        if state.stat().st_size != np.prod(STATE_SHAPE) * np.dtype('<f4').itemsize:
            raise ValueError(f'{key} requires four complete context and target pairs.')
        # Layout is (pair, context/target, current/previous, component, z, y, x).
        a = np.memmap(state, dtype='<f4', mode='r', shape=STATE_SHAPE)
        for snap in a[:, 0]:
            for dim, n in enumerate(SIZES):
                pair = np.moveaxis(snap, -dim-1, -1)[:, :, ::STRIDE, ::STRIDE, :]
                for x in (pair[0], pair[0]-pair[1]):
                    x = np.ascontiguousarray(x, dtype=float).reshape(-1, n)
                    m = x.T @ x
                    norm = np.trace(m)
                    if not np.isfinite(norm) or norm <= 0:
                        raise ValueError(f'Invalid context energy in {key} on axis {dim}.')
                    gs[dim] += m / norm

    factors = []
    for dim, (g, n, rank) in enumerate(zip(gs, SIZES, RANKS)):
        sl = slice(0 if dim == 2 else 2, n-2)
        gram = g[sl, sl] / np.trace(g)
        diff = np.diff(np.eye(len(gram)), axis=0)
        vec = np.linalg.eigh(gram - PENALTY * (diff.T @ diff))[1][:, ::-1][:, :rank]
        b = np.zeros((n, rank), dtype='<f4')
        b[sl, :] = vec
        np.testing.assert_allclose(b.T @ b, np.eye(rank), atol=2e-6)
        factors.append(b.tobytes())
        print(dim, 'retained', np.trace(b.T @ g @ b) / np.trace(g))

    folder = ROOT / 'results'
    (folder / 'basis.bin').write_bytes(b''.join(factors))
    metadata = {'origin': 'training', 'encoder': basis_record(keys, folder)}
    (folder / 'basis.json').write_text(json.dumps(metadata, indent=2) + '\n')


if __name__ == '__main__':
    fit(sys.argv[1:] or BASIS_IDS)
