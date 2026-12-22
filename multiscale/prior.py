"""Forecast the R-series from rest with the frozen Milestone 1D models.

Use --build to regenerate evidence from the long FD outputs. Default replay
only needs the packaged 1D artifacts and prior.npz. Fractions are relative
L2 residuals of signed displacement, with no rescaling or time alignment.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import subprocess

import numpy as np

from cases_multi import ROOT, TEST, WORK, shot

OUT = Path(__file__).resolve().parent/'results'
ARCHIVE = OUT/'prior.npz'
REPORT = OUT/'prior.json'

SEEDS = (17, 43, 83)
ARMS = {name: SEEDS for name in ('jepa','direct','fixed','plain','frozen','state')}
WINDOWS = {'base': (0, 70), 'full': (0, 100), 'extension': (70, 100),
           'tail': (80, 100), 'after26': (85, 100)}
SHAPES = {'vol': (100, 39, 48, 48, 3), 'line': (200, 96)}


def load_fd(key, suffix):
    folder = WORK/key
    path = folder/f'long.{suffix}'
    stored = json.loads((folder/'info.json').read_text())['files'][suffix]
    shape = SHAPES[suffix]
    with path.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    if digest != stored['sha256'] or path.stat().st_size != 4*np.prod(shape):
        raise ValueError(f'Inconsistent FD evidence for {key} {suffix}')
    return np.memmap(path, '<f4', 'r', shape=shape)


def energy(ref, pred):
    """Preserve per-frame signed residual norm and reference/prediction norms."""
    if ref.shape != pred.shape:
        raise ValueError('Incompatible sampling')
    result = np.empty((3, len(ref)), dtype=np.float64)
    for i in range(len(ref)):
        a, b = (x[i].astype(np.float64, copy=False).ravel() for x in (ref, pred))
        for j, field in enumerate((a, b, b-a)):
            result[j, i] = field @ field
    return result


def build():
    sys.path.insert(0, str(ROOT/'horizon'))
    from dynamics import Forecaster, inputs, forecast, model as load
    forecaster = Forecaster()
    models = {(arm, s): load(arm, s) for arm, seeds in ARMS.items() for s in seeds}
    depths = {net.depth for net in models.values()}
    if depths != {4}:
        raise ValueError('Expected four delayed states in every 1D control')
    arrays = {}
    for key in TEST:
        q = shot(key)
        initial = inputs(forecaster, q, 4)
        volume, line = load_fd(key, 'vol'), load_fd(key, 'line')
        for (arm, seed), model in models.items():
            # A single forecast through +3.2 s supplies all intervals.
            u, gather = forecast(forecaster, initial, model, n=100)
            tag = f'{key}_{arm}_{seed}'
            arrays[tag+'_vol'] = energy(volume, u)
            arrays[tag+'_line'] = energy(line, gather)
            del u, gather
        print('Recorded', key, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ARCHIVE, **arrays)


def relative(e, a, b):
    ref, pred, residual = e[:, a:b].sum(axis=1)
    if not ref > 0:
        raise ValueError('Window has no reference energy')
    return float(np.sqrt(residual/ref))


def summarize(data, arm, start, stop):
    rows, shots = {}, {}
    for key in TEST:
        row = rows[key] = {}
        for seed in ARMS[arm]:
            tag = f'{key}_{arm}_{seed}'
            u, line = (data[tag+'_'+s] for s in ('vol', 'line'))
            result = dict(volume=relative(u, start, stop), line=relative(line, 2*start, 2*stop))
            if (start, stop) == WINDOWS['base']:
                result.update(late=relative(u, 40, 70), line_late=relative(line, 80, 140))
            row[str(seed)] = result
        shots[key] = {k: float(np.mean([v[k] for v in row.values()])) for k in row['17']}
    median = {k: float(np.median([r[k] for r in shots.values()])) for k in shots[TEST[0]]}
    return dict(median=median, shots=shots, rows=rows)


def replay():
    with np.load(ARCHIVE, allow_pickle=False) as z:
        data = dict(z)
    expected = {f'{key}_{arm}_{seed}_{suffix}' for key in TEST for arm, seeds in ARMS.items()
                for seed in seeds for suffix in SHAPES}
    if set(data) != expected:
        raise ValueError('Unexpected 1D control archive contents')
    for key in TEST:
        for arm, seeds in ARMS.items():
            for seed in seeds:
                for suffix, shape in SHAPES.items():
                    tag = f'{key}_{arm}_{seed}_{suffix}'
                    e = data[tag]
                    if e.shape != (3, shape[0]) or not np.isfinite(e).all() or np.any(e < 0):
                        raise ValueError(f'Bad energy record {tag}')
                    np.testing.assert_array_equal(e[0], data[f'{key}_jepa_17_{suffix}'][0])
    return {name: {arm: summarize(data, arm, a, b) for arm in ARMS}
            for name, (a, b) in WINDOWS.items()}


def validate(got, expected):
    if isinstance(got, dict):
        if set(got) != set(expected):
            raise ValueError('Different score keys')
        for key in got:
            validate(got[key], expected[key])
    else:
        np.testing.assert_allclose(got, expected, rtol=1e-10, atol=1e-12)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', action='store_true')
    args = parser.parse_args()
    subprocess.run([sys.executable, str(ROOT/'horizon/snapshot.py')], check=True)
    if args.build:
        subprocess.run([sys.executable, str(ROOT/'multiscale/references.py'), '--check'], check=True)
        build()
    scores = replay()
    if args.build:
        REPORT.write_text(json.dumps(scores, indent=2, allow_nan=False)+'\n')
    validate(scores, json.loads(REPORT.read_text()))
    print('Verified the frozen 1D controls and all R-series baseline intervals.')
