"""Replay Milestone 1A on the 1B shots. No refits or use of the 1B decoder."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from cases_mobile import ROOT, WORK, TEST, EXTENDED, shot
from score import block, metrics

sys.path.insert(0, str(ROOT / 'recurrent'))
from model import Forecaster

OUT = Path(__file__).resolve().parent / 'results'
OLD = ROOT / 'recurrent' / 'results'
SEEDS = (17, 43, 83)
SPATIAL = (39, 48, 48, 3)


def verify_models():
    frozen = json.loads((OLD / 'frozen.json').read_text())
    names = [f'jepa30_{i}.npz' for i in SEEDS] + [f'axis{i}.npy' for i in range(3)]
    for name in names:
        with (OLD / name).open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != frozen[name]:
                raise ValueError(f'Unexpected Milestone 1A artifact {name}')


def extension_energy(reference, forecast):
    """Same squared norms as score.block, on 30 extra frames."""
    if reference.shape != (30, *SPATIAL) or reference.shape != forecast.shape:
        raise ValueError('Expected 30 continuation frames')
    e = np.empty((3, 30, 3))
    for i in range(30):
        a, b = (v[i].reshape(-1, 3).astype(float) for v in (reference, forecast))
        for j, field in enumerate((a, b, b-a)):
            e[j, i] = np.einsum('ij,ij->j', field, field)
    return e


def build():
    """Reforecast each shot from rest. Compare only after inference."""
    verify_models()
    data = {}
    basis = None
    nets = {}
    for seed in SEEDS:
        net = Forecaster(f'jepa30_{seed}', folder=OLD, basis=basis)
        nets[seed], basis = net, net.basis
    for stem, keys, n in [('fine', TEST, 70), ('extension', EXTENDED, 30)]:
        for key in keys:
            q = shot(key)
            prefix = key if stem == 'fine' else key + '_extension'
            folder = WORK / key
            ref = np.memmap(folder / (stem+'.vol'), '<f4', 'r', shape=(n, *SPATIAL))
            data[prefix+'_ref'] = np.fromfile(folder / (stem+'.line'), '<f4').reshape(2*n, 96)
            for seed, net in nets.items():
                # For translated 1A receivers the time interpolation is offline.
                # Evaluate the 70-step call separately from the 100-step call.
                u, l = net.predict(q, 70 if n == 70 else 100)
                e = block(ref, u) if n == 70 else extension_energy(ref, u[-30:])
                tag = f'{prefix}_{seed}'
                data[tag+'_energy'] = e
                data[tag+'_line'] = l[-2*n:].copy()
                del u, l
            print('Scored', prefix, flush=True)
    np.savez_compressed(OUT / 'legacy.npz', **data)


def replay_group(z, frames):
    """70 frames through 2 s, 30 after 2 s, or 20 after 2.4 s."""
    base = frames == 70
    rows, shots = {}, {}
    for key in TEST if base else EXTENDED:
        prefix = key if base else key + '_extension'
        obs = z[prefix+'_ref'][-2*frames:]
        row = rows[key] = {}
        for seed in SEEDS:
            tag = f'{prefix}_{seed}'
            e = z[tag+'_energy'][:, -frames:]
            pred = z[tag+'_line'][-2*frames:]
            if e.shape != (3, frames, 3) or not np.isfinite(e).all() or np.any(e < 0):
                raise ValueError(f'Invalid energies {tag}')
            if pred.shape != obs.shape or obs.shape != (frames*2, 96):
                raise ValueError(f'Invalid gather {tag}')
            np.testing.assert_array_equal(e[0], z[f'{prefix}_{SEEDS[0]}_energy'][0,-frames:])
            if base:
                result = metrics(e, obs, pred)
            else:
                line = obs.astype(float)
                result = dict(volume=np.sqrt(e[2].sum()/e[0].sum()),
                              line=np.linalg.norm(pred.astype(float)-line)/np.linalg.norm(line))
            row[str(seed)] = result
        shots[key] = {m:float(np.mean([v[m] for v in row.values()])) for m in result}
    med = {m:float(np.median([s[m] for s in shots.values()])) for m in result}
    return dict(median=med, shots=shots, rows=rows)


def replay():
    verify_models()
    with np.load(OUT / 'legacy.npz', allow_pickle=False) as z:
        return {name:replay_group(z, frames) for name,frames in
                [('base',70),('extension',30),('tail',20)]}


def check(a, b):
    if isinstance(a, dict):
        if set(a) != set(b):
            raise ValueError('Replayed metrics have different keys')
        for k in a:
            check(a[k], b[k])
    else:
        np.testing.assert_allclose(a, b, atol=1.e-10, rtol=1.e-7)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', action='store_true', help='Recompute from raw FD files')
    args = parser.parse_args()
    if args.build:
        build()
    results = replay()
    path = OUT / 'legacy.json'
    if args.build:
        path.write_text(json.dumps(results, indent=2, allow_nan=False)+'\n')
    check(results, json.loads(path.read_text()))
    print('Verified frozen 1A models, six primary shots and two extended records.')
