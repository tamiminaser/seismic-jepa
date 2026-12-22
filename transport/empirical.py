"""Forecast with empirical 12-channel linear latent transport and no PDE solve."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE/'empirical'
WORK = ROOT/'.runs/transfer'
if __package__:
    from . import codec, bank
else:
    import codec, bank
sys.path.insert(0, str(ROOT/'wave'))
import tokens
from cases3d import prepare, load_input, spec

K = 12
N = int(np.prod(codec.GRID))
RIDGES = (.0001, .001, .003, .01, .02, .03, .04, .05, .065, .1, .2, .5, 1.)
TRAIN = codec.GROUPS['train']
VALID = codec.GROUPS['validation']
RADII = (1, 2)


def neighbors():
    coord = np.array(np.unravel_index(np.arange(N), codec.GRID)).T
    offsets = np.r_[np.eye(3, dtype=int), -np.eye(3, dtype=int)]*2
    far = np.clip(coord[:, None, :] + offsets, 0, np.array(codec.GRID)-1)
    ids = np.ravel_multi_index(far.transpose(2, 0, 1), codec.GRID)
    adj = np.c_[tokens.ADJ, ids].astype(np.int32)
    assert adj.shape == (N, 32)
    return adj


ADJ = neighbors()


def geometry(folder):
    # Reuse the earlier shot model, then change the source coordinates to
    # those of the compact spatial encoder. No shot-dependent normalization.
    speed, aux, load, pulse = tokens.geometry(folder)
    drive = codec.encode(tokens.unpack(load)[0]).reshape(N, K)
    return speed, aux, drive, pulse


def populate(buf, now, old, nbor, speed, aux, drive):
    # A common prefix of 43 vector-valued inputs. Radius two appends six
    # additional two-cell axial neighbors. All interactions are fitted.
    buf[:, 0] = now
    buf[:, 1] = old
    buf[:, 2:28] = nbor[:, :26]
    buf[:, 28:36] = buf[:, :8] * speed[:, None]
    buf[:, 36:42] = now[:, None] * aux[:, :, None]
    buf[:, 42] = drive
    if buf.shape[1] == 49:
        buf[:, 43:] = nbor[:, 26:]


def predict(folder, w, limit=1.e6):
    """Use case.txt, force.txt and rock.bin alone, from rest."""
    start = time.perf_counter()
    v, a, d, f = geometry(folder)
    channels = w.shape[0]//K
    if channels not in (43, 49) or w.shape != (channels*K, K):
        raise ValueError('Invalid weight dimensions')
    h = np.zeros((72, N, K), 'f')
    adj = ADJ[:, :channels-17]
    # Restrict workspace while exploiting contiguous matrix products.
    block = 1920
    buf = np.empty((block, channels, K), 'f')
    for i in range(70):
        now = h[i+1]
        for j in range(0, N, block):
            s = slice(j, j+block)
            populate(buf, now[s], h[i, s], now[adj[s]], v[s], a[s], d[s]*f[i])
            h[i+2, s] = buf.reshape(block, -1) @ w
        if not np.max(abs(h[i+2])) < limit:
            raise FloatingPointError('Unstable state')
    x = codec.decode(h[2:].reshape(70, *codec.GRID, K))
    return x, time.perf_counter()-start


def statistics():
    gram = np.zeros((50*K, 50*K), 'd')
    for k in TRAIN:
        print('Training statistics', k, flush=True)
        x = codec.encode(codec.load(k)).reshape(70, N, K)
        v, a, d, f = geometry(WORK/k)
        rng = np.random.default_rng(549+TRAIN.index(k))
        # Same count, seeds and sampling rule as wave/tokens.py.
        idx = np.r_[rng.integers(N, size=12000),
                    rng.choice(np.argsort((d*d).sum(axis=1))[-50:], 2000)]
        t = np.r_[rng.integers(1, 69, size=12000), rng.integers(11, 36, size=2000)]
        buf = np.empty((2000, 50, K), 'f')
        for begin in range(0, len(idx), len(buf)):
            sl = slice(begin, begin+len(buf))
            j, ts = idx[sl], t[sl]
            now = x[ts, j]
            old = x[ts-1, j]
            near = x[ts[:, None], ADJ[j]]
            populate(buf[:, :-1], now, old, near, v[j], a[j], d[j]*f[ts+1, None])
            buf[:, -1] = x[ts+1, j]
            scale = np.sqrt((now**2+old**2).mean(1, keepdims=True)+.005)
            u = (buf.reshape(len(buf), -1)/scale).astype(float)
            gram += u.T @ u
    return gram


def regress(g, radius, reg):
    n = (43 if radius == 1 else 49)*K
    a = g[:n, :n]
    # Keep identical absolute shrinkage on the common coefficients.
    unit = np.trace(g[:43*K, :43*K]) / (43*K)
    return np.linalg.solve(a + np.eye(n)*reg*unit, g[:n, -K:]).astype('f')


def train():
    gram = statistics()
    out = {'gram': gram}
    plan = {}
    for r in RADII:
        scores = []
        for reg in RIDGES:
            w = regress(gram, r, reg)
            values = []
            for k in VALID:
                try:
                    pred, _ = predict(WORK/k, w, limit=1000)
                    y = codec.load(k)
                    values.append(float(np.linalg.norm(pred-y) / np.linalg.norm(y)))
                except FloatingPointError:
                    values.append(1.e5)
            print('Validation', r, reg, values, flush=True)
            scores.append(values)
        best = RIDGES[np.argmin(np.mean(scores, axis=1))]
        out['w'+str(r)] = regress(gram, r, best)
        plan[str(r)] = dict(penalties=RIDGES, validation=scores, selected=best,
                            parameters=int(out['w'+str(r)].size))
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/'fit.npz', **out)
    (OUT/'selection.json').write_text(json.dumps(plan, indent=2, allow_nan=False)+'\n')


def weights(radius):
    if radius not in RADII:
        raise ValueError('radius must be 1 or 2')
    with np.load(OUT/'fit.npz') as data:
        return data['w'+str(radius)]


def forecast(shot, radius):
    """Standalone inference for a named transfer case or custom InputShot."""
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        prepare(shot, folder)
        assert {p.name for p in folder.iterdir()} == {'rock.bin', 'case.txt', 'force.txt'}
        return predict(folder, weights(radius))


def check_fit():
    saved = json.loads((OUT/'selection.json').read_text())
    with np.load(OUT/'fit.npz') as data:
        for r in RADII:
            x = saved[str(r)]
            assert list(RIDGES) == x['penalties']
            m = RIDGES[np.argmin(np.mean(x['validation'], axis=1))]
            assert x['selected'] == m
            np.testing.assert_allclose(regress(data['gram'], r, m), weights(r), atol=2.e-6)
            assert weights(r).size == x['parameters']
            xyz = np.array(np.unravel_index(np.arange(N), codec.GRID)).T
            actual = np.abs(xyz[ADJ[:, :26+6*(r-1)]] - xyz[:, None, :])
            np.testing.assert_array_equal(actual.max(axis=(0, 1)), [r]*3)


def digest(r):
    return hashlib.sha256(weights(r).tobytes()).hexdigest()


def evaluate():
    """Use frozen fits once per reserved shot. Do not use for selection."""
    check_fit()
    archive = {f'r{r}_sha256': digest(r) for r in RADII}
    for key in bank.KEYS:
        for r in RADII:
            shot = bank.shot(key)
            v, elapsed = forecast(shot, r)
            y = np.memmap(WORK/key/'fine.vol', dtype='<f4', mode='r', shape=codec.SHAPE)
            e = np.concatenate([codec.energies(y[t:t+10], v[t:t+10]) for t in range(0, 70, 10)], 1)
            tag = f'{key}_r{r}'
            archive[tag+'_e'] = e
            archive[tag+'_seconds'] = elapsed
            archive[tag+'_slice'] = v[39, :, round(shot.xyz_m[1]/64), :, 2]
    np.savez_compressed(OUT/'observations.npz', **archive)
    (OUT/'scores.json').write_text(json.dumps(scores(), indent=2, allow_nan=False)+'\n')


def scores():
    from score import metrics
    rows = {}
    methods = ('r1', 'r2')
    with np.load(OUT/'observations.npz') as a:
        for r in RADII:
            assert str(a[f'r{r}_sha256']) == digest(r)
        for key in bank.KEYS:
            np.testing.assert_allclose(a[key+'_r1_e'][0], a[key+'_r2_e'][0], rtol=1.e-10)
            rows[key] = {m: metrics(a[f'{key}_{m}_e'], None, None) for m in methods}
    medians = {m: {t: float(np.median([v[m][t] for v in rows.values()]))
                   for t in rows[bank.KEYS[0]][m]} for m in methods}
    gains = {key: float(100*(1-row['r2']['volume']/row['r1']['volume'])) for key, row in rows.items()}
    return dict(rows=rows, medians=medians, paired_reduction_pct=gains,
                median_reduction_pct=float(np.median(list(gains.values()))))


def verify():
    check_fit()
    recorded = json.loads((OUT/'scores.json').read_text())
    def compare(x, y):
        if isinstance(y, dict):
            assert set(x) == set(y)
            for key in y:
                compare(x[key], y[key])
        else:
            np.testing.assert_allclose(x, y, rtol=1.e-8, atol=1.e-10)
    compare(scores(), recorded)
    print('Empirical weights, spatial support, validation choices and score archive verified.')


def superposition():
    """Input-only check on development geology. No measured data are opened."""
    from dataclasses import replace
    from cases3d import InputShot, grid, materials
    case = 'V1'
    q = spec(case)
    a = InputShot(case, grid(case), materials(case), tuple(q['xyz_m']), q['hz'],
                  np.array([.6, 0., -.8]), np.zeros((3, 3)))
    b = replace(a, f=np.zeros(3), M=np.diag([1., -1., 0.])/np.sqrt(2.))
    c = replace(a, M=b.M)
    for r in RADII:
        x = forecast(a, r)[0]
        x += forecast(b, r)[0]
        y = forecast(c, r)[0]
        error = np.linalg.norm(x-y) / np.linalg.norm(y)
        print('Radius', r, 'relative superposition error', error)
        assert error < .0001


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--smoke', action='store_true')
    group.add_argument('--train', action='store_true')
    group.add_argument('--evaluate', action='store_true')
    group.add_argument('--case')
    group.add_argument('--input', type=Path)
    parser.add_argument('--radius', type=int, choices=RADII, default=2)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.smoke:
        superposition()
    elif args.train:
        train()
        check_fit()
    elif args.evaluate:
        evaluate()
        verify()
    elif args.case or args.input:
        if not args.out or args.out.suffix != '.npz' or args.out.exists():
            parser.error('choose a new .npz output')
        if args.input:
            shot = load_input(args.input)
        elif args.case.startswith('W'):
            shot = bank.shot(args.case)
        else:
            shot = args.case
        v, elapsed = forecast(shot, args.radius)
        if not np.isfinite(v).all():
            raise FloatingPointError('Nonfinite prediction')
        args.out.parent.mkdir(exist_ok=True, parents=True)
        np.savez(args.out, u_xyz=v, architecture='empirical', radius=args.radius,
                 metadata=json.dumps(spec(shot)), volume_time_s=(np.arange(70)-19)*.04,
                 x_m=64*np.arange(48), y_m=64*np.arange(48), z_m=64*np.arange(1, 40))
        print(args.out, elapsed, 's')
    else:
        verify()


if __name__ == '__main__':
    main()
