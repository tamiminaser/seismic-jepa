"""Re-evaluate six frozen whole-record packet models on the layered roster.

No fitting or physical simulation. Input generation and FD scoring are separate.
Squared norms of signed residuals permit replay without PyTorch or raw fields.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REF = ROOT / '.runs' / 'layers'
SCRATCH = HERE / '.runs'
ARMS = ('jepa', 'direct')
SEEDS = (17, 43, 83)
DIM = (70, 39, 48, 48, 3)
PROBES = {'P1', 'P2', 'P1i', 'P2i'}
TRAIN = ({f'T{i}' for i in range(1, 7)} | {f'D{i}' for i in range(1, 4)}
         | {f'X{i:02d}' for i in range(1, 13)} | {f'Z{i}' for i in range(1, 7)}
         | {'W1', 'W2', 'W5', 'W6'})
VALID = {'V1', 'V2', 'W3', 'W4'}


def exposure(k):
    """Original packet-graph exposure, independent of the recurrent split."""
    base = k.removesuffix('i')
    if base in TRAIN:
        return 'train-map' if k.endswith('i') else 'train'
    if base in VALID:
        return 'validation-map' if k.endswith('i') else 'validation'
    if '-' in k:
        return 'train-derivative'
    if k in PROBES:
        return 'probe'
    return 'outside-fit'


def check_weights():
    ledger = json.loads((HERE / 'weights.json').read_text())
    assert set(ledger) == {f'{a}{s}.pt' for a in ARMS for s in SEEDS}
    for filename, expected in ledger.items():
        actual = hashlib.sha256((HERE / 'results' / filename).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f'Changed checkpoint {filename}')


def signature(q):
    """Digest of the actual model and source passed to the learned control."""
    h = hashlib.sha256()
    for a, dt in [(q.ids, 'u1'), (q.table, '<f8'), (q.xyz_m, '<f8'),
                  (q.hz, '<f8'), (q.f, '<f8'), (q.M, '<f8')]:
        h.update(np.asarray(a, dtype=dt).tobytes())
    return h.hexdigest()


def norms(ref, pred):
    if ref.shape != pred.shape:
        raise ValueError('Prediction and reference shape mismatch')
    # Sum over space and components in float64. Avoid subtracting rounded norms.
    result = np.empty((2, len(ref)))
    for i in range(0, len(ref), 10):
        a = ref[i:i+10].astype('f8').reshape(-1, np.prod(ref.shape[1:]))
        b = pred[i:i+10].astype('f8').reshape(a.shape)
        b -= a
        result[0, i:i+10] = np.einsum('ij,ij->i', a, a)
        result[1, i:i+10] = np.einsum('ij,ij->i', b, b)
    if not np.isfinite(result).all() or result[0].sum() <= 0:
        raise ValueError('Invalid norm')
    return result


def groups(k, q):
    used = np.unique(q.ids)
    if len(used) < 2 or not np.any(np.diff(q.ids, axis=0)):
        raise ValueError(f'{k} has no internal boundary')
    iso = not np.any(q.table[used, 3:])
    return 'iso' if iso else 'vti'


def ready(k):
    files = [(REF/k/'fine.vol', 4 * np.prod(DIM)), (REF/k/'fine.line', 4 * 140 * 96)]
    return all(p.is_file() and p.stat().st_size == size for p, size in files)


def run(keys, roster, opts):
    from packet import predict, load, torch, clock, unpack, features, locations, scale

    @torch.inference_mode()
    def from_features(net, geo):
        # The untimed repeats reuse identical Earth and source features.
        basis = clock()
        return unpack(np.concatenate([
            ((net(*a) @ basis)*scale(a[0])[..., None]).numpy() for a in geo]))

    nets = {(a, s): load(a, s) for a in ARMS for s in SEEDS}
    if torch.get_num_threads() != 1:
        raise RuntimeError('Expected one PyTorch compute thread')
    platform_info = {
        'system': platform.system(), 'machine': platform.machine(),
        'numpy': np.__version__, 'torch': str(torch.__version__),
        'threads': torch.get_num_threads(), 'seed_timed': 17,
    }
    SCRATCH.mkdir(parents=True, exist_ok=True)
    warm = False
    cutoff = time.monotonic() + opts.wait
    todo = keys.copy()
    while todo:
        progressed = False
        for k in list(todo):
            p = SCRATCH / f'{k}.npz'
            if p.exists() and opts.resume:
                todo.remove(k)
                continue
            if not ready(k):
                continue
            q = roster.shot(k)
            medium = groups(k, q)
            folder = REF/k
            vol = np.memmap(folder/'fine.vol', '<f4', 'r', shape=DIM)
            line = np.fromfile(folder/'fine.line', '<f4').reshape(140, 96)
            if not warm:
                for a in ARMS:
                    for is_line in (False, True):
                        predict(nets[a, 17], q, line=is_line)
                warm = True
            # Alternate the timed arm by case. No features cached between arms.
            order = ARMS[::(-1 if keys.index(k) % 2 else 1)]
            raw = dict(key=k, medium=medium, signature=signature(q),
                       system=json.dumps(platform_info), order=list(order),
                       fd_vol=hashlib.sha256(vol).hexdigest(),
                       fd_line=hashlib.sha256(line).hexdigest())
            probes = {}
            geo = None
            for seed in SEEDS:
                if seed != 17 and geo is None:
                    pts = locations()
                    geo = [features(q, pts[j:j+512]) for j in range(0, len(pts), 512)]
                for a in order:
                    net = nets[a, seed]
                    t = time.perf_counter()
                    u = predict(net, q) if geo is None else from_features(net, geo)
                    y = predict(net, q, line=True)
                    elapsed = time.perf_counter() - t
                    if seed == 17:
                        raw[a+'_s'] = elapsed
                        if k in PROBES:
                            probes[a+'_vol'] = u[:, 12, 24, 24, 2].copy()
                            probes[a+'_line'] = y[:, 48].copy()
                    raw[f'{a}{seed}_vol'] = norms(vol, u)
                    raw[f'{a}{seed}_line'] = norms(line, y)
                    del u, y
            if probes:
                tmp = folder / 'matched.tmp.npz'
                np.savez(tmp, **probes)
                tmp.replace(folder / 'matched.npz')
            del vol, line, geo
            tmp = p.with_suffix('.tmp.npz')
            np.savez(tmp, **raw)
            tmp.replace(p)
            todo.remove(k)
            progressed = True
            print(time.strftime('%H:%M:%S'), k, len(todo), 'remaining', flush=True)
        if todo and not progressed:
            if time.monotonic() >= cutoff:
                if opts.partial:
                    return
                raise TimeoutError(f'Waiting for FD inputs {todo}. Resume with --run --resume.')
            time.sleep(3)


def error(x, start=0, stop=None):
    a, b = x[:, start:stop].sum(1)
    if a <= 0 or b < 0 or not np.isfinite([a, b]).all():
        raise ValueError('Invalid energy fraction')
    return float(100*np.sqrt(b/a))


def verify_inputs(k, q):
    folder = REF/k
    np.testing.assert_array_equal(np.fromfile(folder/'rock.bin', 'u1').reshape(q.ids.shape), q.ids)
    with (folder/'case.txt').open() as f:
        _, x, y, z, hz, _ = f.readline().split()
        np.testing.assert_allclose(np.loadtxt(f), q.table, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal([int(i)*32 for i in [x, y, z]], q.xyz_m)
    np.testing.assert_allclose(float(hz), q.hz, rtol=1e-12)
    np.testing.assert_allclose(np.loadtxt(folder/'force.txt'), np.r_[q.f, q.M.ravel()],
                               rtol=1e-12, atol=1e-12)


def collect(keys, roster, partial):
    arrays = {}
    pending = [k for k in keys if not (SCRATCH/f'{k}.npz').is_file()]
    if pending and not partial:
        raise FileNotFoundError(f'Rerun pending controls before collection: {pending}')
    keys = [k for k in keys if k not in pending]
    if not keys:
        raise ValueError('No completed cases')
    for k in keys:
        with np.load(SCRATCH/f'{k}.npz', allow_pickle=False) as z:
            q = roster.shot(k)
            verify_inputs(k, q)
            if str(z['key']) != k or str(z['signature']) != signature(q):
                raise ValueError(f'Changed shot {k}')
            if str(z['medium']) != groups(k, q):
                raise ValueError(f'Changed medium for {k}')
            arrays[k+'_map'] = hashlib.sha256(q.ids).hexdigest()
            for f in ('vol', 'line'):
                with (REF/k/f'fine.{f}').open('rb') as stream:
                    digest = hashlib.file_digest(stream, 'sha256').hexdigest()
                if digest != str(z[f'fd_{f}']):
                    raise ValueError(f'Changed FD data {k}')
            arrays.update({k+'_'+field: z[field] for field in z.files})
            # Reporting partitions do not condition the frozen control forecasts.
            arrays[k+'_split'] = roster.role(k)
            arrays[k+'_family'] = roster.family(k)
    np.savez_compressed(HERE/'observations.npz', keys=keys, pending=pending, **arrays)


def scores():
    rows, by_key = [], {}
    with np.load(HERE/'observations.npz', allow_pickle=False) as archive:
        pending = archive['pending'].tolist()
        keys = archive['keys'].tolist()
        assert len(set(keys)) == len(keys)
        for k in keys:
            def get(field):
                return archive[k+'_'+field]
            info = json.loads(str(get('system')))
            assert info['threads'] == 1 and info['seed_timed'] == 17
            by_key[k] = dict(medium=str(get('medium')), split=str(get('split')),
                             map_digest=str(get('map')),
                             family=str(get('family')), packet=exposure(k))
            refs = {}
            for arm in ARMS:
                t = float(get(arm+'_s'))
                assert 0 < t < np.inf
                for seed in SEEDS:
                    name = f'{arm}{seed}'
                    v, l = get(name+'_vol'), get(name+'_line')
                    for tag, a, m in [('v', v, 70), ('l', l, 140)]:
                        assert a.shape == (2, m) and np.all(a >= 0)
                        np.testing.assert_array_equal(refs.setdefault(tag, a[0]), a[0])
                    row = dict(case=k, **by_key[k], arm=arm, seed=seed,
                               full_3d_pct=error(v), late_3d_pct=error(v, 50),
                               full_line_pct=error(l), late_line_pct=error(l, 100),
                               seconds=t if seed == 17 else '')
                    for at in range(0, 70, 10):
                        row[f'bin{at//10+1}_3d_pct'] = error(v, at, at+10)
                    rows.append(row)
    seen = {r['map_digest'] for r in rows if r['packet'].startswith(('train','validation'))
            and r['packet'] != 'train-derivative'}
    if any(r['packet'] == 'outside-fit' and r['map_digest'] in seen for r in rows):
        raise ValueError('A control test map matches an original development layout')
    for k in keys:
        if k.endswith('i') and k[:-1] in by_key:
            if by_key[k]['map_digest'] != by_key[k[:-1]]['map_digest']:
                raise ValueError(f'Layout changed between media for {k}')
    return rows, by_key, info, pending


def summarize(rows, by_key, info):
    measures = ('full_3d_pct', 'late_3d_pct', 'full_line_pct', 'late_line_pct')
    a = {(r['case'], r['arm'], r['seed']): r for r in rows}
    def one(keys):
        result = {'cases': keys, 'n': len(keys),
                  'maps': len({by_key[k]['map_digest'] for k in keys})}
        values = {}
        for arm in ARMS:
            data = np.array([[[a[k, arm, s][f] for f in measures] for s in SEEDS]
                             for k in keys])
            values[arm] = data.mean(1)
            result[arm] = dict(zip(measures, np.median(values[arm], axis=0).tolist()))
            result[arm]['seconds'] = float(np.median([a[k, arm, 17]['seconds'] for k in keys]))
        paired = 100*(1-values['jepa']/values['direct'])
        result['paired_gain_pct'] = dict(zip(measures, np.median(paired, axis=0).tolist()))
        result['jepa_wins'] = dict(zip(measures, (paired > 0).sum(0).tolist()))
        # Sensitivity to multiple sources on the same map. Resampling by
        # discrete lithology grid does not imply independent structural families.
        digests = np.array([by_key[k]['map_digest'] for k in keys])
        map_gains = np.array([paired[digests == d].mean(0) for d in np.unique(digests)])
        result['map_gain_pct'] = dict(zip(measures, np.median(map_gains, axis=0).tolist()))
        return result
    result = {'platform': info, 'roster_count': len(by_key)}
    for medium in ('vti', 'iso'):
        subset = [k for k in by_key if by_key[k]['medium'] == medium]
        test = [k for k in subset if by_key[k]['split'] == 'test']
        for label, keys in {
                'recurrent_test': test,
                'common_test': [k for k in test if by_key[k]['packet'] == 'outside-fit'],
                'F_G': [k for k in test if k.startswith(('F', 'G'))],
                'probes': [k for k in subset if by_key[k]['split'] == 'probe'],
                }.items():
            if keys:
                result[label+'_'+medium] = one(keys)
    return result


def report(write):
    rows, info, host, pending = scores()
    summary = summarize(rows, info, host)
    summary['pending'] = pending
    if pending:
        print('Partial analysis only.', len(pending), 'cases outstanding.')
    fp = io.StringIO()
    writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    for f, data in [('scores.csv', fp.getvalue()),
                    ('summary.json', json.dumps(summary, indent=2, allow_nan=False)+'\n')]:
        if write:
            (HERE/f).write_text(data)
        elif f.endswith('.csv'):
            actual = list(csv.DictReader((HERE/f).read_text().splitlines()))
            assert len(actual) == len(rows)
            for record, orig in zip(actual, rows):
                for col, v in orig.items():
                    if isinstance(v, float):
                        np.testing.assert_allclose(float(record[col]), v, rtol=1e-10)
                    else:
                        assert record[col] == str(v)
        else:
            orig = json.loads((HERE/f).read_text())
            assert set(orig) == set(summary)
            for k, v in summary.items():
                if not isinstance(v, dict) or k == 'platform':
                    assert orig[k] == v
                    continue
                assert all(orig[k][f] == v[f] for f in ('cases', 'n', 'maps'))
                for key in (*ARMS, 'paired_gain_pct', 'jepa_wins', 'map_gain_pct'):
                    for name, val in v[key].items():
                        np.testing.assert_allclose(orig[k][key][name], val, rtol=1e-10)
    print('Recomputed', len(rows), 'forecast scores from squared norms.')
    expected = json.loads((HERE/'replication_reference.json').read_text())['fractional_errors']
    differences = []
    for r in rows:
        k = r['case']
        if k in expected:
            got = np.array([r['full_3d_pct'], r['full_line_pct']])/100
            saved = expected[k][r['arm'] + str(r['seed'])]
            differences.append(np.max(np.abs(got-saved)))
    if differences:
        print('F/G replay against prior full-record measurements.',
              len(differences), 'forecast pairs of volume and line, max absolute error-ratio discrepancy',
              f'{max(differences):.3g}')
        if max(differences) > 1e-6:
            print('Investigate numerical or implementation differences before comparing scores.')
    for k, v in summary.items():
        if 'test' in k or 'F_G' in k:
            print(k, v['n'], *(f'{a}: {v[a]["full_3d_pct"]:.3f}% full, '
                  f'{v[a]["late_3d_pct"]:.3f}% late, {v[a]["seconds"]:.3f} s' for a in ARMS))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--run', action='store_true', help='Compute all forecasts using local FD fields.')
    cli.add_argument('--resume', action='store_true', help='Reuse per-case forecasts from controls/.runs.')
    cli.add_argument('--wait', type=int, default=0, help='Seconds to wait for outstanding references.')
    cli.add_argument('--collect', action='store_true', help='Verify and publish the complete local run.')
    cli.add_argument('--partial', action='store_true',
                     help='Allow --collect to report partial results with missing cases identified.')
    args = cli.parse_args()
    check_weights()
    if args.run or args.collect:
        sys.path.insert(0, str(ROOT))
        from geology import roster
        keys = sorted(roster.keys(), key=lambda k: k not in PROBES)
        if args.run:
            run(keys, roster, args)
        if args.collect:
            collect(keys, roster, args.partial)
    if not args.run or args.collect:
        report(args.collect)


if __name__ == '__main__':
    main()
