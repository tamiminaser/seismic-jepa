"""Recompute mixed-training tables from norm records and four reflection probes."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from controls.compare import error
from reflections.analyze import score as reflection_score

WEIGHTS = HERE / 'weights'
FIELDS = ('full_3d_pct', 'late_3d_pct', 'full_line_pct', 'late_line_pct')
METHODS = ('primary_jepa', 'primary_direct', 'mixed_jepa', 'mixed_direct')
PROBES = ('P1', 'P2', 'P1i', 'P2i')
TEST = ([f'{a}{j}' for a,n in [('N',3),('B',9),('Y',3),('W',6),('F',8),('G',8)]
         for j in range(1,n+1)] + [f'X{i:02d}' for i in range(1,13)])


def require(test, label):
    if not test:
        raise ValueError(label)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protocol():
    meta = json.loads((WEIGHTS/'training.json').read_text())
    bases = [f'{a}{j}' for a,n in [('T',12),('D',3),('Z',6)] for j in range(1,n+1)]
    require(meta['cases'] == bases + [k+'i' for k in bases], 'Unexpected training inputs')
    require(set(meta['maps']) == set(bases) and len(set(meta['maps'].values())) == 18,
            'Check training grids')
    require(set(meta['fd_sha256']) == set(meta['cases']), 'Training FD hashes incomplete')
    for k in bases:
        for product in ('vol', 'line'):
            require(meta['fd_sha256'][k][product] != meta['fd_sha256'][k+'i'][product],
                    f'{k} duplicate FD pair')
    require(meta['seed'] == 17 and meta['rows_per_case'] == 3750 and
            meta['transition_samples'] == 157500 and meta['edge_samples_per_direction'] == 60000
            and meta['penalty'] == .06, 'Training budget changed')
    for method in METHODS:
        mode, arm = method.split('_')
        folder = WEIGHTS if mode == 'mixed' else ROOT/'model/weights'
        require(digest(folder/f'{arm}_17.npz') == meta['checkpoints'][method], method)
    return meta


def collect(keys):
    data = {}
    for k in keys:
        path = HERE / '.runs' / (k+'.npz')
        with np.load(path, allow_pickle=False) as raw:
            data.update({k+'__'+field: raw[field] for field in raw.files})
    return data


def read(data, meta, partial=False):
    fit_id = digest(WEIGHTS/'training.json')
    keys = [s[:-5] for s in data if s.endswith('__key')]
    all_cases = set(PROBES) | set(TEST) | {k+'i' for k in TEST}
    require(set(keys) <= all_cases and (partial or set(keys) == all_cases), 'Check test roster')
    rows = []
    layouts = {}
    for k in keys:
        def get(s):
            return data[k+'__'+s]
        require(str(get('key')) == k and str(get('fit_id')) == fit_id, k)
        require(sorted(get('order').tolist()) == sorted(METHODS), k+' methods')
        base = k.removesuffix('i')
        grid = str(get('map_id'))
        require(layouts.setdefault(base, grid) == grid, k+' changed map')
        require(grid not in meta['maps'].values(), k+' development map reused')
        for method in METHODS:
            v, l = get(method+'_v'), get(method+'_l')
            for array, tag, count in ((v,'v',70),(l,'l',140)):
                require(array.shape == (2, count) and np.isfinite(array).all()
                        and (array >= 0).all(), f'{k} norm data')
                np.testing.assert_array_equal(array[0], get('primary_jepa_'+tag)[0])
            seconds = float(get(method+'_seconds'))
            require(0 < seconds < np.inf, k+' timing')
            rows.append(dict(case=k, medium='iso' if k.endswith('i') else 'vti',
                             role='probe' if k in PROBES else 'test', map_id=grid,
                             method=method, seed=17, full_3d_pct=error(v),
                             late_3d_pct=error(v,50), full_line_pct=error(l),
                             late_line_pct=error(l,100), seconds=seconds))
    return rows


def compare(rows):
    """Summarize individual shots, then check sensitivity to repeated source layouts."""
    by_key = {(r['case'], r['method']): r for r in rows}
    keys = [r['case'] for r in rows if r['method'] == METHODS[0]]
    grids = np.array([by_key[k, METHODS[0]]['map_id'] for k in keys])
    result = {'n': len(keys), 'maps': len(set(grids)), 'cases': keys}
    errors = {}
    for method in METHODS:
        values = np.array([[by_key[k,method][f] for f in (*FIELDS,'seconds')] for k in keys])
        result[method] = dict(zip((*FIELDS,'seconds'), np.median(values, axis=0).tolist()))
        errors[method] = values[:, :4]
    for label, candidate, reference in [
        ('training_jepa', 'mixed_jepa', 'primary_jepa'),
        ('training_direct', 'mixed_direct', 'primary_direct'),
        ('jepa_primary', 'primary_jepa', 'primary_direct'),
        ('jepa_mixed', 'mixed_jepa', 'mixed_direct')]:
        gain = 100 * (1-errors[candidate] / errors[reference])
        per_grid = np.stack([gain[grids == d].mean(0) for d in np.unique(grids)])
        result[label] = {
            'median_gain_pct': dict(zip(FIELDS, np.median(gain, axis=0).tolist())),
            'map_gain_pct': dict(zip(FIELDS, np.median(per_grid, axis=0).tolist())),
            'wins': dict(zip(FIELDS, (gain > 0).sum(0).tolist()))}
    return result


def summarize(rows, data, partial=False):
    tables = {}
    for medium, suffix in [('vti',''),('iso','i')]:
        take = [r for r in rows if r['medium'] == medium and r['role'] == 'test']
        if take:
            table = compare(take)
            require(partial or (table['n'] == 49 and table['maps'] == 43),
                    'Unanticipated held-out test layout')
            tables[medium] = table
        if not all(k+suffix+'__key' in data for k in ('P1','P2')):
            continue
        table = {}
        for trace, depth in [('probe',832), ('receiver',160)]:
            def delta(method):
                a, b = [data[k+suffix+'__'+method+'_'+trace].astype(float) for k in ('P1','P2')]
                return a-b
            table[trace] = {m: reflection_score(delta(m), delta('fd'), depth) for m in METHODS}
        tables['probe_'+medium] = table
    return tables


def outputs(rows, tables):
    f = io.StringIO()
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return {'scores.csv': f.getvalue(),
            'summary.json': json.dumps(tables, indent=2, allow_nan=False)+'\n'}


def show(tables):
    for medium in ('vti','iso'):
        if medium not in tables:
            continue
        result = tables[medium]
        print(medium, result['n'], 'of 49 test cases', result['maps'], 'grids')
        print('Seed 17             Full 3D    Late 3D       Line  Late line  Time (s)')
        for label in METHODS:
            print(f'{label:<16}' + ''.join(f'{result[label][f]:11.4f}' for f in (*FIELDS,'seconds')))
        for label in ('training_jepa','training_direct','jepa_primary','jepa_mixed'):
            print(f'{label:<16}' + ''.join(
                f'{result[label]["median_gain_pct"][f]:11.4f}' for f in FIELDS), 'paired gains (%)')
        probe = tables.get('probe_'+medium)
        if probe:
            print('Central P1−P2 832 m error (%)', *(f'{m} {probe["probe"][m]["error_pct"]:.2f}'
                                                      for m in METHODS))


def publish(keys, meta):
    require(meta == protocol(), 'Training metadata inconsistent')
    data = collect(keys)
    rows = read(data, meta)
    tables = summarize(rows, data)
    out = outputs(rows, tables)
    tmp = HERE/'measurements.tmp.npz'
    np.savez_compressed(tmp, **data)
    tmp.replace(HERE/'measurements.npz')
    for path, text in out.items():
        (HERE/path).write_text(text)
    show(tables)


def crosscheck(data, rows):
    """Check FD hashes and primary seed-17 errors against the main experiment."""
    with np.load(ROOT/'results/measurements.npz', allow_pickle=False) as other:
        for case, fields in protocol()['fd_sha256'].items():
            for product, fingerprint in fields.items():
                require(str(other[case+'__'+product+'_hash']) == fingerprint, case+' training FD')
        checked = 0
        for r in rows:
            method = r['method']
            if not method.startswith('primary_'):
                continue
            key = r['case']+'__'
            arm = method.split('_')[1]
            for f in ('vol_hash','line_hash'):
                require(str(data[key+f]) == str(other[key+f]), key+f)
            for tag in ('v','l'):
                old = other[key+arm+'_17_'+tag][:2]
                new = data[key+method+'_'+tag]
                np.testing.assert_allclose(old[0], new[0], atol=0, rtol=1e-12)
                np.testing.assert_allclose(old[1], new[1], atol=0, rtol=2e-6)
            checked += 1
        print('Verified hashes and per-time norms against', checked, 'primary predictions.')


def same(a, b):
    if isinstance(a, dict):
        require(set(a) == set(b), 'Table keys changed')
        for k in a:
            same(a[k], b[k])
    elif isinstance(a, (float, np.floating)):
        np.testing.assert_allclose(a, float(b), rtol=1e-10, atol=1e-12)
    else:
        require(a == b, 'Unexpected text or counts in result tables')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--crosscheck', action='store_true', help='Compare to the main results archive')
    p.add_argument('--scratch', action='store_true', help='Show available local results only')
    args = p.parse_args()
    meta = protocol()
    if args.scratch:
        keys = sorted(k.stem for k in (HERE/'.runs').glob('*.npz') if '.tmp.' not in k.name)
        print('Provisional scratch set with', len(keys), 'of 102 cases')
        data = collect(keys)
    else:
        with np.load(HERE/'measurements.npz', allow_pickle=False) as record:
            data = dict(record)
    rows = read(data, meta, args.scratch)
    tables = summarize(rows, data, args.scratch)
    if not args.scratch:
        same(tables, json.loads((HERE/'summary.json').read_text()))
        with (HERE/'scores.csv').open() as stream:
            saved = list(csv.DictReader(stream))
        require(len(saved) == len(rows), 'CSV row count')
        for row, stored in zip(rows, saved):
            stored['seed'] = int(stored['seed'])
            same(row, stored)
        print('Reproduced', len(rows), 'forecast scores from per-time squared norms.')
    if args.crosscheck:
        crosscheck(data, rows)
    show(tables)


if __name__ == '__main__':
    main()
