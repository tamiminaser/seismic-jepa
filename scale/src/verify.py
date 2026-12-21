"""Check the saved experiment and training split without running the wave solver."""
import csv
import json
import numpy as np

from basis import BASIS_IDS, TRAIN_IDS, SIZES, RANKS, basis_record, fit_record, training_ids
from earth import ROCK, ROOT, SHOTS, earth
from sampling import angular, survey

out = ROOT / 'results'


def load(file):
    return json.loads((out / file).read_text())


def check(x, y, tol=1.e-9):
    np.testing.assert_allclose(x, y, rtol=tol, atol=1.e-12, equal_nan=False)


def relative(x, y):
    a, b = x.astype(float), y.astype(float)
    den = np.linalg.norm(b)
    if not (np.isfinite(a).all() and np.isfinite(den) and den > 0):
        raise ValueError('Invalid prediction or zero-energy reference')
    return np.linalg.norm(a-b) / den


def physical_checks():
    for patch in (False, True):
        a = earth(SHOTS['R1'], patch=patch)
        fine = earth(SHOTS['R1'], 2, patch=patch)
        np.testing.assert_array_equal(a, fine[::2, ::2, ::2])
    a = earth(SHOTS['R1'])
    assert np.where(a == 9)[0].min()*32 == 640
    assert max(np.ptp(np.where(x == 9)[1]) for x in a if (x == 9).any())*32 == 1344
    assert set(np.unique(a)) == set(range(len(ROCK)))

    # Measurements quoted in the sector description are based on sample centers.
    for label, extent in ((2, (384, 608)), (5, (800, 1600))):
        z = np.where(a == label)[0]
        assert (z.min()*32, z.max()*32) == extent
    channel = np.count_nonzero(a == 2, axis=0)*32
    assert np.median(channel[channel > 0]) == 128
    assert np.where(a == 8)[0].min()*32 == 1728
    for depth, span in ((640, 192), (1024, 1152), (2528, 1344)):
        assert np.ptp(np.where(a[depth//32] == 9)[1])*32 == span
    # The 8 m subvolume and its R1 parent must also coincide at every
    # shared node. Its origin in R1 is (864, 2144, 0) metres.
    window = earth(SHOTS['R1'], patch=True)
    np.testing.assert_array_equal(window[::4, ::4, ::4], a[:20, 67:79, 27:39])
    assert not np.any(window == 9)
    for key, params in SHOTS.items():
        if key.startswith(('R','N')):
            x, y, z = params[4:7]
            assert earth(params)[z, y, x] == (2 if key == 'N1' else 1)

    speeds = angular()
    slowest = min(s['min_phase'] for s in speeds)
    fastest = max(s['max_phase'] for s in speeds)
    check(slowest, 1280)
    assert fastest*.0025/32*np.sqrt(3)*7/6 < 1
    assert min(slowest/(32*2.78*shot[7]) for shot in SHOTS.values()) >= 6
    sampling = load('sampling.json')
    for saved, calc in zip(sampling['rock'], speeds, strict=True):
        assert saved['rock'] == calc['rock']
        for field in ['min_phase', 'max_phase']:
            check(saved[field], calc[field])
    for saved, calc in zip(sampling['dispersion'], survey(), strict=True):
        assert saved['case'] == calc['case']
        for field in ['h', 'dt', 'f', 'vs', 'order', 'ppw_peak', 'ppw_edge']:
            check(saved[field], calc[field])
        for band in ('edge', 'peak'):
            if calc[band] is None:
                assert saved[band] is None
            else:
                for field in ('phase_error_pct', 'group_error_pct'):
                    check(saved[band][field], calc[band][field])
        if saved['case'].startswith(('sector', 'fine', 'half', 'patch')):
            assert saved['ppw_edge'] >= 6 and abs(saved['edge']['phase_error_pct']) < .25
    print('Nested material grids, VTI speeds, Courant and dispersion checks passed')


def split_checks():
    # Exercise the input guard independently of the existence of training files.
    assert training_ids(reversed(BASIS_IDS)) == list(BASIS_IDS)
    assert training_ids(reversed(TRAIN_IDS), require_all=True) == list(TRAIN_IDS)
    for keys, full in [([], False), (['T1', 'T1'], False), (['T13'], False),
                       (TRAIN_IDS[:-1], True), (TRAIN_IDS[:-1]+('T1',), True)]:
        with np.testing.assert_raises(ValueError):
            training_ids(keys, require_all=full)
    for key in ('V1', 'R1', 'N1', '../T1'):
        with np.testing.assert_raises(ValueError):
            training_ids(['T1', key])
        with np.testing.assert_raises(ValueError):
            training_ids(TRAIN_IDS[:-1]+(key,), require_all=True)


def fit_check():
    split_checks()
    metadata = load('basis.json')
    assert metadata['origin'] in ('training', 'retrospective')
    assert metadata['encoder'] == basis_record(BASIS_IDS, out), 'Wrong study basis or input IDs'
    assert metadata['correction'] == fit_record(TRAIN_IDS, out), 'Stale training artifacts'
    basis = np.fromfile(out / 'basis.bin', '<f4')
    assert np.isfinite(basis).all()
    for axis, (n, q) in enumerate(zip(SIZES, RANKS, strict=True)):
        b = basis[:n*q].reshape(n, q).astype(float)
        basis = basis[n*q:]
        if axis != 2:
            assert not np.any(b[:2]), 'Nonzero lateral termination'
        assert not np.any(b[-2:]), 'Nonzero outer termination'
        np.testing.assert_allclose(b.T @ b, np.eye(q), atol=2e-6)
    assert not basis.size

    record = load('fit.json')
    assert record['keys'] == list(TRAIN_IDS)
    X = np.load(out / 'gram.npy')
    assert X.shape == (12, 4, 9, 9) and np.isfinite(X).all()
    check(X, X.swapaxes(-1, -2))
    # Each block is a Gram matrix. Allow only roundoff below zero.
    eigenvalues = np.linalg.eigvalsh(X)
    assert np.all(eigenvalues[..., 0] >= -1.e-12 * eigenvalues[..., -1])
    G = X.mean(axis=(0, 1))
    H = G[1:, 1:]
    check(record['relative_penalty'], .01)
    check(record['condition'], np.linalg.cond(H), 1.e-6)
    ridge = .01 * np.trace(H) / 8
    w = np.linalg.solve(H+ridge*np.eye(8), -G[1:, 0])
    check(ridge, record['ridge'])
    check(w, record['weights'])
    check(w, np.loadtxt(out / 'weights.txt'))
    for name, v in [('fixed', np.ones(8)), ('zero', np.zeros(8)), ('learned', w)]:
        b = np.r_[1, v]
        check(np.sqrt(b @ G @ b), record[name])
    print(f"POD factors checked ({metadata['origin']} metadata). Refit eight weights from 48 pairs.")


def score_rows():
    rows = {}
    with (out / 'scores.csv').open(newline='') as file:
        for row in csv.DictReader(file):
            key = row['case']
            pair = (key, row['method'])
            assert pair not in rows, f'Duplicate score row {pair}'
            rows[pair] = row
            shot = SHOTS[key]
            fields = ['width_control_m', 'throw_m', 'fold_m', 'channel_m',
                      'sx_m', 'sy_m', 'sz_m', 'peak_hz']
            check([float(row[k]) for k in fields], [*shot[:4], *(v*32 for v in shot[4:7]), shot[7]])
            assert row['source'] == shot[8], f'Wrong source type for {key}'
    return rows


def scores_check():
    scores = load('scores.json')
    assert list(scores) == [k for k in SHOTS if k.startswith(('V', 'N', 'R'))]
    rows = score_rows()
    # Older curve files used six significant digits. Fresh runs store twelve.
    tol = 6e-6 if load('basis.json')['origin'] == 'retrospective' else 1e-9
    assert set(rows) == {(k, m) for k in scores for m in scores[k]} and len(rows) == 66
    names = ['zero', 'fixed', 'learned', 'fixed_detail', 'learned_detail']
    columns = {'volume':'volume_pct', 'line':'line_pct', 'last':'final_pct',
               'worst':'max_frame_pct', 'latent':'embedding_displacement_pct'}
    evaluation = []
    with np.load(out / 'lines.npz') as lines:
        for key, run in scores.items():
            methods = ['learned', 'learned_detail'] if key.startswith('V') else names
            assert sorted(run) == sorted(methods)
            energy = lines[key+'_energy']
            ref = lines[key+'_reference']
            assert energy.shape == (30,) and np.isfinite(energy).all() and (energy > 0).all()
            assert ref.shape == (30, 96)
            for m, d in run.items():
                curve = np.array(d['curve'])
                assert curve.shape == (30,) and np.isfinite(curve).all() and (curve >= 0).all()
                check(np.sqrt(np.average(curve**2, weights=energy)), d['volume'], tol)
                check(max(curve), d['worst'], tol)
                check(curve[-1], d['last'], tol)
                pred = lines[key+'_'+m]
                assert pred.shape == ref.shape
                check(relative(pred, ref), d['line'], 2e-6)
                check(d['latent'], run[m.split('_')[0]]['latent'])
                for field, col in columns.items():
                    assert d[field] >= 0 and abs(d[field]*100-float(rows[key, m][col])) < 5.1e-8
            if not key.startswith('V'):
                evaluation.append([run[m]['volume'] for m in names])
    assert len(evaluation) == 12
    print('Checked 66 score records, shot definitions and receiver gathers')
    print('Evaluation medians (%)', dict(zip(names, (np.median(evaluation, axis=0)*100).round(5).tolist())))


def grid_check():
    d = load('grid.json')
    with np.load(out / 'grid.npz') as g:
        sums, fields, samples = g['sums'], g['line'], g['sample_sums']
    assert sums.shape == (8, 30) and np.isfinite(sums).all() and (sums >= 0).all()
    assert fields.shape == (4, 30, 96) and samples.shape == (2, 30)
    blocks = sums.sum(axis=1)
    assert min(blocks[[3, 4, 6]]) > 0
    x, y, l, t = fields
    for name, i, j, a, b in [('base_fine', 0, 4, x, y), ('learned_base', 1, 3, l, x),
                              ('learned_fine', 2, 4, l, y), ('base_halfdt', 5, 6, x, t),
                              ('halfdt_fine', 7, 4, t, y)]:
        check(np.sqrt(blocks[i]/blocks[j]), d['volume'][name])
        check(relative(a, b), d['line'][name])
    # Reconstruct the centered correlation from sums and squared distances.
    n = 30*39*48*48*3
    sx, sy = samples.sum(axis=1)
    xy = (blocks[3]+blocks[4]-blocks[0]) / 2
    centered = blocks[3:5] - np.square([sx, sy])/n
    assert min(centered) > 0
    check((xy-sx*sy/n)/np.sqrt(np.prod(centered)), d['volume']['correlation'])
    check(np.corrcoef(x.ravel(), y.ravel())[0, 1], d['line']['correlation'])
    with np.load(out / 'lines.npz') as lines:
        check(x, lines['R1_reference'])
        check(l, lines['R1_learned_detail'])
    print('Full-sector grid test verified', d['volume'])


def patch_check():
    summary = load('patch.json')
    assert summary['spacing_m'] == [8, 4] and summary['dt_ms'] == [0.625, 0.3125]
    assert summary['receiver_count'] == 48 and summary['output_interval_ms'] == 5
    assert summary['windows_ms'] == {'full':[0, 300], 'late':[130, 300]}
    with np.load(out / 'patch.npz') as patch:
        for f in (12, 16):
            x, y = patch[f'coarse{f}'], patch[f'fine{f}']
            assert x.shape == y.shape == (61, 48)
            metrics = summary['relative_l2'][str(f)]
            check(relative(x, y), metrics['full'])
            check(relative(x[26:], y[26:]), metrics['late'])
            print(f, 'Hz local grid difference (%)', 100*metrics['full'], 'late', 100*metrics['late'])


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Enable Python assertions to run this audit.')
    physical_checks()
    fit_check()
    scores_check()
    grid_check()
    patch_check()
    from domain import check_domain
    from axis_test import check_axis
    from traces import check_traces
    from ablations import main as check_ablations
    from consistency import check_consistency
    check_consistency()
    from report import update
    update(check=True)
    check_domain()
    check_axis()
    check_traces()
    check_ablations(['--check'])
