"""Check the continuation scores from frame norms and derive the error budget."""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'paper/results'
SEEDS = (17, 43, 83)


def measure(frames):
    # Rows are the squared norms of FD, prediction and prediction minus FD.
    assert frames.shape in ((3, 100), (3, 200))
    assert np.isfinite(frames).all() and frames.min() >= 0
    pre, late = np.split(frames.astype(float), [frames.shape[1]*4//5], axis=1)
    a, b, c = late.sum(axis=1)
    f, _, e = frames.sum(axis=1, dtype=float)
    w = a/f
    error = np.sqrt(c/a)
    early = np.sqrt(pre[2].sum()/pre[0].sum())
    np.testing.assert_allclose(e/f, (1-w)*early**2 + w*error**2, rtol=1e-11)
    # Minimize ||FD - g*prediction|| over one real scalar, post hoc.
    cosine = (a+b-c)/(2*np.sqrt(a*b))
    assert abs(cosine) <= 1+1e-10
    optimal = np.sqrt(max(0, 1-cosine**2))
    assert optimal <= error+1e-10
    return np.array([np.sqrt(e/f), error, w, c/e, optimal, early])


def replay(folder, prefix, n, ledger):
    path = ROOT / folder / 'results'
    scores = json.loads((path / ledger).read_text())
    records = {}
    with np.load(path / 'observations.npz') as z:
        for arm in scores['full']:
            rows = []
            for i in range(1, n+1):
                shot = f'{prefix}{i}'
                x = np.mean([[measure(z[f'{shot}_{arm}_{s}_{key}'])
                              for key in ('vol', 'line')] for s in SEEDS], axis=0)
                for k, window in enumerate(('full', 'tail')):
                    stats = scores[window][arm]['shots'][shot]
                    np.testing.assert_allclose(x[:, k], [stats['volume'], stats['line']],
                                               rtol=1e-6, atol=1e-10)
                rows.append(x)
            records[arm] = np.stack(rows)
            for k, window in enumerate(('full', 'tail')):
                stats = scores[window][arm]['median']
                np.testing.assert_allclose(np.median(records[arm][:, :, k], axis=0),
                                           [stats['volume'], stats['line']], rtol=1e-6)
    print(f'{folder}: verified {len(records)*n*len(SEEDS)} forecasts')
    return records


def table(file, header, rows):
    lines = [' & '.join(r'\hd{' + name + '}' for name in header) + r'\\', r'\midrule']
    for label, cells in rows:
        lines.append(label + ''.join(f' & {100*x:.3f}' for x in cells) + r'\\')
    (OUT / file).write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    replay('exchange', 'P', 6, 'accuracy.json')
    replay('horizon', 'Q', 8, 'scores.json')
    r = replay('multiscale', 'R', 8, 'scores.json')
    labels = dict(jepa=r'\rowcolor{mist}\hd{Moving teacher}', free='No agreement',
                  frozen='Frozen teacher', plain='Unprojected motion', state='State loss only',
                  direct='Direct supervision', fixed='Fixed POD messages')
    table('continuation.tex', ['Training', 'Full 3D', 'Late 3D', 'Full line', 'Late line'],
          [(name, np.median(r[key][:, :, :2], axis=0).ravel()) for key, name in labels.items()])
    budget = r['jepa'][:, 0, [2, 3, 5, 0, 1, 4]]
    med = np.median(budget, axis=0)
    table('budget.tex', ['Shot', 'FD share', 'Error share', 'Early', 'Full', 'Late', 'Best gain'],
          [(f'R{i}', row) for i, row in enumerate(budget, 1)]
          + [(r'\rowcolor{mist}\hd{Median}', med)])
    print(f'If early motion were exact, a 3% full error allows {3/np.sqrt(med[0]):.2f}% '
          'late error at median FD share.')

    # Deformation diagnostics are archived per forecast, separate from displacement scores.
    data = json.loads((ROOT / 'recurrent/results/modes.json').read_text())
    keys = ['p_error', 's_error', 'p_direct_error', 's_direct_error']
    tests = ['H1', 'H2', 'H3', 'H4', 'O1', 'O2', 'R1', 'R2']
    rows = []
    for arm, label, seeds in [('jepa30', 'JEPA', SEEDS), ('direct30', 'Direct', SEEDS),
                              ('dmd30', 'DMDc', [17])]:
        values = np.array([[[data[shot][f'{arm}_{seed}'][k] for k in keys] for seed in seeds]
                           for shot in tests]).mean(axis=1)
        assert np.isfinite(values).all() and values.min() >= 0
        rows.append((label + ', H1--H4', np.median(values[:4], axis=0)))
        if arm == 'jepa30':
            stress = [(f'JEPA, {key}', row) for key, row in zip(tests[4:], values[4:])]
        else:
            # Test the stated agreement of whole-record deformation errors on stress shots.
            np.testing.assert_allclose(values[4:, :2], np.stack([s[1][:2] for s in stress]),
                                       rtol=0, atol=.0002)
    table('deformation.tex', ['1A test', 'Divergence', 'Curl', 'P window', 'S window'],
          rows + stress)
