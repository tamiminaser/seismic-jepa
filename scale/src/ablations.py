"""Recompute one-step ablations, geometric overlap and paired rollout effects.

Run with --check to test the calculations against the published JSON and TeX.
Only the archived training Gram matrices are used to fit coefficients. The
30-output effects are read separately and never used to choose a model.
"""
import argparse
import json

import numpy as np

from earth import ROOT, SHOTS, earth

RESULTS = ROOT / 'results'
TRAIN = [f'T{i}' for i in range(1, 13)]
BASIS_SHOTS = TRAIN[:4]
EVAL = [f'N{i}' for i in range(1, 4)] + [f'R{i}' for i in range(1, 10)]
# Each column of B expands one free parameter to the original eight weights.
MODELS = {
    'None': np.zeros(8),
    'Unit weights': np.ones(8),
    'One gain': np.ones((8, 1)),
    'Shared across fields': np.vstack([np.eye(4)] * 2),
    'Displacement only': np.eye(8)[:, :4],
    'Separate fields': np.eye(8),
}
PENALTIES = (0., 0.0001, 0.001, 0.01, 0.1, 1.)
ENDPOINTS = {
    'Displacement embedding': ('latent', ''),
    'Linear volume': ('volume', ''),
    'Volume with detail': ('volume', '_detail'),
    'Linear receiver line': ('line', ''),
    'Receiver line with detail': ('line', '_detail'),
}


def read(name):
    return json.loads((RESULTS / name).read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-8, atol=1e-12)


def fit(gram, basis, multiplier):
    if basis.ndim == 1:  # Fixed baselines have no fitted parameters.
        return basis
    h = gram[1:, 1:]
    beta = multiplier * np.trace(h) / 8
    # Keep the same penalty on the EXPANDED vector for all tied models.
    lhs = basis.T @ (h + beta * np.eye(8)) @ basis
    weights = basis @ np.linalg.solve(lhs, -basis.T @ gram[1:, 0])

    # Independent numerical check via a square root of the augmented Gram.
    # R.T @ R = gram. Column zero is the uncorrected residual.
    r = np.linalg.cholesky(gram).T
    design = np.vstack([r[:, 1:] @ basis, np.sqrt(beta) * basis])
    target = np.r_[-r[:, 0], np.zeros(8)]
    direct = np.linalg.lstsq(design, target, rcond=None)[0]
    close(weights, basis @ direct)
    return weights


def loss(gram, w):
    v = np.r_[1., w]
    return v @ gram @ v


def one_step(samples, basis, multiplier):
    pooled = samples.mean(axis=(0, 1))
    w = fit(pooled, basis, multiplier)
    held = {}
    # Exclude an entire shot, never selected time pairs. T1--T4 supplied
    # encoder snapshots, so none can be counted as a held-out example.
    for i, key in enumerate(TRAIN):
        if key in BASIS_SHOTS:
            continue
        training = np.delete(samples, i, axis=0).mean(axis=(0, 1))
        w_fold = fit(training, basis, multiplier)
        held[key] = 100 * np.sqrt(loss(samples[i].mean(axis=0), w_fold))
    rms = np.sqrt(np.mean(np.square(list(held.values()))))
    if basis.ndim == 1:
        close(rms, 100 * np.sqrt(loss(samples[4:].mean(axis=(0, 1)), w)))
    return dict(free_parameters=0 if basis.ndim == 1 else basis.shape[1],
                full_fit_weights=w.tolist(), full_fit_norm=np.linalg.norm(w),
                train_pct=100 * np.sqrt(loss(pooled, w)), held_pct=rms,
                held_by_shot_pct=held)


def ablations():
    samples, record = np.load(RESULTS / 'gram.npy'), read('fit.json')
    require(record['keys'] == TRAIN, 'Expected T1--T12 training data in order')
    require(samples.shape == (12, 4, 9, 9) and np.isfinite(samples).all(),
            'Expected 48 finite augmented Gram matrices')
    close(samples, samples.swapaxes(-1, -2))
    require(np.linalg.eigvalsh(samples).min() > -1e-17, 'Indefinite Gram matrix')
    multiplier = record['relative_penalty']
    models = {name: one_step(samples, b, multiplier) for name, b in MODELS.items()}
    full = MODELS['Separate fields']
    ridge = {str(p): one_step(samples, full, p) for p in PENALTIES}
    for name, key in [('None', 'zero'), ('Unit weights', 'fixed'), ('Separate fields', 'learned')]:
        close(models[name]['train_pct'], 100 * record[key])
    close(models['Separate fields']['full_fit_weights'], record['weights'])
    close(models['Separate fields']['full_fit_weights'], np.loadtxt(RESULTS / 'weights.txt'))
    h = samples.mean(axis=(0, 1))[1:, 1:]
    beta = multiplier * np.trace(h) / 8
    close(beta, record['ridge'])
    penalized = h + np.eye(8) * beta
    return dict(basis_shots=BASIS_SHOTS, training_shots=TRAIN, relative_penalty=multiplier,
                condition=np.linalg.cond(h), ridge_condition=np.linalg.cond(penalized),
                ridge_effective_df=np.trace(np.linalg.solve(penalized, h)),
                models=models, ridge_sensitivity=ridge)


def overlap():
    training = {k: earth(SHOTS[k]) for k in TRAIN}
    groups = {}
    for k in EVAL:
        groups.setdefault(tuple(SHOTS[k][:4]), []).append(k)
    require(len(groups) == 6, 'Expected six distinct evaluation structures')
    rows = []
    for keys in groups.values():
        volume = earth(SHOTS[keys[0]])
        require(all(np.array_equal(volume, earth(SHOTS[k])) for k in keys[1:]),
                'Geometry changed across source replicates')
        count, nearest = min((int(np.count_nonzero(volume != a)), k) for k, a in training.items())
        require(count > 0, f'Exact train/evaluation geology overlap at {keys[0]}')
        rows.append(dict(cases=keys, nearest=nearest, nodes=volume.size,
                         different_nodes=count, different_pct=100 * count / volume.size))
    return rows


def paired():
    data = read('scores.json')
    rows = {}
    for name, (endpoint, suffix) in ENDPOINTS.items():
        fixed, fitted = np.array([[data[k][m + suffix][endpoint] for k in EVAL]
                                  for m in ('fixed', 'learned')])
        require(np.isfinite([fixed, fitted]).all() and (fixed > 0).all() and (fitted >= 0).all(),
                f'Invalid paired errors for {name}')
        difference = 100 * (fixed - fitted)
        relative = difference / fixed
        close(relative, 100 * (1 - fitted / fixed))
        rows[name] = dict(wins=int(np.sum(difference > 0)), pairs=len(EVAL),
                          median_pp=np.median(difference), median_relative_pct=np.median(relative),
                          min_relative_pct=relative.min(), max_relative_pct=relative.max(),
                          by_shot={k: dict(decrease_pp=d, relative_pct=r)
                                   for k, d, r in zip(EVAL, difference, relative, strict=True)})
    return rows


def tables(report):
    """TeX rows only, for insertion between the paper's table rules."""
    step = report['one_step']
    yield 'models', [[k, str(m['free_parameters']), f"{m['train_pct']:.3f}", f"{m['held_pct']:.3f}"]
                     for k, m in step['models'].items()]
    yield 'ridge', [[f'{float(k):g}', f"{m['full_fit_norm']:.2f}", f"{m['held_pct']:.3f}"]
                    for k, m in step['ridge_sensitivity'].items()]
    yield 'geology', [[' / '.join(r['cases']), r['nearest'], f"{r['different_nodes']:,}",
                       f"{r['different_pct']:.2f}"] for r in report['overlap']]
    yield 'pairs', [[k, f"{r['wins']}/{r['pairs']}", f"${r['median_pp']:.4f}$",
                     f"${r['median_relative_pct']:.2f}$",
                     f"${r['min_relative_pct']:.2f}$ to ${r['max_relative_pct']:.2f}$"]
                    for k, r in report['paired'].items()]


def compare(actual, archived):
    if isinstance(actual, dict):
        require(actual.keys() == archived.keys(), 'Archive schema mismatch')
        for k, v in actual.items():
            compare(v, archived[k])
    elif isinstance(actual, list):
        for a, b in zip(actual, archived, strict=True):
            compare(a, b)
    elif isinstance(actual, str):
        require(actual == archived, 'Archive label mismatch')
    else:
        close(actual, archived)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Check saved outputs without rewriting them')
    args = parser.parse_args(argv)
    schema = {
        'one_step': 'Unpenalized joint latent RMS error in percent. Train uses 48 pairs. Held pools all 32 pairs from T5 through T12, each predicted after omitting its entire shot. T1 through T4 always stay in training. Norms use all 8 expanded weights.',
        'overlap': 'Nearest training material grid by unequal fraction of all physical nodes without padding. Shots with identical geology are grouped.',
        'paired': '30-output errors. For each shot, decrease_pp = 100*(fixed-fitted), relative_pct = 100*(fixed-fitted)/fixed. Positive means improvement. Medians are across 12 configurations, not 12 independent geologies.',
    }
    report = dict(schema=schema, one_step=ablations(), overlap=overlap(), paired=paired())
    if args.check:
        compare(report, read('ablations.json'))
    else:
        (RESULTS / 'ablations.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    for name, rows in tables(report):
        path = RESULTS / f'ablation_{name}.tex'
        body = ''.join(' & '.join(row) + r' \\' + '\n' for row in rows)
        if args.check:
            require(path.read_text() == body, f'Stale TeX rows in {path.name}')
        else:
            path.write_text(body)
        if not args.check:
            print(name + '\n' + body, end='')
    if args.check:
        print('Checked blocked validation, ridge sensitivity, lithology overlap and paired differences')


if __name__ == '__main__':
    main()
