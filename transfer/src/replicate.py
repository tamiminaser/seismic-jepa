"""Paired solver-free replication. Run python transfer/src/replicate.py.

Requires the frozen teacher archive and the full fine.vol / fine.line bank.
All six networks are selected before looking at any test data.
"""
import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'

import hashlib
import json
from pathlib import Path
import platform
import shutil
import tempfile
from unittest.mock import patch

import numpy as np
import torch
import modal
from cases3d import OUT, WORK, TEST, TRAIN, VALID

PAIRS = ((317, 47), (1409, 71))
METHODS = ('modal_field', 'modal_ema', 'modal_future')
METRICS = ('volume', 'late', 'line', 'line_late')


def fingerprint(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def fit(folder, seed, teacher):
    folder.mkdir()
    shutil.copyfile(OUT / 'teachers.npz', folder / 'teachers.npz')
    teachers = {'modal_ema': f'jepa_{teacher}_', 'modal_future': f'future_{teacher}_'}
    with patch.multiple(modal, OUT=folder, SEED=seed, TEACHERS=teachers):
        modal.train(steps=2400, methods=METHODS)
        run = json.loads((folder / 'modal.json').read_text())
        models = {name: modal.load_model(name) for name in METHODS}
    run['teacher_seed'] = teacher
    for name, model in models.items():
        data = run[name]
        data['selected_step'] = 200 * (1 + int(np.argmin(data['history'])))
        data['state_sha256'] = fingerprint(model)
        data['test'] = {}
    return run, models


def evaluate(runs, models):
    from tangents import load
    from score import block, metrics
    if len(TEST) != 12 or set(TEST) & set(TRAIN + VALID):
        raise ValueError('Expected 12 disjoint evaluation shots')
    for key in TEST:
        for ext, count in [('vol', np.prod(modal.SHAPE)), ('line', 140*96)]:
            path = WORK / key / ('fine.' + ext)
            if path.stat().st_size != count*4:
                raise ValueError(f'Incomplete reference {path}')
    for key in TEST:
        truth, sensors = load(key, 'fine')
        # Reuse geometry and material inputs, with identical inference batches.
        terms = tuple(modal.inputs(key, modal.points()))
        for run, fitted in zip(runs, models):
            for name, model in fitted.items():
                with patch.object(modal, 'inputs', return_value=terms):
                    volume = modal.predict(model, key)
                line = modal.predict_line(model, key)
                row = metrics(block(truth, volume), sensors, line)
                run[name]['test'][key] = {m: float(row[m]) for m in METRICS}
                del volume
        del terms
        print('Scored', key, flush=True)
    for run in runs:
        run['summary'] = {}
        for m in METRICS:
            values = {name: np.array([run[name]['test'][k][m] for k in TEST])
                      for name in METHODS}
            run['summary'][m] = {
                'median': {name: float(np.median(x)) for name, x in values.items()},
                'ema_wins': {name: int((values['modal_ema'] < x).sum())
                             for name, x in values.items() if name != 'modal_ema'},
            }


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    runs, models = [], []
    with tempfile.TemporaryDirectory(dir=WORK) as temp:
        for seed, teacher in PAIRS:
            run, fitted = fit(Path(temp) / str(seed), seed, teacher)
            runs.append(run)
            models.append(fitted)
    print('All six validation-selected predictors frozen.', flush=True)
    evaluate(runs, models)
    result = dict(
        command='python transfer/src/replicate.py',
        python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
        threads=1, methods=METHODS, test=TEST,
        teachers_sha256=hashlib.sha256((OUT/'teachers.npz').read_bytes()).hexdigest(),
        design='Paired predictor and teacher seed changes, not a factorial design. '
               'The predictor seed also controls sampling. Cases repeat across seeds.',
        selection='Minimum pooled validation relative L2 on a fixed within-seed sample '
                  'every 200 updates. Validation entries are full volumes at that step.',
        evaluation='Relative L2 by shot. Late volume starts at index 40 and late line at 80. '
                   'All six checkpoints frozen before any test data access.',
        runs=runs)
    (OUT / 'replicates.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
