"""A seed-17 sensitivity to training on the paired isotropic and VTI media.

No primary module state, fit or field is overwritten. Run replay.py afterwards.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from geology import roster
from model import graph
from controls.compare import verify_inputs, groups, ready, norms
from controls.mixed import replay

WORK = HERE / '.runs'
WEIGHTS = HERE / 'weights'
ORIGINAL = ROOT / 'model/weights'
TRAIN_PATH = ROOT / 'model/train.py'
ARMS = ('jepa', 'direct')
SEED = 17
PROBES = ['P1', 'P2', 'P1i', 'P2i']
ROWS = 3750
PENALTY = .06


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write_npz(path, **entries):
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, **entries)
    tmp.replace(path)


def design():
    original = json.loads((ORIGINAL / 'training.json').read_text())
    training = [k for k in roster.keys() if roster.role(k) == 'train']
    if (original['cases'] != training or len(training) != 21 or SEED not in original['seeds']
            or original['penalty'] != PENALTY or not set(ARMS).issubset(original['arms'])):
        raise ValueError('Primary training protocol changed')
    mixed = training + [k + 'i' for k in training]
    if any(roster.role(k) != 'paired' for k in mixed[21:]):
        raise ValueError('Paired training data missing')
    test = [k for k in roster.keys() if roster.role(k) == 'test']
    if set(mixed).intersection(test + PROBES) or len(test) != 98:
        raise ValueError('Invalid test partition')
    if any(roster.role(k) != 'probe' for k in PROBES):
        raise ValueError('Unexpected probe')
    return mixed, PROBES + test


def private_trainer(cases):
    # The trainer refers to its module-level TRAIN in three functions. Load
    # a private instance so the primary training constants are never altered.
    spec = importlib.util.spec_from_file_location('_paired_training', TRAIN_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if module.TRAIN != cases[:21] or module.designs.__defaults__ != (7500,):
        raise ValueError('Unexpected primary training parameters')
    module.TRAIN = list(cases)
    return module


def validate(k):
    q = roster.shot(k)
    verify_inputs(k, q)
    if (groups(k, q) == 'iso') != k.endswith('i'):
        raise ValueError(f'Unexpected anisotropy for {k}')
    return q


def wall():
    return time.strftime('%H:%M:%S')


def check_pair(k):
    v, i = validate(k), validate(k + 'i')
    if v.hz != i.hz:
        raise ValueError(f'Changed frequency for {k}')
    for a, b in ((v.ids, i.ids), (v.table[:, :3], i.table[:, :3]),
                 (v.xyz_m, i.xyz_m), (v.f, i.f), (v.M, i.M)):
        np.testing.assert_array_equal(a, b)
    return hashlib.sha256(v.ids).hexdigest()


def fit(cases):
    t = private_trainer(cases)
    WEIGHTS.mkdir(exist_ok=True)
    start = time.perf_counter()
    layouts = {k: check_pair(k) for k in cases[:21]}
    prints = {k: {ext: digest(roster.WORK / k / ('fine.'+ext)) for ext in ('vol','line')}
              for k in cases}
    print(wall(), 'Fitting 42 layered training cases', cases, flush=True)
    tic = time.perf_counter()
    common, z, local = t.data()
    times = {'basis_line_s': time.perf_counter() - tic}
    tic = time.perf_counter()
    sampled = t.designs(z, SEED, rows=ROWS)
    if len(sampled) != 42 or any(len(row[0]) != ROWS for row in sampled):
        raise ValueError('Transition sample budget changed')
    times['design_s'] = time.perf_counter() - tic
    print(wall(), 'Common design ready', times, flush=True)
    for arm in ARMS:
        tic = time.perf_counter()
        weights = t.fit(z, local, sampled, SEED, arm, PENALTY)
        times[arm+'_fit_s'] = time.perf_counter() - tic
        write_npz(WEIGHTS / f'{arm}_17.npz', **common, **weights)
        print(wall(), arm, 'fit', times[arm+'_fit_s'], flush=True)
    times['total_including_input_checks_s'] = time.perf_counter() - start
    meta = dict(cases=cases, maps=layouts, fd_sha256=prints, seed=SEED, arms=list(ARMS),
                penalty=PENALTY, rows_per_case=ROWS, transition_samples=len(cases)*ROWS,
                edge_samples_per_direction=60000, seconds=times, numpy=np.__version__,
                system=platform.system(), machine=platform.machine(),
                train_code_sha256=digest(TRAIN_PATH), graph_code_sha256=digest(Path(graph.__file__)),
                thread_settings={k: os.environ.get(k) for k in
                                 ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS')},
                checkpoints=checkpoints())
    tmp = WEIGHTS / 'training.tmp.json'
    tmp.write_text(json.dumps(meta, indent=2, allow_nan=False)+'\n')
    tmp.replace(WEIGHTS / 'training.json')


def checkpoints():
    return {f'{mode}_{arm}': digest(folder / f'{arm}_17.npz')
            for mode, folder in [('primary', ORIGINAL), ('mixed', WEIGHTS)] for arm in ARMS}


def restore(cases):
    meta = json.loads((WEIGHTS / 'training.json').read_text())
    if (meta['cases'] != cases or meta['seed'] != SEED or meta['checkpoints'] != checkpoints()
            or meta['rows_per_case'] != ROWS or meta['penalty'] != PENALTY):
        raise ValueError('Input design or weights changed. Refit before resuming.')
    models = {}
    for mode, folder in [('primary', ORIGINAL), ('mixed', WEIGHTS)]:
        for arm in ARMS:
            with np.load(folder / f'{arm}_17.npz', allow_pickle=False) as data:
                models[f'{mode}_{arm}'] = dict(data)
        for f in ('basis', 'line', 'scale'):
            np.testing.assert_array_equal(models[mode+'_jepa'][f], models[mode+'_direct'][f])
    return models, meta


def score(k, models, fit_id, order, warm):
    q = validate(k)
    folder = roster.WORK / k
    a = np.memmap(folder / 'fine.vol', '<f4', 'r', shape=(70,39,48,48,3))
    b = np.fromfile(folder / 'fine.line', '<f4').reshape(140,96)
    data = dict(key=k, fit_id=fit_id, map_id=hashlib.sha256(q.ids).hexdigest(),
                order=order, vol_hash=hashlib.sha256(a).hexdigest(),
                line_hash=hashlib.sha256(b).hexdigest())
    if warm:
        for model in models.values():
            graph.predict(q, model)
    if k in PROBES:
        data['fd_probe'] = a[:,12,24,24,2].copy()
        data['fd_receiver'] = b[:,48].copy()
    for label in order:
        tic = time.perf_counter()
        x, y, z = graph.predict(q, models[label])
        data[label+'_seconds'] = time.perf_counter() - tic
        data[label+'_v'] = norms(a, x)
        data[label+'_l'] = norms(b, y)
        if k in PROBES:
            data[label+'_probe'] = x[:,12,24,24,2].copy()
            data[label+'_receiver'] = y[:,48].copy()
        del x, y, z
    write_npz(WORK / (k+'.npz'), **data)


def available(k):
    return (roster.WORK / k / 'complete.json').is_file() and ready(k)


def run(args):
    WORK.mkdir(exist_ok=True)
    cases, keys = design()
    deadline = time.monotonic() + args.wait
    if not args.reuse_weights and not (args.resume and (WEIGHTS/'training.json').exists()):
        last = None
        while missing := [k for k in cases if not available(k)]:
            if missing != last:
                print(wall(), 'Awaiting training references', missing, flush=True)
                last = missing
            if time.monotonic() >= deadline:
                raise TimeoutError('Awaiting training references '+str(missing))
            time.sleep(5)
        fit(cases)
    models, meta = restore(cases)
    fit_id = digest(WEIGHTS/'training.json')
    todo = []
    for k in keys:
        saved = WORK / (k+'.npz')
        if args.resume and saved.exists():
            with np.load(saved, allow_pickle=False) as previous:
                if str(previous['fit_id']) == fit_id and str(previous['key']) == k:
                    continue
        todo.append(k)
    warm = True
    while todo:
        done = []
        for k in todo:
            if not available(k):
                continue
            names = list(models)
            n = keys.index(k) % len(names)
            score(k, models, fit_id, names[n:] + names[:n], warm)
            warm = False
            done.append(k)
            print(wall(), k, len(todo)-len(done), 'remaining', flush=True)
        todo = [k for k in todo if k not in done]
        if todo and not done:
            if time.monotonic() >= deadline:
                raise TimeoutError('Awaiting test references '+str(todo))
            time.sleep(5)
    replay.publish(keys, meta)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--wait', type=int, default=0, help='Time allowance in seconds for pending FD inputs')
    p.add_argument('--resume', action='store_true', help='Reuse completed checkpoints and scores')
    p.add_argument('--reuse-weights', action='store_true', help='Run new predictions using saved weights')
    run(p.parse_args())
