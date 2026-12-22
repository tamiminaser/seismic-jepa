"""Compare warm forecasts with fresh, separate 100-frame CPU FD runs.

Run after horizon/references.py with no concurrent training or simulation.
A normal invocation replays the saved arithmetic without loading any weights.
"""
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import numpy as np
from cases_long import WORK, TEST, shot

PATH = Path(__file__).resolve().parent / 'results' / 'timing.json'
ARMS = ('jepa', 'direct')
SEED = 17


def trial(forecaster, model, q):
    from dynamics import inputs, forecast
    start = perf_counter()
    initial = inputs(forecaster, q, model.depth)
    handoff = perf_counter()
    volume, line = forecast(forecaster, initial, model, 100)
    finish = perf_counter()
    if volume.shape != (100, 39, 48, 48, 3) or line.shape != (200, 96):
        raise ValueError('Expected 100 sampled 3D frames and 200 receiver samples')
    if not np.isfinite(volume).all() or not np.isfinite(line).all():
        raise ValueError('Nonfinite forecast')
    return dict(initialize=handoff-start, forecast=finish-handoff, seconds=finish-start)


def order(i, repeat):
    shift = (i+repeat) % len(ARMS)
    return ARMS[shift:] + ARMS[:shift]


def benchmark(passes):
    from dynamics import Forecaster, model as load
    exe = WORK / 'uniform100'
    if not exe.is_file() or any(not (WORK/k/'info.json').is_file() for k in TEST):
        raise FileNotFoundError('Run python horizon/references.py before timing')
    start = perf_counter()
    forecaster = Forecaster()
    setup = perf_counter()-start
    models, loading = {}, {}
    for arm in ARMS:
        start = perf_counter()
        models[arm] = load(arm, SEED)
        loading[arm] = perf_counter()-start
    # Touch each model before measuring. Every timed call rebuilds all
    # shot-dependent state, even when the preceding arm used the same input.
    for arm in ARMS:
        trial(forecaster, models[arm], shot(TEST[0]))
    runs = {key:{arm:[] for arm in ARMS} for key in TEST}
    for repeat in range(passes):
        for i, key in enumerate(TEST):
            for arm in order(i, repeat):
                runs[key][arm].append(trial(forecaster, models[arm], shot(key)))
        print('Completed warm forecast pass', repeat+1, flush=True)
    # The timer in homogeneous.cpp includes material setup, propagation and
    # sampling. The dash skips writing outputs. Ignore generation timings.
    for key in TEST:
        seconds = float(subprocess.check_output([exe, 'fine', '-'], cwd=WORK/key))
        runs[key]['fd'] = [seconds]
        print(key, 'fresh FD seconds', seconds, flush=True)
    threads = {k:os.environ.get(k) for k in ('VECLIB_MAXIMUM_THREADS',
                                            'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS')}
    return dict(platform=platform.platform(), python=platform.python_version(),
                numpy=np.__version__, thread_environment=threads, seed=SEED,
                passes=passes, volume_frames=100, line_samples=200,
                setup_seconds=setup, load_seconds=loading, runs=runs)


def summarize(runs, passes=3):
    if set(runs) != set(TEST) or passes not in (1, 3):
        raise ValueError('Unexpected shot roster or pass count')
    fd = {}
    for key in TEST:
        times = runs[key]['fd']
        if len(times) != 1 or not 0 < times[0] < np.inf:
            raise ValueError(f'Expected one fresh FD time for {key}')
        fd[key] = times[0]
    summary = dict(fd_seconds=float(np.median(list(fd.values()))))
    fields = ('initialize', 'forecast', 'seconds')
    for arm in ARMS:
        shots = {}
        for key in TEST:
            rows = runs[key][arm]
            if len(rows) != passes:
                raise ValueError(f'Unexpected repeat count for {key} {arm}')
            for row in rows:
                if not all(0 < row[m] < np.inf for m in fields) or not np.isclose(
                        row['seconds'], row['initialize']+row['forecast'], rtol=1e-10, atol=1e-12):
                    raise ValueError(f'Invalid component times for {key} {arm}')
            record = {m:float(np.median([r[m] for r in rows])) for m in fields}
            record['speedup'] = fd[key]/record['seconds']
            shots[key] = record
        median = {m:float(np.median([r[m] for r in shots.values()])) for m in (*fields, 'speedup')}
        summary[arm] = dict(shots=shots, median=median)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', action='store_true', help='Retime and replace the saved evidence')
    parser.add_argument('--passes', type=int, choices=(1, 3), default=3,
                        help='Warm passes per method and shot for --build (default 3)')
    args = parser.parse_args()
    if args.build:
        result = benchmark(args.passes)
        result['summary'] = summarize(result['runs'], args.passes)
        PATH.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    data = json.loads(PATH.read_text())
    if (data['seed'], data['volume_frames'], data['line_samples']) != (SEED, 100, 200):
        raise ValueError('Unexpected benchmark configuration')
    if data['summary'] != summarize(data['runs'], data['passes']):
        raise ValueError('Timing summary disagrees with raw records')
    print('Fresh FD median seconds', data['summary']['fd_seconds'])
    for name in ARMS:
        print(name, data['summary'][name]['median'])
