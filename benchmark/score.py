"""Replay the fixed R benchmark. Requires Python 3.12 and NumPy only."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ENGINE = ROOT / 'engine' if (ROOT / 'engine/multiscale').is_dir() else ROOT
DATA = ENGINE / 'multiscale/results'
PLAN = json.loads((HERE / 'manifest.json').read_text())
SHOTS = tuple(PLAN['shots'])
SEEDS = tuple(PLAN['fitting']['seeds'])
MODELS = ('jepa', 'direct')
WINDOWS = PLAN['windows_s']
GRID = PLAN['physical_grid']
PRODUCTS = {'volume': 'u_xyz', 'line': 'uz'}


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def require(test, message):
    if not test:
        raise ValueError(message)


def compare(actual, expected, label):
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-12, err_msg=label)


def measure(norms, bounds):
    """Rows of norms are squared norms of FD, forecast and signed residual."""
    start, stop = bounds
    result = {}
    for product, key in PRODUCTS.items():
        step = PLAN['outputs'][key]['period_s']
        i, j = [round((t - GRID['time_start_s']) / step) for t in (start, stop)]
        data = norms[product]
        require(0 <= i < j <= data.shape[1], 'Window outside sampled times')
        reference, _, residual = data[:, i:j].sum(axis=1)
        require(reference > 0, 'Undefined error because the FD norm is zero')
        result[product + '_pct'] = 100 * np.sqrt(residual / reference)
        result[product + '_fd_share_pct'] = 100 * reference / data[0].sum()
        # An exact forecast has zero residual, so no share is defined.
        total = data[2].sum()
        result[product + '_residual_share_pct'] = 100 * residual / total if total else None
    return result


def assess(norms):
    for product, key in PRODUCTS.items():
        data = norms[product]
        require(data.shape == (3, PLAN['outputs'][key]['shape'][0]), 'Unexpected frame count')
        require(np.isfinite(data).all() and data.min() >= 0, 'Invalid squared norms')
    row = {}
    for name, bounds in WINDOWS.items():
        for key, value in measure(norms, bounds).items():
            if name == 'late' or key in ('volume_pct', 'line_pct'):
                row[name + '_' + key] = value
    bins = []
    dt = PLAN['diagnostic_bin_s']
    left, right = WINDOWS['full']
    for i in range(round((right - left) / dt)):
        start = round(left + i*dt, 8)
        stop = round(start + dt, 8)
        current = measure(norms, (start, stop))
        cumulative = measure(norms, (left, stop))
        bins.append(dict(start_s=start, end_s=stop,
                         **{k: v for k, v in current.items() if 'residual' not in k},
                         cumulative_volume_pct=cumulative['volume_pct'],
                         cumulative_line_pct=cumulative['line_pct']))
    return row, bins


def reduce_rows(rows, operation):
    """Keep missing metrics explicit, including the exact-zero-residual case."""
    return {k: None if any(r[k] is None for r in rows) else float(operation([r[k] for r in rows]))
            for k in rows[0]}


def aggregate(shots):
    require(tuple(shots) == SHOTS, 'Expected R1 through R8 in order')
    by_shot, profiles = {}, []
    for shot, runs in shots.items():
        require(tuple(runs) == SEEDS, 'Missing or reordered training seeds')
        by_shot[shot] = reduce_rows([r[0] for r in runs.values()], np.mean)
        profiles.append([reduce_rows(rows, np.mean) for rows in zip(*(r[1] for r in runs.values()))])
    drift = [reduce_rows(rows, np.median) for rows in zip(*profiles)]
    return by_shot, drift


def summarize(by_shot):
    goal = PLAN['late_goal_pct_per_product_per_shot']
    late = [r for r in by_shot.values()]
    return dict(median=reduce_rows(late, np.median),
                late_volume_passes=sum(r['late_volume_pct'] <= goal for r in late),
                late_line_passes=sum(r['late_line_pct'] <= goal for r in late),
                late_joint_passes=sum(max(r['late_volume_pct'], r['late_line_pct']) <= goal for r in late))


def timing(runs, model):
    spec = PLAN['timing']
    require(len(runs['fd']) == spec['fresh_fd_trials_per_shot'] and
            len(runs[model]) == spec['warm_trials_per_model_per_shot'], 'Unexpected trial counts')
    fd = runs['fd'][0]
    trials = runs[model]
    seconds = [r['seconds'] for r in trials]
    require(all(0 < x < np.inf for x in [fd, *seconds]), 'Invalid timing')
    compare(seconds, [r['initialize'] + r['forecast'] for r in trials], 'Time components')
    elapsed = float(np.median(seconds))
    return dict(warm_s=elapsed, fd_s=fd, fd_over_warm=fd/elapsed)


def replay():
    for path, expected in PLAN['sha256_multiscale'].items():
        require(digest(DATA.parent / path) == expected, f'Frozen evidence changed in {path}')
    references = json.loads((DATA / 'reference.json').read_text())
    require(tuple(references) == SHOTS, 'Reference roster mismatch')
    for name in SHOTS:
        hashes = {k: item['sha256'] for k, item in references[name]['files'].items()}
        require(PLAN['shots'][name]['fd_sha256'] == hashes, f'Reference mismatch for {name}')
    scores = json.loads((DATA / 'scores.json').read_text())
    times = json.loads((DATA / 'timing.json').read_text())
    require(times['seed'] == PLAN['timing']['seed'], 'Timing seed mismatch')
    report = dict(id=PLAN['id'], n_shots=len(SHOTS), seeds=SEEDS, timing_seed=times['seed'],
                  platform=times['platform'], models={})
    table, drift = [], []
    with np.load(DATA / 'observations.npz', allow_pickle=False) as z:
        for model in MODELS:
            cases = {}
            for shot in SHOTS:
                runs = cases[shot] = {}
                for seed in SEEDS:
                    prefix = f'{shot}_{model}_{seed}_'
                    norms = {'volume': z[prefix + 'vol'], 'line': z[prefix + 'line']}
                    for key, suffix in [('volume', 'vol'), ('line', 'line')]:
                        np.testing.assert_array_equal(norms[key][0], z[f'{shot}_jepa_17_{suffix}'][0])
                    runs[seed] = assess(norms)
                    for name in WINDOWS:
                        ledger = scores[{'late': 'tail', 'base_late': 'base'}.get(name, name)]
                        raw = ledger[model]['rows'][shot][str(seed)]
                        for key in PRODUCTS:
                            ref = {'volume': 'late', 'line': 'line_late'}[key] if name == 'base_late' else key
                            compare(runs[seed][0][name + '_' + key + '_pct'], 100 * raw[ref], prefix + name)
            by_shot, profile = aggregate(cases)
            for shot, row in by_shot.items():
                row.update(timing(times['runs'][shot], model))
                table.append(dict(model=model, shot=shot, **row))
            drift.extend(dict(model=model, **row) for row in profile)
            result = report['models'][model] = summarize(by_shot)
            med = result['median']
            for name, ledger in [('full', 'full'), ('late', 'tail')]:
                for key in PRODUCTS:
                    compare(med[name + '_' + key + '_pct'],
                            100 * scores[ledger][model]['median'][key], name + key)
            t = times['summary']
            compare([med['warm_s'], med['fd_s'], med['fd_over_warm']],
                    [t[model]['median']['seconds'], t['fd_seconds'], t[model]['median']['speedup']],
                    'Reported timings')
    values = {m: np.array([r['late_volume_pct'] for r in table if r['model'] == m]) for m in MODELS}
    gain = 100 * (1 - values['jepa'] / values['direct'])
    ci = np.random.default_rng(123).integers(0, len(gain), size=(20000, len(gain)))
    pair = report['paired_late_volume'] = dict(
        jepa_gain_over_direct_pct=float(np.median(gain)), jepa_wins=int((gain > 0).sum()),
        whole_shot_interval_pct=np.percentile(np.median(gain[ci], axis=1), [2.5, 97.5]).tolist())
    archived = scores['comparisons']['tail']['jepa_direct']['volume']
    compare([pair['jepa_gain_over_direct_pct'], *pair['whole_shot_interval_pct']],
            100 * np.array([archived['gain'], *archived['ci']]), 'Paired gains')
    require(pair['jepa_wins'] == archived['wins'], 'Inconsistent win count')
    return report, table, drift


def rounded(value):
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v) for v in value]
    if isinstance(value, float):
        return float(f'{value:.10g}')
    return value


def csv_text(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(rounded(rows))
    return out.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true', help='Check saved tables (default)')
    mode.add_argument('--write', action='store_true', help='Rebuild the three derived tables')
    args = parser.parse_args()
    report, table, drift = replay()
    outputs = {'summary.json': json.dumps(rounded(report), indent=2, allow_nan=False) + '\n',
               'shots.csv': csv_text(table), 'drift.csv': csv_text(drift)}
    for file, contents in outputs.items():
        path = HERE / file
        if args.write:
            path.write_text(contents)
        else:
            require(path.read_text() == contents, f'Stale report {file}')
    for model, data in report['models'].items():
        m = data['median']
        print(f"{model}: full 3D {m['full_volume_pct']:.3f}%, late 3D {m['late_volume_pct']:.3f}%, "
              f"late line {m['late_line_pct']:.3f}%, warm {m['warm_s']:.3f} s, "
              f"FD {m['fd_s']:.3f} s, paired ratio {m['fd_over_warm']:.2f}x at this error.")


if __name__ == '__main__':
    main()
