"""Score a candidate forecast against raw FD outputs, separate from inference."""
import argparse
import json
from pathlib import Path

import numpy as np

from score import (ENGINE, PLAN, PRODUCTS, SEEDS, SHOTS, aggregate, assess, digest,
                   require, rounded, summarize, timing)


def raw_reference(directory, shot):
    """Map the exact reference specified by the benchmark."""
    result = {}
    for key, suffix in [('u_xyz', 'vol'), ('uz', 'line')]:
        path = directory / shot / ('long.' + suffix)
        shape = tuple(PLAN['outputs'][key]['shape'])
        require(path.stat().st_size == 4 * np.prod(shape), f'Incorrect dimensions for {path}')
        require(digest(path) == PLAN['shots'][shot]['fd_sha256'][suffix],
                f'{path} differs from the frozen reference. Verify the generator and build environment.')
        result[key] = np.memmap(path, '<f4', 'r', shape=shape)
    return result


def check_metadata(z, shot, seed):
    for k in ('source_xyz_m', 'material', 'force', 'hz'):
        expected = PLAN['shots'][shot][k]
        require(np.shape(expected) == z[k].shape, f'Unexpected {k} dimensions')
        np.testing.assert_allclose(z[k], expected, rtol=2e-7, atol=1e-9, err_msg=k)
    require(z['seed'].ndim == 0 and z['seed'].item() == seed, 'Unexpected seed')
    axes = dict(volume_time_s=.04 * (np.arange(100) - 19),
                receiver_time_s=.02 * (np.arange(200) - 39),
                x_m=64*np.arange(48), y_m=64*np.arange(48), z_m=64*np.arange(1, 40),
                receiver_x_m=32*np.arange(96), receiver_y_m=1536, receiver_z_m=160)
    for key, axis in axes.items():
        require(z[key].shape == np.shape(axis), f'Unexpected axis shape for {key}')
        np.testing.assert_allclose(z[key], axis, rtol=0, atol=3e-7, err_msg=key)


def frame_norms(field, reference):
    require(field.shape == reference.shape, 'Unexpected forecast shape')
    require(field.dtype.kind == 'f' and np.isfinite(field).all(), 'Expected finite real-valued fields')
    norms = np.empty((3, len(reference)))
    for i in range(len(reference)):
        a = reference[i].astype(np.float64).ravel()
        b = field[i].astype(np.float64).ravel()
        e = b - a
        norms[:, i] = (a @ a, b @ b, e @ e)
    return norms


def score_file(path, shot, seed, reference):
    with np.load(path, allow_pickle=False) as z:
        check_metadata(z, shot, seed)
        arm = str(z['arm'].item())
        require(bool(arm), 'Missing arm identifier')
        data = {product: frame_norms(z[key], reference[key]) for product, key in PRODUCTS.items()}
    return arm, assess(data)


def score_suite(directory, fd, trials):
    cases, models = {}, set()
    for shot in SHOTS:
        reference = raw_reference(fd, shot)
        cases[shot] = {}
        for seed in SEEDS:
            arm, result = score_file(directory / f'{shot}_{seed}.npz', shot, seed, reference)
            models.add(arm)
            require(len(models) == 1, 'Mixed models in candidate suite')
            cases[shot][seed] = result
    by_shot, drift = aggregate(cases)
    result = dict(id=PLAN['id'], model=arm, seeds=SEEDS, shots=by_shot, drift=drift,
                  timing='Unmeasured. No latency or speed inference.')
    if trials:
        t = json.loads(trials.read_text())
        require(t['seed'] == PLAN['timing']['seed'] and t['volume_frames'] == 100
                and t['line_samples'] == 200, 'Timing setup differs from protocol')
        require(set(t['runs']) == set(SHOTS), 'Timing roster mismatch')
        for shot in SHOTS:
            by_shot[shot].update(timing(t['runs'][shot], arm))
        result['timing'] = dict(seed=t['seed'], platform=t['platform'])
    result.update(summarize(by_shot))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidate', type=Path, help='One forecast NPZ or a directory of 24 named NPZs')
    parser.add_argument('--shot', choices=SHOTS, help='Required for a single file')
    parser.add_argument('--seed', type=int, choices=SEEDS, help='Required for a single file')
    parser.add_argument('--fd', type=Path, default=ENGINE / '.runs/multiscale',
                        help='Directory of raw R1…R8 reference folders')
    parser.add_argument('--timing', type=Path, help='Optional fresh paired timing JSON for a full suite')
    args = parser.parse_args()
    if args.candidate.is_dir():
        if args.shot or args.seed:
            parser.error('Omit --shot and --seed for a full suite')
        report = score_suite(args.candidate, args.fd, args.timing)
    else:
        if not args.shot or not args.seed or args.timing:
            parser.error('For a single forecast provide --shot and --seed and omit --timing')
        ref = raw_reference(args.fd, args.shot)
        arm, (scores, profile) = score_file(args.candidate, args.shot, args.seed, ref)
        report = dict(id=PLAN['id'], model=arm, shot=args.shot, seed=args.seed,
                      metrics=scores, drift=profile,
                      scope='Single forecast only. No estimate of benchmark accuracy or latency.')
    print(json.dumps(rounded(report), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
