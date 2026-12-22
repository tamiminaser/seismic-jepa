"""Check the transition, delay buffer and solver-free deployment of Milestone 1E."""
import argparse
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np

from cases_multi import shot
from paths_e import ARMS, SEEDS, OUT, LAGS, CUT, WIDTH, N, Forecaster, inputs, model, forecast
from blocks import geometry, pack


def compare(a, b, name, tol=1.e-5):
    if a.shape != b.shape:
        raise ValueError(f'{name} shape {a.shape} differs from {b.shape}')
    err = np.linalg.norm(a-b)/max(np.linalg.norm(b), 1.e-30)
    if not np.isfinite(err) or err > tol:
        raise ValueError(f'{name} relative discrepancy {err:.3g} exceeds {tol}')


@contextmanager
def forecast_guard():
    # A regression check on calls from Python, not a security sandbox.
    active = True
    scratch = OUT.parents[1] / '.runs'
    forbidden = {'jumps', 'train_e'}
    if any(n.split('.')[-1] in forbidden for n in sys.modules):
        raise RuntimeError('Run the deployment check separately from 1E training')
    deploy = {f'{arm}_{seed}.npz' for arm in ARMS for seed in SEEDS}

    def audit(event, args):
        if not active:
            return
        if event == 'import' and args[0].split('.')[-1] in forbidden:
            raise RuntimeError(f'Unexpected training code in prediction: {args[0]}')
        if event in ('subprocess.Popen', 'os.system', 'os.exec', 'os.posix_spawn'):
            raise RuntimeError(f'Unexpected external process in prediction: {event}')
        if event == 'open' and isinstance(args[0], (str, Path)):
            p = Path(args[0])
            if (p.suffix in ('.vol', '.line') or p.name in ('observations.npz', 'old.npz', 'prior.npz')
                    or p.stem.split('.')[0] in forbidden):
                raise RuntimeError(f'Unexpected training or evidence input: {p}')
            if p.suffix in ('.npy', '.npz'):
                p = p.resolve()
                if p.is_relative_to(scratch) or (p.is_relative_to(OUT) and p.name not in deploy):
                    raise RuntimeError(f'Unexpected forecast dependency: {p}')

    sys.addaudithook(audit)
    try:
        yield
    finally:
        active = False


def check_graph(seeds):
    rng = np.random.default_rng(1407)
    xyz = geometry()
    i = 3*64+3*8+3
    distance = np.max(abs(xyz-xyz[:, i:i+1]), axis=0)
    impulse = np.zeros((N, WIDTH), 'f')
    impulse[i] = rng.normal(size=WIDTH)
    zeros = np.zeros_like(impulse)
    for arm in ARMS:
        for seed in seeds:
            # The deployed archive contains one 80 ms transition only.
            with np.load(OUT/f'{arm}_{seed}.npz', allow_pickle=False) as files:
                expected = {'lags', 'speed'} | {f'w{i}' for i in range(6)}
                if sorted(files.files) != sorted(expected):
                    raise ValueError(f'Unexpected deployment weights for {arm}/{seed}')
            net = model(arm, seed)
            if list(net.lags) != LAGS:
                raise ValueError(f'Unexpected history configuration for {arm}/{seed}')
            past = [zeros]*net.depth
            first = net.step(past+[impulse], .17)
            second = net.step(past+[impulse, first], .17)
            np.testing.assert_array_equal(first[distance > 1], 0.)
            np.testing.assert_array_equal(second[distance > 2], 0.)
            if not np.all(np.linalg.norm(first[distance == 1], axis=1) > 0):
                raise ValueError('Missing transfer to an immediate neighbor')
            for t, w, _ in net.lags:
                h = [zeros]*(net.depth+1)
                h[-1-t] = impulse
                response = net.step(h, .17)
                np.testing.assert_array_equal(response[distance > 0], 0.)
                if not np.linalg.norm(response[i]) > 0:
                    raise ValueError(f'Delay {t} has no effect in {arm}/{seed}')
                h[-1-t] = impulse.copy()
                h[-1-t][:, :w] = 0.
                np.testing.assert_array_equal(net.step(h, .17), 0.)
            h = [rng.normal(size=impulse.shape).astype('f') for _ in range(net.depth+1)]
            compare(net.step([-1.5*v for v in h], .17), -1.5*net.step(h, .17), 'Signed scaling')
            np.testing.assert_array_equal(net.step([impulse]+h, .17), net.step(h, .17))
    print(f'Verified two-hop locality, delay support and signed scaling for {len(ARMS)*len(seeds)} models.')


def verify(seeds=SEEDS, require_observations=False):
    archive = OUT/'observations.npz'
    if require_observations and not archive.exists():
        raise FileNotFoundError(archive)
    with forecast_guard():
        check_graph(seeds)
        f = Forecaster()
        net = model()
        q = shot('R4')
        init = inputs(f, q, net.depth)
        history, early, _, _, _ = init
        # Recompute from decoded predictions for this identity test only.
        for i, state in enumerate(reversed(history)):
            end = CUT-2*i
            v = early[end-4:end].reshape(4, 39, 48, 48, 3)
            compare(state, pack(v)[0] @ f.basis, 'Global-to-local transfer')
        u, line = forecast(f, init, net, 100)
        if not np.isfinite(u).all() or not np.isfinite(line).all():
            raise ValueError('Nonfinite forecast')
        early_u, early_line = forecast(f, init, net, 70)
        compare(early_u, u[:70], 'Volume prefix')
        compare(early_line, line[:140], 'Receiver prefix')
        del early_u, early_line
        scale = -1.75
        changed = replace(q, f=q.f*scale)
        scaled = inputs(f, changed, net.depth)
        v, gather = forecast(f, scaled, net, 100)
        compare(v[80:], scale*u[80:], 'Tail volume under source scaling', 2.e-4)
        compare(gather, scale*line, 'Gather under source scaling', 2.e-4)
        del v, gather
    print('Verified all initial states, 70-frame prefixes and source scaling without FD inputs or training jumps.')
    if archive.exists():
        with np.load(archive, allow_pickle=False) as evidence:
            compare(line, evidence['R4_jepa_17_gather'], 'R4 receiver line', 1.e-4)
            compare(u[89, :, 24, :, 2], evidence['R4_jepa_17_section'], 'R4 section', 1.e-4)
        print('Verified R4 seed 17 against the archived line and +2.80 s section.')
    else:
        print('Comparison skipped because observations.npz has not been generated.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=SEEDS, help='Restrict graph tests to one seed')
    parser.add_argument('--require-observations', action='store_true', help='Require the R4 replay comparison')
    args = parser.parse_args()
    verify(SEEDS if args.seed is None else (args.seed,), args.require_observations)
