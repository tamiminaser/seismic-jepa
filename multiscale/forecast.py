"""Forecast a homogeneous isotropic shot using the 1E recurrent model. The multiscale heads are used only during training."""
import argparse
from pathlib import Path
import sys

import numpy as np

from cases_multi import CONFIG, shot
from cases3d import load_input
from paths_e import ARMS, SEEDS, CUT, Forecaster, inputs, model, forecast
from kernel import vector


def validate(q):
    if np.any(q.ids != q.ids.flat[0]):
        raise ValueError('Use one material ID throughout the 3D domain')
    if np.any(q.M) or not np.any(q.f):
        raise ValueError('Provide a nonzero vector force f and set the moment tensor M to zero')
    vp, vs, rho, *anis = q.table[q.ids.flat[0]]
    if any(anis) or vp**2 <= 4*vs**2/3 or min(vp, vs, rho, q.hz) <= 0:
        raise ValueError('Use a stable isotropic solid with zero Thomsen parameters')


def support(q, lib, n):
    x = vector(q)
    bounds = lib.samples[:, [0, 1, 2, 6]]
    coord = x[[0, 1, 2, 6]]
    if np.any((coord < bounds.min(0)) | (coord > bounds.max(0))):
        yield 'Position or Vp/Vs lies outside the training ranges'
    c = q.table[q.ids.flat[0], 1] / 1700
    if not 1.4 <= q.hz/c <= 2.05:
        yield 'Speed-adjusted peak frequency lies outside 1.40–2.05 Hz'
    if not 1690 <= q.table[q.ids.flat[0], 1] <= 1750:
        yield 'Shear speed lies outside the R-series range of 1690–1750 m/s'
    if (n-20)*c > 60:
        yield 'The recording extends beyond the +2.40 s canonical training window'


def run(args):
    if args.out.exists():
        raise ValueError(f'Choose a new output path. {args.out} already exists')
    q = shot(args.case) if args.case else load_input(args.input)
    validate(q)
    net = Forecaster()
    for message in support(q, net.lib, args.steps):
        print('Warning. ' + message + '.', file=sys.stderr)
    transition = model(args.arm, args.seed)
    initial = inputs(net, q, transition.depth)
    u, line = forecast(net, initial, transition, n=args.steps)
    if u.shape != (args.steps, 39, 48, 48, 3) or line.shape != (2*args.steps, 96):
        raise ValueError('Prediction has unexpected dimensions')
    if not np.isfinite(u).all() or not np.isfinite(line).all():
        raise ValueError('Nonfinite prediction. Check source and material scales')
    row = q.table[q.ids.flat[0]]
    c = row[1] / 1700
    handoff = (CUT-20)*.04
    with args.out.open('xb') as f:
        np.savez(f, u_xyz=u, uz=line, volume_time_s=(np.arange(len(u))-19)*.04,
                 x_m=np.arange(48)*64, y_m=np.arange(48)*64, z_m=np.arange(1,40)*64,
                 receiver_time_s=(np.arange(len(line))-39)*.02, receiver_x_m=32*np.arange(96),
                 receiver_y_m=1536, receiver_z_m=160, source_xyz_m=q.xyz_m, hz=q.hz,
                 force=q.f, material=row, arm=args.arm, seed=args.seed, prefix='dmd',
                 handoff_canonical_s=handoff, handoff_time_s=handoff/c,
                 history_lags_s=np.array([int(t)*.08/c for t, _, _ in transition.lags]),
                 history_widths=np.array([int(w) for _, w, _ in transition.lags], dtype=int))
    print(f'Global DMDc through +{handoff:.2f} s canonical time (+{handoff/c:.4f} s physical), '
          f'then 80 ms canonical latent updates with {args.arm}, seed {args.seed}.')
    print(f'Wrote {args.out} with u_xyz {u.shape} and uz {line.shape}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--case', choices=CONFIG, help='Built-in source and material')
    source.add_argument('--input', type=Path, help='Custom six-array NPZ shot')
    p.add_argument('--arm', choices=ARMS, default='jepa', help='Local continuation model (default jepa)')
    p.add_argument('--seed', type=int, choices=SEEDS, default=17, help='Training seed (default 17)')
    p.add_argument('--steps', type=int, choices=(70, 100), default=100,
                   help='Number of 40 ms frames from −0.8 s (default 100)')
    p.add_argument('--out', required=True, type=Path, help='New output NPZ path')
    try:
        run(p.parse_args())
    except (OSError, ValueError) as exc:
        p.error(str(exc))


if __name__ == '__main__':
    main()
