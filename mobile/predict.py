"""Predict one homogeneous isotropic 3D shot from rest using the packaged model."""
import argparse
from pathlib import Path
import sys

import numpy as np

from cases_mobile import CONFIG, shot
from cases3d import load_input
from decoder import Library, Recurrent
from kernel import vector


def validate(q):
    if np.any(q.ids != q.ids.flat[0]):
        raise ValueError('Use one material ID throughout the 3D domain')
    if np.any(q.M) or not np.any(q.f):
        raise ValueError('Provide a nonzero vector force f and set the moment tensor M to zero')
    vp, vs, rho, *anis = q.table[q.ids.flat[0]]
    if any(anis) or vp**2 <= 4*vs**2/3 or min(vs, rho, q.hz) <= 0:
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
    if n > 70:
        yield 'The primary evaluation ends at +2.00 s'
    if (n-20)*c > 60:
        yield 'The speed-adjusted record extends beyond the +2.40 s training window'


def run(args):
    if args.arm == 'dmd' and args.seed != 17:
        raise ValueError('DMDc is deterministic. Use --seed 17')
    if args.steps < 1:
        raise ValueError('Use a positive --steps value')
    if args.out.exists():
        raise ValueError(f'Choose a new output path. {args.out} already exists')
    q = shot(args.case) if args.case else load_input(args.input)
    validate(q)
    lib = Library()
    for message in support(q, lib, args.steps):
        print('Warning. ' + message + '.', file=sys.stderr)
    net = Recurrent(args.arm, seed=args.seed)
    w = lib.condition([q])[:, 0]
    decoder = lib.readout(q, w)
    u, l = net.predict(q, decoder, n=args.steps)
    if not np.isfinite(u).all() or not np.isfinite(l).all():
        raise ValueError('Nonfinite prediction. Check source and material scales')
    with args.out.open('xb') as f:
        np.savez(f, u_xyz=u, uz=l, volume_time_s=(np.arange(len(u))-19)*.04,
                 x_m=np.arange(48)*64, y_m=np.arange(48)*64, z_m=np.arange(1,40)*64,
                 receiver_time_s=(np.arange(len(l))-39)*.02, receiver_x_m=32*np.arange(96),
                 receiver_y_m=1536, receiver_z_m=160, source_xyz_m=q.xyz_m, hz=q.hz,
                 force=q.f, material=q.table[q.ids.flat[0]], arm=args.arm, seed=args.seed)
    print(f'Wrote {args.out} with u_xyz {u.shape} and uz {l.shape}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--case', choices=CONFIG, help='Built-in source and material')
    source.add_argument('--input', type=Path, help='Custom six-array NPZ shot')
    p.add_argument('--arm', choices=('jepa', 'direct', 'dmd'), default='jepa')
    p.add_argument('--seed', type=int, choices=(17, 43, 83), default=17,
                   help='Training initialization. DMDc only supports 17')
    p.add_argument('--steps', type=int, default=70, help='Number of 40 ms frames from −0.8 s')
    p.add_argument('--out', required=True, type=Path, help='New output NPZ path')
    try:
        run(p.parse_args())
    except (OSError, ValueError) as exc:
        p.error(str(exc))


if __name__ == '__main__':
    main()
