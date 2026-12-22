"""From a prescribed heterogeneous model and source to signed displacement."""
import argparse
import time
from pathlib import Path
import numpy as np
from geology import roster
from geology.axes import coordinates
from model.graph import load,predict

def validate(q):
    used=np.unique(q.ids)
    if len(np.unique(q.table[used],axis=0))<2 or not np.any(np.diff(q.ids,axis=0)):
        raise ValueError('Require vertically varying rock and at least two elastic materials')
    pairs=np.any(q.table[:,None,:]!=q.table[None,:,:],axis=-1)
    if not np.any(pairs[q.ids[1:],q.ids[:-1]]):
        raise ValueError('No physical change across the layers')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument('--case',choices=roster.keys(),metavar='CASE')
    source.add_argument('--input',type=Path,help='Input archive as specified in REPRODUCE.md')
    p.add_argument('--arm',choices=['direct','jepa','frozen','isolated'],default='jepa')
    p.add_argument('--seed',type=int,choices=[17,43,83],default=17)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    q=roster.shot(args.case) if args.case else roster.c.load_input(args.input)
    validate(q)
    model=load(args.arm,args.seed)
    if args.out.exists():p.error('Choose an unused path')
    tic=time.perf_counter()
    x,y,z=predict(q,model)
    dt=time.perf_counter()-tic
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise FloatingPointError('Nonfinite forecast')
    with args.out.open('xb') as f:
        np.savez(f,u_xyz=x,uz=y,**coordinates(),ids=q.ids,materials=q.table,
                 xyz_m=q.xyz_m,hz=q.hz,f=q.f,M=q.M,arm=args.arm,seed=args.seed,
                 case=q.name,seconds=dt)
    print(f'{args.out} {x.shape} {y.shape} in {dt:.3f} s excluding I/O, loading and validation')
    print('Research surrogate. Internal reflections are poorly recovered. Do not use for interpretation.')
if __name__=='__main__':main()
