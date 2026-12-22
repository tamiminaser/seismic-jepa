"""Finite-horizon noise-growth diagnostic, independent of source and FD data."""
import json
from pathlib import Path
import numpy as np
from blocks import N, OUT, WORK
from graph import WIDTH, SEEDS, ARMS, Dynamics
from train import train

def probe(model,r):
    rng=np.random.default_rng(10)
    h=rng.normal(size=(N,WIDTH)).astype('f')
    h/=np.linalg.norm(h)
    total=0.
    trace=[]
    for step in range(100):
        h=model.step(h,r)
        mag=float(np.linalg.norm(h))
        total+=np.log(max(mag,1.e-30))
        h/=max(mag,1.e-30)
        trace.append(float(total))
    return trace

def audit():
    results={}
    for seed in SEEDS:
        for arm in ARMS:
            p=OUT/f'{arm}_{seed}.npz'
            model=Dynamics.load(p)
            row={str(r):probe(model,r) for r in [-1.,-.8,0.,1.]}
            print(p.stem,'norm 100',*[f'{np.exp(v[-1]):.3g}' for v in row.values()],flush=True)
            results[p.stem]=row
    model=train('jepa',17,iterations=0)
    model.save(WORK/'unstabilized.npz')
    model=Dynamics.load(WORK/'unstabilized.npz')
    row={str(r):probe(model,r) for r in [-1.,-.8,0.,1.]}
    results['no_penalty']=row
    print('At step 75, r=-.8, before and after',
          *[np.exp(results[k]['-0.8'][74]) for k in ('no_penalty','jepa_17')])
    (OUT/'growth.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':audit()
