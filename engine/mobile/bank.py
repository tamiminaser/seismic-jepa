"""Offline design is independent of evaluation. Train on an ensemble of point forces."""
from pathlib import Path
import json
import time
import subprocess
import numpy as np
from cases_mobile import ROOT,WORK,InputShot
from cases3d import prepare
SPEED=1700.
PEAK=2.05
CENTER=np.array([47.5,47.5,30])
HERE=Path(__file__).resolve().parent
def design():
    # Independent continuous force directions. Space-fill a wedge of the source box.
    from scipy.stats import qmc
    x=qmc.Halton(5,scramble=True,seed=319).random(96)
    ratios=[3050.]*28+[3300.]*12+[2800.]*12+[3050.]*12
    for i,(a,vp) in enumerate(zip(x,ratios)):
        rad=np.sqrt(.05+.95*a[0])*10
        x0=max(2,int(round(rad)))
        y0=min(x0-1,int(np.floor(x0*a[1])))
        z=int(round(8*(2*a[2]-1)))
        xyz=[48+x0,48+y0,30+z]
        phi=2*np.pi*a[3]
        c=2*a[4]-1
        s=np.sqrt(1-c*c)
        f=np.array([s*np.cos(phi),s*np.sin(phi),c])
        yield dict(key=f'B{i:02d}',xyz=xyz,f=f.tolist(),vp=vp)
def generate(d):
    p=WORK/d['key']
    if (p/'ready').exists():
        assert json.loads((p/'ready').read_text())['design']==d
        return
    t=time.perf_counter()
    q=InputShot(d['key'],np.zeros((80,96,96),'u1'),np.tile([d['vp'],SPEED,2300.,0.,0.,0.],(10,1)),
                tuple(int(32*i) for i in d['xyz']),PEAK,np.array(d['f']),np.zeros((3,3)))
    prepare(q,p)
    subprocess.run([WORK/'bankfd'],cwd=p,check=True)
    assert (p/'train.vol').stat().st_size==80*39*56*56*3*4
    assert (p/'train.line').stat().st_size==160*384*4
    elapsed=time.perf_counter()-t
    (p/'ready').write_text(json.dumps(dict(design=d,seconds=elapsed)))
    print(time.strftime('%T'),d['key'],round(elapsed,2),flush=True)
if __name__=='__main__':
    import sys
    for d in list(design())[:int(sys.argv[1]) if len(sys.argv)>1 else 52]:generate(d)
