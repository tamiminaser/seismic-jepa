"""Same input and output products. CPU timings exclude training and result export."""
import platform
import json
import sys
import time
import tempfile
import subprocess
import numpy as np
from cases import WORK, PRIMARY, shot
from model import Forecaster, OUT
from evaluate import models, verify, write, check
from validate import reference
from score import block, metrics

UNIFORM=WORK/'uniform'
ARM=['jepa30_17','direct30_17','dmd30_17']
def bench():
    nets=models()
    samples={}
    init=[]
    for i in range(5):
        tic=time.perf_counter()
        net=Forecaster('jepa30_17')
        init.append(time.perf_counter()-tic)
        del net
    for i,k in enumerate(PRIMARY):
        q=shot(k)
        row=samples[k]={a:[] for a in ARM}
        def run(a):
            tic=time.perf_counter()
            volume,line=nets[a].predict(q)
            dt=time.perf_counter()-tic
            assert volume.shape==(70,39,48,48,3) and line.shape==(140,96)
            return dt
        for a in ARM:run(a)
        # Warm process inference. Process-local FD clock includes model
        # initialization and loading its inputs, stops before output export.
        for r in range(12):
            order=ARM[r%3:]+ARM[:r%3]
            for a in order if r%2==0 else order[::-1]:row[a].append(run(a))
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            row['fd']=float(subprocess.check_output([UNIFORM,'fine',tmp+'/out'],cwd=WORK/k))
            u=np.fromfile(tmp+'/out.vol','<f4').reshape(70,39,48,48,3)
            p=np.fromfile(tmp+'/out.line','<f4').reshape(140,96)
            v,l=reference(k)
            result=metrics(block(v,u),l,p)
            row['fd_replay']={j:result[j] for j in ('volume','line')}
            if max(row['fd_replay'].values())>=1e-4:raise ValueError('FD variants disagree')
        print(k, row['fd'],row['fd_replay'],np.median(row[ARM[0]]),flush=True)
    return dict(system=platform.platform(),machine=platform.machine(),numpy=np.__version__,
                load_weights=init,samples=samples,summary=summary(samples))

def summary(rows):
    assert list(rows)==PRIMARY
    for row in rows.values():
        assert all(len(row[a])==12 and min(row[a])>0 for a in ARM)
        assert max(row['fd_replay'].values())<1e-4 and row['fd']>0
    return {a:{'seconds':np.median([np.median(r[a]) for r in rows.values()]),
               'paired_speed':np.median([r['fd']/np.median(r[a]) for r in rows.values()])}
            for a in ARM+['fd']}

if __name__=='__main__':
    verify()
    if '--run' in sys.argv:write('timing',bench())
    stats=json.loads((OUT/'timing.json').read_text())
    check(stats['summary'],summary(stats['samples']))
    print(stats['summary'])
