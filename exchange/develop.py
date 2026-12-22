"""M1 and M6 only. Earlier benchmarks now serve as development data."""
from blocks import BANK,OUT
from propagate import Forecaster, load, ARMS
from cases_mobile import shot
import numpy as np
import time

def old(key,name,shape):
    return np.concatenate([np.fromfile(BANK/key/(s+'.'+name),'<f4').reshape(-1,*shape)
                           for s in ('fine','extension')])

def error(a,b):
    return round(float(100*np.linalg.norm(a-b)/np.linalg.norm(b)),3)

if __name__=='__main__':
    f=Forecaster()
    for key in ['M1','M6']:
        q=shot(key)
        v=old(key,'vol',(39,48,48,3))
        l=old(key,'line',(96,))
        a=time.perf_counter()
        states=f.initialize(q)
        print(key,'init',round(time.perf_counter()-a,3))
        for arm in ARMS:
            model=load(arm)
            t=time.perf_counter()
            u,b=f.predict(states,model)
            print(arm,round(time.perf_counter()-t,3),'V, line, late V, tail V, tail line',
                  error(u[:70],v[:70]),error(b[:140],l[:140]),error(u[40:70],v[40:70]),
                  error(u[80:],v[80:]),error(b[160:],l[160:]),flush=True)
