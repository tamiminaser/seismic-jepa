from cases import WORK, shot, VALID
from model import OUT,Forecaster
from score import metrics,block
import numpy as np
import time

def reference(key,which='fine',n=70):
    path=WORK/key
    return (np.memmap(path/(which+'.vol'),'<f4','r',shape=(n,39,48,48,3)),
            np.fromfile(path/(which+'.line'),'<f4').reshape(2*n,96))

if __name__=='__main__':
    basis=None
    for name in sorted(OUT.glob('*_*.npz')):
        net=Forecaster(name.stem,basis=basis)
        basis=net.basis
        for k in VALID:
            if not (WORK/k/"fine.time").exists():continue
            v,l=reference(k)
            tic=time.perf_counter()
            u,a=net.predict(shot(k))
            dt=time.perf_counter()-tic
            score=metrics(block(v,u),l,a)
            print(name.stem,k,round(dt,3),*[round(100*score[x],4) for x in ('volume','late','line')],flush=True)
