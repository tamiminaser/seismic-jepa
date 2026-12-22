import sys
"""Development on historical shots only."""
from bank import ROOT,WORK
from decoder import *
import time
sys.path.insert(0,str(ROOT/'recurrent'))
import cases
from score import metrics,block
def dev(keys,net,params):
    qs=[cases.shot(k) for k in keys]
    for kw in params:
        start=time.perf_counter()
        W=net.condition(qs,**kw)
        print(kw,round(time.perf_counter()-start,2),flush=True)
        for k,q,w in zip(keys,qs,W.transpose(1,0,2)):
            path=ROOT/'.runs/recurrent'/k
            v=np.memmap(path/'fine.vol','<f4','r',shape=(70,39,48,48,3))
            l=np.fromfile(path/'fine.line','<f4').reshape(140,96)
            t=time.perf_counter()
            D=net.readout(q,w)
            print(k,'sec',round(time.perf_counter()-t,2),end=' ')
            for arm in ['jepa','dmd']:
                u,p=Recurrent(arm).predict(q,D)
                e=block(v,u)
                err=metrics(e,l,p)
                print(arm,*[round(err[m]*100,3) for m in ['volume','late','line']], 'early',round(100*np.sqrt(e[2,:30].sum()/e[0,:30].sum()),2),end=' ')
            print('',flush=True)

if __name__=='__main__':
    net=Library(count=int(sys.argv[1]) if len(sys.argv)>1 else None)
    dev(['H1','H2','O1','O2','R1','R2'],net,[{}])
