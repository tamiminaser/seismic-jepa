"""Exploratory horizon test for sensitivity to the buried interface shift."""
from pathlib import Path
import argparse,sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from geology import roster
from model import graph as g
from model.train import ref, SEEDS
from benchmark.score import csvtext

HORIZONS=(0,1,2,4,8,16)
T=np.flatnonzero(np.abs(g.TIMES-(2*1456-448-832)/2750)<=.120)
# Projection of the central vertical sample, index (z=12,y=24,x=24,c=2).
BLOCK=np.ravel_multi_index((3,6,6),g.SHAPE)
LOCAL=np.ravel_multi_index((0,0,0,2),(4,4,4,3))

def predict_trace(q,net,truth):
    drv=g.driver(q)
    a,b=g.gates(g.rock(q))
    z=g.pack(truth)@net['basis']/net['scale']
    output=np.empty((len(HORIZONS),len(T)),dtype=float)
    for i,t in enumerate(T):
        for j,k in enumerate(HORIZONS):
            # At horizon zero decode the true FD projection.
            h=np.zeros((g.N+1,g.WIDTH),'f')
            h[:g.N]=z[t-k]
            prev=z[t-k-1]
            for n in range(t-k+1,t+1):
                msg=g.messages(h,g.LINK,net['enc'])
                x=g.features(h[:-1],prev,msg,drv[n],a,b)
                prev=h[:-1].copy()
                h[:-1]=x@net['transition']
            output[j,i]=(h[BLOCK]*net['scale'])@net['basis'][LOCAL]
    return output

def record():
    out={'frame':T}
    for k in ('P1','P2','P1i','P2i'):
        for arm in ['jepa','direct']:
            for seed in SEEDS:
                net=g.load(arm,seed)
                out[k+'_'+arm+str(seed)]=predict_trace(roster.shot(k),net,ref(k,'vol'))
                if seed!=17:
                    x= g.predict(roster.shot(k),net)[0]
                    out[k+'_'+arm+str(seed)+'_free']=x[T,12,24,24,2].copy()
                    del x
    np.savez(HERE/'histories.npz',**out)

def summary():
    rows=[]
    with np.load(HERE/'traces.npz') as a,np.load(HERE/'histories.npz') as b:
        np.testing.assert_array_equal(T,b['frame'])
        for m,s in [('VTI',''),('ISO','i')]:
            p,q='P1'+s,'P2'+s
            for k in (p,q):np.testing.assert_array_equal(b[k+'_jepa17'][0],b[k+'_direct17'][0])
            def delta(arm):
                return a[p+'_'+arm+'_832'][T].astype(float)-a[q+'_'+arm+'_832'][T]
            fd=delta('fd')
            for arm in ('jepa','direct'):
              for seed in SEEDS:
                key='_'+arm+str(seed)
                v=b[p+key]-b[q+key]
                free=delta(arm) if seed==17 else b[p+key+'_free'].astype(float)-b[q+key+'_free']
                for horizon,x in zip([*HORIZONS,'free'],[*v,free]):
                    e=np.linalg.norm(x-fd)/np.linalg.norm(fd)
                    r=np.linalg.norm(x)/np.linalg.norm(fd)
                    c=(x@fd)/(np.linalg.norm(x)*np.linalg.norm(fd)) if r else 0.
                    rows.append(dict(medium=m,arm=arm,seed=seed,steps=horizon,err_pct=100*e,ratio=r,cosine=c))
    return csvtext(rows)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--extract',action='store_true')
    args=p.parse_args()
    if args.extract:record()
    s=summary()
    if args.extract:(HERE/'histories.csv').write_text(s)
    else:assert (HERE/'histories.csv').read_text()==s
    print(s)
