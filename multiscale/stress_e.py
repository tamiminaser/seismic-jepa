"""Finite-time growth starting from normalized random histories."""
import numpy as np
from paths_e import N,WIDTH,OUT,SEEDS,ARMS,model
def probe(net,r,steps=100,seed=10):
    hs=list(np.random.default_rng(seed).standard_normal((net.depth+1,N,WIDTH)).astype('f'))
    initial=float(np.linalg.norm(hs[-1]))
    trace=[]
    gain=1/initial
    for _ in range(steps):
        h=net.step(hs,r)
        hs=(hs+[h])[-net.depth-1:]
        norm=float(np.linalg.norm(h))
        trace.append(gain*norm)
        if norm>1.e4 or 0.<norm<1.e-5:
            gain*=norm
            hs=[x/norm for x in hs]
    return trace

def sweep():
    traces={}
    for a in ARMS:
        traces[a]={}
        for s in SEEDS:
            net=model(a,s)
            traces[a][str(s)]={str(r):probe(net,float(r)) for r in (-1,0,1)}
        print('Probed',a,flush=True)
    return traces

def summarize(records):
    result={}
    for a in ARMS:
        curves=np.array([records[a][str(s)][str(r)] for s in SEEDS for r in (-1,0,1)])
        if curves.shape!=(9,100) or not np.isfinite(curves).all() or np.any(curves<0):
            raise ValueError('Bad perturbation record for '+a)
        result[a]={str(t):float(curves[:,t-1].max()) for t in (1,10,20,25,50,100)}
        result[a]['peak']=float(curves.max())
    return result

if __name__=='__main__':
    import argparse
    import json
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build',action='store_true')
    args=p.parse_args()
    path=OUT/'growth.json'
    if args.build:
        records=sweep()
        path.write_text(json.dumps(dict(records=records,summary=summarize(records)),
                                   indent=1,allow_nan=False)+'\n')
    data=json.loads(path.read_text())
    if summarize(data['records'])!=data['summary']:
        raise ValueError('Inconsistent perturbation summaries')
    print('Maximal JEPA norm ratios',data['summary']['jepa'])
