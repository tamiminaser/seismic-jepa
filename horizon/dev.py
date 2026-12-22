"""Development only on historical P-series inputs."""
from dynamics import *
from cases_new import shot
import time

def setup(keys,depth):
    f=Forecaster()
    states={}
    for k in keys:
        p=WORK/f'dev_{k}_{depth}.npz'
        if not p.exists():
            hs,v,l,r,c=inputs(f,shot(k),depth)
            np.savez(p,hs=hs,v=v,l=l,r=r,c=c)
        with np.load(p) as data:
            states[k]=(list(data['hs']),data['v'],data['l'],float(data['r']),float(data['c']))
    return f,states

def evaluate(f,states,net):
    results=[]
    for k,state in states.items():
        v,l=forecast(f,state,net)
        fold=ROOT/'.runs/exchange'/k
        u=np.memmap(fold/'long.vol','<f4','r',shape=v.shape)
        line=np.fromfile(fold/'long.line','<f4').reshape(l.shape)
        err=lambda a,b:float(100*np.linalg.norm(a-b)/np.linalg.norm(b))
        results.append([err(v[80:],u[80:]),err(l[160:],line[160:]),err(v,u)])
    scores=np.array(results)
    print('tails',np.round(scores[:,0],2),'line',np.round(scores[:,1],2),'med',np.round(np.median(scores,0),3),flush=True)
    return scores
if __name__=='__main__':
    f,s=setup(['P1','P4','P6'],8)
    print('ready',flush=True)
    base=load()
    evaluate(f,s,Transition(base.encoders,base.weights))
