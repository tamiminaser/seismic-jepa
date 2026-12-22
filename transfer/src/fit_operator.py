"""One trust-region operator update with matched target-space controls.

The neural teachers see no test fields. Finite response directions are shared
by all objectives. Only the compact normal matrices are needed to refit.
"""
import argparse, time
import numpy as np
from scipy.optimize import lsq_linear
from scipy.special import expit
from cases3d import TRAIN,VALID,WORK,OUT,json
from tangents import D
from representation import SEEDS,WIDTH,LAT

GROUPS=('volume','late_volume','line','late_line')
TRAINERS=('field','pod','future','metric','jepa')
SCALES=(.0001,.001,.01,.1,1.)
def energy(g):
    g=g.astype('d').reshape(-1,D+1)
    return g.T@g

def encode(x,w):
    a=x@w['0.weight'].T+w['0.bias']
    s=expit(a)
    y=(a*s)@w['2.weight'].T+w['2.bias']
    jac=(w['2.weight']*(s*(1+a*(1-s)))[:,None,:])@w['0.weight']
    return y,jac

def packets(d,group):
    volume=group.endswith('volume')
    a,b,j=('target','context','jac') if volume else ('sensor','line','line_jac')
    # Interleaved phases preserve both 20 ms receiver grids at the same
    # 40 ms embedding stride used for the three displacement channels.
    target,base,J=d[a],d[b],d[j]
    def split(x):
        return x.reshape(len(x),70,-1,*x.shape[2:]).swapaxes(1,2).reshape(-1,70,*x.shape[2:])
    t,s,h=map(split,(target,base,J))
    # A single shot/window weighting, identical for all methods. Scale is fixed
    # by training reference, cancels identically in the decoded-field objective.
    scale=np.sqrt(np.mean(t**2,axis=1)+1.e-4*np.mean(t**2))
    start=40 if group.startswith('late') else 0
    def cut(x):return x[:,start:].reshape(-1,WIDTH,*x.shape[2:])
    return cut(t),cut(s),cut(h),np.repeat(scale,(70-start)//WIDTH)

def await_samples(key):
    path=WORK/key/'sens.npz'
    if WAIT:
        for _ in range(600):
            if path.exists() and path.stat().st_size>80_000_000:
                time.sleep(1);break
            time.sleep(2)
    return path

WAIT=False
def build_basis():
    g=np.zeros((WIDTH,WIDTH))
    for k in TRAIN:
        with np.load(await_samples(k)) as d:
            for group in ('volume','line'):
                t=packets(d,group)[0].astype(float)
                g+=t.T@t/np.sum(t*t)
    return np.linalg.eigh(g)[1][:,-LAT:].T.copy()

def gradients(d,group,basis,weights):
    t,b,j,s=packets(d,group)
    linear=np.concatenate([(b-t)[:,:,None],j],axis=2)
    raw=energy(linear)
    projection=energy(basis@linear)
    out={'field':raw,'pod':projection}
    for name in ('jepa','future'):
        for seed in SEEDS:
            prefix=f'{name}_{seed}_'
            w={k[len(prefix):]:weights[k] for k in weights if k.startswith(prefix)}
            gram=np.zeros_like(raw);metric=np.zeros((WIDTH,WIDTH))
            for i in range(0,len(t),4096):
                sl=slice(i,i+4096)
                y,H=encode(b[sl]/s[sl,None],w)
                v,_=encode(t[sl]/s[sl,None],w)
                aug=np.concatenate([((y-v)*s[sl,None])[:,:,None], H@j[sl]],axis=2)
                gram+=energy(aug)
                if name=='jepa':
                    h=H.reshape(-1,WIDTH).astype('d')
                    metric+=h.T@h
            out[name+str(seed)]=gram
            if name=='jepa':
                eig,U=np.linalg.eigh(metric/len(t))
                out['metric'+str(seed)]=energy((np.sqrt(eig.clip(0))[:,None]*U.T)@linear)
    # Match initial objective to relative field error squared in every block.
    denom=np.sum(t.astype('d')**2)
    return {k:M/M[0,0]*(raw[0,0]/denom) for k,M in out.items()}

def build():
    basis=build_basis()
    data={'basis':basis}
    with np.load(OUT/'teachers.npz') as a:weights=dict(a)
    for key in TRAIN+VALID:
        print(time.strftime('%H:%M:%S'),key,flush=True)
        with np.load(await_samples(key)) as d:
            data[key+'_seconds']=d['seconds']
            for group in GROUPS:
                if key in TRAIN:
                    grams=gradients(d,group,basis,weights)
                else:
                    t,b,j,s=packets(d,group)
                    grams={'field':energy(np.concatenate([(b-t)[:,:,None],j],axis=2))/np.sum(t.astype('d')**2)}
                for tag,g in grams.items():data[f'{key}_{group}_{tag}']=g
    np.savez(OUT/'gram.npz',**data)
    return data

def solve(g,ridge,remove_memory=False):
    eig,v=np.linalg.eigh(g)
    A=np.sqrt(eig.clip(0))[:,None]*v.T
    penalty=ridge*np.trace(g[1:,1:])/D
    matrix=np.vstack([A[:,1:],np.eye(D)*np.sqrt(penalty)])
    target=np.r_[-A[:,0],np.zeros(D)]
    bounds=np.array([1,.95,.54,.54,.54,.54,.54,.85,.85,.85,.85,.6])
    low=-bounds.copy()
    if remove_memory:bounds[1]=1e-12;low[1]=-1e-12
    res=lsq_linear(matrix,target,bounds=(low,bounds),tol=1e-14,method='bvls')
    if not res.success:raise RuntimeError(res.message)
    return res.x

def fit(data):
    def average(key,tag):
        kinds=[tag] if tag in ('field','pod') or tag[-1].isdigit() else [tag+str(s) for s in SEEDS]
        return np.array([[data[f'{key}_{g}_{k}'] for k in kinds] for g in GROUPS]).mean(axis=1)
    # Equalize relative influence of each shot, product and window using the
    # same baseline denominators, regardless of embedding scale.
    results={}
    for tag in (*TRAINERS,'no_memory',*['jepa'+str(s) for s in SEEDS]):
        mats=np.concatenate([average(k,tag if tag!='no_memory' else 'jepa') for k in TRAIN])
        g=(mats/mats[:,0,0,None,None]).mean(axis=0)
        vals=np.concatenate([average(k,'field') for k in VALID])
        def evaluate(z):
            u=np.r_[1.,z]
            return np.sqrt(np.maximum(0,u@vals@u)/vals[:,0,0])
        trial=[]
        for ridge in SCALES:
            z=solve(g,ridge,tag=='no_memory')
            ratios=evaluate(z)
            trial.append(dict(ridge=ridge,theta=z.tolist(),validation=float(np.mean(ratios)),ratios=ratios.tolist()))
        selected=min(trial,key=lambda x:x['validation'])
        results[tag]=dict(**selected,curve=[r['validation'] for r in trial])
        print(tag,'predicted validation ratios',np.round(results[tag]['curve'],5),'weights',np.round(selected['theta'],4))
    return results

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--wait',action='store_true',help='Wait up to 20 min per sensitivity set')
    global WAIT
    args=parser.parse_args();WAIT=args.wait
    path=OUT/'parameters.json'
    if args.check:
        with np.load(OUT/'gram.npz') as data:report=fit(data)
        earlier=json.loads(path.read_text())
        for name,r in report.items():
            for key in r:np.testing.assert_allclose(r[key],earlier[name][key],rtol=1.e-5,atol=2.e-7)
        print('Reproduced all constrained fits and development choices.')
    else:
        report=fit(build())
        path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
