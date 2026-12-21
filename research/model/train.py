"""Joint embedding predictor for 3D acoustic mode pairs. No field files required."""
from pathlib import Path
import math,json
import numpy as np
import torch
ROOT=Path(__file__).parent
def geometry(cfg):
    n=cfg['n']
    z,y,x=np.mgrid[1:n,1:n,1:n]/n
    h=cfg['depth']; kind=cfg['kind']
    if kind=='uniform':return z<0
    if kind=='flat':return z>=h
    if kind=='dip':return z>=h+.30*(x-.5)-.18*(y-.5)
    if kind=='dome':return z>=h-.14*np.exp(-((x-.55)**2+(y-.47)**2)/.055)
    if kind=='lens':return ((x-.55)/.245)**2+((y-.45)/.18)**2+((z-h)/.125)**2<=1
    raise ValueError(kind)
def handoff(f):return 8*math.ceil(1500/f/8)
def material(cfg):
    return np.where(geometry(cfg),cfg['other'],cfg['speed'])
def reference(cfg,end=240):
    n=cfg['n']; speed=material(cfg)
    r2=(speed*.001/cfg['dx'])**2
    assert 3*r2.max()<1
    a,b,c=[np.zeros((n+1,)*3) for _ in range(3)]
    z,y,x=np.mgrid[1:n,1:n,1:n]
    dist=(x-cfg['sx'])**2+(y-cfg['sy'])**2+(z-cfg['sz'])**2
    width=cfg['sigma']/cfg['dx']
    g=np.exp(-dist/(2*width**2)) if width else (dist==0).astype(float)
    g/=g.sum()
    H=handoff(cfg['freq'])
    for t in range(-H,end+1):
        p=b[1:-1,1:-1,1:-1]
        if t>=0:yield p.copy()
        dst=c[1:-1,1:-1,1:-1]
        dst[:]=2*p-a[1:-1,1:-1,1:-1]+r2*(b[2:,1:-1,1:-1]+b[:-2,1:-1,1:-1]+b[1:-1,2:,1:-1]+b[1:-1,:-2,1:-1]+b[1:-1,1:-1,2:]+b[1:-1,1:-1,:-2]-6*p)
        if t<H:
            u=(np.pi*t*.001*cfg['freq'])**2
            dst+=g*((1-2*u)*np.exp(-u))
        a,b,c=b,c,a

def eigensystem(cfg):
    m=cfg['n']-1
    L=2*np.eye(m)-np.eye(m,k=1)-np.eye(m,k=-1)
    A=np.kron(np.eye(m*m),L)+np.kron(L,np.eye(m*m))+np.kron(np.eye(m),np.kron(L,np.eye(m)))
    r=material(cfg).ravel()*.001/cfg['dx']
    l,U=np.linalg.eigh(r[:,None]*A*r[None,:])
    return np.sqrt(l),U.T/r[None,:],r[:,None]*U

def samples(seed=804):
    rng=np.random.default_rng(seed)
    n=12
    rows=[];logs=[]
    for j in range(24):
        cfg=dict(n=n,kind=['uniform','flat','dip','dome'][j%4],depth=float(rng.choice([.5,.6,.7])),
             sx=int(rng.integers(3,10)),sy=int(rng.integers(3,10)),sz=int(rng.integers(3,8)),
             speed=int(rng.choice([1500,1700,1900,2100,2300])),other=int(rng.choice([2200,2400,2600,2800,3000])),
             freq=int(rng.choice([12,14,16,20,22,24])),dx=float(rng.choice([8,10,12])),
             sigma=0 if j%3==0 else 12)
        q,P,_=eigensystem(cfg)
        base=handoff(cfg['freq'])+int(rng.integers(0,30))
        lags=[0,1,4,8,16,48,96,176]
        want={base+t-h for t in lags for h in (0,1)}
        U={t:P@p.ravel() for t,p in enumerate(reference(cfg,max(want))) if t in want}
        def state(t):return np.stack((U[t],(U[t]-U[t-1])/q),axis=1)
        a=state(base)
        norm=np.linalg.norm(a,axis=1)
        keep=np.flatnonzero((norm>norm.max()*1e-5)&(q<.62))
        logs.append(dict(**cfg,context_ms=base,modes=len(keep)))
        for lag in lags[1:]:
            ids=rng.choice(keep,96,replace=len(keep)<96)
            rows.append(np.column_stack((q[ids],np.full(len(ids),lag),a[ids]/norm[ids,None],state(base+lag)[ids]/norm[ids,None])))
        if j%6==5:print('Shots generated:',j+1,flush=True)
    return torch.tensor(np.concatenate(rows),dtype=torch.float64).T,logs
def encode(x,y,q,params):
    # The identity pressure channel prevents a constant latent representation.
    h,b,c = params
    return x, (y-h*q*x)*(1+b*q*q+c*q**4)

def fit(data):
    q,lag,x,y,xt,yt=data
    pars = torch.tensor([0.,0.,0.,.90,0.,0.],dtype=torch.float64,requires_grad=True)
    teacher = pars[:3].detach().clone()
    history = []
    # Fit shorter horizons first, to avoid phase-wrapped local minima.
    for epoch in range(60):
        mask = lag <= [4,16,48,96,176][min(epoch,4)]
        target = encode(xt,yt,q,teacher)
        opt = torch.optim.LBFGS([pars],max_iter=20,line_search_fn='strong_wolfe',
                                  tolerance_grad=1.e-12,tolerance_change=1.e-16)
        def closure():
            opt.zero_grad()
            u,v = encode(x,y,q,pars[:3])
            w0,w1,w2 = pars[3:]
            ang = lag*q*(w0+w1*q**2+w2*q**4)
            cs,sn = ang.cos(),ang.sin()
            loss = ((cs*u+sn*v-target[0])**2+(cs*v-sn*u-target[1])**2)[mask].mean()
            loss.backward()
            if epoch<4: pars.grad[:3].zero_()
            return loss
        opt.step(closure)
        loss = float(closure().detach())
        history.append(loss)
        teacher.lerp_(pars[:3].detach(),.85)
        if epoch%5==0 or epoch==59: print(epoch,loss,pars.detach().tolist(),flush=True)
    return pars.detach().numpy(),history

if __name__=='__main__':
    torch.set_num_threads(2)
    data,shots=samples()
    weights,loss=fit(data)
    (ROOT/'model.json').write_text(json.dumps(dict(weights=weights.tolist(),loss=loss,shots=shots),indent=2))
