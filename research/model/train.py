"""Fit a JEPA-style spectral rotation to pseudo-acoustic VTI snapshots."""
from pathlib import Path
import math, json
import numpy as np
import torch
ROOT=Path(__file__).parent
def geometry(n,kind,depth):
    """Mask of material B. Interior arrays indexed [z-1, x-1]."""
    z,x=np.mgrid[1:n,1:n]
    if kind=='uniform':return z<0
    if kind=='flat':return z>=depth
    if kind=='dip':return z>=depth+(x-n/2)*.32
    if kind=='fold':return z>=depth-.105*n*np.cos(2*np.pi*(x-n/2)/(.84*n))
    if kind=='lens':return ((x-.52*n)/(.25*n))**2+((z-depth)/(.108*n))**2<=1.
    raise ValueError(kind)
def handoff(f): return 4*math.ceil(1500/f/4)
def medium(cfg,n):
    B=geometry(n,cfg['kind'],cfg['depth'])
    r2=(np.where(B,cfg['other'],cfg['speed'])/5000)**2
    a=1+2*np.where(B,cfg['epsB'],cfg['eps'])
    b=np.sqrt(1+2*np.where(B,cfg['delB'],cfg['delA']))
    assert (a>=b**2-1e-12).all() and (r2*(1+a)).max()<1
    return r2*a,r2*b,r2

def reference(cfg,n,end=360):
    a,b,c=medium(cfg,n)
    sx,sz=cfg['sx'],cfg['sz']
    o,p,d=[np.zeros((2,n+1,n+1)) for _ in range(3)]
    z,x=np.mgrid[1:n,1:n]
    if cfg['source']=='point':g=((x==sx)&(z==sz)).astype(float)
    else:
        g=np.exp(-((x-sx)**2+(z-sz)**2)/8)
        g/=g.sum()
    injection=np.array([g*(a+b)/(b+c),g])
    H=handoff(cfg['freq'])
    for t in range(-H,end+1):
        f=p[:,1:-1,1:-1]
        if t>=0:yield f.copy()
        xx=p[0,1:-1,:-2]+p[0,1:-1,2:]-2*f[0]
        zz=p[1,:-2,1:-1]+p[1,2:,1:-1]-2*f[1]
        dest=d[:,1:-1,1:-1]
        dest[:]=2*f-o[:,1:-1,1:-1]
        dest[0]+=a*xx+b*zz
        dest[1]+=b*xx+c*zz
        if t<H:
            arg=(np.pi*cfg['freq']*.001*t)**2
            dest+=injection*((1-2*arg)*np.exp(-arg))
        o,p,d=p,d,o

def eigensystem(cfg,n):
    # H=M L with L=diag(Lx,Lz). Transform by L^(1/2) to a symmetric problem.
    m=n-1
    d=2*np.eye(m)-np.eye(m,k=1)-np.eye(m,k=-1)
    w,V=np.linalg.eigh(d)
    def block(y):
        X=np.kron(np.eye(m),y)
        Z=np.kron(y,np.eye(m))
        O=np.zeros_like(X)
        return np.block([[X,O],[O,Z]])
    Lhalf=block((V*w**.5)@V.T)
    Linv=block((V*w**-.5)@V.T)
    a,b,c=[np.diag(y.ravel()) for y in medium(cfg,n)]
    M=np.block([[a,b],[b,c]])
    lam,U=np.linalg.eigh(Lhalf@M@Lhalf)
    assert lam.min()>-1e-10
    return np.sqrt(lam.clip(0)),U.T@Lhalf,Linv@U

def samples(seed=43):
    rng=np.random.default_rng(seed)
    n=24
    rows=[];logs=[]
    for j in range(24):
        kind=['uniform','flat','dip','fold'][j%4]
        def pair():
            eps=int(rng.integers(6,31))
            return eps/100,int(rng.integers(-6,eps-1))/100
        e,d=pair();e2,d2=pair()
        cfg=dict(kind=kind,depth=int(rng.integers(13,18)),sx=int(rng.integers(6,19)),sz=int(rng.integers(5,12)),
             speed=int(rng.choice([1500,1700,1900,2100,2300])),other=int(rng.choice([2200,2400,2600,2800,3000])),
             freq=int(rng.choice([14,18,20,24,26,30,34])),eps=e,delA=d,epsB=e2,delB=d2,
             source='point' if j%3==0 else 'smooth')
        q,P,_=eigensystem(cfg,n)
        base=handoff(cfg['freq'])+int(rng.integers(0,50))
        lags=[0,1,4,16,48,96,176]
        want={base+t-h for t in lags for h in (0,1)}
        U={t:P@p.ravel() for t,p in enumerate(reference(cfg,n,max(want))) if t in want}
        def state(t):return np.stack((U[t],(U[t]-U[t-1])/q.clip(1e-12)),axis=1)
        a=state(base)
        norm=np.linalg.norm(a,axis=1)
        keep=np.flatnonzero((norm>norm.max()*1e-5)&(q<.62)&(q>1e-6))
        logs.append(dict(**cfg,context_ms=base,modes=len(keep)))
        for lag in lags[1:]:
            ids=rng.choice(keep,128,replace=len(keep)<128)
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
