"""Fit a JEPA-style spectral rotation to variable-speed acoustic snapshots."""
from pathlib import Path
import math, json
import numpy as np
import torch
ROOT=Path(__file__).parent
def geometry(n,kind,depth):
    """Mask of material B. Interior arrays indexed [z-1, x-1]."""
    z,x=np.mgrid[1:n,1:n]
    if kind=='flat':return z>=depth
    if kind=='dip':return z>=depth+(x-n/2)*.32
    if kind=='fold':return z>=depth-.105*n*np.cos(2*np.pi*(x-n/2)/(.84*n))
    if kind=='lens':return ((x-.52*n)/(.25*n))**2+((z-depth)/(.108*n))**2<=1.
    raise ValueError(kind)
def handoff(f): return 4*math.ceil(1500/f/4)
def reference(speed,freq,sx,sz,end):
    c2=(speed/5000)**2
    assert c2.max()<.5
    a,b,d=[np.zeros((len(speed)+2,)*2) for _ in range(3)]
    H=handoff(freq)
    for t in range(-H,end+1):
        p=b[1:-1,1:-1]
        if t>=0: yield p.copy()
        d[1:-1,1:-1]=2*p-a[1:-1,1:-1]+c2*(b[:-2,1:-1]+b[2:,1:-1]+b[1:-1,:-2]+b[1:-1,2:]-4*p)
        if t<H:
            arg=(np.pi*freq*t*.001)**2
            d[sz,sx]+=(1-2*arg)*np.exp(-arg)
        a,b,d=b,d,a
def eigensystem(speed):
    # H=-D² Laplacian is similar to -D Laplacian D, D=c*dt/dx.
    m=len(speed)
    L=2*np.eye(m)-np.eye(m,k=1)-np.eye(m,k=-1)
    A=np.kron(L,np.eye(m))+np.kron(np.eye(m),L)
    r=speed.ravel()/5000
    e,V=np.linalg.eigh(r[:,None]*A*r[None,:])
    return np.sqrt(e),V,r
def samples(seed=93):
    rng=np.random.default_rng(seed)
    n=32
    logs=[];rows=[]
    for j in range(24):
        kind=['flat','dip','fold'][j%3]  # lens deliberately withheld
        depth=int(rng.integers(16,23))
        speed1,speed2=rng.choice([1500,1700,1900,2100,2300,2500,2700,2900,3000],size=2,replace=False)
        f=int(rng.choice([14,18,20,24,26,30,32,34]))
        speed=np.where(geometry(n,kind,depth),speed2,speed1)
        sx,sz=int(rng.integers(8,24)),int(rng.integers(6,13))
        q,V,r=eigensystem(speed)
        base=handoff(f)+int(rng.integers(0,60))
        lags=[0,1,4,16,48,96,176]
        want={base+t-h for t in lags for h in (0,1)}
        U={t:V.T@(p.ravel()/r) for t,p in enumerate(reference(speed,f,sx,sz,max(want))) if t in want}
        def state(t):return np.stack((U[t],(U[t]-U[t-1])/q),axis=1)
        a=state(base)
        norm=np.linalg.norm(a,axis=1)
        keep=np.flatnonzero((norm>norm.max()*1e-5)&(q<.62))
        logs.append(dict(kind=kind,depth=depth,speed=int(speed1),other=int(speed2),freq=f,sx=sx,sz=sz,context_ms=base,modes=len(keep)))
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
