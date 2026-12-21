"""Joint embedding predictor for 3D elastic VTI mode pairs. No field files required."""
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
def tensor(vp,vs,e,d,g,dx):
    t=(.001/dx)**2
    c=vp**2*t;l=vs**2*t;a=c*(1+2*e);h=l*(1+2*g)
    f=np.sqrt((c-l)*(c-l+2*d*c))-l
    assert a>h and (a-h)*c>f*f and h>0
    return np.array([a,c,f,l,h])

def coeff(cfg):
    n=cfg['n']
    A=tensor(cfg['speed'],cfg['vs'],cfg['eps'],cfg['delta'],cfg['gamma'],cfg['dx'])
    B=tensor(cfg['other'],cfg['vsB'],cfg['epsB'],cfg['deltaB'],cfg['gammaB'],cfg['dx'])
    inside=np.pad(geometry(cfg),1,mode='edge')
    a,c,f,l,h=np.where(inside[None,:,:,:],B[:,None,None,None],A[:,None,None,None])
    def shear(v,i,j):
        r=1/v
        return 4/(r+np.roll(r,-1,i)+np.roll(r,-1,j)+np.roll(r,(-1,-1),(i,j)))
    return a,c,f,a-2*h,shear(h,2,1),shear(l,2,0),shear(l,1,0)
def force(cfg):
    n=cfg['n'];z,y,x=np.mgrid[0:n+1,0:n+1,0:n+1]
    v=np.array([x-cfg['sx'],y-cfg['sy'],z-cfg['sz']],float)
    sig=cfg['sigma']/cfg['dx']
    def blob(x):return np.exp(-(x*x).sum(0)/(2*sig**2))
    p=np.zeros_like(v)
    if cfg['source']=='explosion':
        g=blob(v)
        for k in range(3):p[k]=g-np.roll(g,-1,2-k)
    else:
        k=['x','y','vertical'].index(cfg['source'])
        v[k]+=.5
        p[k]=blob(v)
    p=p[:,1:-1,1:-1,1:-1].copy()
    return p/np.linalg.norm(p)
def matrix(cfg):
    # Independent dense assembly K=B^T C B on the interior using strain row products.
    n=cfg['n'];m=(n-1)**3
    J=np.full((3,n+1,n+1,n+1),-1,int)
    J[:,1:-1,1:-1,1:-1]=np.arange(3*m).reshape(3,n-1,n-1,n-1)
    rows=[]
    for i in range(3):
        r=J[i];s=np.roll(r,1,2-i)
        rows.append([(r.ravel(),1),(s.ravel(),-1)])
    for i,j in [(0,1),(0,2),(1,2)]:
        rows.append([(np.roll(J[i],-1,2-j).ravel(),1),(J[i].ravel(),-1),
                     (np.roll(J[j],-1,2-i).ravel(),1),(J[j].ravel(),-1)])
    a,c,f,k,xy,xz,yz=coeff(cfg)
    K=np.zeros((3*m,3*m))
    for i,j,weight in [(0,0,a),(1,1,a),(2,2,c),(0,1,k),(1,0,k),(0,2,f),(2,0,f),
                       (1,2,f),(2,1,f),(3,3,xy),(4,4,xz),(5,5,yz)]:
        for r,s in rows[i]:
            for t,u in rows[j]:
                ok=(r>=0)&(t>=0)
                np.add.at(K,(r[ok],t[ok]),s*u*weight.ravel()[ok])
    assert np.allclose(K,K.T)
    return K

def reference(cfg,end):
    a,c,f,k,xy,xz,yz=coeff(cfg)
    n=cfg['n'];src=force(cfg)
    old,p,nextp=[np.zeros((3,n+1,n+1,n+1)) for _ in range(3)]
    H=handoff(cfg['freq'])
    def F(v,i):return np.roll(v,-1,2-i)-v
    def B(v,i):return v-np.roll(v,1,2-i)
    for t in range(-H,end+1):
        if t>=0:yield p[:,1:-1,1:-1,1:-1].copy()
        x,y,z=p
        X,Y,Z=B(x,0),B(y,1),B(z,2)
        P=a*X+k*Y+f*Z;Q=a*Y+k*X+f*Z;R=c*Z+f*(X+Y)
        L=xy*(F(x,1)+F(y,0));M=xz*(F(x,2)+F(z,0));N=yz*(F(y,2)+F(z,1))
        du=np.array([F(P,0)+B(L,1)+B(M,2),F(Q,1)+B(L,0)+B(N,2),F(R,2)+B(M,0)+B(N,1)])
        nextp[:,1:-1,1:-1,1:-1]=(2*p-old+du)[:,1:-1,1:-1,1:-1]
        if t<H:
            arg=(np.pi*cfg['freq']*t*.001)**2
            nextp[:,1:-1,1:-1,1:-1]+=src*(1-2*arg)*np.exp(-arg)
        old,p,nextp=p,nextp,old

def samples(seed=505):
    rng=np.random.default_rng(seed);n=8
    base=json.loads((ROOT/'default.json').read_text())
    rows=[];logs=[]
    for j in range(24):
        cfg=dict(base,n=n,kind=['uniform','flat','dip','dome'][j%4],depth=float(rng.choice([.55,.65,.75])),
             sx=int(rng.integers(2,7)),sy=int(rng.integers(2,7)),sz=int(rng.integers(2,5)),
             speed=int(rng.choice([2000,2300,2500])),vs=int(rng.choice([950,1100,1250])),
             other=int(rng.choice([2600,2900,3100])),vsB=int(rng.choice([1300,1500,1650])),
             freq=int(rng.choice([10,12,16,18])),dx=float(rng.choice([10,13,16])),
             eps=float(rng.choice([.1,.15,.25])),delta=float(rng.choice([0,.04,.08])),
             gamma=float(rng.choice([.05,.12,.2])),sigma=12,source=['vertical','explosion','x','y'][(j+j//4)%4])
        lam,V=np.linalg.eigh(matrix(cfg))
        assert lam.min()>0 and lam.max()<4
        q=np.sqrt(lam);base_t=handoff(cfg['freq'])+int(rng.integers(0,30))
        lags=[0,1,4,8,16,48,96,176]
        want={base_t+t-h for t in lags for h in (0,1)}
        U={t:V.T@p.ravel() for t,p in enumerate(reference(cfg,max(want))) if t in want}
        def state(t):return np.stack((U[t],(U[t]-U[t-1])/q),axis=1)
        a=state(base_t);norm=np.linalg.norm(a,axis=1)
        keep=np.flatnonzero((norm>norm.max()*1e-5)&(q<.62))
        logs.append(dict(**cfg,context_ms=base_t,modes=len(keep)))
        for lag in lags[1:]:
            ids=rng.choice(keep,128,replace=len(keep)<128)
            rows.append(np.column_stack((q[ids],np.full(len(ids),lag),a[ids]/norm[ids,None],state(base_t+lag)[ids]/norm[ids,None])))
        if j%6==5:print('Shots generated:',j+1,flush=True)
    return torch.tensor(np.concatenate(rows),dtype=torch.float64).T,logs
def encode(x,y,q,params):
    # The identity displacement channel prevents a constant latent representation.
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
