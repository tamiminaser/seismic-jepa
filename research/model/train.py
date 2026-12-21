"""Train and test a small spectral joint-embedding predictive model.

Run python train.py in this directory. Only synthetic fields are used.
The JS application implements the same finite differences and inference.
"""
from pathlib import Path
import json, math
import numpy as np
import torch

N, K = 192, 48   # N intervals along each axis, K sine modes retained per axis
DX, DT = 5., .001
END, SAMPLE = 360, 4
idx = np.arange(1, N)
modes = np.arange(1, K+1)
B = np.sqrt(2/N) * np.sin(np.pi/N * np.outer(idx, modes))
lam = 4 * np.sin(np.pi * modes / (2*N))**2
WAVE = np.sqrt(lam[:, None] + lam[None, :])

def handoff(f):
    return SAMPLE*math.ceil(1500/f/SAMPLE)

def reference(speed, f, sx, sz, end=END):
    """Return p_t in the interior every millisecond, from pulse peak t=0.
    Zero pressure along all four sides. Time step and f in ms and Hz.
    """
    r2 = (speed*DT/DX)**2
    assert 0 < r2 <= .5
    prev, cur, work = (np.zeros((N+1,N+1)) for _ in range(3))
    start = handoff(f)
    for t in range(-start, end+1):
        if t>=0:
            yield cur[1:-1,1:-1].copy()
        if t==end: return
        p = cur[1:-1,1:-1]
        work[1:-1,1:-1] = ((2-4*r2)*p - prev[1:-1,1:-1]
            +r2*(cur[1:-1,2:]+cur[1:-1,:-2]+cur[2:,1:-1]+cur[:-2,1:-1]))
        if t<start:
            a = (np.pi*f*t*DT)**2
            work[sz,sx] += (1-2*a)*np.exp(-a)
        prev,cur,work = cur,work,prev

def samples(seed=17):
    rng = np.random.default_rng(seed)
    rows = []
    for speed in [1500,1750,2250,2500,2750,3000]:
        for freq in [14,18,22,26,30,34]:
            x,z = rng.integers(38,154,2)
            q = WAVE*speed*DT/DX
            base = handoff(freq) + rng.integers(0,55)
            lags = [0,1,4,16,48,96,176]
            want = {i+base-j for i in lags for j in (1,0)}
            p = {i:B.T@field@B for i,field in enumerate(reference(speed,freq,x,z,max(want))) if i in want}
            def state(i):
                return np.stack([p[i],(p[i]-p[i-1])/q], axis=-1)
            a = state(base)
            norm = np.linalg.norm(a,axis=-1)
            # Equalize modal energies, ignoring modes below a numerical floor.
            good = np.flatnonzero(norm>norm.max()*1.e-5)
            for lag in lags[1:]:
                ids = rng.choice(good,size=128,replace=False)
                rows.append(np.column_stack([q.ravel(),np.full(q.size,lag),
                    (a/norm[...,None].clip(1e-15)).reshape(-1,2),
                    (state(base+lag)/norm[...,None].clip(1e-15)).reshape(-1,2)])[ids])
    return torch.tensor(np.concatenate(rows),dtype=torch.float64).T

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

def rollout(weights, speed, freq, sx, sz):
    """Per-frame relative pressure errors and cumulative space-time metrics."""
    start=handoff(freq)
    q=WAVE*speed*DT/DX
    w0,w1,w2=weights[3:]
    angle=q*(w0+w1*q**2+w2*q**4)
    sums = np.zeros(4)
    frames = []
    for t,p in enumerate(reference(speed,freq,sx,sz)):
        if t==start-1: prior=B.T@p@B
        if t==start:
            u=B.T@p@B
            u,v=encode(u,(u-prior)/q,q,weights[:3])
        if t<=start or t%SAMPLE: continue
        arg=(t-start)*angle
        hat=np.cos(arg)*u+np.sin(arg)*v
        proj=B.T@p@B
        exact=B@proj@B.T
        prediction=B@hat@B.T
        a=np.array([np.sum(x*x) for x in (p,p-prediction,p-exact,proj-hat)])
        np.testing.assert_allclose(a[1],a[2]+a[3],rtol=1e-7,atol=1e-12)
        sums+=a
        frames.append([t,*np.sqrt(a[1:]/a[0]),float(prediction[95,143]),float(p[95,143])])
    return dict(speed=speed,freq=freq,sx=sx,sz=sz,forecast_from_ms=start,
                relative_l2=np.sqrt(sums[1:]/sums[0]).tolist(),frames=frames)

if __name__=='__main__':
    torch.set_num_threads(2)
    weights,history=fit(samples())
    cases=[(2000,24,96,96),(2000,24,62,76),(2000,24,96,40),
           (1600,32,62,76),(2400,20,96,40),(2900,16,96,96),(1500,34,96,96)]
    results=[rollout(weights,*case) for case in cases]
    for c in results: print(c['speed'],c['freq'],c['relative_l2'])
    out=Path(__file__).resolve().parent
    (out/'model.json').write_text(json.dumps(dict(weights=weights.tolist(),loss=history,tests=results),indent=2))
