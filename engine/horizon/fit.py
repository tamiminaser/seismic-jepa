"""Moment-based initialization. The only field data come from the B training bank."""
import numpy as np
from scipy.linalg import solve,cho_factor,cho_solve
from dynamics import *
from train import training_set

def moments(x,enc,seed,lags,ridge=.009,speed=.3,limit=85000):
    rng=np.random.default_rng(seed)
    records=[]
    first=max([4]+[t for t,w,a in lags])
    for g in REGIONS:
        count=52*(22-first)*len(g)
        sub=rng.choice(count,min(limit,count),replace=False)
        dest=g[sub%len(g)]
        i,t=divmod(sub//len(g),22-first)
        t+=first
        face=WIDTH+6*FACE
        dim=WIDTH+sum(e.shape[1] for e in enc)+sum(w for t0,w,a in lags)
        if speed:dim+=face
        X=np.empty((len(dest),dim),'f')
        X[:,:WIDTH]=x[i,t,dest]
        start=WIDTH
        for e,j in zip(enc,LINKS):
            index=j[dest]
            src=x[i,t,np.minimum(index,N-1)]
            src[index==N]=0
            end=start+e.shape[1]
            X[:,start:end]=src@e
            start=end
        for lag,w,a in lags:
            X[:,start:start+w]=x[i,t-lag,dest,:w]*a
            start+=w
        if speed:
            coeff=np.select([i<28,i<40],[0,1],-1).astype('f')
            X[:,start:]=X[:,:face]*(speed*coeff[:,None])
        scale=1/np.sqrt(np.einsum('ij,ij->i',X,X)[:,None]+3)
        X*=scale
        Y=x[i,t+1,dest]*scale
        G=np.zeros((dim,dim))
        for b in np.array_split(X,12): G+=b.T@b
        G.flat[::dim+1]+=ridge
        records.append((G,X.T@Y))
    return records

def stabilize(enc,records,lags,seed,speed=.3,iterations=4,penalty=.035):
    rng=np.random.default_rng(seed+126)
    depth=max([0]+[t for t,w,a in lags])
    for k in range(iterations+1):
        factors=[cho_factor(G) for G,Y in records]
        weights=[cho_solve(f,Y).astype('f') for f,(G,Y) in zip(factors,records)]
        model=Transition(enc,weights,lags,speed)
        if k==iterations:return model, factors
        noise=[]
        for r in (-1.,0.,1.):
            hs=[rng.normal(size=(N,WIDTH)).astype('f') for _ in range(depth+1)]
            for t in range(32):
                hs.append(model.step(hs,r))
                hs=hs[-depth-1:]
                if t in (3,8,15,23,31):
                    noise.append(model.features(hs,r))
                    amp=max(max(np.linalg.norm(x) for x in hs),1.e-15)
                    hs=[x/amp for x in hs]
        for (G,_),g in zip(records,REGIONS):
            X=np.concatenate([u[g] for u in noise])
            X/=np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1.e-10)
            X*=np.sqrt(len(g)*penalty/np.sum(X*X))
            G+=X.T@X
