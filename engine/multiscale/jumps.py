"""Training-only global jump maps and differentiable multi-lead agreement."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from paths_e import N, LEADS, WIDTH, WORK
from trajectory import metric, FutureHead

CHANNELS=32
RANK=16
RIDGE=.002

def representation():
    # A motion-sensitive but nonsingular scaling of leading POD coefficients.
    k=metric()[:CHANNELS,:CHANNELS].astype(float)
    d,v=np.linalg.eigh(k)
    return ((v*np.sqrt(1.+12.*np.maximum(d,0.)))@v.T).astype('f')

class Jumps:
    """Direct predictors from a single global context, without recursive steps.

    Rows are whole B-series snapshots from 52 trajectories and 8 anchor times.
    Factorization avoids constructing a dense 16384 x 16384 matrix per lead.
    """
    def __init__(self,transform,dual,targets):
        self.transform=transform
        self.dual=dual
        self.targets=targets

    @classmethod
    def fit(cls,x):
        if x.shape!=(52,23,N,WIDTH):
            raise ValueError('Expected 52 complete training trajectories')
        T=representation()
        def rows(lead):
            return (x[:,7+lead:15+lead,:,:CHANNELS]@T).reshape(416,-1)
        X=rows(0)
        # Apply the same row scale to input and all future targets, keeping
        # the resulting operator linear in the context at every amplitude.
        scale=np.linalg.norm(X,axis=1,keepdims=True)
        X/=scale
        G=(X@X.T).astype(float)
        G.flat[::len(G)+1]+=RIDGE
        dual=cho_solve(cho_factor(G),X).astype('f')
        Y=np.stack([rows(h)/scale for h in LEADS])
        return cls(T,dual,Y)

    def project(self,h):
        return h[...,:CHANNELS]@self.transform

    def predict(self,anchor):
        alpha=self.dual@self.project(anchor).ravel()
        return (alpha@self.targets).reshape(len(LEADS),N,CHANNELS)

    def backward(self,grad):
        g=(self.targets@grad.reshape(len(LEADS),-1,1)).sum(axis=0).ravel()
        return (g@self.dual).reshape(N,CHANNELS)@self.transform.T

    def save(self,path):
        np.savez(path,transform=self.transform,dual=self.dual,targets=self.targets)

    @classmethod
    def read(cls,path):
        with np.load(path) as z:
            return cls(**dict(z))


class Projection(FutureHead):
    """Independent student and stop-gradient EMA teacher for one lead."""
    def __init__(self,seed,moving=True):
        rand=np.random.default_rng(seed).normal(size=(CHANNELS,RANK))
        self.online=np.linalg.qr(rand)[0].astype('f')
        self.teacher=self.online.copy()
        self.moving=moving
        self.g=np.zeros_like(self.online)


def penalty(jumps,heads,history,truth,index,grads,consistency=1.,strength=1.):
    """Compare direct and composed codes, supervised by the true future.

    history and truth use identical indices. Only truth supplies targets.
    Both sides of the agreement term differentiate back through the rollout.
    """
    direct=jumps.predict(history[index])
    g=np.zeros_like(direct)
    logs=np.zeros(3)
    for j,h in enumerate(LEADS):
        k=index+h
        a=jumps.project(history[k])
        b=direct[j]
        y=jumps.project(truth[k])
        if heads is None:
            p,q,t=a,b,y
        else:
            head=heads[j]
            p,q,t=a@head.online,b@head.online,y@head.teacher
        scale=strength*(1 if heads is None else CHANNELS/RANK)/(np.sum(y*y,dtype=float)+1.e-10)
        u,v,w=p-t,q-t,p-q
        logs+=.5*scale*np.array([np.sum(u*u,dtype=float),np.sum(v*v,dtype=float),
                                  consistency*np.sum(w*w,dtype=float)])
        dp=scale*(u+consistency*w)
        dq=scale*(v-consistency*w)
        if heads is not None:
            head.g+=a.T@dp+b.T@dq
            dp=dp@head.online.T
            dq=dq@head.online.T
        grads[k][:,:CHANNELS]+=dp@jumps.transform.T
        g[j]=dq
    grads[index][:,:CHANNELS]+=jumps.backward(g)
    return logs
