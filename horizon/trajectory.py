"""Differentiate entire forecasts without a teacher reset. Also used to test gradients."""
import numpy as np
from dynamics import *
from scipy.linalg import cho_solve
from functools import lru_cache

@lru_cache(None)
def metric():
    # Temporal derivative in a patch. The energy ratio cancels constant density,
    # cell volume and the common clock interval of the homogeneous trajectory.
    b=np.load(ROOT/'exchange/results/basis.npy').reshape(4,-1,WIDTH)
    diff=np.diff(b,axis=0).reshape(-1,WIDTH).astype(float)
    return (diff.T@diff).astype('f')

def loss_gradient(h,y,beta):
    """Relative state loss + pooled kinetic energy ratio discrepancy per region."""
    err=h-y
    scale=float(np.sum(y*y,dtype=float))+1.e-12
    loss=.5*float(np.sum(err*err,dtype=float))/scale
    grad=err/scale
    if beta:
        K=metric()
        v=h@K
        target=y@K
        ref=np.einsum('ij,ij->i',target,y,dtype=float)
        pred=np.einsum('ij,ij->i',v,h,dtype=float)
        # Disjoint sets of blocks. Normalize by the total to avoid amplifying
        # regions that have little motion.
        total=ref.sum()+1.e-12
        for g in REGIONS:
            denom=(ref[g].sum()+.005*total)*total
            delta=pred[g].sum()-ref[g].sum()
            loss+=.5*beta*delta**2/denom
            grad[g]+=float(2*beta*delta/denom)*v[g]
    return float(loss),grad

def adjoint(net,hbar,r,hsbar):
    """Accumulate one time step's adjoint into the earlier token gradients."""
    z=np.concatenate([hbar[g]@w.T for g,w in zip(REGIONS,net.weights)])[ORDER]
    if net.speed:z[:,:net.faces]+=z[:,-net.faces:]*(net.speed*r)
    hsbar[-1]+=z[:,:WIDTH]
    ptr=WIDTH
    for e,adj in zip(net.encoders,LINKS):
        # Translation on the valid senders is one-to-one.
        valid=adj<N
        hsbar[-1][adj[valid]]+=z[valid,ptr:ptr+e.shape[1]]@e.T
        ptr+=e.shape[1]
    for t,w,a in net.lags:
        hsbar[-1-t][:,:w]+=z[:,ptr:ptr+w]*a
        ptr+=w

def linear(x,weights):
    return np.concatenate([x[g]@w for g,w in zip(REGIONS,weights)])[ORDER]

def rollout(net,seq,r,beta=0.,gradients=None,head=None):
    # seq begins with depth+1 true tokens. Every later state is generated.
    m=net.depth+1
    hist=list(seq[:m])
    tape=[]
    dh=[np.zeros_like(seq[0]) for _ in range(m)]
    value=0.
    for target in seq[m:]:
        X=net.features(hist,r)
        if gradients is not None:tape.append(X)
        h=linear(X,net.weights)
        hist.append(h)
        loss,grad=loss_gradient(h,target,beta)
        if head is not None:
            aux,daux=head.loss(h,target)
            loss+=aux
            grad+=daux
        dh.append(grad)
        value+=loss
    if gradients is not None:
        for t in range(len(tape)-1,-1,-1):
            if t:adjoint(net,dh[m+t],r,dh[:m+t])
        for g,gw in zip(REGIONS,gradients):
            X=np.concatenate([u[g] for u in tape])
            Y=np.concatenate([v[g] for v in dh[m:]])
            gw+=X.T@Y
    return value

def gradient(net,x,shots,beta,begin=12,end=22,head=None):
    gs=[np.zeros_like(w) for w in net.weights]
    loss=0.
    for i in shots:
        r=0 if i<28 else (1 if i<40 else -1)
        loss+=rollout(net,x[i,begin-net.depth:end+1],r,beta,gs,head)
    return loss,gs

def direction(grads,factors):
    return [cho_solve(f,g,check_finite=False).astype('f') for f,g in zip(factors,grads)]

def inner(x,y):
    return sum(float(np.einsum('ij,ij->',a,b,dtype=float)) for a,b in zip(x,y))

def altered(net,ds,step):
    return Transition(net.encoders,[w-step*v for w,v in zip(net.weights,ds)],net.lags,net.speed)


class FutureHead:
    """Training-only prediction of features of future local motion.

    The context input is the free forecast from the last visible token.
    The target encoder sees the actual future token and has no gradients.
    """
    def __init__(self,seed,moving=True):
        K=metric().astype(float)
        e,u=np.linalg.eigh(K)
        self.map=((u*np.sqrt(np.maximum(e,0)))@u.T).astype('f')
        q=np.random.default_rng(seed+24).standard_normal((WIDTH,96))
        self.online=np.linalg.qr(q)[0].astype('f')
        self.teacher=self.online.copy()
        self.moving=moving
        self.g=np.zeros_like(self.online)

    def loss(self,h,y):
        a=h@self.map
        b=y@self.map
        diff=a@self.online-b@self.teacher
        scale=.4/max(1.e-10,float((b*b).sum()))
        self.g+=scale*(a.T@diff)
        return .5*scale*float(np.sum(diff*diff)),scale*((diff@self.online.T)@self.map.T)

    def update(self):
        # Polar projection keeps every online direction nonzero and independent.
        # Normalize tangent motion before retraction, so scaling the loss
        # or a change in training amplitude cannot silently freeze the teacher.
        a=self.online.T@self.g
        tangent=self.g-self.online@(.5*(a+a.T))
        rate=.065/max(1.e-6,float(np.linalg.norm(tangent)))
        u,_,vh=np.linalg.svd(self.online-rate*tangent,full_matrices=False)
        self.online=u@vh
        if self.moving:self.teacher+=.2*(self.online-self.teacher)
        self.g.fill(0.)

def optimize(start,factors,x,seed,beta=.3,epochs=3,mode='state'):
    """Reverse-mode differentiation through 10 to 15 uninterrupted steps."""
    rng=np.random.default_rng(seed+407)
    head=FutureHead(seed,moving=mode!='frozen') if mode in ('jepa','noenergy','short','frozen') else None
    net=start
    records=[]
    for epoch in range(epochs):
        for batch in np.array_split(rng.permutation(len(x)),13):
            begin=int(rng.integers(7,13))
            value,gs=gradient(net,x,batch,beta,begin=begin,head=head)
            ds=direction(gs,factors)
            slope=inner(gs,ds)
            step=min(.08,.36*value/max(1.e-15,slope))
            alpha=(.9-.4*epoch/max(1,epochs-1))*step
            net=altered(net,ds,alpha)
            if head is not None:head.update()
            if not np.isfinite(value):raise ArithmeticError('Nonfinite training objective')
            records.append([int(begin),value,alpha])
    return net,records,head
