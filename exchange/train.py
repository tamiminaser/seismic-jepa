"""Learn directional messages from withheld future regions, then fit latent transitions."""
import numpy as np
from scipy.linalg import solve, eigh
from graph import WIDTH, FACE, DIAGONAL, ARMS, SEEDS, DIRS, LINKS, REGIONS, Dynamics, degree
from blocks import WORK, OUT, N
import argparse
import time

def training_set(width):
    return np.stack([np.load(WORK/f'x{i}.npy',mmap_mode='r')[:,:,:width] for i in range(52)])

def root_inverse(G):
    e,u=eigh(G,check_finite=False)
    return (u / np.sqrt(e + max(e[-1]*1.e-5, -e[0]+1.e-9)))@u.T

def statistics(x,j,seed,n=20000):
    # Entire target region withheld. Each example is normalized once,
    # with the same factor for the source and all future targets.
    rng=np.random.default_rng(seed)
    sites=np.flatnonzero(j<N)
    p=rng.choice(sites,n)
    i=rng.integers(0,len(x),n)
    t=rng.integers(2,17,n)
    a=x[i,t,j[p]]
    future=[x[i,t+k,p] for k in (2,4,6)]
    den=np.sqrt(3+sum(np.sum(v*v,axis=1,keepdims=True) for v in [a]+future))
    a=a/den
    return (a.T@a).astype(float),[(a.T@(y/den)).astype(float) for y in future]

def leading(M,r):
    return eigh(M,check_finite=False)[1][:,-r:][:,::-1]

def direction(G,cross,r,arm,steps):
    # The optimal linear least-squares head can be eliminated analytically.
    # Use a regularized Gram to standardize the learned embeddings.
    R=root_inverse(G)
    orth=leading(G,r)
    E=orth@root_inverse(orth.T@G@orth)
    cov=[R@C for C in cross]
    teacher=E.copy()
    for _ in range(steps if arm=='jepa' else 1):
        if arm=='direct':targets=cov
        elif arm=='white':targets=[C@R for C in cov]
        else:targets=[C@teacher for C in cov]
        E=R@leading(sum(T@T.T for T in targets),r)
        # Align latent coordinates before the moving average.
        if arm=='jepa':
            u,_,v=np.linalg.svd(E.T@G@teacher,full_matrices=False)
            teacher=.7*teacher+.3*(E@u@v)
    # A QR change of basis keeps the subspace and equalizes ridge penalties.
    return np.linalg.qr(E)[0]

def pretrain(x,arm,face,diagonal,seed,steps=8):
    if arm=='isolated':return []
    encoders=[]
    for j,(d,adj) in enumerate(zip(DIRS,LINKS)):
        r=face if degree(d)==1 else diagonal
        if arm=='fixed':
            E=np.eye(x.shape[-1],r)
        else:
            G,C=statistics(x,adj,seed+19*j)
            E=direction(G,C,r,arm,steps)
        encoders.append(E.astype('f'))
    return encoders

def fit(x,encoders,seed,ridge=.006,speed=.2,limit=85000,iterations=4):
    # Training history ends at +2.4 seconds. Predict the next two samples by
    # learning the new four-frame token, including the two overlapping samples.
    rng=np.random.default_rng(seed)
    moments=[]
    for g in REGIONS:
        count=52*18*len(g)
        sub=rng.choice(count,min(limit,count),replace=False)
        dest=g[sub%len(g)]
        i,t=divmod(sub//len(g),18)
        t+=4
        h=x[i,t,dest]
        future=x[i,t+1,dest]
        dim=x.shape[-1]+sum(e.shape[1] for e in encoders)
        face=x.shape[-1]+sum(e.shape[1] for e in encoders[:6])
        if speed:dim+=face
        X=np.empty((len(dest),dim),'f')
        X[:,:x.shape[-1]]=h
        start=x.shape[-1]
        for e,j in zip(encoders,LINKS):
            index=j[dest]
            src=x[i,t,np.minimum(index,N-1)]
            src[index==N]=0
            end=start+e.shape[1]
            X[:,start:end]=src@e
            start=end
        if speed:
            coeff=np.select([i<28,i<40],[0,1],-1).astype('f')
            X[:,start:]=X[:,:face]*(speed*coeff[:,None])
        scale=1/np.sqrt(np.einsum('ij,ij->i',X,X)[:,None]+3)
        X*=scale
        future*=scale
        gram=(X.T@X).astype(float)
        gram.flat[::dim+1]+=ridge
        moments.append((gram,X.T@future))
    return stabilize(encoders,moments,speed,seed,iterations=iterations)

def stabilize(encoders,moments,speed,seed,iterations=4,penalty=.035):
    # Synthetic errors, without any held-out data or reference correction.
    rng=np.random.default_rng(seed+126)
    for k in range(iterations+1):
        weights=[solve(G,Y,assume_a='pos').astype('f') for G,Y in moments]
        model=Dynamics(encoders,weights,speed)
        if k==iterations:
            return model
        noise=[]
        for r in (-1.,0.,1.):
            h=rng.normal(size=(N,model.width)).astype('f')
            for t in range(32):
                h=model.step(h,r)
                h/=max(np.linalg.norm(h),1.e-15)
                if t in (3,8,15,23,31):
                    noise.append(model.features(h,r))
        for (G,_),g in zip(moments,REGIONS):
            X=np.concatenate([u[g] for u in noise])
            X*=np.sqrt(len(g)*penalty/np.sum(X*X))
            G+=X.T@X


def train(arm,seed,x=None,iterations=4):
    if x is None:x=training_set(WIDTH)
    encoders=pretrain(x,arm,FACE,DIAGONAL,seed)
    return fit(x,encoders,seed,ridge=.009,speed=.3,iterations=iterations)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    parser.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=SEEDS)
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    np.save(OUT/'basis.npy',np.load(WORK/'basis.npy')[:,:WIDTH].copy())
    x=training_set(WIDTH)
    for seed in args.seeds:
        for arm in args.arms:
            start=time.perf_counter()
            net=train(arm,seed,x)
            net.save(OUT/f'{arm}_{seed}.npz')
            print(seed,arm,'seconds',round(time.perf_counter()-start,3),flush=True)
