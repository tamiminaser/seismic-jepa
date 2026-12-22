"""Fit directional JEPA messages and a forced recurrent graph on layered VTI cases."""
import argparse,json
import numpy as np
from scipy.linalg import solve,eigh
from geology import roster
from model.graph import WIDTH,N,RANK,HERE,LINK,pack,features,gates,rock,driver

TRAIN=[k for k in roster.keys() if roster.role(k)=='train']
SEEDS=(17,43,83)
ARMS=('jepa','direct','frozen','isolated')
def ref(k,ext):
    return np.memmap(roster.WORK/k/('fine.'+ext),'<f4','r',shape=(70,39,48,48,3) if ext=='vol' else (140,96))

def principal(A,r):
    v=eigh(A)[1][:,-r:][:,::-1]
    return v*np.sign(v[np.abs(v).argmax(axis=0),np.arange(r)])

def whitening(A):
    e,u=eigh(A)
    return (u/np.sqrt(np.maximum(e,0)+e[-1]*1.e-5))@u.T

def learn_edge(a,targets,arm):
    """Fit reduced-rank linear predictors to a hidden neighbor at three future times."""
    den=np.sqrt(.25+sum((x*x).mean(1,keepdims=True) for x in [a]+targets))
    a=(a/den).astype(float)
    G=a.T@a
    S=whitening(G)
    C=[S@(a.T@(v/den)) for v in targets]
    U=principal(G,RANK)
    teacher=U@whitening(U.T@G@U)
    for _ in range(8 if arm=='jepa' else 1):
        # The teacher sees only the future receiver. No differentiation through it.
        B=C if arm=='direct' else [x@teacher for x in C]
        E=S@principal(sum(x@x.T for x in B),RANK)
        if arm=='jepa':
            l,_,r=np.linalg.svd(E.T@G@teacher,full_matrices=False)
            teacher=.7*teacher+.3*(E@l@r)
    return np.linalg.qr(E)[0].astype('f')

def data():
    cov=np.zeros((192,192))
    for k in TRAIN:
        x=pack(ref(k,'vol')).reshape(-1,192)[::4]
        x=x/np.sqrt(.02+np.mean(x*x,axis=1,keepdims=True))
        cov+=x.T@x
    basis=principal(cov,WIDTH).astype('f')
    all_z=[];gx=[];gy=[];local=[]
    for k in TRAIN:
        z=pack(ref(k,'vol'))@basis
        all_z.append(z)
        l=z.reshape(70,10,12,12,WIDTH)[:,0,6]
        block=np.concatenate([l,np.roll(l,1,axis=0)],axis=-1)
        block[0,:,WIDTH:]=0
        gx.append(block.reshape(-1,WIDTH*2))
        gy.append(ref(k,'line').reshape(70,2,12,8).transpose(0,2,1,3).reshape(-1,16))
        local.append(rock(roster.shot(k)))
    x=np.vstack(gx).astype(float);y=np.vstack(gy)
    line=solve(x.T@x+.005*np.eye(2*WIDTH),x.T@y,assume_a='pos').astype('f')
    scale=np.float32(5.)
    return dict(basis=basis,line=line,scale=scale),np.stack(all_z)/scale,np.stack(local)

def designs(z,seed,rows=7500):
    rng=np.random.default_rng(seed)
    all_tr=[]
    for i,k in enumerate(TRAIN):
        t=rng.integers(1,70,rows)
        j=rng.integers(0,N,rows)
        q=roster.shot(k)
        drv=driver(q)[t,j]
        all_tr.append((t,j,drv))
    return all_tr

def fit(z,local,design,seed,arm,penalty):
    enc=[]
    for d in range(6):
        rng=np.random.default_rng(seed+19*d)
        i=rng.integers(len(TRAIN),size=60000)
        t=rng.integers(6,66,len(i))
        j=rng.choice(np.flatnonzero(LINK[:,d]!=N),len(i))
        a=z[i,t,LINK[j,d]]
        enc.append(learn_edge(a,[z[i,t+h,j] for h in (1,2,4)],arm)
                   if arm!='isolated' else np.zeros((WIDTH,RANK),'f'))
    G=np.zeros((456,456));rhs=np.zeros((456,WIDTH))
    for i,(t,j,drv) in enumerate(design):
        a,b=gates(local[i])
        neigh=[]
        for d,E in enumerate(enc):
            sender=LINK[j,d]
            msg=z[i,t-1,np.minimum(sender,N-1)]@E
            msg[sender==N]=0
            neigh.append(msg)
        h=z[i,t-1,j]
        past=z[i,np.maximum(t-2,0),j]*(t[:,None]>=2)
        X=features(h,past,np.concatenate(neigh,axis=1),drv,a[j],b[j])
        y=z[i,t,j]
        # Weight shots equally in RMS, temper dominance of near-source blocks.
        den=np.sqrt(.05+np.mean(y*y,axis=1,keepdims=True))
        w=1/(den*np.sqrt(np.mean(z[i]**2)+1e-5))
        w=w.astype(float)
        G+=(X*w).T@(X*w)
        rhs+=(X*w).T@(y*w)
    ridge=penalty*np.maximum(np.diag(G),.025*np.max(np.diag(G)))
    ridge[:144]*=.1
    W=solve(G+np.diag(ridge),rhs,assume_a='pos')
    return dict(enc=np.stack(enc),transition=W.astype('f'))

def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--penalty',type=float,default=.06)
    arg.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    arg.add_argument('--arms',nargs='+',default=ARMS,choices=ARMS)
    arg.add_argument('--output',type=str,default='weights')
    args=arg.parse_args()
    dest=HERE/args.output;dest.mkdir(parents=True,exist_ok=True)
    print('Training inputs',TRAIN,flush=True)
    model,z,local=data()
    print('Basis ready',flush=True)
    for seed in args.seeds:
        design=designs(z,seed)
        for arm in args.arms:
            trained=fit(z,local,design,seed,arm,args.penalty)
            np.savez(dest/f'{arm}_{seed}.npz',**model,**trained)
            print(seed,arm,flush=True)
    (dest/'training.json').write_text(json.dumps(dict(cases=TRAIN,**vars(args)),indent=2)+'\n')
if __name__=='__main__':main()
