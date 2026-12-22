"""Fit the recurrent operator with four independently predicted horizons."""
import argparse
import json
import time
import numpy as np
from paths_e import (ARMS,BASE,SEEDS,REGIONS,WIDTH,LEADS,LAGS,WORK,OUT,load)
from jumps import Jumps,Projection,penalty
from fit import training_set, moments, stabilize
from trajectory import adjoint,linear,loss_gradient,direction,inner,altered


def simulate(net,seq,r,anchor,gs,jumps=None,heads=None,consistency=1.,strength=1.):
    n=net.depth+1
    hs=list(seq[:n])
    tape=[]
    dh=[np.zeros_like(hs[0]) for _ in hs]
    values=np.zeros(4)
    for goal in seq[n:]:
        X=net.features(hs,r)
        tape.append(X)
        h=linear(X,net.weights)
        hs.append(h)
        loss,grad=loss_gradient(h,goal,0.)
        values[0]+=loss
        dh.append(grad)
    if jumps is not None:
        if not n<=anchor or anchor+max(LEADS)>=len(seq):
            raise ValueError('Anchor must be predicted and all leads observed')
        values[1:]=penalty(jumps,heads,hs,seq,anchor,dh,consistency,strength)
    if gs is not None:
        for t in range(len(tape)-1,0,-1):
            adjoint(net,dh[n+t],r,dh[:n+t])
        for g,gw in zip(REGIONS,gs):
            X=np.concatenate([t[g] for t in tape])
            Y=np.concatenate([v[g] for v in dh[n:]])
            gw+=X.T@Y
    return values


def initialize(x,seed,family):
    enc=load(family,seed).encoders
    G=moments(x,enc,seed,LAGS,ridge=.0025,limit=120000)
    return stabilize(enc,G,LAGS,seed,penalty=.024)


def optimize(net,factors,x,seed,jumps,arm,epochs=4,strength=1.,gamma=1.,callback=None):
    rng=np.random.default_rng(seed+1577)
    heads=None
    if arm in ('jepa','frozen','free'):
        heads=[Projection(seed+47*h,arm!='frozen') for h in LEADS]
        initial=[head.teacher.copy() for head in heads]
    if arm=='state':
        jumps=None
    if arm=='free':
        gamma=0.
    log=[]
    for epoch in range(epochs):
        for ids in np.array_split(rng.permutation(len(x)),13):
            begin=int(rng.integers(6,12))
            anchor=int(rng.integers(begin+1,15))
            gs=[np.zeros_like(w) for w in net.weights]
            total=np.zeros(4)
            for i in ids:
                r=0 if i<28 else (1 if i<40 else -1)
                offset=begin-net.depth
                total+=simulate(net,x[i,offset:],r,anchor-offset,gs,jumps,heads,gamma,strength)
            ds=direction(gs,factors)
            slope=inner(gs,ds)
            # Normalize using the common state loss. Do not raise the
            # learning rate just because direct heads have irreducible error.
            step=min(.10,.52*total[0]/max(1.e-15,slope))
            alpha=(1.-.45*epoch/max(1,epochs-1))*step
            net=altered(net,ds,alpha)
            if heads is not None:
                for head in heads:
                    head.update()
            if not np.isfinite(total).all():
                raise ArithmeticError('Nonfinite objective')
            log.append([begin,anchor,*total,float(alpha)])
        if callback is not None:
            callback(net,epoch,log)
    info=dict(training=log)
    if heads is not None:
        info.update(shift=[float(np.linalg.norm(h.teacher-z)/np.linalg.norm(z)) for h,z in zip(heads,initial)],
                    min_sv=[float(np.linalg.svd(h.teacher,compute_uv=False).min()) for h in heads])
    return net,info,heads


def learn(arms,seeds):
    from paths_e import previous
    WORK.mkdir(exist_ok=True,parents=True)
    OUT.mkdir(exist_ok=True,parents=True)
    x=training_set(WIDTH)
    j=Jumps.fit(x)
    for seed in seeds:
        for family in ('jepa','direct','fixed'):
            group=[a for a in arms if BASE[a]==family]
            if not group:
                continue
            tic=time.perf_counter()
            # Reconstruct the same inverse moment preconditioner as in 1D.
            _,fac=initialize(x,seed,family)
            init='state' if family=='jepa' else family
            start=previous(init,seed)
            setup=time.perf_counter()-tic
            for arm in group:
                tic=time.perf_counter()
                net,record,heads=optimize(start,fac,x,seed,j,arm,epochs=2,strength=.75)
                seconds=time.perf_counter()-tic
                name=f'{arm}_{seed}'
                record.update(start=init,seed=seed,arm=arm,setup=setup,seconds=seconds)
                net.save(OUT/f'{name}.npz')
                if heads:
                    np.savez(OUT/f'{name}_heads.npz',
                             online=np.stack([p.online for p in heads]),
                             teacher=np.stack([p.teacher for p in heads]))
                (OUT/f'{name}.json').write_text(json.dumps(record,indent=1,allow_nan=False)+'\n')
                print(time.strftime('%T'),name,'setup',round(setup,2),'train',round(seconds,2),flush=True)
            del fac


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    p.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=SEEDS)
    args=p.parse_args()
    learn(args.arms,args.seeds)
