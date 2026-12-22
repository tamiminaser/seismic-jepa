"""Post hoc experiments with true FD states. No such state enters a forecast."""
import argparse
import json
import numpy as np
from blocks import OUT,N,DIM,pack
from cases_new import TEST, shot
from propagate import CUT, Forecaster, load, resample
from graph import SEEDS

def decode(patches,basis):
    y=np.stack(patches)@basis[DIM//2:].T.copy()
    return y.reshape(-1,8,8,8,2,5,6,6,3).transpose(0,4,1,5,2,6,3,7,8).reshape(-1,40,48,48,3)[:,:39]
from previous import load_fd, energy, relative, validate
from lock import verify

ARCH=OUT/'diagnostics.npz'
REPORT=OUT/'diagnostics.json'

def build():
    f=Forecaster()
    archive={}
    for k in TEST:
        q=shot(k)
        v=load_fd(k,'vol')
        vp,vs=q.table[0,:2]
        c=vs/1700
        r=(vp/c-3050)/250
        # Offline interpolation can see later samples. Used only to estimate the
        # sensitivity to a better handoff and to a reset before every step.
        t=(np.arange(92)-19)/c+19
        canonical=(resample(np.eye(100),t).astype('f')@v.reshape(100,-1)).reshape(-1,39,48,48,3)
        h=(pack(canonical[CUT-4:CUT])@f.basis)[0]
        # Prefix and line buffers cannot affect tail output. The only
        # nonzero initial condition in this diagnostic is h.
        state=(h,np.zeros((CUT,v[0].size),'f'),np.zeros((2*CUT,96),'f'),r,c)
        for seed in SEEDS:
            model=load('jepa',seed)
            u,_=f.predict(state,model)
            archive[f'{k}_{seed}_start']=energy(v[80:],u[80:])
            del u
            # Same canonical interval as the frequent resets, with only
            # the handoff initialized from the FD history.
            continuous=[]
            z=h
            for i in range(CUT,92,2):
                z=model.step(z,r)
                if i>=80:
                    continuous.append(z)
            archive[f'{k}_{seed}_single']=energy(canonical[80:92],decode(continuous,f.basis))
            updates=[]
            # Six separate 80 ms forecasts covering canonical (+2.40, +2.88].
            for i in range(80,92,2):
                a=(pack(canonical[i-4:i])@f.basis)[0]
                updates.append(model.step(a,r))
            archive[f'{k}_{seed}_reset']=energy(canonical[80:92],decode(updates,f.basis))
        print('Diagnosed',k,flush=True)
    np.savez_compressed(ARCH,**archive)


def replay():
    with np.load(ARCH) as data,np.load(OUT/'observations.npz') as obs:
        shots={}
        for k in TEST:
            a=[]
            for s in SEEDS:
                z=data[f'{k}_{s}_start']
                e=obs[f'{k}_jepa_{s}_vol']
                np.testing.assert_allclose(z[0],e[0,80:],rtol=1.e-10)
                a.append([relative(e,80,100),relative(z,0,20),relative(data[f'{k}_{s}_reset'],0,12),
                          relative(data[f'{k}_{s}_single'],0,12)])
            scores=dict(zip(('actual','reference_handoff','reference_resets','single_same_window'),np.mean(a,axis=0)))
            scores['tail_norm']=float(np.sqrt(e[0,80:].sum()/e[0,:70].sum()))
            scores['reconstruction']=relative(obs[k+'_codec'],0,20)
            shots[k]=scores
    return dict(shots=shots,median={m:float(np.median([x[m] for x in shots.values()])) for m in scores})

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build',action='store_true')
    args=p.parse_args()
    verify()
    if args.build:build()
    result=replay()
    if args.build:REPORT.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    validate(result,json.loads(REPORT.read_text()))
    print('Post hoc sensitivities',result['median'])
