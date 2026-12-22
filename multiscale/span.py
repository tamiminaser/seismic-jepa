"""Post hoc output-space bounds. Never call during fitting or forecasting."""
import argparse
import json
import numpy as np
from scipy.linalg import qr
from cases_multi import TEST,shot
from paths_e import OUT,ROOT,LEADS,SEEDS,N,WIDTH
from jumps import Jumps,CHANNELS
from dynamics import pack,resample
from prior import load_fd,validate
from fit import training_set
from lock_e import verify

PATH=OUT/'span.npz'
REPORT=OUT/'span.json'


def project(bank,targets):
    """Numerically orthogonalize the rows of the training target matrix.

    A separate best-fit coefficient vector is allowed for every future token.
    """
    basis,r=qr(bank.reshape(len(bank),-1).T.astype(float),mode='economic',
               check_finite=False)
    np.testing.assert_allclose(basis.T@basis,np.eye(len(bank)),atol=1.e-11)
    if np.min(np.abs(np.diag(r))) < 1.e-11*np.linalg.norm(r):
        raise ValueError('Training span needs rank revealing decomposition')
    t=targets.reshape(-1,basis.shape[0]).astype(float)
    orth=t-(t@basis)@basis.T
    np.testing.assert_allclose(orth@basis,0.,atol=2.e-10*max(1.,abs(t).max()))
    return np.stack([np.einsum('ij,ij->i',v,v).reshape(len(TEST),-1) for v in (t,orth)])


def build():
    jumps=Jumps.fit(training_set(WIDTH))
    basis=np.load(ROOT/'exchange/results/basis.npy')
    targets=[]
    for k in TEST:
        ratio=shot(k).table[0,1]/1700
        v=load_fd(k,'vol')
        t=(np.arange(92)-19)/ratio+19
        frames=(resample(np.eye(100),t).astype('f')@v.reshape(100,-1)).reshape(-1,39,48,48,3)
        targets.append(np.stack([pack(frames[b-4:b])[0]@basis for b in range(82,93,2)]))
    y=jumps.project(np.stack(targets))
    evidence={}
    for i,h in enumerate(LEADS):
        bank=jumps.targets[i].reshape(416,N,CHANNELS)
        evidence[str(h)]=project(bank,y)
        for s in SEEDS:
            with np.load(OUT/f'jepa_{s}_heads.npz') as z:
                student=z['online'][i].astype(float)
                teacher=z['teacher'][i].astype(float)
            evidence[f'{h}_{s}']=project(bank.astype(float)@student,y.astype(float)@teacher)
        print('Bound computed for',h*80,'ms',flush=True)
    np.savez_compressed(PATH,**evidence)


def replay():
    with np.load(PATH) as z,np.load(OUT/'diagnostic.npz') as d:
        shots={}
        for i,k in enumerate(TEST):
            row=shots[k]={}
            for h in LEADS:
                vals=[]
                for s in (None,*SEEDS):
                    tag=str(h) if s is None else f'{h}_{s}'
                    key=f'{k}_jump_late_{h}' if s is None else f'{k}_jepa_{s}_{h}_jump16'
                    truth,_,err=d[key]
                    f,res=z[tag][:,i]
                    # The projection calculation uses double precision, including
                    # the 16D matrix products previously evaluated in float32.
                    np.testing.assert_allclose(f,truth,rtol=2e-6,atol=1e-12)
                    if np.any(res<0) or np.any(res>err+1.e-5*truth):
                        raise ValueError(f'Unattainable bound at {key}')
                    vals.append([np.sqrt(res.sum()/f.sum()),np.sqrt(err.sum()/truth.sum()),
                                 res.sum()/err.sum()])
                row[str(h)]={}
                for space,v in [('32',vals[0]),('16',np.mean(vals[1:],axis=0))]:
                    for name,value in zip(('floor','error','fraction'),v):
                        row[str(h)][name+space]=float(value)
    med={str(h):{m:float(np.median([a[str(h)][m] for a in shots.values()]))
                 for m in row[str(h)]} for h in LEADS}
    return dict(median=med,shots=shots)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build',action='store_true')
    args=p.parse_args()
    if args.build:
        verify()
        build()
        REPORT.write_text(json.dumps(replay(),indent=2,allow_nan=False)+'\n')
    scores=replay()
    validate(scores,json.loads(REPORT.read_text()))
    print('Output-space bounds',scores['median'])
