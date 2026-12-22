"""Frozen 16-D representation probe. See PROBE.md for scope."""
from train import ARMS, SEEDS, Joint
from graph import *
from evaluate import check, KEYS, shot, WORK
from statistics_free import verify
import json

def sample(k):
    q=shot(k)
    pts=locations()[np.random.default_rng(810+KEYS.index(k)).choice(19*24*24,512,replace=False)]
    x,y,z=np.moveaxis((pts/64).astype(int),-1,0)
    ref=np.memmap(WORK/k/'fine.vol','<f4','r',shape=SHAPE)
    return (*features(q,pts),torch.from_numpy(ref[:,z-1,y,x].transpose(1,2,3,0).copy()))

@torch.inference_mode()
def evaluate():
    from data import TRAIN
    tr,_=torch.load(CACHE/'inputs.pt',weights_only=True,mmap=True)
    idx=torch.arange(len(TRAIN))[:,None]*2304+torch.arange(32)
    g,r,f,a,y,_=(v[idx.flatten()] for v in tr)
    test={k:sample(k) for k in KEYS}
    c=clock()
    archive={}
    for seed in SEEDS:
        base=load('wave',seed)
        def design(inputs):
            z=base(*inputs)
            return (z@(c@c.T/35.)*3).reshape(-1,48),z@c
        train_x,_=design((g,r,f,a))
        target=y.reshape(-1,70).double()
        dirs=torch.linalg.eigh(train_x.T@train_x)[1][:,-16:]
        encoders={'pca':lambda x:x@dirs}
        for arm in ARMS[1:]:
            j=Joint(arm)
            j.load_state_dict(torch.load(OUT/f'{arm}{seed}_head.pt',weights_only=True)['joint'])
            encoders[arm]=j.encoder
        def affine(x):return torch.cat((x.double(),torch.ones(len(x),1,dtype=torch.double)),1)
        weights={}
        for name,enc in encoders.items():
            u=affine(enc(train_x))
            gram=u.T@u
            penalty=torch.eye(17,dtype=torch.double)*gram.trace()/17*1.e-5
            penalty[-1,-1]=0
            weights[name]=torch.linalg.solve(gram+penalty,u.T@target)
        for k,(q,l,b,R,obs) in test.items():
            x,standard=design((q,l,b,R))
            preds={n:(affine(m(x))@weights[n]).reshape_as(obs) for n,m in encoders.items()}
            preds['synthesis']=standard
            for name,pred in preds.items():
                err=pred.double()*scale(q)[...,None]-obs.double()
                archive[f'{k}_{name}{seed}']=np.array([obs.double().square().sum().item(),err.square().sum().item()])
    np.savez(OUT/'probe.npz',**archive)

def summary():
    rows={}
    with np.load(OUT/'probe.npz') as data:
        for arm in [*ARMS[1:],'pca','synthesis']:
            vals=np.array([[data[f'{k}_{arm}{i}'] for i in SEEDS] for k in KEYS])
            rows[arm]=np.sqrt(vals[...,1]/vals[...,0])
    return dict(medians={m:np.median(r.mean(1)) for m,r in rows.items()},
                gains={m:np.median((100*(1-rows['jepa']/r)).mean(1)) for m,r in rows.items() if m!='jepa'},
                errors={m:r.tolist() for m,r in rows.items()})

if __name__=='__main__':
    check()
    path=OUT/'probe.json'
    if '--build' in sys.argv:
        evaluate()
        path.write_text(json.dumps(summary(),indent=2,allow_nan=False)+'\n')
    out=summary()
    verify(out,json.loads(path.read_text()))
    print(out['medians'],out['gains'])
