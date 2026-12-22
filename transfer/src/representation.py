"""Training-only local context-to-future representation. No inference dependency."""
from cases3d import *
from time import perf_counter
import torch
from torch import nn
from copy import deepcopy

WIDTH=10
LAT=6
SEEDS=(29,47,71)
STEPS=1250

def teacher_data(keys):
    assert set(keys)<=set(TRAIN+VALID)
    rows=[]
    for j,key in enumerate(keys):
        vol=np.memmap(WORK/key/'fine.vol','<f4','r',shape=(70,39*48*48,3))
        ix=np.random.default_rng(j+97).choice(vol.shape[1],4096,replace=False)
        traces=vol[:,ix].reshape(70,-1).T.copy()
        # A smooth per-trace scale used only for learning a representation.
        traces/=np.sqrt(np.mean(traces**2,axis=1,keepdims=True)+1e-4*np.mean(traces**2))
        rows.append(traces)
    return torch.from_numpy(np.concatenate(rows))

def draw(data,n):
    series=data[torch.randint(len(data),(n,))]
    # No overlap between visible and masked intervals.
    idx=torch.randint(0,71-2*WIDTH,(n,1))+torch.arange(2*WIDTH)[None,:]
    block=series.gather(1,idx)
    return block[:,:WIDTH],block[:,WIDTH:]

def encoder():
    return nn.Sequential(nn.Linear(WIDTH,48),nn.SiLU(),nn.Linear(48,LAT))

def identity_penalty(z):
    z=z-z.mean(0)
    g=z.T@z/len(z)
    return (g-torch.eye(LAT)).square().sum()/LAT

def fit(data,valid,seed,kind):
    torch.manual_seed(seed)
    net=encoder();teacher=deepcopy(net).requires_grad_(False)
    head=nn.Sequential(nn.Linear(LAT,32),nn.SiLU(),nn.Linear(32,LAT if kind=='jepa' else WIDTH))
    opt=torch.optim.AdamW([*net.parameters(),*head.parameters()],lr=.003,weight_decay=.003)
    for step in range(STEPS):
        a,b=draw(data,512)
        ctx=net(a)
        target=teacher(b) if kind=='jepa' else b
        prediction=head(ctx)
        loss=(prediction-target).square().mean()+.5*identity_penalty(ctx)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            for old,new in zip(teacher.parameters(),net.parameters()):old.lerp_(new,.025)
    with torch.no_grad():
        a,b=draw(valid,4096)
        z=teacher(b)
        cov=torch.cov(z.T)
        vals=torch.linalg.eigvalsh(cov).clamp_min(0)
        v=vals/vals.sum()
        tgt=z if kind=='jepa' else b
        pred=head(net(a))
        diagnostics={'seed':seed,'validation_ratio':float(torch.mean((pred-tgt)**2)/torch.mean((tgt-tgt.mean(0))**2)),
                     'permuted_ratio':float(torch.mean((pred-tgt.roll(1,0))**2)/torch.mean((tgt-tgt.mean(0))**2)),
                     'spectrum':vals.tolist(),'effective_rank':float(1/(v@v))}
    state={name:p.detach().numpy() for name,p in teacher.named_parameters()}
    return state,diagnostics

def main():
    torch.set_num_threads(1)
    data=teacher_data(TRAIN)
    valid=teacher_data(VALID)
    results={};archive={}
    for kind in ['jepa','future']:
        results[kind]=[]
        for seed in SEEDS:
            t=perf_counter()
            weights,info=fit(data,valid,seed,kind)
            info['seconds']=perf_counter()-t
            print(kind,info,flush=True)
            if not np.isfinite(info['effective_rank']):raise ValueError('degenerate target')
            results[kind].append(info)
            archive.update({f'{kind}_{seed}_{k}':v for k,v in weights.items()})
    OUT.mkdir(exist_ok=True,parents=True)
    np.savez(OUT/'teachers.npz',**archive)
    (OUT/'teachers.json').write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':main()
