"""Packet-level JEPA and direct-future teacher pretraining plus frozen probes.

The default command replays held-out diagnostics with NumPy and PyTorch.
--train requires only T1..6, D1..3, V1..2 reference volumes and replaces the
archive. Only weights.npz is consumed by the downstream circuit objectives.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

torch.set_num_threads(1)
HERE = Path(__file__).resolve().parent
BANK = HERE.parent / '.runs' / 'transfer'
OUT = HERE / 'teachers'
TRAIN = ('T1','T2','T3','T4','T5','T6','D1','D2','D3')
VALID = ('V1','V2')
SEEDS = (27,63,109)
D, C, CONTEXT, STEPS, EPS = 60, 16, 2, 3, 1.e-5
B, UPDATES, PROBE_UPDATES = 256, 1400, 650
FUTURE = slice(CONTEXT, CONTEXT+STEPS)
PARAMS = ('W1','b1','W2','b2')
HORIZON = torch.tensor([1.,.8,.64])


def normalized(x):
    # Each packet uses only its own 60 entries. No future samples in context.
    return x/torch.sqrt(EPS+x.square().mean(-1,keepdim=True))


def sites(keys):
    """Return selected traces organized as pair, time, site times component."""
    assert keys in (TRAIN,VALID)
    traces = []
    for key in keys:
        rng = np.random.default_rng(46299+(TRAIN+VALID).index(key))
        p = rng.choice(39*47*47, size=2048, replace=False)
        i = (p%47) + 48*((p//47)%47) + 48*48*(p//(47*47))
        near = np.stack([i, i+np.where(np.arange(len(i))%2,1,48)],axis=1)
        a = np.memmap(BANK/key/'fine.vol', '<f4', 'r', shape=(70,39*48*48,3))
        traces.append(torch.from_numpy(a[:,near].transpose(1,0,2,3).copy().reshape(-1,70,6)))
    return torch.cat(traces)


def sample(x,n,g,flip=True):
    idx = torch.randint(len(x),(n,1),generator=g)
    first = torch.randint(21,(n,1),generator=g)
    a = x[idx,first+torch.arange(50)].reshape(n,CONTEXT+STEPS,D)
    if flip:
        a.mul_(torch.randint(2,(n,1,1),generator=g)*2-1)
    return normalized(a)


def encoder():
    return nn.Sequential(nn.Linear(D,64), nn.SiLU(), nn.Linear(64,C))


class Roll(nn.Module):
    """No teacher forcing. Each new state is a function of prior states only."""
    def __init__(self, objective):
        super().__init__()
        self.step = nn.Sequential(nn.Linear(2*C,64),nn.SiLU(),nn.Linear(64,C))
        # Output width differs. Match total trainable budget at 2,541 per readout.
        width, out = (77,C) if objective=='jepa' else (33,D)
        self.head = nn.Sequential(nn.Linear(C,width),nn.SiLU(),nn.Linear(width,out,bias=False))
        assert sum(p.numel() for p in self.head.parameters()) == 2541

    def forward(self,z):
        assert z.shape[1:] == (CONTEXT,C)
        prev, now = z.unbind(dim=1)
        future=[]
        for _ in range(STEPS):
            prev,now = now,self.step(torch.cat([prev,now],dim=-1))
            future.append(now)
        return self.head(torch.stack(future,dim=1))


def objective(pred,truth):
    return ((pred-truth).square().mean((0,2))*HORIZON).sum()/HORIZON.sum()


def pretrain(data,seed,kind):
    torch.manual_seed(seed)
    source = encoder()
    teacher = deepcopy(source).requires_grad_(False)
    head = Roll(kind)
    opt = torch.optim.AdamW([*source.parameters(),*head.parameters()],lr=.0025,weight_decay=.002)
    rng = torch.Generator().manual_seed(seed+10000)
    for _ in range(UPDATES):
        pack = sample(data,B,rng)
        states = source(pack[:,:CONTEXT])
        forecast = head(states)
        goal = teacher(pack[:,FUTURE]) if kind=='jepa' else pack[:,FUTURE]
        z = states.flatten(0,1)
        z = z - z.mean(0)
        penalty = ((z.T@z/len(z))-torch.eye(C)).square().sum()/C
        loss = objective(forecast,goal) + .45*penalty
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            for a,b in zip(teacher.parameters(),source.parameters()):
                a.lerp_(b,.035)
    return teacher,head


def fresh(data,teacher):
    """Discard the old predictor and fit identical signed waveform probes."""
    torch.manual_seed(511)
    head = Roll('direct')
    opt = torch.optim.AdamW(head.parameters(),lr=.003,weight_decay=.002)
    rng = torch.Generator().manual_seed(33001)
    for _ in range(PROBE_UPDATES):
        pack = sample(data,B,rng)
        with torch.no_grad():
            context = teacher(pack[:,:CONTEXT])
        pred = head(context)
        loss = objective(pred,pack[:,FUTURE])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return head


def put(module,name,archive):
    for k,p in module.state_dict().items():
        archive[name+'.'+k] = p.detach().numpy().copy()


def train():
    t = perf_counter()
    out, tests = {}, {}
    data = sites(TRAIN)
    val = sites(VALID).reshape(2,2048,70,6)
    for i,k in enumerate(VALID):
        g = torch.Generator().manual_seed(917+i)
        tests[k] = sample(val[i],512,g,flip=False).numpy()
    x = sample(data,4096,torch.Generator().manual_seed(4321),False).flatten(0,1)
    out['pod'] = torch.linalg.eigh(x.T@x)[1][:,-C:].T.numpy().copy()
    out['random'] = torch.linalg.qr(torch.randn(D,C,generator=torch.Generator().manual_seed(411)))[0].T.numpy().copy()
    for j,seed in enumerate(SEEDS,1):
        for kind in ('jepa','direct'):
            name = kind+str(j)
            teacher,head = pretrain(data,seed,kind)
            for key,p in zip(PARAMS,teacher.parameters()):
                out[name+'_'+key] = p.detach().numpy().copy()
            put(head,name,tests)
            print(name,'finished at',round(perf_counter()-t,1),'s',flush=True)
    OUT.mkdir(exist_ok=True)
    np.savez(OUT/'weights.npz',**out)
    print('Weights complete',flush=True)
    for name in names():
        teacher = recover(name,out)
        put(fresh(data,teacher),'probe.'+name,tests)
        print(name,'fresh at',round(perf_counter()-t,1),'s',flush=True)
    np.savez_compressed(OUT/'probes.npz',**tests)
    print('Total elapsed seconds',round(perf_counter()-t,2),flush=True)


def names():
    return [kind+str(j) for kind in ('jepa','direct') for j in (1,2,3)] + ['pod','random']


def recover(name,params):
    if name in ('pod','random'):
        w = torch.from_numpy(params[name])
        torch.testing.assert_close(w@w.T,torch.eye(C),atol=2.e-6,rtol=2.e-6)
        return lambda x:x@w.T
    net = encoder().requires_grad_(False)
    for key,p in zip(PARAMS,net.parameters()):
        w = torch.from_numpy(params[name+'_'+key])
        assert w.shape==p.shape and w.isfinite().all()
        p.copy_(w)
    return net


def restore(name,archive):
    m = Roll('jepa' if name.startswith('jepa') else 'direct')
    p = {k:torch.from_numpy(archive[name+'.'+k]) for k in m.state_dict()}
    m.load_state_dict(p)
    return m.eval().requires_grad_(False)


def permutation(i):
    # Reproduce validation sample starts and rotate context locations within
    # the same shot and start time. Targets retain their original ordering.
    g = torch.Generator().manual_seed(917+i)
    torch.randint(2048,(512,1),generator=g)
    t = torch.randint(21,(512,1),generator=g)[:,0]
    idx = torch.arange(len(t))
    for j in range(21):
        group = torch.where(t == j)[0]
        assert len(group)>1
        idx[group] = group.roll(len(group)//2)
    assert torch.equal(t[idx],t) and (idx != torch.arange(len(t))).all()
    return idx


def evaluate(head,z,y,shuffle):
    # Ratios use all targets in one shot. A zero prediction scores one.
    def mse(pred):
        truth = y.double()
        num = (pred.double()-truth).square().sum((0,2))
        denom = truth.square().sum((0,2))
        return float(num.sum()/denom.sum()), (num/denom).tolist()
    error,steps = mse(head(z))
    baseline,_ = mse(head(z[shuffle]))
    return dict(relative_mse=error, step_relative_mse=steps, permuted_mse=baseline)


@torch.no_grad()
def replay():
    with np.load(OUT/'weights.npz') as f:
        params = dict(f)
    with np.load(OUT/'probes.npz') as f:
        archive = dict(f)
    assert set(params) == {n+'_'+p for n in names()[:6] for p in PARAMS}|{'random','pod'}
    report = {}
    for name in names():
        encode = recover(name,params)
        probe = restore('probe.'+name,archive)
        native = None if name in ('random','pod') else restore(name,archive)
        row = {}
        for i,key in enumerate(VALID):
            pack = torch.from_numpy(archive[key])
            assert pack.shape == (512,5,D) and pack.isfinite().all()
            assert pack.square().mean(-1).max() <= 1.000002
            z = encode(pack[:,:CONTEXT])
            y = pack[:,FUTURE]
            t = encode(y)
            cov = torch.cov(t.flatten(0,1).double().T)
            rank = float(cov.trace()**2/cov.square().sum())
            assert 1. <= rank <= C+.0001
            shuffle = permutation(i)
            rec = dict(participation_rank=rank, fresh=evaluate(probe,z,y,shuffle))
            if native is not None:
                target = t if name.startswith('jepa') else y
                rec['native'] = evaluate(native,z,target,shuffle)
            row[key] = rec
        row['mean_fresh_relative_mse'] = float(np.mean([r['fresh']['relative_mse'] for r in row.values()]))
        print(name,'fresh mean',round(row['mean_fresh_relative_mse'],6))
        report[name] = row
    return report


def verify(a,b):
    if isinstance(a,dict):
        assert isinstance(b,dict) and set(a) == set(b)
        for k,v in a.items():
            verify(v,b[k])
    else:
        np.testing.assert_allclose(a,b,rtol=2.e-5,atol=1.e-6)


def main():
    if not __debug__:
        raise RuntimeError('Run without -O to enable the numerical assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train',action='store_true')
    args = parser.parse_args()
    file = OUT/'validation.json'
    if args.train:
        train()
        file.write_text(json.dumps(replay(),indent=2,allow_nan=False)+'\n')
    verify(replay(),json.loads(file.read_text()))
    print('Verified packet teacher diagnostics and fresh predictors.')


if __name__ == '__main__':
    main()
