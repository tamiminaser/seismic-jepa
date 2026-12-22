"""A temporal Fourier neural operator for the residual of a reduced elastic solve.

Training uses the six designated shots. Validation selects a checkpoint. At
prediction time the supplied coarse prediction and material map suffice.
"""
import argparse
import json
from time import perf_counter

import numpy as np
import torch
from torch import nn
from cases3d import OUT, WORK, TRAIN, VALID, grid, materials, spec

SHAPE = (70, 39, 48, 48, 3)
WEIGHTS = OUT/'fno.pt'
REPORT = OUT/'fno-validation.json'
N = int(np.prod(SHAPE[1:4]))
BATCH = 128
STEPS = 3200
SEED = 1307
WIDTH = 16
MODES = 18
DEPTH = 2
DT = 0.04
# The same scale is applied for all input and output components within a patch.
RESIDUAL_SCALE = 0.025

# Grid offsets follow physical xyz order, depth positive downward.
Z, Y, X = [q.ravel() for q in np.indices(SHAPE[1:4])]
XYZ = np.stack((X, Y, Z), axis=1)
SITES = (XYZ + [0, 0, 1]) * 2
OFFSETS = np.vstack((np.eye(3,dtype=int), -np.eye(3,dtype=int)))


def neighbours():
    q = (XYZ[:,None,:] + OFFSETS).clip(0,[47,47,38])
    return torch.from_numpy(np.column_stack((np.arange(N), (q[...,2]*48+q[...,1])*48+q[...,0])))


NB = neighbours()


def static(key):
    """Model conditioning from the fine input parameters, with no target fields."""
    rock = grid(key)
    table = materials(key)
    vp, vs, rho, ep, de, ga = table[rock[tuple(SITES[:,::-1].T)]].T
    r = SITES * 0.032 - np.asarray(spec(key)['xyz_m']) * 0.001
    distance = np.linalg.norm(r,axis=1)
    direction = r / np.maximum(distance[:,None],.064)
    near = (SITES[:,None,:]+OFFSETS).clip(0,[95,95,79])
    c = table[rock[near[...,2],near[...,1],near[...,0]],1]
    contrast = (c-vs[:,None])/800.
    # Relative coordinates, material descriptors and boundary distances.
    q = np.column_stack((direction, contrast, distance, np.exp(-distance/.25),
                         np.exp(-Z/3), Z/38, np.exp(-np.minimum(X,47-X)/3),
                         np.exp(-np.minimum(Y,47-Y)/3), np.exp(-(38-Z)/3),
                         (vp-3300)/1000,(vs-1780)/600,(rho-2350)/400,
                         ep/.2,de/.1,ga/.15))
    return torch.from_numpy(q.astype('f'))


class SpectralBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.mix = nn.Parameter(torch.randn(MODES,WIDTH,WIDTH,2)*.5/np.sqrt(WIDTH))
        self.point = nn.Linear(WIDTH,WIDTH,bias=False)
        # Local, time-varying bias in the multiplicative activation only.
        self.clock = nn.Parameter(torch.zeros(1,70,WIDTH))
        # Forward and inverse low-mode DFT matrices. These avoid complex FFT
        # dispatch for the compact CPU model without changing its basis.
        dft = torch.fft.rfft(torch.eye(70),n=90,dim=1,norm='ortho')[:,:MODES]
        inv = dft.clone() * 2
        inv[:,0] *= 0.5
        self.register_buffer('dft',torch.view_as_real(dft).flatten(1).T.contiguous(),persistent=False)
        self.register_buffer('inv',torch.view_as_real(inv).flatten(1).contiguous(),persistent=False)

    def forward(self,x,g):
        # 90 time samples with 20 appended zeros to reduce temporal wrap.
        h = (self.dft@x).view(-1,MODES,2*WIDTH).transpose(0,1)
        re,im = self.mix.unbind(-1)
        kernel = torch.cat((torch.cat((re,im),2),torch.cat((-im,re),2)),1)
        y = torch.bmm(h,kernel).transpose(0,1).reshape(-1,2*MODES,WIDTH)
        y = self.inv@y + self.point(x)
        # Odd activation preserves polarity reversal. The skip path avoids attenuation.
        return x + torch.tanh(y) * torch.sigmoid(g+self.clock)


class FourierCorrector(nn.Module):
    def __init__(self):
        super().__init__()
        self.lift = nn.Linear(21,WIDTH,bias=False)
        self.cond = nn.Sequential(nn.Linear(22,48),nn.SiLU(),nn.Linear(48,WIDTH*DEPTH))
        self.blocks = nn.ModuleList(SpectralBlock() for _ in range(DEPTH))
        self.readout = nn.Linear(WIDTH,3,bias=False)
        nn.init.zeros_(self.readout.weight)

    def forward(self,stencil,meta):
        # Stencil [site, 7 locations, 70 times, xyz]. Both spatial derivatives
        # and the spectral kernel operate on the sampled coarse solution.
        center = stencil[:,:1]
        front, back = stencil[:,1:4],stencil[:,4:]
        features = torch.cat((center,front-back,front+back-2.*center),dim=1)
        rms = stencil.square().mean((1,2,3)).sqrt().clamp_min(1e-12)[:,None,None]
        x = features.transpose(1,2).reshape(len(stencil),70,21) / rms
        x = self.lift(x)
        gates = self.cond(meta[:,None]).chunk(DEPTH,dim=-1)
        for block,g in zip(self.blocks,gates):
            x = block(x,g)
        return RESIDUAL_SCALE * rms * self.readout(x)


def trace_tensor(a):
    if a.shape!=SHAPE:
        raise ValueError(f'Expected {SHAPE} for a full coarse record.')
    return torch.from_numpy(np.ascontiguousarray(a.reshape(70,N,3).transpose(1,0,2),dtype='f'))


def load_model(path=WEIGHTS):
    torch.set_num_threads(2)
    model = FourierCorrector()
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return model.eval()


@torch.inference_mode()
def predict(model,key,base):
    """Full-record operator, using no future observations or fine solves."""
    inputs = trace_tensor(base)
    context = static(key)
    output = torch.empty_like(inputs)
    for i in range(0,N,512):
        pos = slice(i,i+512)
        output[pos] = inputs[pos]+model(inputs[NB[pos]], context[pos])
    return np.ascontiguousarray(output.numpy().transpose(1,0,2).reshape(SHAPE))


def read_train(key):
    if key not in (*TRAIN,*VALID):
        raise ValueError('Training/validation only')
    def field(stem):
        raw = np.memmap(WORK/key/(stem+'.vol'),dtype='<f4',mode='r',shape=SHAPE)
        return trace_tensor(raw)
    x = field('base')
    y = field('fine')
    energy = y.square().sum((1,2)).double().numpy()
    # Mixed importance sampling covers both large and weak-amplitude traces.
    p = .5*energy/energy.sum()+.5/N
    weights = 1/(p * energy.sum() * RESIDUAL_SCALE**2)
    return dict(x=x,target=y-x,meta=static(key),cdf=np.cumsum(p),
                weight=torch.from_numpy(weights.astype('f')))


def batch(row,rng,n,augment):
    ids = torch.from_numpy(np.searchsorted(row['cdf'],rng.random(n)))
    s = row['x'][NB[ids]]
    y = row['target'][ids]
    m = row['meta'][ids]
    if augment:
        # D4 symmetry through rotations/reflections in the horizontal plane.
        i,j = (0,1) if rng.integers(2) else (1,0)
        p = [i,j,2]
        sign = torch.tensor([1.-2.*rng.integers(2),1.-2.*rng.integers(2),1.],dtype=s.dtype)
        a,b = [k if sign[t]>0 else k+3 for t,k in enumerate((i,j))]
        q = [a,b,2,(a+3)%6,(b+3)%6,5]
        s = s[:,[0]+[k+1 for k in q]][:,:,:,p]*sign
        y = y[:,:,p]*sign
        m = m[:,p+[3+k for k in q]+[9,10,11,12,13+i,13+j]+list(range(15,22))]
        m[:,:3] *= sign
    return s,m,y,row['weight'][ids]


def objective(model,data):
    s,m,y,w = data
    err = (model(s,m)-y).square().sum((1,2))
    return (err*w).mean()


@torch.inference_mode()
def validation_loss(model,chunks):
    return float(torch.stack([objective(model,b) for b in chunks]).mean())


def train(seed,steps):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    vrng = np.random.default_rng(1719)
    start = perf_counter()
    trainset = [read_train(k) for k in TRAIN]
    validation = []
    for key in VALID:
        val = read_train(key)
        validation.extend(batch(val,vrng,256,False) for _ in range(16))
        del val
    model = FourierCorrector()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0025, weight_decay=.005)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=steps,eta_min=.0001)
    best, best_step, history = float('inf'),None,[]
    OUT.mkdir(parents=True,exist_ok=True)
    train_err = []
    for step in range(steps+1):
        if step>0:
            optimizer.zero_grad(set_to_none=True)
            minibatch = batch(trainset[rng.integers(len(trainset))],rng,BATCH,True)
            loss = objective(model,minibatch)
            if not torch.isfinite(loss):
                raise FloatingPointError('Unstable update')
            train_err.append(loss.item())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1)
            optimizer.step()
            schedule.step()
        if step in (25,50,100) or step%200==0 or step==steps:
            error = validation_loss(model,validation)
            train_pct = float(100*RESIDUAL_SCALE*np.sqrt(np.mean(train_err))) if train_err else None
            val_pct = float(100*RESIDUAL_SCALE*np.sqrt(error))
            history.append(dict(step=step,train_sample_pct=train_pct,validation_sample_pct=val_pct))
            print(f'{step}  validation {val_pct:.4f}%  elapsed {perf_counter()-start:.1f}s',flush=True)
            train_err = []
            if step>0 and error<best:
                best,best_step = error,step
                torch.save(model.state_dict(),WEIGHTS)
    fit_s = perf_counter()-start
    del trainset, validation, model
    model = load_model()
    report = dict(train=TRAIN,validation=VALID,seed=seed,steps=steps,best_step=best_step,
                  torch=torch.__version__, params=sum(q.numel() for q in model.parameters()),
                  fit_wall_seconds=fit_s,history=history,exact_validation={})
    for key in VALID:
        row = read_train(key)
        b = row['x'].numpy().transpose(1,0,2).reshape(SHAPE)
        t = perf_counter()
        pred = predict(model,key,b)
        elapsed = perf_counter()-t
        assert pred.dtype==np.float32 and pred.shape==SHAPE and np.isfinite(pred).all()
        delta = trace_tensor(pred)-row['x']
        y = row['target']
        denom = torch.linalg.vector_norm((row['x']+y).double())
        err0,err1 = [float(torch.linalg.vector_norm(a.double())/denom) for a in (y,y-delta)]
        report['exact_validation'][key] = dict(base_fraction=err0,fno_fraction=err1,predict_wall_seconds=elapsed)
        print(key,report['exact_validation'][key],flush=True)
    REPORT.write_text(json.dumps(report,indent=2)+'\n')


@torch.inference_mode()
def check():
    """Check bundled weights, Fourier implementation, and source symmetries."""
    torch.manual_seed(1)
    model = load_model()
    report = json.loads(REPORT.read_text())
    assert report['train']==TRAIN and report['validation']==VALID
    assert sum(q.numel() for q in model.parameters())==report['params']
    history = [q for q in report['history'] if q['step']>0]
    assert min(history,key=lambda x:x['validation_sample_pct'])['step']==report['best_step']
    for block in model.blocks:
        x = torch.randn(16,70,WIDTH)
        g = torch.randn(16,1,WIDTH)
        h = torch.fft.rfft(x,n=90,dim=1,norm='ortho')[:,:MODES].transpose(0,1)
        h = torch.bmm(h,torch.view_as_complex(block.mix))
        u = torch.fft.irfft(h.transpose(0,1),n=90,dim=1,norm='ortho')[:,:70]
        expected = x + torch.tanh(u+block.point(x))*torch.sigmoid(g+block.clock)
        torch.testing.assert_close(block(x,g),expected,atol=3e-6,rtol=1e-5)
    stencil = torch.randn(16,7,70,3)
    context = static('T1')[:16]
    y = model(stencil,context)
    assert y.abs().max()>0
    for scale in (0.,-1.,2.):
        torch.testing.assert_close(model(scale*stencil,context),scale*y,atol=2e-6,rtol=1e-5)
    print('Fourier kernels, selected checkpoint metadata, polarity and gain verified.')


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--seed',type=int,default=SEED)
    cli.add_argument('--steps',type=int,default=STEPS)
    cli.add_argument('--check',action='store_true',help='Check bundled network, no training or solves')
    args = cli.parse_args()
    if args.check:
        check()
        raise SystemExit
    if args.steps<1:
        cli.error('at least one training step required')
    train(args.seed,args.steps)
