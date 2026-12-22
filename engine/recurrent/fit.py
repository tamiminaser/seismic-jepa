"""Train a predictive state encoder on two 3D trajectories of three axis loads each."""
import numpy as np
import torch
from pathlib import Path
from time import perf_counter
from model import drive, OUT

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)

def rollout(A,B,u):
    # Exact parallel prefix evaluation of the very same causal linear recurrence.
    y=u@B
    i=1
    while i<y.shape[1]:
        y=torch.cat([y[:,:i],y[:,i:]+y[:,:-i]@A],1)
        A=A@A
        i*=2
    return y

def train(d=24,seed=17,arm='jepa',steps=600,ridge=1e-8,*,folder=OUT,peaks=(2.2,1.4)):
    tic=perf_counter()
    X=torch.tensor(np.load(folder/'coordinates.npz')['snapshots'])
    U=torch.tensor(np.stack([drive(f,X.shape[1]) for f in peaks]))
    m=X.shape[-1]
    I=torch.eye(m)
    torch.manual_seed(seed)
    # An orthonormal encoder cannot collapse to a constant. Use a randomly
    # tilted subspace; DMDc instead uses the first d fixed PCA coordinates.
    initial=0. if arm=='dmd' else .035
    par=torch.nn.Parameter(torch.randn(m,m)*initial)
    def encode():
        skew=par-par.T
        return torch.linalg.solve(I-skew,(I+skew)[:,:d])
    teacher=encode().detach().clone()
    opt=torch.optim.Adam([par],lr=.002)
    for i in range(steps+1 if arm!='dmd' else 1):
        E=encode()
        ctx=X@E
        target=X@teacher if arm=='jepa' else ctx
        # Ridge head with exact inner optimization on one-step targets.
        # Direct target regression with the tied orthogonal decoder D=E.T
        # has the same minimizer as regression onto X@E.
        regress=torch.cat([torch.nn.functional.pad(ctx[:,:-1],(0,0,1,0)),U],2).flatten(0,1)
        K=torch.linalg.solve(regress.T@regress+ridge*torch.eye(d+U.shape[-1]),
                             regress.T@target.flatten(0,1))
        A,B=K[:d],K[d:]
        z=rollout(A,B,U)
        def err(pred,k):
            if arm=='jepa':
                return (pred-target[:,k:]).square().sum(-1).mean()
            return (pred@E.T-X[:,k:]).square().sum(-1).mean()
        # Missing future windows predicted from an earlier encoding plus
        # only known source samples. No intervening teacher corrections.
        multi=0.
        for k in (1,4,12,24):
            future=z[:,k:]+(ctx[:,:-k]-z[:,:-k])@torch.linalg.matrix_power(A,k)
            multi=multi+err(future,k)/4
        recon=(ctx@E.T-X).square().sum(-1).mean()
        loss=err(z,0)+multi+recon
        if i%100==0 or i==steps:
            rad=float(torch.linalg.eigvals(A.detach()).abs().max())
            rms=float((z@E.T-X).detach().square().sum(-1).mean().sqrt())
            print(i,arm,d,seed,'train',round(rms,6),'multistep',round(float(multi.detach().sqrt()),6),'rho',round(rad,6),flush=True)
        if i==steps or arm=='dmd':break
        opt.param_groups[0]['lr']=.002*(.01+.99*np.cos(np.pi*i/(2*steps))**2)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([par],.1)
        opt.step()
        with torch.no_grad():
            teacher.lerp_(encode(),.15)
    if rad>=1:raise ValueError('unstable rollout')
    name=f'{arm}{d}_{seed}'
    np.savez(folder/(name+'.npz'),A=A.detach().numpy(),B=B.detach().numpy(),D=E.detach().T.numpy(),
             teacher=teacher.numpy(),radius=rad,training=rms,multi=float(multi.detach().sqrt()),seconds=perf_counter()-tic)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--dim',type=int,default=30)
    p.add_argument('--seed',type=int,default=17)
    p.add_argument('--steps',type=int,default=1800)
    p.add_argument('--arm',choices=['jepa','direct','dmd','all'],default='all')
    args=p.parse_args()
    for method in (['dmd','direct','jepa'] if args.arm=='all' else [args.arm]):
        train(args.dim,args.seed,method,args.steps)
