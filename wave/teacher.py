"""Two adjacent 3C sites, sealed future windows. Independent of the native graph."""
from model import *
from copy import deepcopy
from time import perf_counter
import torch
from torch import nn
torch.set_num_threads(1)
SEEDS=[27,63,109]
D=60
B=384
C=16

def data(keys):
    assert set(keys)<=set(DEV+VALID)
    out=[]
    for k in keys:
        v,_=load(WORK/k)
        rng=np.random.default_rng(818+(DEV+VALID).index(k))
        a=rng.choice(39*47*47,2048,replace=False)
        ix=a%47+48*((a//47)%47)+48*48*(a//(47*47))
        ix=np.stack([ix,ix+np.where(np.arange(len(a))%2,1,48)],axis=1)
        x=v.reshape(70,-1,3)[:,ix].transpose(1,0,2,3).reshape(-1,70,6).copy()
        out.append(torch.from_numpy(x))
    return torch.cat(out)
def draw(data,n,g):
    idx=torch.randint(len(data),(n,),generator=g)
    row=data[idx[:,None],torch.randint(51,(n,1),generator=g)+torch.arange(20)]
    past,future=row.flatten(1).chunk(2,1)
    # Bounded, scale-independent packets. Context never uses a future value.
    def norm(x):return x/torch.sqrt(.00001+x.square().mean(-1,keepdim=True))
    return norm(past),norm(future)
def train(data,val,seed,task):
    torch.manual_seed(seed)
    net=nn.Sequential(nn.Linear(D,64),nn.SiLU(),nn.Linear(64,C))
    target=deepcopy(net).requires_grad_(False)
    head=nn.Sequential(nn.Linear(C,48),nn.SiLU(),nn.Linear(48,C if task=='jepa' else D))
    opt=torch.optim.AdamW([*net.parameters(),*head.parameters()],lr=.003,weight_decay=.002)
    g=torch.Generator().manual_seed(seed+1000)
    t=perf_counter()
    for epoch in range(1200):
        x,y=draw(data,B,g)
        z=net(x)
        w=target(y) if task=='jepa' else y
        pred=head(z)
        zm=z-z.mean(0)
        loss=(pred-w).square().mean()+.45*((zm.T@zm/B)-torch.eye(C)).square().sum()/C
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            for t0,t1 in zip(target.parameters(),net.parameters()):t0.lerp_(t1,.035)
    with torch.no_grad():
        x,y=draw(val,4096,g)
        z=target(y);cov=torch.cov(z.T)
        w=z if task=='jepa' else y
        pred=head(net(x))
        mse=lambda a:float((a-pred).square().mean()/w.var(dim=0).mean())
        row=dict(rank=float(cov.trace()**2/cov.square().sum()),ratio=mse(w),shuffled=mse(w.roll(1,0)),seconds=perf_counter()-t)
        print(task,seed,row,flush=True)
        return [a.numpy().copy() for a in target.parameters()],row
if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    data0,val=data(DEV),data(VALID)
    archive={};diag={}
    for kind in ['jepa','future']:
        for seed in SEEDS:
            key=kind+str(seed)
            arrays,diag[key]=train(data0,val,seed,kind)
            for i,a in enumerate(arrays):archive[key+'_'+str(i)]=a
    torch.manual_seed(912)
    a=draw(data0,20000,torch.Generator().manual_seed(916))[1]
    archive['pod']=torch.linalg.eigh(a.T@a)[1][:,-C:].T.numpy().copy()
    archive['random']=torch.linalg.qr(torch.randn(D,C))[0].T.numpy().copy()
    np.savez(OUT/'teacher.npz',**archive)
    (OUT/'teacher.json').write_text(json.dumps(diag,indent=2)+'\n')
