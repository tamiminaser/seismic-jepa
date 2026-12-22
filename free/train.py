"""Train the common latent graph directly from prescribed inputs."""
from graph import *
from data import VALID
from copy import deepcopy
import time,sys,json
from torch.nn import functional as F

D=16
SEEDS=(17,43,83)
ARMS=('wave','direct','pod','random','jepa')
STEPS=4000
AUX=.35
class Joint(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(48,48),nn.SiLU(),nn.Linear(48,D))
        # 11 x (16+1+70) = 29 x (16+1+16) = 957 trainable scalars.
        width,output=(11,70) if arm=='direct' else (29,D)
        self.head=nn.Sequential(nn.Linear(D,width),nn.SiLU(),nn.Linear(width,output,bias=False))
        self.teacher=deepcopy(self.encoder).requires_grad_(False)

    @torch.no_grad()
    def update(self):
        for v,w in zip(self.teacher.parameters(),self.encoder.parameters()):
            v.lerp_(w,.025)

    def forward(self,x,y,target,proj):
        # Context includes only forecast tokens. Reference is withheld.
        ctx=self.encoder(x)
        pred=self.head(ctx)
        with torch.no_grad():
            if target=='jepa': t=self.teacher(y)
            elif target=='direct': t=y
            else:t=y@proj
            if target=='direct':
                t=t-t.mean(0)
                t=t/(t.square().mean().sqrt()+1.e-4)
            else:t=(t-t.mean(0))/(t.std(0,unbiased=False)+1.e-4)
        centered=ctx-ctx.mean(0)
        cov=centered.T@centered/len(ctx)
        reg=(cov-torch.eye(D)).square().sum()/D
        return F.mse_loss(pred,t)+.08*reg

def batch(row,idx):return [arr[idx] for arr in row]

@torch.inference_mode()
def validate(net,val):
    errors=[]
    for ix in torch.arange(len(val[0])).split(96):
        g,r,f,R,y,_=batch(val,ix)
        x=net(g,r,f,R)@clock()
        v=scale(g)[...,None]
        errors.append(torch.stack([((v*(x-y))**2).sum((1,2,3)),((v*y)**2).sum((1,2,3))],1))
    a,b=torch.cat(errors).reshape(len(VALID),-1,2).sum(1).T
    return (a/b).sqrt().numpy()

def fit(train,val,arm,seed,steps,aux,folder):
    torch.manual_seed(seed)
    net=Spatial()
    joint=Joint(arm)
    rng=torch.Generator().manual_seed(seed+123)
    C=clock()
    # Fixed temporal analysis on the same finite observation interval.
    analysis=C.T/35.
    vectors=train[4][::13].reshape(-1,70)@analysis
    pod=torch.linalg.eigh(vectors.T@vectors)[1][:,-D:]
    random=torch.linalg.qr(torch.randn(48,D))[0]
    proj=random if arm=='random' else pod
    opt=torch.optim.AdamW([{'params':net.parameters()},{'params':joint.parameters()}],lr=.003,weight_decay=.0005)
    history=[]
    best=float('inf')
    start=time.perf_counter()
    for i in range(steps):
        lr=.0002+.0028*(.5+.5*np.cos(np.pi*i/steps))
        for group in opt.param_groups:group['lr']=lr
        g,r,f,R,y,w=batch(train,torch.randint(len(train[0]),(48,),generator=rng))
        z=net(g,r,f,R)
        x=z@C
        norm=(w+.03)
        mse=((x-y)/norm).square().mean()
        loss=mse
        if arm!='wave':
            # Both views are windowed identically. Compute the latent view
            # from z without reconstructing any context from observations.
            xx=(z/norm)@(C@analysis)
            yy=y/norm if arm=="direct" else (y/norm)@analysis
            obj=joint(xx.flatten(0,2)*3,yy.flatten(0,2)*3,arm,proj)
            loss=loss+aux*obj
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),.8)
        opt.step()
        joint.update()
        if (i+1)%250==0 or i==steps-1:
            score=validate(net,val)
            elapsed=time.perf_counter()-start
            print(arm,seed,i+1,round(elapsed,2),round(float(mse.detach()),3),score.round(4),round(score.mean(),5),flush=True)
            history.append(dict(step=i+1,seconds=elapsed,validation=score.tolist()))
            if score.mean()<best:
                best=score.mean()
                chosen=i+1
                if arm!='wave':
                    torch.save(dict(joint=joint.state_dict(),proj=proj),folder/f'{arm}{seed}_head.pt')
                torch.save(net.state_dict(),folder/f'{arm}{seed}.pt')
    (folder/f'{arm}{seed}.json').write_text(json.dumps(dict(arm=arm,seed=seed,steps=steps,aux=aux,chosen=chosen,history=history),indent=2)+'\n')

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,choices=SEEDS)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    train,val=torch.load(CACHE/'inputs.pt',weights_only=True,mmap=True)
    OUT.mkdir(exist_ok=True,parents=True)
    for seed in SEEDS if args.seed is None else [args.seed]:
        for arm in ARMS:
            if args.resume and (OUT/f'{arm}{seed}.json').exists():continue
            fit(train,val,arm,seed,STEPS,AUX,OUT)
