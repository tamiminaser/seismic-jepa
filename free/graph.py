"""Source-to-volume neural operator. Deployment imports no numerical wave solver."""
import numpy as np
import torch
from torch import nn
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=HERE/'results'
CACHE=ROOT/'.runs/free'
SHAPE=(70,39,48,48,3)
sys.path.insert(0,str(ROOT/'transfer/src'))
from cases3d import load_input, InputShot
torch.set_num_threads(1)

def locations(line=False):
    if line:
        pts=np.stack((np.arange(96)*32,np.full(96,1536),np.full(96,160)),1)
        # Query two interleaved 3D lattices with the same cell layout.
        base=pts.reshape(-1,4,3)[:,:2].reshape(-1,1,3)
        dx=np.indices((2,2,2)).reshape(3,-1)[::-1].T*64
        return (base+dx[None]).astype('f')
    z,y,x=np.indices((40,48,48))
    pts=np.stack((x,y,np.minimum(z+1,39)),-1)*64
    return pts.reshape(20,2,24,2,24,2,3).transpose(0,2,4,1,3,5,6).reshape(-1,8,3).astype('f')

def features(shot,q):
    # Project the force and symmetric tensor into a local orthonormal frame.
    src=np.array(shot.xyz_m,'f')
    d=q-src
    r=np.linalg.norm(d,axis=-1)
    h=np.linalg.norm(d[...,:2],axis=-1)
    u=d/np.maximum(r[...,None],1)
    u[r==0]=[0,0,1]
    t=np.stack((-d[...,1],d[...,0],np.zeros_like(r)),-1)/np.maximum(h[...,None],1)
    t[h==0]=[0,1,0]
    axes=np.stack((u,np.cross(t,u),t),axis=-2)
    f=axes@shot.f.astype('f')
    m=axes@shot.M.astype('f')@axes.swapaxes(-1,-2)
    # Two even and one odd output w.r.t. the vertical propagation plane.
    load=np.stack((f[...,0],f[...,1],m[...,0,0],m[...,0,1],m[...,1,1],m[...,2,2],
                   f[...,2],m[...,0,2],m[...,1,2]),-1)
    values=(shot.table.astype('f')-np.array([3200,1700,2300,.08,.04,.06],'f'))/np.array([1000,600,400,.1,.08,.08],'f')
    values[:,:2]=(np.array([3200.,1700.])/shot.table[:,:2]-1)*3
    def sample(x):
        i,j,k=np.moveaxis(np.clip(np.rint(x/32).astype(np.int32),0,[95,95,79]),-1,0)
        return values[shot.ids[k,j,i]]
    # No ray tracing. A graph edge receives material samples and the
    # surrounding volume supplies context through coarse 3D pooled features.
    path=np.stack([sample(src+((i+.5)/16)*d) for i in range(16)],axis=-2)
    nodes=path.reshape(*r.shape,4,4,6).mean(-2)
    broad=np.mean([sample(src+.5*d+a) for a in np.vstack((np.eye(3),-np.eye(3))).astype('f')*256],0)
    # Include material above and below the direct links. Pool columns
    # into four shared latent depth bands at the link midpoint.
    mid=src+.5*d
    depth=np.arange(80,dtype='f')[2::5]*32
    ix,iy=np.rint(mid[...,:2]/32).astype('i').transpose(2,0,1)
    column=values[shot.ids[(depth/32).astype('i'),iy[...,None],ix[...,None]]]
    bands=column.reshape(*r.shape,4,4,6).mean(-2)
    dz=q[...,2]
    s=np.broadcast_to(src[2],r.shape)
    hz=np.full_like(r,shot.hz)
    g=np.stack((r/1000,u[...,2],np.sqrt(np.maximum(0,1-u[...,2]**2)),(hz-1.75)*2,
                128/(128+r),np.log1p(r/256),dz/1000,s/1000,
                np.exp(-dz/300),np.exp(-s/300),np.minimum(dz,s)/(128+r),np.hypot(h,dz+s)/1000),axis=-1)
    rock=np.concatenate([path.mean(-2),nodes.reshape(*r.shape,24),sample(q),
                         np.broadcast_to(sample(src),q.shape[:-1]+(6,)),broad,bands.reshape(*r.shape,24)],axis=-1)
    return tuple(torch.from_numpy(np.ascontiguousarray(a,dtype='f')) for a in (g,rock,load,axes))

class Spatial(nn.Module):
    def __init__(self,h=64):
        super().__init__()
        self.k=6
        self.link=nn.Sequential(nn.Linear(84,h),nn.SiLU(),nn.Linear(h,h),nn.SiLU())
        self.pool=nn.Linear(h,h,bias=False)
        self.depth=nn.Sequential(nn.Linear(7,24),nn.SiLU(),nn.Linear(24,h))
        self.mix=nn.Sequential(nn.Linear(h,h),nn.SiLU(),nn.Linear(h,h),nn.SiLU())
        self.rate=nn.Linear(h,self.k)
        self.load=nn.Linear(h,self.k*15*2)
        self.couple=nn.Linear(h,3,bias=False)
        self.register_buffer('freq',torch.arange(1,25)/6)
        # Broad initial distribution of delays in seconds per km.
        with torch.no_grad():
            self.rate.weight.mul_(.1)
            self.rate.bias.copy_(torch.tensor([-1.1,-.25,.25,.65,-1.,.2]))

    def forward(self,g,rock,force,axes,isolated=False):
        # Shared vertical encoder sees the four bands, then passes
        # pooled depth information to each edge.
        bands=rock[...,48:].unflatten(-1,(4,6))
        depths=torch.linspace(-1,1,4).view(1,1,4,1).expand_as(bands[...,:1])
        h=self.link(torch.cat([g,rock],-1))+.2*self.depth(torch.cat([bands,depths],-1)).mean(-2)
        # Residual graph pass on each cell, with shared node transforms.
        if not isolated:h=h+self.pool(h.mean(1,keepdim=True)-h)
        h=self.mix(h)+h
        r=g[...,0:1]
        hz=1.75+g[...,3:4]*.5
        length=torch.cat([r.expand(-1,-1,4),g[...,11:12].expand(-1,-1,2)],-1)
        delay=(.13+.8*torch.sigmoid(self.rate(h)))*length
        # Link messages carry complex source amplitudes. The projection
        # commutes with summing any two loads at a common origin and frequency.
        a=self.load(h).view(*r.shape[:-1],self.k,2,15)
        even=(a[...,:12].unflatten(-1,(2,6))*force[...,None,None,None,:6]).sum(-1)
        odd=(a[...,12:]*force[...,None,None,6:]).sum(-1,keepdim=True)
        amp=torch.cat([even,odd],-1)
        phase=delay[...,None]*(2*torch.pi*self.freq)
        cs,sn=phase.cos(),phase.sin()
        re,im=amp.unbind(-2)
        signal=torch.cat((re.transpose(-1,-2)@cs+im.transpose(-1,-2)@sn,
                          re.transpose(-1,-2)@sn-im.transpose(-1,-2)@cs),-1)
        # Exchange signed hidden states in a common Cartesian frame.
        signal=axes.transpose(-1,-2)@signal
        if not isolated:
            signal=signal+.3*self.couple(h).tanh()[...,None]*(signal.mean(1,keepdim=True)-signal)
        band=(self.freq/hz).square()
        pulse=band*torch.exp(1-band)
        return signal*torch.cat((pulse,pulse),-1).unsqueeze(-2)

def clock(line=False):
    t=torch.arange(1,141 if line else 71)*(.02 if line else .04)-.8
    w=torch.arange(1,25)[:,None]*(torch.pi/3)*t[None]
    return torch.cat((w.cos(),w.sin()),0)

def scale(g):
    return .15/(.12+g[...,0:1])

def unpack(x,line=False):
    if line:return x.reshape(24,2,8,3,140)[:,:,:2,2].transpose(0,2,1,3).reshape(96,140).T.copy()
    return x.reshape(20,24,24,2,2,2,3,70).transpose(7,0,3,1,4,2,5,6).reshape(70,40,48,48,3)[:,:39].copy()

@torch.inference_mode()
def predict(net,shot,line=False,isolated=False):
    q=locations(line)
    parts=[]
    for start in range(0,len(q),512):
        a=features(shot,q[start:start+512])
        z=net(*a,isolated=isolated)
        parts.append(((z@clock(line))*scale(a[0])[...,None]).numpy())
    return unpack(np.concatenate(parts),line)

def load(arm='jepa',seed=17):
    net=Spatial()
    folder=OUT/'fixed' if arm=='fixed' else OUT
    net.load_state_dict(torch.load(folder/f'{arm}{seed}.pt',map_location='cpu',weights_only=True))
    return net.eval()

if __name__=='__main__':
    import argparse,time,json
    from axes import coordinates
    from cases3d import spec
    cli=argparse.ArgumentParser(description=__doc__)
    group=cli.add_mutually_exclusive_group(required=True)
    group.add_argument('--case',metavar='F1…F8 or G1…G8')
    group.add_argument('--input',type=Path)
    cli.add_argument('--arm',choices=('wave','direct','pod','random','fixed','jepa'),default='jepa')
    cli.add_argument('--seed',type=int,choices=(17,43,83),default=17)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    if args.out.exists() or args.out.suffix!='.npz':cli.error('choose an unused .npz path')
    net=load(args.arm,args.seed)
    if args.input:q=load_input(args.input)
    else:
        import bank, replica
        if args.case not in bank.KEYS+replica.KEYS:
            cli.error('case must be F1 through F8 or G1 through G8')
        q=bank.shot(args.case) if args.case in bank.KEYS else replica.shot(args.case)
    start=time.perf_counter()
    volume=predict(net,q)
    trace=predict(net,q,line=True)
    duration=time.perf_counter()-start
    assert volume.shape==SHAPE and trace.shape==(140,96)
    if not np.isfinite(volume).all() or not np.isfinite(trace).all():raise ValueError('nonfinite forecast')
    args.out.parent.mkdir(exist_ok=True,parents=True)
    with args.out.open('xb') as f:
        np.savez(f,u_xyz=volume,uz=trace,arm=args.arm,seed=args.seed,
                 metadata=json.dumps(spec(q)),**coordinates())
    print(args.out,volume.shape,trace.shape,round(duration,4),'seconds including input features and decoding')
