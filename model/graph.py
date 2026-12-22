"""Source-conditioned block recurrence. This module neither imports nor calls the FD solver."""
from pathlib import Path
import numpy as np
from itertools import product

HERE=Path(__file__).resolve().parent
SHAPE=(10,12,12)
N=int(np.prod(SHAPE))
WIDTH=48
RANK=12
TIMES=(np.arange(70,dtype='f')-19)*.04
DIRS=np.concatenate((np.eye(3,dtype=int),-np.eye(3,dtype=int)))
POINTS=np.indices(SHAPE).reshape(3,-1).T
def adjacency():
    adj=[]
    for d in DIRS:
        xyz=POINTS+d
        bad=np.any((xyz<0)|(xyz>=SHAPE),axis=1)
        adj.append(np.where(bad,N,xyz@[144,12,1]))
    return np.stack(adj,axis=1)
LINK=adjacency()

def pack(x):
    # Pad to a multiple of four using the last observation at 2496 m depth.
    x=np.concatenate([x,x[:,-1:]],axis=1)
    return x.reshape(-1,10,4,12,4,12,4,3).transpose(0,1,3,5,2,4,6,7).reshape(-1,N,192)

def unpack(x):
    return x.reshape(-1,10,12,12,4,4,4,3).transpose(0,1,4,2,5,3,6,7).reshape(-1,40,48,48,3)[:,:39]

def read_line(z,L):
    # Within each x block, two consecutive 20 ms instants and eight stations.
    u=z.reshape(70,10,12,12,-1)[:,0,6]
    out=np.concatenate((u,np.roll(u,1,axis=0)),axis=-1)
    out[0,:,WIDTH:]=0
    return (out@L).reshape(70,12,2,8).transpose(0,2,1,3).reshape(140,96)

def rock(q):
    # Sample local elasticity throughout each block. Use density, anisotropy
    # and vertical P/S speeds. Missing neighbors have zero illumination.
    ids=q.ids.reshape(10,8,12,8,12,8).transpose(0,2,4,1,3,5).reshape(N,512)
    norm=(q.table.astype('f')-[3300,1750,2350,.09,.04,.08])/[1000,650,350,.10,.06,.08]
    return norm.astype('f')[ids].mean(axis=1)

def driver(q):
    """Static source-to-block features at eight subblock locations.
    Direct and mirrored straight segments. No eikonal solve or data lookup.
    An approximate clock for each polarization is an input to regression.
    """
    if q.ids.shape!=(80,96,96) or np.all(q.ids==q.ids.flat[0]):
        raise ValueError('A heterogeneous 3D material field is required')
    f=q.f.astype('f'); M=q.M.astype('f')
    src=np.array(q.xyz_m,'f')
    pts=(POINTS[:,None,::-1]*256+np.array(list(product([32,160],repeat=3))))+[0,0,64]
    pts=pts.astype('f')
    pts[...,2]=np.minimum(pts[...,2],2496)
    A=q.table.astype('f')
    tape=[]
    for img in (False,True):
        parity=np.array([1,1,-1 if img else 1],'f')
        d=pts-src*parity
        r=np.linalg.norm(d,axis=-1,keepdims=True)
        v=d/np.maximum(r,1)
        sh=np.stack((-v[...,1],v[...,0],np.zeros_like(v[...,0])),axis=-1)
        sh/=np.maximum(np.linalg.norm(sh,axis=-1,keepdims=True),1e-7)
        sv=np.cross(sh,v)
        s2=np.clip(1-v[...,2]**2,0,1)
        c2=1-s2
        # Weak-anisotropy phase proxies used as features, not ray solutions.
        slow=np.zeros((3,N,8),'f')
        for alpha in (np.arange(16)+.5)/16:
            pos=abs(pts-d*float(alpha))
            i,j,k=np.moveaxis(np.minimum(np.rint(pos/32).astype('i'),[95,95,79]),-1,0)
            vp,vs,rho,eps,delta,gamma=np.moveaxis(A[q.ids[k,j,i]],-1,0)
            slow[0]+=1/(vp*(1+eps*s2**2+delta*c2*s2))
            slow[1]+=1/(vs*(1+(vp/vs)**2*(eps-delta)*c2*s2))
            slow[2]+=1/(vs*(1+gamma*s2))
        slow/=16
        m=((v*parity)@M.T)*parity
        gain=1000/np.sqrt(110**2+r*r)
        for a,basis in enumerate((v,sv,sh)):
            speed=slow[a]
            travel=r[...,0]*speed
            # Bandwidth adjustment for the finite Gaussian source width.
            hz=q.hz/np.sqrt(1+2*(np.pi*q.hz*72*speed)**2)
            phase=(TIMES[:,None,None]-travel[None])*hz[None]*np.pi
            e=np.exp(-phase**2)
            ff=np.sum(basis*f*parity,axis=-1)
            mm=np.sum(basis*m,axis=-1)
            pulse=(1-2*phase**2)*ff+(4*phase**2-6)*phase*mm*(np.pi*hz*72*speed)
            u=(pulse*e)[...,None]*(basis*gain)[None]
            tape.append(u.reshape(70,N,-1))
    return np.concatenate(tape,axis=-1).astype('f',copy=False)

def gates(g):
    # Signed face impedance proxy and local speed modulation.
    imp=.65*g[:,0]+.35*g[:,2]
    contrast=np.clip(np.r_[imp,0][LINK]-imp[:,None],-1.5,1.5)
    return np.clip(g, -1.5,1.5),contrast

def messages(z,index,enc):
    # z includes an all-zero sentinel at node N.
    return np.concatenate([z[index[:,d]]@E for d,E in enumerate(enc)],axis=1)

def features(z,prev,msg,drive,g,contrast):
    parts=[drive,z,prev,msg, (msg.reshape(-1,6,RANK)*contrast[...,None]).reshape(len(z),-1)]
    # Interact local rock with dominant state and driver subspaces.
    parts.extend([g[:,i:i+1]*z[:,:12] for i in range(6)])
    return np.concatenate(parts,axis=1)

def rollout(model,drv,g,ablate=None):
    scale=model['scale']; transition=model['transition'];enc=model['enc']
    code=np.zeros((70,N,WIDTH),'f')
    h=np.zeros((N+1,WIDTH),'f');prev=h[:N]
    a,b=gates(g)
    if ablate=='local-rock':
        a=np.zeros_like(a);b=np.zeros_like(b)
    for t in range(70):
        msg=messages(h,LINK,enc)
        if ablate=='mute':msg.fill(0)
        X=features(h[:N],prev,msg,drv[t],a,b)
        code[t]=X@transition
        prev=h[:N].copy()
        h[:N]=code[t]
    return code*scale

def load(arm='jepa',seed=17):
    with np.load(HERE/'weights'/f'{arm}_{seed}.npz') as f:
        return dict(f)

def predict(q,model,drv=None,ablate=None):
    g=rock(q)
    if drv is None:drv=driver(q)
    z=rollout(model,drv,g,ablate)
    x=unpack(z@model['basis'].T)
    return x,read_line(z,model['line']),z
