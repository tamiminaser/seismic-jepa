"""Fully empirical 3D block recurrence. The only dynamic quantities are
compressed patch tokens and their short history. No prescribed stencil, time
integrator, velocity rule, reference, or rollout-dependent normalization.
"""
from model import *
import itertools, time

G=(20,24,24)
N=np.prod(G)
R=10
O=OUT/'tokens'
def pack(v):
    a=np.concatenate([v,v[...,-1:,:,:,:]],axis=-4)
    return a.reshape(-1,20,2,24,2,24,2,3).transpose(0,1,3,5,2,4,6,7).reshape(-1,N,24)
def unpack(a):
    return a.reshape(-1,*G,2,2,2,3).transpose(0,1,4,2,5,3,6,7).reshape(-1,40,48,48,3)[:,:39]
def graph():
    z,y,x=np.indices(G).reshape(3,-1)
    axis=[];corners=[]
    for i,j,k in itertools.product(range(-1,2),repeat=3):
        d=abs(i)+abs(j)+abs(k)
        if not d: continue
        idx=((z+i).clip(0,19)*24+(y+j).clip(0,23))*24+(x+k).clip(0,23)
        (axis if d==1 else corners).append(idx)
    return np.array(axis+corners,dtype=np.int32).T.copy()
ADJ=graph()
def geometry(folder):
    with (folder/'case.txt').open() as f:
        _,x,y,z,hz,_=f.readline().split()
        mat=np.loadtxt(f)
    mechanism=np.loadtxt(folder/'force.txt')
    rock=np.fromfile(folder/'rock.bin','u1').reshape(80,96,96)
    # Full six-property conditioning, averaged by patch.
    m=mat[rock].reshape(20,4,24,4,24,4,6).mean((1,3,5)).reshape(N,6)
    p,s,r,e,d,g=m.T
    v=(p/3200-1)
    top=np.indices(G)[0].ravel()==0
    extra=np.stack([s/1700-1,r/2350-1,e-.08,d-.03,g-.06,top],-1)
    # Input adapter maps the known Gaussian load onto the sampled sites.
    zz,yy,xx=np.indices((39,48,48))
    dr=(np.stack([xx,yy,zz+1],-1)*2-np.array([x,y,z],float))*32./72
    a=(mechanism[:3]+dr@mechanism[3:].reshape(3,3).T)*np.exp(-.5*(dr*dr).sum(-1,keepdims=True))
    a*=2300/mat[rock[2::2,::2,::2],2,None]
    pulse=(np.arange(70)-20)*.04*np.pi*float(hz)
    pulse=(1-2*pulse**2)*np.exp(-pulse**2)
    return (v.astype('f')[:,None],extra.astype('f'),pack(16*a)[0].astype('f'),pulse.astype('f'))

def pairs():
    train=[];samples=[]
    for k in DEV:
        v,_=load(WORK/k)
        x=pack(v)
        rng=np.random.default_rng(980+DEV.index(k))
        ids=rng.integers(N,size=20000)
        t=rng.integers(1,67,size=len(ids))
        # Context of spatial neighbors at two times, with future patch masked.
        center=x[t,ids]
        near=x[t[:,None],ADJ[ids,:6]]
        past=x[t-1,ids]
        future=x[t+2,ids]
        stack=np.concatenate([center[:,None],past[:,None],near,future[:,None]],axis=1)
        scale=np.sqrt(np.mean(stack[:,:-1]**2,axis=(1,2),keepdims=True)+1.e-4)
        train.append(stack/scale)
        samples.append(center)
    return np.concatenate(train),np.concatenate(samples)

def encoders():
    import torch
    from torch import nn
    from copy import deepcopy
    torch.set_num_threads(1)
    O.mkdir(exist_ok=True,parents=True)
    arr,x=pairs()
    cov=x.astype('d').T@x
    pod=np.linalg.eigh(cov)[1][:,-R:].T
    models={'pod':pod}
    # Shared initialization, predictor family, batches, number of steps and
    # weight regularization. Orthogonalization after fitting only changes basis.
    data=torch.from_numpy(arr)
    for kind in ['jepa','future','reconstruct']:
        for seed in ([31,53,89] if kind=='jepa' else [31]):
            torch.manual_seed(seed)
            enc=nn.Linear(24,R,bias=False)
            tgt=deepcopy(enc).requires_grad_(False)
            head=nn.Linear(8*R,R if kind=='jepa' else 24,bias=False)
            opt=torch.optim.AdamW([*enc.parameters(),*head.parameters()],lr=.003)
            rng=torch.Generator().manual_seed(seed+100)
            for step in range(1800):
                block=data[torch.randint(len(arr),(512,),generator=rng)]
                z=enc(block[:,:-1])
                ctx=z[:,0]
                gram=ctx.T@ctx/len(z)
                y=block[:,-1]
                if kind=='jepa':y=tgt(y)
                if kind=='reconstruct':y=block[:,0]
                err=head(z.flatten(1))-y
                loss=err.square().mean()+.12*(gram-torch.eye(R)).square().sum()/R
                opt.zero_grad(set_to_none=True)
                loss.backward();opt.step()
                with torch.no_grad():tgt.weight.lerp_(enc.weight,.025)
            basis=np.linalg.qr(tgt.weight.numpy().T)[0].T
            models[kind+('' if seed==31 else str(seed))]=basis
            # A constrained variant explicitly preserves the 3 patch means.
            # Extract seven orthogonal directions in their complement with
            # the greatest variance of the target response over training data.
            if seed==31:
                avg=np.tile(np.eye(3),(8,1))/np.sqrt(8)
                diff=basis@(np.eye(24)-avg@avg.T)
                d=np.linalg.eigh(diff@cov@diff.T)[1][:,-7:]
                models[kind+'_mean']=np.linalg.qr(np.column_stack([avg,diff.T@d]))[0].T
            print(kind,seed,float(loss.detach()),'energy',np.trace(basis@cov@basis.T)/np.trace(cov),flush=True)
    np.savez(O/'basis.npz',**{k:v.astype('f') for k,v in models.items()})


def decode(basis,cov):
    # Minimum MSE linear decoder. Balance the latent coordinates using the
    # QR of the synthesis matrix. No change to the reconstruction map.
    decoder=cov@basis.T@np.linalg.inv(basis@cov@basis.T)
    Q,T=np.linalg.qr(decoder)
    return (T@basis).astype('f'),Q.T.copy().astype('f')
def features(z,old,near,v,extra,drive):
    # Complete 26-neighbor map + media-specific couplings on six primary
    # neighbors. Every mixing matrix is learned with no prescribed signs.
    return np.concatenate([z,old,near.reshape(len(z),-1),v*z,v*old,
        (near[:,:6]*v[:,None,:]).reshape(len(z),-1),
        (extra[:,:,None]*z[:,None,:]).reshape(len(z),-1),drive],axis=-1)

def training(models):
    accum={m:0. for m in models}
    for k in DEV:
        x=pack(load(WORK/k)[0])
        p,a,d,f=geometry(WORK/k)
        rng=np.random.default_rng(549+DEV.index(k))
        # Mix whole-domain uniform samples with source-region samples.
        idx=np.r_[rng.integers(N,size=12000),rng.choice(np.argsort(np.sum(d*d,axis=1))[-50:],2000)]
        t=np.r_[rng.integers(1,69,size=12000),rng.integers(11,36,size=2000)]
        t0=x[t,idx];t1=x[t-1,idx];t2=x[t+1,idx];tn=x[t[:,None],ADJ[idx]]
        drive=d[idx]*f[t+1,None]
        scale=1/np.sqrt(np.mean(t0**2+t1**2,axis=1,keepdims=True)+.005)
        for name,(enc,dec) in models.items():
            feat=features(t0@enc.T,t1@enc.T,tn@enc.T,p[idx],a[idx],drive@enc.T)
            samp=(np.concatenate([feat,t2@enc.T],1)*scale).astype('d')
            accum[name]+=samp.T@samp
        print('statistics',k,flush=True)
    return accum
def predict(folder,params,limit=1e6,fast=True,training=None):
    enc,dec,W=params
    t=time.perf_counter()
    p,a,d,f=geometry(folder)
    src=d@enc.T
    h=np.zeros((72,N,R),'f')
    if training is not None:
        assert folder.parent==WORK and folder.name in DEV
        h[2:]=training
    if fast and (CACHE/'mix.so').exists():
        import ctypes as ct
        fn=ct.CDLL(str(CACHE/'mix.so')).predict
        assert W.shape==(430,10) and R==10 and ADJ.shape==(N,26)
        args=[ADJ,*map(np.ascontiguousarray,(p,a,src,f,W)),h]
        assert all(x.dtype==np.float32 for x in args[1:])
        if fn(*[ct.c_void_p(x.ctypes.data) for x in args],ct.c_float(limit),ct.c_int(5 if training is not None else 0)):
            raise FloatingPointError("unstable")
    else:
        for j in range(70):
            if training is not None and j%5<2:continue
            z=h[j+1]
            y=features(z,h[j],z[ADJ],p,a,src*f[j])
            h[j+2]=y@W
            if np.max(np.abs(h[j+2]))>limit:raise FloatingPointError('unstable')
    if training is not None:return h[2:]
    v=unpack(h[2:]@dec).copy()
    return v,time.perf_counter()-t
def fit_tokens():
    with np.load(O/'basis.npz') as a:weights0=dict(a)
    # All training frames determine the decoder, disjoint validation shots.
    cov=np.zeros((24,24))
    for k in DEV:
        x=pack(load(WORK/k)[0]).reshape(-1,24)
        for r in np.array_split(x,10):
            u=r.astype(float);cov+=u.T@u
    models={m:decode(b,cov) for m,b in weights0.items()}
    np.savez(O/'statistics.npz',cov=cov,**training(models))
    select()
def regress(g,ridge):
    A=g[:-R,:-R];B=g[:-R,-R:]
    return np.linalg.solve(A+ridge*np.eye(len(A))*np.trace(A)/len(A),B).astype('f')
def select():
    archive={};scores={}
    with np.load(O/'statistics.npz') as s,np.load(O/'basis.npz') as a:
        cov=s['cov']
        for m in a.files:
            enc,dec=decode(a[m],cov)
            e=np.eye(24)-dec.T@enc
            oracle=np.sqrt(np.trace(e@cov@e.T)/np.trace(cov))
            best=np.inf
            stats=[]
            for reg in [.001,.01,.025,.033,.04,.05,.065,.1,1.]:
                w=regress(s[m],reg)
                vals=[]
                for k in VALID:
                    try:
                        v,t=predict(WORK/k,(enc,dec,w),1000)
                        y=load(WORK/k)[0]
                        vals.append(float(np.linalg.norm(y-v)/np.linalg.norm(y)))
                    except FloatingPointError:vals.append(1.e5)
                score=float(np.mean(vals))
                if score<best:
                    best=score;archive[m+'_W']=w;chosen=reg
                stats.append(vals)
            print('validation',m,round(oracle,5),chosen,np.round(np.mean(stats,1),4),flush=True)
            scores[m]=dict(grid=[.001,.01,.025,.033,.04,.05,.065,.1,1.],train_reconstruction_error=oracle,validation=stats,ridge=chosen)
            archive[m+'_enc']=enc;archive[m+'_dec']=dec
            np.savez(O/'checkpoints.npz',**archive)
            (O/'validation.json').write_text(json.dumps(scores,indent=2)+'\n')
def checkpoint(m):
    with np.load(O/'checkpoints.npz') as a:
        return tuple(a[m+'_'+k] for k in ('enc','dec','W'))
if __name__=='__main__' and '--encode' in sys.argv:encoders()
if __name__=='__main__' and '--train' in sys.argv:fit_tokens()
if __name__=='__main__' and '--select' in sys.argv:select()
