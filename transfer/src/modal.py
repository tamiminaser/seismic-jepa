"""Source-relative temporal oscillator operator. No reference data in predict()."""
from time import perf_counter
import json
import numpy as np
import torch
from torch import nn
from cases3d import OUT, WORK, TRAIN, VALID, spec, grid, materials

SHAPE=(70,39,48,48,3)
L=16
H=96
SEED=753
MODES=('modal_field','modal_jepa','modal_ema','modal_future')
TEACHERS={'modal_ema':'jepa_29_','modal_future':'future_29_'}
BAND=np.arange(1,L+1)/2.80
t=np.arange(70)*.04-.76

def decoder(line=False):
    # Advance Re,Im oscillator pairs. A trajectory is the fixed readout of
    # the unforced recurrence. Batch inference compiles its 70 readout rows.
    dt=.02 if line else .04
    z=np.exp(2j*np.pi*BAND*(dt-.80)); step=np.exp(2j*np.pi*BAND*dt)
    rows=[]
    for i in range(140 if line else 70):
        rows.append(np.r_[z.real,-z.imag])
        z=z*step
    return torch.tensor(np.stack(rows,axis=1),dtype=torch.float32)


def points():
    z,y,x=np.mgrid[1:40,0:48,0:48]
    return np.stack((x,y,z),axis=-1).reshape(-1,3).astype('f')*64


def features(k,xyz,src,f,ids,table):
    # Straight-ray path averages conditioned on the supplied geology.
    d=xyz-src
    r=np.sqrt((d*d).sum(1)+68.**2)
    h=np.hypot(d[:,0],d[:,1])
    ca=d[:,0]/np.maximum(h,1.e-4); sa=d[:,1]/np.maximum(h,1.e-4)
    ca[h==0]=1.
    fr=ca*f[0]+sa*f[1]; ft=ca*f[1]-sa*f[0]
    force=np.stack((ca,sa,fr,ft,np.full_like(ca,f[2])),axis=1).astype('f')
    rc=np.zeros((len(r),6),dtype='f')
    inv=table.copy()
    inv[:,:2]=1/inv[:,:2]
    for l in range(16):
        # Nearest material node at each straight-ray midpoint.
        a,b,c=np.rint((src+((l+.5)/16)*d)/32).astype('i').T
        rc+=inv[ids[c,b,a]]*(1/16)
    sp,ss,rho,eps,delta,gamma=rc.T
    sl=np.square(h/r)
    # First-order vertical-axis speed prior, used for phase alignment only.
    tp=r*sp/(1+eps*sl**2+delta*sl*(1-sl))
    ts=r*ss/(1+gamma*sl*.5+1.5*(eps-delta)*sl*(1-sl))
    tx=xyz[:,2]; zs=np.full_like(tx,src[2])
    image=np.hypot(h,tx+zs)
    hz=spec(k)['hz']
    features=np.stack((ts,tp,ts-tp,h/r,d[:,2]/r,sl,100/r,tx/(tx+250),
         zs/(zs+300),np.exp(-tx/260),np.exp(-zs/260),np.log1p(h/300),
         (image-r)*ss,ts*hz,tp*hz,sp*3000-1,ss*1500-1,eps,gamma,
         delta,(rho-2300)/1000),axis=1).astype('f')
    scale=200/r*(2300/rho)
    a=BAND/hz
    specamp=(a*a*np.exp(1-a*a)*1.7/hz).astype('f')
    phase=-2*np.pi*BAND[None,None,:]*np.stack((tp,ts),axis=1)[:,:,None]
    exp=np.stack((np.cos(phase),np.sin(phase)),axis=-2).astype('f')
    coeff=scale[:,None,None,None]*specamp*exp
    return tuple(torch.from_numpy(x) for x in (features,force,coeff))


class Operator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(21,H),nn.SiLU(),nn.Linear(H,H),nn.SiLU(),
                     nn.Linear(H,H),nn.SiLU(),nn.Linear(H,2*2*5*L))
        self.register_buffer('readout',decoder())

    def forward(self,x,f,b,readout=None):
        # Five Green-tensor channels per P/S alignment in R,T,Z axes.
        v=self.net(x).reshape(-1,2,2,5,L)
        ca,sa,fr,ft,fz=[q[:,None,None] for q in f.unbind(1)]
        re,im=b.unbind(2)
        a,c=v.unbind(2)
        real=(a*re[:,:,None]-c*im[:,:,None]).sum(1)
        imag=(a*im[:,:,None]+c*re[:,:,None]).sum(1)
        rr,rz,tt,zr,zz=torch.cat((real,imag),-1).unbind(1)
        ca,sa,fr,ft,fz=[q.squeeze(-1) for q in (ca,sa,fr,ft,fz)]
        blend=x[:,3:4].clamp(0.,1.)
        # Cylindrical regularity near the symmetry axis.
        rr=tt+(rr-tt)*blend**2
        ur,ut,uz=fr*rr+fz*rz*blend,ft*tt,fr*zr*blend+fz*zz
        state=torch.stack((ca*ur-sa*ut,sa*ur+ca*ut,uz),1)
        return state@(self.readout if readout is None else readout)


def load_model(method='modal_jepa'):
    if method not in MODES:raise ValueError(method)
    m=Operator()
    m.load_state_dict(torch.load(OUT/(method+'.pt'),map_location='cpu',weights_only=True))
    return m.eval()


def inputs(key,xyz,*,force_override=None):
    s=spec(key)
    src=np.asarray(s['xyz_m'],'f')
    mat=np.array(s['M'],'f'); f=np.array(s['f'],'f')
    if force_override is not None:
        f=np.asarray(force_override,dtype='f')
        if np.any(mat) or f.shape!=(3,) or not np.isfinite(f).all():
            raise ValueError('A finite xyz vector can replace only a vector force')
    ids=grid(key);table=materials(key).astype('f')
    # The derivative of a translated Gaussian is r_j/sigma^2 times
    # that Gaussian. Synthesize source moments by centered translations.
    terms=[(src,f)] if np.any(f) else []
    step=40.
    for j,v in enumerate(mat.T):
        if np.any(v):
            shift=np.eye(3,dtype='f')[j]*step
            terms.extend([(src+shift,v*72/(2*step)),(src-shift,-v*72/(2*step))])
    for origin,v in terms:
        yield features(key,xyz,origin,v,ids,table)


@torch.inference_mode()
def _infer(model,key,xyz,line,*,force_override=None):
    u=np.zeros((len(xyz),3,140 if line else 70),dtype='f')
    readout=decoder(line)
    for x,f,b in inputs(key,xyz,force_override=force_override):
        for i in range(0,len(xyz),4096):
            sl=slice(i,i+4096)
            u[sl]+=model(x[sl],f[sl],b[sl],readout).numpy()
    return np.ascontiguousarray(u.transpose(2,0,1))


def predict(model,key,*,force_override=None):
    """Return [70,39,48,48,3]. Optionally replace the force in a vector shot."""
    return _infer(model,key,points(),False,force_override=force_override).reshape(SHAPE)


def predict_line(model,key):
    xyz=np.zeros((96,3),dtype='f')
    xyz[:,0]=np.arange(96)*32;xyz[:,1]=1536;xyz[:,2]=160
    return _infer(model,key,xyz,True)[:,:,2].copy()


def examples(keys,count):
    rng=np.random.default_rng(SEED)
    rows=[]
    for key in keys:
        if key not in TRAIN+VALID:raise ValueError(key)
        s=spec(key)
        if s['mechanism']=='radial':continue
        ref=np.memmap(WORK/key/'fine.vol','<f4','r',shape=SHAPE)
        src=np.array(s['xyz_m'],'f');xyz=points()
        # Sample additional near-source points for the short ranges.
        near=np.flatnonzero(np.linalg.norm(xyz-src,axis=1)<450)
        idx=np.r_[rng.choice(len(xyz),count,replace=False),rng.choice(near,count//20)]
        obs=np.ascontiguousarray(ref.reshape(70,-1,3)[:,idx,:].transpose(1,2,0))
        ctx=features(key,xyz[idx],src,np.array(s['f'],'f'),grid(key),materials(key).astype('f'))
        rows.append((*ctx,torch.from_numpy(obs)))
    return [torch.cat(cols) for cols in zip(*rows)]


def future_map(y):
    """Closed-form joint past/future embeddings via regularized CCA.

    We maximize the correlation of paired context and target scores with
    whitened within-window covariance, retaining the top four directions.
    """
    z=y[::3].reshape(-1,70).unfold(1,24,4).reshape(-1,24).double()
    z=z-z.mean(0)
    c=z.T@z/len(z)
    def invsqrt(c):
        d,q=torch.linalg.eigh(c)
        return (q*(d.clamp(min=0)+.01*d.mean()).rsqrt())@q.T
    a=invsqrt(c[:12,:12]);b=invsqrt(c[12:,12:])
    _,s,right=torch.linalg.svd(a@c[:12,12:]@b)
    target=b@right[:4].T
    # Normalize the target metric by the average window energy.
    return (target*torch.sqrt((c[12:,12:].trace()/
            (target.T@c[12:,12:]@target).trace()))).float(),s[:4].tolist()


def metric(proj):
    # Equivalent 70x70 loss using the learned embedding window operators.
    E=torch.eye(70)[:,12:].unfold(-1,12,2)@proj
    gram=E.flatten(1)@E.flatten(1).T
    gram*=70/(3*E.shape[1]*E.shape[2])
    gram=(gram+torch.eye(70))*.5
    return torch.linalg.cholesky(gram)


def frozen_teacher(method):
    # No network initialization may change the predictor RNG stream.
    from representation import encoder
    with torch.random.fork_rng(devices=[]):
        teacher=encoder()
    prefix=TEACHERS[method]
    with np.load(OUT/'teachers.npz') as weights:
        teacher.load_state_dict({k[len(prefix):]:torch.from_numpy(weights[k])
                                 for k in weights.files if k.startswith(prefix)})
    return teacher.eval().requires_grad_(False)


def embedding_loss(teacher,pred,target):
    # Each 70-sample component trace is divided into seven 10-sample packets.
    # Use the target scale for both sides, then restore the amplitude weighting.
    power=target.square().mean(-1,keepdim=True)
    scale=(power+1.e-4*power.mean()).sqrt().clamp_min(1.e-10)
    shape=(*target.shape[:2],7,10)
    z=teacher((pred/scale).reshape(shape))
    y=teacher((target/scale).reshape(shape))
    return ((z-y)*scale.unsqueeze(-1)).square().mean()


def train(steps=2400,methods=MODES):
    torch.set_num_threads(1)
    start=perf_counter()
    tr=examples(TRAIN,18000)
    val=examples(VALID,3500)
    # All six training shots are used. The radial mechanism is supervised
    # only after summing its six translated point-force evaluations.
    radial_key='T3'
    idx=np.random.default_rng(SEED+1).choice(len(points()),14000,replace=False)
    radial=tuple(torch.cat(z) for z in zip(*inputs(radial_key, points()[idx])))
    radial_y=torch.from_numpy(np.memmap(WORK/radial_key/'fine.vol','<f4','r',
        shape=SHAPE).reshape(70,-1,3)[:,idx,:].transpose(1,2,0).copy())
    n_radial=len(radial_y)
    proj,corr=future_map(torch.cat((tr[-1],radial_y)))
    P=metric(proj)
    results={'train':TRAIN,
             'valid':VALID,'canonical_correlations':corr,'seed':SEED,'steps':steps}
    for method in methods:
        teacher=frozen_teacher(method) if method in TEACHERS else None
        torch.manual_seed(SEED)
        model=Operator()
        optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0001)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps,eta_min=.00015)
        best=1.e8;hist=[]
        t0=perf_counter()
        for i in range(steps):
            idx=torch.randint(len(tr[0]),(256,))
            x,f,b,y=[z[idx] for z in tr]
            pred=model(x,f,b)
            delta=pred-y
            if teacher is not None:
                extra=embedding_loss(teacher,pred,y)
            if i%2==1:
                ids=torch.randint(n_radial,(48,))
                batch=(ids[None,:]+torch.arange(6)[:,None]*n_radial).flatten()
                rad=model(*(z[batch] for z in radial)).view(6,-1,3,70).sum(0)
                delta=torch.cat([delta,2.*(rad-radial_y[ids])])
                if teacher is not None:
                    radial_loss=embedding_loss(teacher,rad,radial_y[ids])
                    extra=(len(y)*extra+4*len(ids)*radial_loss)/(len(y)+len(ids))
            if method=='modal_jepa':
                delta=delta@P
            loss=delta.square().mean()
            if teacher is not None:
                loss=.5*loss+.5*extra
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step();sched.step()
            if (i+1)%200==0:
                with torch.no_grad():
                    e=model(*val[:-1])-val[-1]
                    error=float(torch.linalg.norm(e)/torch.linalg.norm(val[-1]))
                hist.append(error)
                if error<best:
                    best=error
                    torch.save(model.state_dict(),OUT/(method+'.pt'))
                print(method,i+1,error,perf_counter()-t0,flush=True)
        model=load_model(method)
        exact={}
        for k in VALID:
            pred=predict(model,k);actual=np.memmap(WORK/k/'fine.vol','<f4','r',shape=SHAPE)
            exact[k]=float(np.linalg.norm(pred-actual)/np.linalg.norm(actual))
        results[method]=dict(validation=exact,history=hist,fit_and_eval_s=perf_counter()-t0)
        print(method,exact,flush=True)
    results['wall_s']=perf_counter()-start
    record='modal.json' if len(methods)>1 else methods[0]+'.json'
    (OUT/record).write_text(json.dumps(results,indent=2)+'\n')
    if 'modal_jepa' in methods:
        np.save(OUT/'modal_target.npy',proj.numpy())

def check():
    # Both training losses use exactly the same inference graph. The learned
    # target objective is a tractable example of a weighted metric equivalence.
    torch.set_num_threads(1)
    torch.manual_seed(515)
    delta=torch.randn(32,3,70)
    proj=torch.from_numpy(np.load(OUT/'modal_target.npy'))
    direct=.5*delta.square().mean()+(.5/3)*(delta[:,:,12:].unfold(-1,12,2)@proj).square().mean()
    weighted=(delta@metric(proj)).square().mean()
    torch.testing.assert_close(direct,weighted,atol=1.e-6,rtol=1.e-6)
    z=np.exp(2j*np.pi*BAND[:,None]*t)
    np.testing.assert_allclose(decoder().numpy(),np.concatenate((z.real,-z.imag)),atol=1.e-6)
    torch.testing.assert_close(decoder(True)[:,1::2],decoder(),atol=1.e-6,rtol=1.e-6)
    for name in MODES:
        model=load_model(name)
        u=predict_line(model,VALID[0])
        if u.shape!=(140,96) or not np.isfinite(u).all():
            raise ValueError(name)
        err=float(np.linalg.norm(u))
        print(name,'parameters',sum(x.numel() for x in model.parameters()),'V1 trace norm',err)
    print('Compiled oscillator recurrence and CCA metric identity verified.')


if __name__=='__main__':
    import argparse
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--check',action='store_true')
    arg.add_argument('--method',choices=MODES)
    args=arg.parse_args()
    if args.check:
        check()
    else:
        train(methods=(args.method,) if args.method else MODES)
