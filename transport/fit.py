"""One bounded Gauss-Newton update on common free runs, with sealed W cases."""
from operator3d import CACHE, DEV, VALID, OUT, HERE, N, np, json
from scipy.special import expit
from scipy.optimize import lsq_linear
import sys,time

GRID=[.0001,.001,.01,.1,1.,10.]
AUX=['jepa1','jepa2','jepa3','direct1','direct2','direct3','pod','random']
# Each loss is divided by its initial value within a shot.
ARMS={'A':[], 'B':['align'], 'C':['jepa'], 'D':['align','jepa'],
      'direct':['align','direct'],'pod':['align','pod'],'random':['align','random'],
      **{'D'+str(i):['align','jepa'+str(i)] for i in [1,2,3]}}

def gram(diff,jac):
    u=np.concatenate((diff[...,None],jac),-1).reshape(-1,N+1).astype(float)
    return u.T@u

def normalize(x,j=None):
    scale=np.sqrt(1.e-5+np.mean(x*x,axis=-1,keepdims=True))
    u=x/scale
    if j is None:return u
    proj=(u[...,None]*j).mean(axis=-2,keepdims=True)
    return u,(j-u[...,None]*proj)/scale[...,None]

def encode(x,w,m,j=None):
    if m in ('pod','random'):
        z=x@w[m].T
        if j is None:return z
        return z,w[m]@j
    a,b,c,d=[w[m+'_'+key] for key in ('W1','b1','W2','b2')]
    h=x@a.T+b
    gate=expit(h)
    z=(h*gate)@c.T+d
    if j is None:return z
    deriv=gate*(1+h*(1-gate))
    return z,c@(deriv[...,None]*(a@j))

def aggregate(k,w):
    assert k in DEV+VALID
    f=CACHE/(k+'.npz')
    if '--wait' in sys.argv:
        for _ in range(600):
            if f.exists():break
            time.sleep(1)
    with np.load(f) as data:
        y,p,J=data['ref'],data['base'],data['J']
        out=dict(seconds=data['seconds'])
    out.update(field=gram(p-y,J),energy=np.sum(y.astype('d')**2))
    if k in VALID:return out
    # The trajectory-direction term aligns successive decoded increments,
    # independently of teacher features. The signed field loss fixes amplitudes.
    a=np.diff(p,axis=1)
    b=np.diff(y,axis=1)
    d=np.diff(J,axis=1)
    v,j=normalize(a,d)
    out['align']=gram(v-normalize(b),j)
    del a,b,d,v,j
    ref=normalize(y.reshape(-1,60))
    z,j=normalize(p.reshape(-1,60),J.reshape(-1,60,N))
    for m in AUX:
        g=0.
        for i in range(0,len(z),512):
            sl=slice(i,i+512)
            pred,jac=encode(z[sl],w,m,j[sl])
            g=g+gram(pred-encode(ref[sl],w,m),jac)
        out[m]=g
    return out

def collect():
    with np.load(HERE/'teachers/weights.npz') as f:w=dict(f)
    archive={}
    for k in VALID+DEV:
        part=aggregate(k,w)
        archive.update({k+'_'+tag:v for tag,v in part.items()})
        print(k, time.strftime('%T'),flush=True)
    np.savez(OUT/'moments.npz',**archive)

def fit():
    with np.load(OUT/'moments.npz') as f:data=dict(f)
    validation=np.stack([data[k+'_field']/data[k+'_energy'] for k in VALID])
    gs={}
    for m in ['field','align',*AUX]:
        matrices=[data[k+'_'+m] for k in DEV]
        gs[m]=np.mean([g/g[0,0] for g in matrices],axis=0)
    for name in ['jepa','direct']:
        gs[name]=np.mean([gs[name+str(i)] for i in [1,2,3]],axis=0)
    results={'initial':dict(weights=[0.]*N)}
    for name,terms in ARMS.items():
        g=gs['field']+sum(.5*gs[t] for t in terms)
        v,U=np.linalg.eigh(g)
        assert v.min()>-1.e-10
        X=np.sqrt(v.clip(0))[:,None]*U.T
        candidates=[]
        for reg in GRID:
            L=np.sqrt(reg*np.trace(g[1:,1:])/N)*np.eye(N)
            r=lsq_linear(np.vstack([X[:,1:],L]),np.r_[-X[:,0],np.zeros(N)],
                         bounds=(-1,1),method='bvls')
            assert r.success
            v=np.r_[1.,r.x]
            val=np.sqrt(v@validation@v)
            candidates.append(dict(validation=val.tolist(),reg=reg,weights=r.x.tolist()))
        select=int(np.argmin([np.mean(i['validation']) for i in candidates]))
        results[name]=dict(**candidates[select],terms=terms,grid=GRID,
                           trials=[c['validation'] for c in candidates])
        print(name,'validation (linearized)',select,candidates[select]['validation'])
    return results

def check():
    frozen=json.loads((OUT/'frozen.json').read_text())
    for k,row in fit().items():
        for m,v in row.items():
            if m=='terms': assert frozen[k][m]==v
            else:np.testing.assert_allclose(frozen[k][m],v,rtol=1e-6,atol=1e-7)
    print('All frozen circuit objectives and validation choices replayed.')

if __name__=='__main__':
    if '--build' in sys.argv:
        OUT.mkdir(exist_ok=True)
        collect()
        (OUT/'frozen.json').write_text(json.dumps(fit(),indent=2)+'\n')
    check()
