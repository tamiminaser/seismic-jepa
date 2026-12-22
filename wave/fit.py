"""Fit every objective to identical samples, sensitivities, and search space."""
import time
from model import *
from scipy.optimize import lsq_linear
from scipy.special import expit
from teacher import SEEDS

def gram(x):
    u=x.reshape(-1,22).astype('d')
    return u.T@u

def calculate(k,w):
    d=CACHE/(k+'.npz')
    for _ in range(1800):
        if d.exists():break
        time.sleep(2)
    with np.load(d) as a:
        y,b,J=a['y'],a['u'],a['J']
        data={'seconds':a['times']}
    # Independent observations of ten consecutive times, two neighboring 3C sites.
    y=y.reshape(-1,60);b=b.reshape(-1,60);J=J.reshape(-1,60,21)
    r=np.concatenate([(b-y)[:,:,None],J],2)
    data['field']=gram(r)
    data['norm']=np.sum(y.astype('d')**2)
    if k in VALID:return data
    for name in ['pod','random']:data[name]=gram(w[name]@r)
    for kind in ['jepa','future']:
        for seed in SEEDS:
            key=kind+str(seed)
            A,a0,C,c0=[w[key+'_'+str(j)] for j in range(4)]
            g=np.zeros((22,22))
            for j in range(0,len(y),512):
                sl=slice(j,j+512)
                # Same input-scale factor for predicted and target packets.
                scale=np.sqrt(1.e-5+(y[sl]**2).mean(1,keepdims=True))
                a=b[sl]/scale@A.T+a0
                c=y[sl]/scale@A.T+a0
                z=expit(a)
                e=((a*z-c*expit(c))@C.T)*scale
                proj=(C*(z*(1+a*(1-z)))[:,None,:])@A
                g+=gram(np.concatenate([e[:,:,None],proj@J[sl]],2))
            data[key]=g
            data['%s'%kind]=data.get(kind,0)+g/g[0,0]/len(SEEDS)
    return data

def build():
    archive={}
    with np.load(OUT/'teacher.npz') as npz:w=dict(npz)
    for k in ['T1','D2','T3','D1','T4','D3',*VALID,'T2','T5','T6']:
        data=calculate(k,w)
        archive.update({k+'_'+tag:v for tag,v in data.items()})
        np.savez(CACHE/'partial.npz',**archive)
        print(k,time.strftime('%T'),flush=True)
    np.savez(OUT/'gram.npz',**archive)
    return archive

def fit(data):
    methods=['field','jepa','future','pod','random',*['jepa'+str(s) for s in SEEDS]]
    models={}
    vs=np.stack([data[k+'_field']/data[k+'_norm'] for k in VALID])
    for m in methods:
        gs=[data[k+'_'+m] for k in DEV]
        g=np.mean([a/a[0,0] for a in gs],0)
        u,v=np.linalg.eigh(g)
        X=np.sqrt(u.clip(0))[:,None]*v.T
        scores=[];opts=[]
        for reg in [1.e-4,.001,.01,.1,1.]:
            A=np.vstack([X[:,1:],np.sqrt(reg*np.trace(g[1:,1:])/21)*np.eye(21)])
            res=lsq_linear(A,np.r_[-X[:,0],np.zeros(21)],bounds=(-1,1),method='bvls')
            assert res.success
            z=np.r_[1.,res.x]
            scores.append(float(np.mean(np.sqrt(z@vs@z))))
            opts.append(dict(weights=weights(res.x).tolist(),normalized=res.x.tolist(),penalty=reg))
        models[m]=dict(**opts[np.argmin(scores)],validation=scores)
        print(m,np.round(scores,6),models[m]['penalty'])
    models['initial']=dict(weights=weights(np.zeros(21)).tolist())
    return models

if __name__=='__main__':
    if '--build' in sys.argv:build()
    with np.load(OUT/'gram.npz') as d:models=fit(d)
    p=OUT/'models.json'
    if '--check' in sys.argv:
        saved=json.loads(p.read_text())
        for k,m in models.items():
            for name,a in m.items():np.testing.assert_allclose(a,saved[k][name],rtol=1e-5,atol=1e-7)
    else:p.write_text(json.dumps(models,indent=2)+'\n')
