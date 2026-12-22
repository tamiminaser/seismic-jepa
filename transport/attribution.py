"""Post hoc local controllability test. Training shots only. No model selection."""
from fit import AUX, DEV, OUT, HERE, CACHE, normalize, encode, expit, np, json
import sys
NAMES=['field','jepa','direct','pod','random']
FILE=OUT/'projection.npz'

def pullback(x,y,w,name):
    # Half gradient of the squared, normalized packet-feature residual.
    a=normalize(x)
    dz=encode(a,w,name)-encode(normalize(y),w,name)
    if name in ('random','pod'):
        grad=dz@w[name]
    else:
        u,b,v=[w[name+'_'+key] for key in ('W1','b1','W2')]
        h=a@u.T+b
        g=expit(h)
        grad=((dz@v)*(g*(1+h*(1-g))))@u
    return (grad-a*np.mean(a*grad,axis=1,keepdims=True))/np.sqrt(1.e-5+np.mean(x*x,axis=1,keepdims=True))

def build():
    archive={}
    with np.load(HERE/'teachers/weights.npz') as f:w=dict(f)
    with np.load(OUT/'moments.npz') as f:m=dict(f)
    for k in DEV:
        with np.load(CACHE/(k+'.npz')) as f:
            x,y=[f[r].reshape(-1,60) for r in ('base','ref')]
            J=f['J'].reshape(-1,16).astype(float)
        e=m[k+'_field'][0,0]
        gradients={'field':(x-y)/e}
        for name in AUX:
            gradients[name]=pullback(x,y,w,name)/m[k+'_'+name][0,0]
        for name in ['jepa','direct']:
            gradients[name]=np.mean([gradients[name+str(i)] for i in range(1,4)],axis=0)
        # Common coordinates for the waveform metric, per-shot loss at the origin = 1.
        G=np.stack([gradients[n].ravel() for n in NAMES])*np.sqrt(e)
        archive[k+'_raw']=G@G.T
        archive[k+'_cross']=G@(J/np.sqrt(e))
        print('Computed full packet gradients',k,flush=True)
    np.savez(FILE,**archive)

def run():
    with np.load(FILE) as f:raw=dict(f)
    with np.load(OUT/'moments.npz') as f:m=dict(f)
    def matrix(k,n):
        if n in ('direct','jepa'):return np.mean([matrix(k,n+str(i)) for i in (1,2,3)],0)
        u=m[k+'_'+n]
        return u/u[0,0]
    for k in DEV:
        np.testing.assert_allclose(raw[k+'_cross'],np.stack([matrix(k,n)[0,1:] for n in NAMES]),
                                   rtol=2.e-5,atol=1.e-7)
    def measure(keys):
        R=np.mean([raw[k+'_raw'] for k in keys],0)
        M=np.mean([[matrix(k,n) for n in NAMES] for k in keys],0)
        H=M[0,1:,1:]
        b=M[:,0,1:]
        P=b@np.linalg.solve(H,b.T)
        assert np.linalg.eigvalsh(H).min()>0
        assert np.linalg.eigvalsh(R-P).min()>-1.e-7
        def cos(g):return dict(zip(NAMES,g[1]/np.sqrt(g[1,1]*g.diagonal())))
        return dict(raw=cos(R),projected=cos(P),retained_squared_fraction=dict(zip(NAMES,P.diagonal()/R.diagonal())),
                    oracle_training_reduction_pct=100*(1-np.sqrt(1-P[0,0])))
    return dict(all=measure(DEV),omitting={k:measure([j for j in DEV if j!=k]) for k in DEV})

if __name__=='__main__':
    if '--build' in sys.argv:build()
    report=run()
    path=OUT/'projection.json'
    if '--build' in sys.argv:path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    from stats import compare
    compare(report,json.loads(path.read_text()))
    print(report['all'])
