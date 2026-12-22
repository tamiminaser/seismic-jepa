"""Check the gradient projection using independent backward probes on training shots."""
from fit import AUX, DEV, OUT, CACHE, N, np, json, sys, aggregate, HERE
from operator3d import forecast, WORK
import fit, time
from attribution import NAMES, FILE
from stats import compare

ALT=CACHE/'backward'
STEP=-.05

def build():
    ALT.mkdir(exist_ok=True,parents=True)
    for k in DEV:
        f=ALT/(k+'.npz')
        with np.load(CACHE/(k+'.npz')) as a:
            ref=a['ref']
            base=a['base']
        rng=np.random.default_rng(776+DEV.index(k))
        z=rng.integers(39,size=2048)
        x=rng.integers(47,size=len(z))
        y=rng.integers(47,size=len(z))
        flat=(z*48+y)*48+x
        index=np.stack((flat,flat+np.where(np.arange(len(flat))%2,1,48)),axis=1)
        arr=np.empty(base.shape+(N,),'f')
        seconds=[]
        for n in range(N):
            w=np.zeros(N)
            w[n]=STEP
            u,_,_,s,_=forecast(WORK/k,w)
            p=u.reshape(70,-1,3)[:,index].transpose(1,0,2,3).reshape(-1,70,6)
            arr[...,n]=(p-base)/STEP
            seconds.append(s)
        np.savez(f,ref=ref,base=base,J=arr,seconds=seconds)
        print(time.strftime('%T'),k,flush=True)
    with np.load(HERE/'teachers/weights.npz') as f:w=dict(f)
    old=fit.CACHE
    try:
        fit.CACHE=ALT
        reduced={}
        for k in DEV:
            reduced.update({k+'_'+m:v for m,v in aggregate(k,w).items()})
    finally:fit.CACHE=old
    np.savez(OUT/'backward.npz',**reduced)

def analyze(path):
    with np.load(path) as f:m=dict(f)
    with np.load(FILE) as f:raw=np.mean([f[k+'_raw'] for k in DEV],0)
    def part(k,n):
        if n in ('direct','jepa'):return np.mean([part(k,n+str(i)) for i in (1,2,3)],0)
        mat=m[k+'_'+n]
        return mat/mat[0,0]
    def proj(H,B):return B@np.linalg.solve(H,B.T)
    mtx=np.array([[part(k,n) for n in NAMES] for k in DEV])
    H=mtx[:,0,1:,1:]
    B=mtx[:,:,0,1:]
    def stats(R):
        inner=R[1,1]+R[2,2]-2*R[1,2]
        den=raw[1,1]+raw[2,2]-2*raw[1,2]
        assert np.linalg.eigvalsh(raw-R).min()>-1e-7
        return dict(jepa=R[1,1]/raw[1,1],difference=inner/den,
                    cos=R[1,2]/np.sqrt(R[1,1]*R[2,2]))
    return dict(shared=stats(proj(H.mean(0),B.mean(0))),
                independent=stats(np.mean([proj(h,b) for h,b in zip(H,B)],0)))

if __name__=='__main__':
    dest=OUT/'sensitivity.json'
    if '--build' in sys.argv:build()
    report={name:analyze(OUT/(name+'.npz')) for name in ('moments','backward')}
    if '--build' in sys.argv:dest.write_text(json.dumps(report,indent=2)+'\n')
    compare(report,json.loads(dest.read_text()))
    print('Gradient projections',report)
