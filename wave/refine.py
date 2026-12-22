"""Exploratory 2–4 step refit. All state resets are training-only."""
from tokens import *
from score import block, metrics

NAMES=['jepa','pod','future','reconstruct','jepa_mean','future_mean']
REG=[.0003,.001,.003,.01,.02,.04]
def refit():
    archive={}
    results={}
    for m in NAMES:
        enc,dec,w=checkpoint(m)
        A=0
        for i,k in enumerate(DEV):
            folder=WORK/k
            x=pack(load(folder)[0])@enc.T
            p,a,d,f=geometry(folder)
            h=predict(folder,(enc,dec,w),training=x)
            rng=np.random.default_rng(204+i)
            ix=np.r_[rng.integers(N,size=12000),rng.choice(np.argsort(np.sum(d*d,axis=1))[-50:],2000)]
            # Two exact frames, then three rolled states and a fourth target.
            t=np.r_[rng.integers(13,size=12000),rng.integers(2,7,size=2000)]*5+rng.integers(2,5,size=len(ix))
            z=h[t,ix];old=h[t-1,ix]
            y=x[t+1,ix]
            feat=features(z,old,h[t[:,None],ADJ[ix]],p[ix],a[ix],(d[ix]@enc.T)*f[t+1,None])
            samp=np.concatenate([feat,y],1)/np.sqrt(.005+np.mean(z*z+old*old,1,keepdims=True))
            samp=samp.astype(float)
            A+=samp.T@samp
        with np.load(O/'statistics.npz') as s:base=s[m]
        A=.5*base+.5*A
        scores=[]
        for reg in REG+[None]:
            ww=w if reg is None else regress(A,reg)
            estimates=[]
            for k in VALID:
                try:
                    v,t=predict(WORK/k,(enc,dec,ww),1000)
                    y=load(WORK/k)[0]
                    estimates.append(float(np.linalg.norm(v-y)/np.linalg.norm(y)))
                except FloatingPointError:estimates.append(1.e5)
            scores.append(estimates)
        j=np.argmin(np.mean(scores,1))
        selected=(REG+[None])[j]
        print(m,selected,np.mean(scores,1),flush=True)
        archive[m+'_W']=w if selected is None else regress(A,selected)
        results[m]=dict(grid=REG+[None],selected=selected,validation=scores)
    np.savez(O/'refit.npz',**archive)
    (O/'refit.json').write_text(json.dumps(results,indent=2)+'\n')

def run_tests():
    archive={}
    for k in Z:
        for m in NAMES:
            enc,dec,w=checkpoint(m)
            with np.load(O/'refit.npz') as a:ww=a[m+'_W']
            v,t=predict(WORK/k,(enc,dec,ww))
            y,_=load(WORK/k)
            archive[k+'_'+m]=block(y,v)
    np.savez(O/'refit_measures.npz',**archive)

def summary():
    with np.load(O/'refit_measures.npz') as a:
        for m in NAMES:
            vals=[metrics(a[k+'_'+m],None,None) for k in Z]
            print(m,*[np.median([r[t] for r in vals]) for t in ['volume','late']])
if __name__=='__main__':
    if '--fit' in sys.argv:refit()
    if '--run' in sys.argv:run_tests()
    summary()
