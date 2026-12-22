"""Post hoc tests only. No fitted coefficients are used for prediction."""
import numpy as np
from cases import WORK,TEST,shot
from model import drive,V,CENTER,shift,OUT
from evaluate import models,write
from validate import reference
import sys

def norm(x):
    return float(np.sqrt(np.einsum('i,i->',x.ravel(),x.ravel(),dtype=np.float64)))

def analyze(net,key,kind):
    q=shot(key)
    count=30 if kind=='extension' else 70
    v,b=reference(key,kind,count)
    u,l=net.predict(q,n=100 if kind=='extension' else 70)
    u,l=u[-count:],l[-2*count:]
    # Calculate the best coefficients at each frame. Allow every latent
    # coordinate to vary independently. No source, recurrence or line loss.
    H=sum(float(a)*p[:,:V] for a,p in zip(q.f,net.basis))
    D=net.D@H
    if np.any(np.asarray(q.xyz_m)!=CENTER):
        D=shift(D.astype('f').reshape(-1,39,48,48,3),np.array(q.xyz_m)-CENTER)[0].reshape(len(D),V).astype(float)
    y=v.reshape(count,V).astype(float)
    G=D@D.T
    a=np.linalg.solve(G,D@y.T)
    r=y-a.T@D
    residual=u-v
    scores=dict(volume=norm(residual)/norm(y),line=norm(l-b)/norm(b),oracle=norm(r)/norm(y),
                fraction_outside=(norm(r)/norm(residual))**2,
                gram_cond=float(np.linalg.cond(G)),amplitude=norm(u)/norm(y))
    if count==70:
        scores.update(first=norm(residual[:30])/norm(v[:30]),late=norm(residual[40:])/norm(v[40:]))
    else:
        overlap=reference(key)[0]
        scores.update(continuation_norm=norm(y)/norm(overlap))
    return scores

if __name__=='__main__':
    nets=models()
    if '--sensitivity' in sys.argv:
        names=['halfdt','refined']
        assert all((WORK/'H1'/(n+'.vol')).exists() for n in names)
        measured={k:{m:analyze(net,'H1',k) for m,net in nets.items()} for k in names}
        write('sensitivity',measured)
        print({k:d['jepa30_17'] for k,d in measured.items()})
    else:
        results={k:analyze(nets['jepa30_17'],k,'fine') for k in TEST}
        for k,r in results.items():print(k,r,flush=True)
        extra={name:analyze(net,'H1','extension') for name,net in nets.items()}
        print('extension',extra)
        write('diagnostics',dict(spatial=results,extension=extra))
