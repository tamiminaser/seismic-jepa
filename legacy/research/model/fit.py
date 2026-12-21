"""Train a linear latent residual head using aggregated squared errors."""
from pathlib import Path
import json,numpy as np
root=Path(__file__).resolve().parent
d=json.loads((root/'statistics.json').read_text())
n=d['order']
def grams(key):
    return {t:np.mean([np.array(obs[t]) for obs in d[key]],axis=0) for t in ('Z','V','U','W','A')}
tr=grams('train');va=grams('validation')
def both(a,k):
    # future displacement and 1 ms displacement difference get equal relative weight
    ids=[0,*range(1,k+1),*range(n+1,n+k+1)]
    return ((a['Z']+a['V'])/2)[np.ix_(ids,ids)]
def fit(a,ridge=1e-2):
    b=a[1:,1:]
    return np.linalg.solve(b+ridge*np.eye(len(b))*np.trace(b)/len(b),a[1:,0])
def score(a,w):
    v=np.r_[1.,-w]
    return np.sqrt(v@a@v)
results={}
for k in range(1,n+1):
    m=both(tr,k);v=both(va,k)
    w=fit(m)
    alpha=fit(tr['A'][:k+1,:k+1])
    record=dict(u=w[:k].tolist(),v=w[k:].tolist(),force=alpha.tolist(),
        train=float(score(m,w)),validation=float(score(v,w)),
        train0=float(np.sqrt(m[0,0])),validation0=float(np.sqrt(v[0,0])))
    results[str(k)]=record
    print(k,'train %',round(record['train']*100,4),'val %',round(100*record['validation'],4),'uncorrected',round(100*record['validation0'],4),'coeffs',np.round(w,3),'force',np.round(alpha,3))
(root/'heads.json').write_text(json.dumps(results,indent=2))

rows=[]
for reg in [1e-4,.01,.1]:
    w=fit(both(tr,4),reg)
    rows.append(dict(reg=reg,u=w[:4].tolist(),v=w[4:].tolist()))
(root/'penalties.json').write_text(json.dumps(rows))
