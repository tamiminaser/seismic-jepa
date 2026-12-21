"""Leave out whole training shots. Never fit on validation or test targets."""
from pathlib import Path
import json,numpy as np
root=Path(__file__).resolve().parent
S=json.loads((root/'model'/'statistics.json').read_text())
def G(rows):
    return np.mean([.5*(np.array(r['Z'])+np.array(r['V'])) for r in rows],axis=0)
def calc(g,r=1e-2):
    B=g[1:,1:]
    return np.linalg.solve(B+r*np.trace(B)/8*np.eye(8),g[1:,0])
def score(M,a):
    p=np.r_[1.,-a]
    return float(100*np.sqrt(p@M@p))
tr,va=G(S['train']),G(S['validation'])
a=calc(tr)
weights=json.loads((root/'model'/'heads.json').read_text())['4']
assert np.max(np.abs(a-np.r_[weights['u'],weights['v']]))<1.e-8
M=tr[1:,1:]
results={'condition':float(np.linalg.cond(M)),'penalty':float(1.e-2*np.trace(M)/8),
'regularized_condition':float(np.linalg.cond(M+np.eye(8)*1.e-2*np.trace(M)/8)),
'fixed_val':score(va,np.ones(8)),'learned_val':score(va,a),'drop':[],'sweep':[]}
for i in range(12):
    w=calc(G([r for r in S['train'] if r['shot']!=i]))
    results['drop'].append(dict(omitted=i,validation=score(va,w),test_on_omitted=score(G([r for r in S['train'] if r['shot']==i]),w),coefs=w.tolist()))
for l in (0,1e-6,1e-5,1e-4,1e-3,1e-2,.1):
    w=calc(tr,l)
    results['sweep'].append(dict(relative_penalty=l,validation=score(va,w),train=score(tr,w),coefficient_norm=float(np.linalg.norm(w))))
print({k:v for k,v in results.items() if k!='drop'})
print('drop:',np.percentile([v['validation'] for v in results['drop']],[0,50,100]))
(root/'sensitivity.json').write_text(json.dumps(results,indent=1))
