"""Replay the paired pilot from archived norms, observations and line gathers."""
from evaluate import OUT, SHOTS, VALID, LENSES, np, json, metrics
from itertools import product
import sys
HERE=OUT.parent

def compare(x,y):
    if isinstance(y,dict):
        assert x.keys()==y.keys()
        for k in y:compare(x[k],y[k])
    elif isinstance(y,(bool,str)):
        assert x==y
    else:
        np.testing.assert_allclose(x,y,rtol=1.e-8,atol=1.e-9)

def study():
    data=json.loads((HERE/'bank/controls.json').read_text())
    emp=json.loads((HERE/'empirical/scores.json').read_text())
    model=json.loads((OUT/'frozen.json').read_text())
    lens={}
    with np.load(OUT/'observations.npz') as new,np.load(HERE/'bank/observations.npz') as base:
        for k in SHOTS+VALID:
            ref=new[k+'_ref']
            if k in SHOTS:
                np.testing.assert_array_equal(ref,base[k+'_ref'])
                data[k].update(emp['rows'][k])
            else:data[k]={}
            for m in model:
                pre=k+'_'+m
                e=new[pre+'_e']
                if k in SHOTS:np.testing.assert_allclose(e[0],base[k+'_fixed_e'][0],rtol=1.e-10)
                data[k][m]=metrics(e,ref,new[pre+'_line'])
        for k in LENSES:
            def response(name):
                return new[k+'-lens_'+name].astype(float)-new[k+'_'+name].astype(float)
            truth=response('ref')
            lens[k]={'signal':np.linalg.norm(truth)/np.linalg.norm(new[k+'_ref'].astype(float))}
            for m in ['B','D']:
                pred=response(m+'_line')
                lens[k][m]=dict(error=np.linalg.norm(pred-truth)/np.linalg.norm(truth),
                                correlation=np.vdot(pred,truth)/np.linalg.norm(pred)/np.linalg.norm(truth),
                                ratio=np.linalg.norm(pred)/np.linalg.norm(truth))
    med={m:{c:np.median([data[k][m][c] for k in SHOTS]) for c in r} for m,r in data['W1'].items()}
    def contrast(m,baseline):
        change=np.array([100*(1-data[k][m]['volume']/data[k][baseline]['volume']) for k in SHOTS])
        pairs=change.reshape(3,2)
        boot=[np.median(pairs[list(indices)]) for indices in product(range(3),repeat=3)]
        return dict(median=np.median(change),by_shot=change.tolist(),wins=int(sum(change>0)),
                    family=np.median(pairs,axis=1).tolist(),interval=np.percentile(boot,[2.5,97.5]).tolist())
    tests={m+'_vs_'+b:contrast(m,b) for m,b in [('D','B'),('C','A'),('D','direct'),('D','random'),
            ('D','pod'),('B','A'),('A','initial'),('D','initial'),('D','fixed'),('D','field'),
            ('D','structured_initial'),('r2','r1')]+[('D'+str(i),'B') for i in range(1,4)]}
    primary=tests['D_vs_B']
    decision=dict(effect=bool(primary['median']>=5),families=min(primary['family'])>0,
                  seeds=bool(min(tests['D'+str(i)+'_vs_B']['median'] for i in range(1,4))>0),
                  late=bool(med['D']['late']<=med['B']['late']),line=bool(med['D']['line']<=med['B']['line']))
    return dict(rows=data,medians=med,contrasts=tests,decision=decision,passed=all(decision.values()),lens=lens)

if __name__=='__main__':
    s=study()
    path=OUT/'summary.json'
    if '--write' in sys.argv:path.write_text(json.dumps(s,indent=2,allow_nan=False)+'\n')
    compare(s,json.loads(path.read_text()))
    for k,r in s['medians'].items():
        print(f"{k:19s}",*[f"{100*r[j]:9.5f}" if j in r else '         ' for j in ['volume','late','line']])
    print('D vs B, paired % reduction',s['contrasts']['D_vs_B'])
    print('Decision:',s['decision'],'Pass:',s['passed'])
