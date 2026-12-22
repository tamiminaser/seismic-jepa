"""Replay primary paired comparisons with families as independent clusters."""
from evaluate import ARMS,SEEDS,KEYS,OUT,HERE,metrics,check,np,json,sys
from itertools import product

def verify(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x:verify(x[k],y[k])
    elif isinstance(x,(bool,str)):assert x==y
    else:np.testing.assert_allclose(x,y,rtol=1.e-7,atol=1.e-8)

def summarize():
    check()
    rows={}
    diag={}
    with np.load(OUT/'observations.npz') as z,np.load(HERE/'bank/observations.npz') as ref:
        for k in KEYS:
            rows[k]={}
            trace=z[k+'_ref']
            np.testing.assert_array_equal(trace,ref[k+'_ref'])
            target=ref[k+'_field_e'][0]
            def row(e,line):
                np.testing.assert_allclose(e[0],target,rtol=1.e-10)
                assert e.shape==(3,70,3) and line.shape==trace.shape==(140,96)
                d=metrics(e,trace,line)
                # t <= -0.4 s, weak Ricker precursor possible.
                d['early_rms']=np.sqrt(e[1,:10].sum()/target.sum())
                d['early_reference']=np.sqrt(target[:10].sum()/target.sum())
                return d
            rows[k]['field']=row(ref[k+'_field_e'],ref[k+'_field_line'])
            for a in ARMS:
                for i in SEEDS:
                    pre=k+'_'+a+str(i)
                    rows[k][a+str(i)]=row(z[pre+'_e'],z[pre+'_line'])
            diag[k]={a:{m:metrics(z[k+'_'+a+'_'+m],None,None)['volume'] for m in ['isolated','wrong']}
                     for a in ['wave','direct','jepa']}
    def values(a,metric='volume'):
        return np.array([[rows[k][a+str(i)][metric] for i in SEEDS] for k in KEYS])
    agg={}
    for a in (*ARMS,'field'):
        agg[a]={}
        for metric in rows['F1']['field']:
            x=values(a,metric).mean(1) if a!='field' else [rows[k][a][metric] for k in KEYS]
            agg[a][metric]=np.median(x)
    def paired(a):
        g=100*(1-values('jepa')/values(a))
        shots=g.mean(1)
        fam=shots.reshape(4,2)
        boot=[np.median(fam[list(j)]) for j in product(range(4),repeat=4)]
        return dict(median=np.median(shots),shots=shots.tolist(),seeds=np.median(g,axis=0).tolist(),
                    families=fam.mean(1).tolist(),force_dc=np.median(fam,axis=0).tolist(),
                    wins=int(np.sum(shots>0)),interval=np.percentile(boot,[2.5,97.5]).tolist())
    contrasts={a:paired(a) for a in ARMS if a!='jepa'}
    passed={}
    for a,c in contrasts.items():
        if a in ('wave','direct'):
            passed[a]=bool(c['median']>=5 and min(c['seeds'])>0 and min(c['families'])>0 and
                         all(agg['jepa'][m]<=agg[a][m] for m in ('late','line')))
        else:passed[a]=bool(c['median']>0)
    return dict(rows=rows,medians=agg,contrasts=contrasts,ablations=diag,criteria=passed,passed=all(passed.values()))

if __name__=='__main__':
    s=summarize()
    path=OUT/'summary.json'
    if '--write' in sys.argv:path.write_text(json.dumps(s,indent=2,allow_nan=False)+'\n')
    verify(s,json.loads(path.read_text()))
    print('Median over shots of seed means, percent errors')
    for a,v in s['medians'].items():print(a,*[round(100*v[m],4) for m in ['volume','late','line']])
    for a,v in s['contrasts'].items():print('vs',a,round(v['median'],4),v['wins'],np.round(v['interval'],4))
    print('JEPA criteria:',s['criteria'],'Pass:',s['passed'])
