"""Recompute shot, subgroup, time and paired estimates from unrounded norm arrays."""
from pathlib import Path
import io, csv, json, argparse
import numpy as np
from geology.roster import ROOT, WORK, role, keys, family
from model.train import SEEDS, ARMS
from run_study import EXTRA
HERE=ROOT/'results'
NAMES=('volume','late_volume','line','late_line')
ROSTER={r['case']:r for r in csv.DictReader((ROOT/'geology/manifest.csv').open())}
TEST=[k for k in keys() if role(k)=='test']

def load(scratch=False):
    if not scratch:
        with np.load(HERE/'measurements.npz') as f:
            assert set(k.split('__')[0] for k in f)==set(keys())
            d={k:{} for k in keys()}
            for k in f:
                a,b=k.split('__')
                d[a][b]=f[k]
            return d
    d={}
    for k in keys():
        if (WORK/k/'scored.npz').exists():
            with np.load(WORK/k/'scored.npz') as f:d[k]=dict(f)
    return d

def err(v):
    s=v.sum(axis=1)
    if s[0]<=0:raise ValueError('Empty reference')
    return 100*np.sqrt(s[1]/s[0])

def record(k,x):
    assert str(x['role'])==role(k) and str(x['key'])==k and str(x['family'])==family(k)
    rows={}
    for arm in ARMS+EXTRA:
        runs=[]
        for seed in SEEDS if arm in ARMS else (17,):
            v,l=(x[f'{arm}_{seed}_{p}'] for p in 'vl')
            for w,n,p in ((v,70,'v'),(l,140,'l')):
                assert w.shape==(3,n) and np.isfinite(w).all() and w.min()>=0
                np.testing.assert_array_equal(w[0],x['jepa_17_'+p][0])
                assert np.all(np.abs(w[0]+w[2]-w[1])<=2.0000001*np.sqrt(w[0]*w[2])+1e-14)
            runs.append([err(v),err(v[:,50:]),err(l),err(l[:,100:])])
        t=float(x[arm+'_17_sec'])
        assert np.isfinite(t) and t>0
        rows[arm]=np.r_[np.mean(runs,axis=0),t]
    return rows

def csvtext(rows):
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    for row in rows:w.writerow({k:format(v,'.8g') if isinstance(v,float) else v for k,v in row.items()})
    return buf.getvalue()

def drift(d,ks,arm):
    out=[]
    for j in range(7):
        rows=[]
        for k in ks:
            rep=[]
            for s in SEEDS:
                x=d[k][f'{arm}_{s}_v']
                y=x[:,10*j:10*(j+1)]
                a,b,c=y.sum(axis=1)
                rep.append([err(y),100*a/x[0].sum(),np.sqrt(c/a),(a+c-b)/(2*np.sqrt(a*c)) if c>0 else 0])
            rows.append(np.mean(rep,0))
        e,r,g,c=np.median(rows,axis=0)
        out.append(dict(end_ms=400*j-400,vol_pct=e,ref_sq_pct=r,norm_ratio=g,cosine=c))
    return out

def gains(rows,ks,other):
    ids=np.array([ROSTER[k]['map_id'] for k in ks])
    g=np.array([100*(1-rows[k]['jepa'][:4]/rows[k][other][:4]) for k in ks])
    m=np.array([np.median(g[ids==i],0) for i in sorted(set(ids))])
    samp=np.random.default_rng(241).integers(len(m),size=(10000,len(m)))
    bounds=np.percentile(np.median(m[samp],axis=1),[2.5,97.5],axis=0)
    return [dict(against=other,metric=name,shots=len(ks),wins=int((g[:,i]>0).sum()),
                 median_pct=np.median(g[:,i]),maps=len(m),map_pct=np.median(m[:,i]),
                 low=bounds[0,i],high=bounds[1,i]) for i,name in enumerate(NAMES)]

def aggregate(d):
    rows={k:record(k,v) for k,v in d.items()}
    shots=[]; groups=[]; contrasts=[]; timeline=[]
    for k,v in rows.items():
        for arm,a in v.items():
            shots.append(dict(case=k,role=role(k),medium=ROSTER[k]['material'],family=family(k),
                       map_id=ROSTER[k]['map_id'],arm=arm,seeds=3 if arm in ARMS else 1,
                       **dict(zip(NAMES,a)),seed17_s=a[4],fd_s=float(d[k]['fd_seconds']),fd_origin=str(d[k]['origin'])))
    for kind in ('VTI','ISO','both'):
        ks=[k for k in TEST if k in d and kind in (ROSTER[k]['material'],'both')]
        if not ks:continue
        print(kind,len(ks),'test observations')
        for other in ('direct','frozen','isolated'):
            for g in gains(rows,ks,other):
                contrasts.append(dict(medium=kind,**g))
                if other=='direct' and 'line' not in g['metric']:
                    print('vs direct',g['metric'],g['wins'],'wins, shot gain / map gain / 95% range',
                          *[round(g[x],4) for x in ('median_pct','map_pct','low','high')])
        if kind=='both':continue
        for arm in ('jepa','direct','isolated'):
            timeline.extend(dict(medium=kind,arm=arm,**x) for x in drift(d,ks,arm))
        subsets={'all':ks}
        for k in ks:
            for token in ('source','family'):
                subsets.setdefault(token+' '+ROSTER[k][token],[]).append(k)
            if k[0] in 'NBYFG':subsets.setdefault('common',[]).append(k)
        for name,sub in subsets.items():
            for arm in ARMS+EXTRA:
                a=np.array([rows[k][arm] for k in sub])
                m=np.median(a,axis=0)
                if name=='all':print(arm,np.round(m,4))
                times=[float(d[k]['fd_seconds']) for k in sub if np.isfinite(d[k]['fd_seconds'])]
                groups.append(dict(medium=kind,group=name,arm=arm,n=len(sub),**dict(zip(NAMES,m)),seed17_s=m[4],
                              fd_n=len(times),fd_s=np.median(times) if times else '',q25=np.percentile(a[:,0],25),
                              q75=np.percentile(a[:,0],75),worst=a[:,0].max(),worst_case=sub[a[:,0].argmax()]))
    return dict(shots=shots,groups=groups,paired=contrasts,drift=timeline)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    opt=p.add_mutually_exclusive_group()
    opt.add_argument('--scratch',action='store_true')
    opt.add_argument('--write',action='store_true')
    args=p.parse_args()
    d=load(args.scratch)
    print(len(d),'cases, provisional' if args.scratch else 'cases, final')
    for name,rows in aggregate(d).items():
        if args.scratch:continue
        path=HERE/(name+'.csv')
        text=csvtext(rows)
        if args.write:path.write_text(text)
        elif text!=path.read_text():raise ValueError(f'Derived table mismatch {path}')
