"""Paired changes in the signed displacement. Use seed 17 throughout."""
from benchmark.score import HERE, csvtext, TEST, ROSTER
from geology import roster
from model import graph
from model.train import ref
from run_study import sums
from pathlib import Path
import argparse, time
import numpy as np
SCRATCH=roster.WORK/'differentials'
PLAN=[('lens',k+i,k+'-lens'+i) for i in ('','i') for k in ('X01','X05','X09')]
PLAN.extend(('anisotropy',k+'i',k) for k in TEST if not k.endswith('i'))
ARMS=('jepa','direct')

def field(k,arm,typ):
    shape=(70,39,48,48,3) if typ=='vol' else (140,96)
    return np.memmap(roster.WORK/k/f'{arm}.{typ}','<f4','r',shape=shape)

def change(a,b,z=None):
    if z is not None:a,b=a[:,:z],b[:,:z]
    return b.astype(float)-a

def emit(kind,k,p):
    z=roster.shot(k).xyz_m[2]//64 if kind=='lens' else None
    q,r=roster.shot(k),roster.shot(p)
    np.testing.assert_array_equal(q.f,r.f)
    np.testing.assert_array_equal(q.M,r.M)
    assert q.hz==r.hz and q.xyz_m==r.xyz_m
    if kind=='lens':
        diff=np.where(q.ids!=r.ids)[0]
        assert len(diff)>0 and 32*diff.min()>q.xyz_m[2]
        np.testing.assert_array_equal(q.table,r.table)
    else:
        np.testing.assert_array_equal(q.ids,r.ids)
        np.testing.assert_array_equal(q.table[:,:3],r.table[:,:3])
    fd=[change(ref(k,'vol'),ref(p,'vol'),z),change(ref(k,'line'),ref(p,'line'))]
    out={}
    for arm in ARMS+(('isolated','mute') if kind=='lens' else ()):
        if kind=='lens':
            pairs=[(field(k,arm,t),field(p,arm,t)) for t in ('vol','line')]
        else:
            m=graph.load(arm,17)
            pairs=list(zip(graph.predict(q,m)[:2],graph.predict(r,m)[:2]))
        for i,(a,b) in enumerate(pairs):
            pred=change(a,b,z if i==0 else None)
            out[arm+('_v' if i==0 else '_l')]=sums(fd[i],pred)
    np.savez(SCRATCH/(kind+'_'+k+'.npz'),**out)

def measure():
    result=[]
    with np.load(HERE/'contrast.npz') as data:
        for kind,k,p in PLAN:
            for typ in 'vl':
                for arm in ARMS+(('isolated','mute') if kind=='lens' else ()):
                    v=data[f'{kind}_{k}__{arm}_{typ}']
                    assert v.shape==(3,70 if typ=='v' else 140) and np.isfinite(v).all()
                    a,b,c=v.sum(1)
                    assert a>0
                    if arm in ('mute','isolated'):assert c==0
                    result.append(dict(change=kind,before=k,after=p,arm=arm,
                        product='line' if typ=='l' else 'upper' if kind=='lens' else 'volume',
                        err_pct=100*np.sqrt(b/a),ratio=np.sqrt(c/a),
                        cosine=(a+c-b)/(2*np.sqrt(a*c)) if c else '',fd_norm=np.sqrt(a)))
    for kind,typ in [('lens','upper'),('lens','line'),('anisotropy','volume'),('anisotropy','line')]:
        for arm in ARMS:
            vals=[(r['err_pct'],r['ratio'],r['cosine']) for r in result if (r['change'],r['product'],r['arm'])==(kind,typ,arm)]
            print(kind,typ,arm,len(vals),np.round(np.median(vals,axis=0),5))
    return csvtext(result)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--extract',action='store_true')
    ap.add_argument('--wait',type=int,default=0)
    ap.add_argument('--resume',action='store_true')
    a=ap.parse_args()
    if a.extract:
        SCRATCH.mkdir(exist_ok=True)
        out={};todo=list(PLAN);stop=time.time()+a.wait
        while todo:
            for spec in list(todo):
                kind,k,p=spec
                if not all((roster.WORK/key/'scored.npz').exists() for key in (k,p)):continue
                path=SCRATCH/f'{kind}_{k}.npz'
                if not (a.resume and path.exists()):emit(*spec)
                with np.load(path) as f:
                    for key in f:out[f'{kind}_{k}__{key}']=f[key]
                todo.remove(spec)
                print(kind,k,p,len(todo),'left',flush=True)
            if not todo:break
            if time.time()>stop:raise SystemExit('Missing inputs '+str(todo))
            time.sleep(5)
        np.savez_compressed(HERE/'contrast.npz',**out)
        (HERE/'contrast.csv').write_text(measure())
    else:
        assert measure()==(HERE/'contrast.csv').read_text()
