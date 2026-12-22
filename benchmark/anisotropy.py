"""Secondary matched diagnostic on the signed change VTI minus layered isotropic."""
from benchmark.score import TEST,HERE,ROSTER,csvtext,err
from model.train import SEEDS,ref
from model import graph
from geology import roster
from run_study import sums
import numpy as np
from pathlib import Path
import argparse

PAIRS=[k for k in TEST if not k.endswith('i')]
ARMS=('jepa','direct','frozen')
def compute(k):
    q=roster.shot(k)
    i=roster.shot(k+'i')
    drv=graph.driver(q),graph.driver(i)
    fd=[ref(k,t).astype(float)-ref(k+'i',t) for t in ['vol','line']]
    rec={}
    # Retain the independently evaluated seed 17 from the paired intervention.
    with np.load(roster.WORK/'differentials'/('anisotropy_'+k+'i.npz')) as a:
        for arm in ARMS[:2]:
            for p in 'vl':rec[f'{arm}_17_{p}']=a[f'{arm}_{p}']
    for seed in SEEDS:
        for arm in ARMS:
            if arm!='frozen' and seed==17:continue
            mod=graph.load(arm,seed)
            a=graph.predict(q,mod,drv[0])[:2]
            b=graph.predict(i,mod,drv[1])[:2]
            for j,p in enumerate('vl'):
                rec[f'{arm}_{seed}_{p}']=sums(fd[j],a[j].astype(float)-b[j])
            del a,b
    return rec

def summarize():
    rows=[]; stats=[]
    with np.load(HERE/'anisotropy.npz') as f:
        for k in PAIRS:
            for arm in ARMS:
                for seed in SEEDS:
                    item=dict(case=k,map_id=ROSTER[k]['map_id'],arm=arm,seed=seed)
                    for p,product in zip('vl',['volume','line']):
                        a=f[f'{k}__{arm}_{seed}_{p}']
                        np.testing.assert_allclose(a[0],f[f'{k}__jepa_17_{p}'][0],rtol=1e-12)
                        assert np.isfinite(a).all()
                        for label,w in [(product,a),('late_'+product,a[:,50 if p=='v' else 100:])]:
                            energy,loss,power=w.sum(1)
                            item[label+'_ratio']=np.sqrt(power/energy)
                            item[label+'_cosine']=(energy+power-loss)/np.sqrt(4*energy*power)
                        item[product]=err(a)
                        item['late_'+product]=err(a[:,50 if p=='v' else 100:])
                    rows.append(item)
    maps=np.array([ROSTER[k]['map_id'] for k in PAIRS])
    for metric in ('volume','late_volume','line','late_line'):
        scores={arm:np.array([np.mean([r[metric] for r in rows if r['case']==k and r['arm']==arm])
                              for k in PAIRS]) for arm in ARMS}
        for other in ARMS[1:]:
            gain=100*(1-scores['jepa']/scores[other])
            mg=np.array([np.median(gain[maps==i]) for i in sorted(set(maps))])
            bs=np.random.default_rng(241).choice(mg,size=(10000,len(mg)))
            lo,hi=np.percentile(np.median(bs,axis=1),[2.5,97.5])
            stats.append(dict(metric=metric,against=other,jepa=np.median(scores['jepa']),
                         comparator=np.median(scores[other]),wins=int(sum(gain>0)),
                         gain_pct=np.median(gain),map_pct=np.median(mg),low=lo,high=hi))
    return {'anisotropy':csvtext(rows),'effects':csvtext(stats)}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--extract',action='store_true')
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    if args.extract:
        out={}
        for k in PAIRS:
            path=roster.WORK/k/'additional.npz'
            if not (args.resume and path.exists()):np.savez(path,**compute(k))
            with np.load(path) as a:
                for key in a:out[k+'__'+key]=a[key]
            print(k,flush=True)
        np.savez_compressed(HERE/'anisotropy.npz',**out)
    for key,txt in summarize().items():
        path=HERE/(key+'.csv')
        if args.extract:path.write_text(txt)
        else:assert path.read_text()==txt
        if key=='effects':print(txt)
