"""Forecast from rest, then compare with FD. Replay saved sufficient statistics by default."""
import argparse
from dataclasses import replace
import json
import numpy as np

from cases_mobile import TEST, EXTENDED, WORK, CENTER, shot
from baseline import SPATIAL, OUT, SEEDS, extension_energy, check
from score import block, metrics
import arrivals
from decoder import Library, Recurrent
from freeze import verify

MODELS={'jepa':SEEDS, 'direct':SEEDS, 'dmd':(17,)}
PERTURB=('fixed_site','fixed_ratio')
OBS=OUT/'observations.npz'
SCORES=OUT/'accuracy.json'


def view(p,stem,n):
    vol=np.memmap(p/(stem+'.vol'),'<f4','r',shape=(n,*SPATIAL))
    line=np.fromfile(p/(stem+'.line'),'<f4').reshape(2*n,96)
    return vol,line


def build():
    lib=Library()
    nets={(a,s):Recurrent(a,seed=s) for a,seeds in MODELS.items() for s in seeds}
    data={}
    for k in TEST:
        q=shot(k)
        p=WORK/k
        ref,l=view(p,'fine',70)
        data[k+'_ref']=l
        data[k+'_slice']=ref[39,:,24,:,2].copy()
        if k in EXTENDED:
            extra,el=view(p,'extension',30)
            data[k+'_after']=el
        D=lib.readout(q,lib.condition([q])[:,0])
        for (arm,seed),net in nets.items():
            u,b=net.predict(q,D)
            tag=f'{k}_{arm}_{seed}'
            data[tag+'_e']=block(ref,u)
            data[tag+'_l']=b
            data[tag+'_slice']=u[39,:,24,:,2].copy()
            data[tag+'_modes']=json.dumps(arrivals.metrics(q,u,ref),allow_nan=False)
            if k in EXTENDED:
                v,b=net.predict(q,D,n=100)
                data[tag+'_tail']=extension_energy(extra,v[70:])
                data[tag+'_after']=b[140:].copy()
                del v
            del u
        table=q.table.copy()
        table[:,0]=table[:,1]*(3050./1700)
        for alt,modified in zip(PERTURB,[replace(q,xyz_m=CENTER),replace(q,table=table)]):
            d=lib.readout(modified,lib.condition([modified])[:,0])
            for s in SEEDS:
                u,b=nets['jepa',s].predict(q,d)
                tag=f'{k}_{alt}_{s}'
                data[tag+'_e']=block(ref,u)
                data[tag+'_l']=b
                del u
            del d
        print('Scored',k,flush=True)
    np.savez_compressed(OBS,**data)


def average(rows,fun=np.mean):
    return {key:float(fun([row[key] for row in rows.values()])) for key in next(iter(rows.values()))}


def group(z,arm,seeds,n):
    shots,raw={},{}
    for k in TEST if n==70 else EXTENDED:
        row=raw[k]={}
        for s in seeds:
            tag=f'{k}_{arm}_{s}'
            suffix='_e' if n==70 else '_tail'
            e=z[tag+suffix][:,-n:]
            np.testing.assert_array_equal(e[0],z[k+'_jepa_17'+suffix][0,-n:])
            if not (e.shape==(3,n,3) and np.isfinite(e).all() and np.all(e>=0)):
                raise ValueError(tag)
            if n==70:
                r=metrics(e,z[k+'_ref'],z[tag+'_l'])
                if arm in MODELS:
                    r.update(json.loads(str(z[tag+'_modes'])))
            else:
                l=z[k+'_after'][-2*n:].astype(float)
                r=dict(volume=np.sqrt(e[2].sum()/e[0].sum()),
                       line=np.linalg.norm(z[tag+'_after'][-2*n:]-l)/np.linalg.norm(l))
            row[str(s)]=r
        shots[k]=average(row)
    passes={k:int(v['volume']<=.03 and v.get('late',0)<=.05 and v['line']<=.03) for k,v in shots.items()}
    return dict(median=average(shots,np.median),passes=passes,shots=shots,rows=raw)


def replay():
    result={}
    with np.load(OBS,allow_pickle=False) as z,np.load(OUT/'legacy.npz',allow_pickle=False) as old:
        for k in TEST:
            np.testing.assert_array_equal(z[k+'_ref'],old[k+'_ref'])
            np.testing.assert_array_equal(z[k+'_jepa_17_e'][0],old[k+'_17_energy'][0])
            if k in EXTENDED:
                np.testing.assert_array_equal(z[k+'_after'],old[k+'_extension_ref'])
                np.testing.assert_array_equal(z[k+'_jepa_17_tail'][0],old[k+'_extension_17_energy'][0])
        for name,n in [('base',70),('extension',30),('tail',20)]:
            result[name]={a:group(z,a,seeds,n) for a,seeds in MODELS.items()}
        result['sensitivity']={a:group(z,a,SEEDS,70) for a in PERTURB}
    paired=result['paired']={}
    base=result['base']
    for control in ('direct','dmd'):
        def gain(k):
            return 1-base['jepa']['shots'][k]['volume']/base[control]['shots'][k]['volume']
        g={k:gain(k) for k in TEST}
        raw=[1-base['jepa']['rows'][k][str(s)]['volume']/
             base[control]['rows'][k][str(s if control=='direct' else 17)]['volume']
             for s in SEEDS for k in TEST]
        paired[control]=dict(shots=g,median=float(np.median(list(g.values()))),
                             shot_wins=sum(v>0 for v in g.values()),seed_shot_wins=int(sum(v>0 for v in raw)))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build',action='store_true',help='Forecast again and replace the saved observations and scores')
    args=parser.parse_args()
    verify()
    if args.build:
        build()
    scores=replay()
    if args.build:
        SCORES.write_text(json.dumps(scores,indent=2,allow_nan=False)+'\n')
    check(scores,json.loads(SCORES.read_text()))
    for section in ['base','sensitivity','extension','tail']:
        for arm,group_result in scores[section].items():
            v=group_result['median']
            print(section,arm,'median %',*[round(v[k]*100,4) for k in ('volume','late','line') if k in v],
                  'passed',sum(group_result['passes'].values()))
    print('Relative gains for JEPA',scores['paired'])
