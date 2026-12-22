"""Score from rest or replay relative errors from signed residual energies."""
import argparse
from itertools import product
import json
import numpy as np
from cases_new import TEST, shot
from blocks import OUT,pack,unpack
from graph import ARMS, SEEDS
from propagate import Forecaster, load
from previous import energy, relative, load_fd, WINDOWS, validate
from lock import verify

EVIDENCE=OUT/'observations.npz'
RESULTS=OUT/'accuracy.json'
SNAP=89  # +2.80 seconds
def build():
    f=Forecaster()
    archive={}
    nets={(arm,s):load(arm,s) for arm in ARMS for s in SEEDS}
    for key in TEST:
        q=shot(key)
        initial=f.initialize(q)
        v=load_fd(key,'vol')
        b=load_fd(key,'line')
        archive[key+'_reference']=b
        archive[key+'_section']=v[SNAP,:,24,:,2].copy()
        # Retrospective, four-frame reconstruction only. No predictive use.
        u=unpack((pack(v[80:])@f.basis)@f.basis.T)
        archive[key+'_codec']=energy(v[80:],u)
        for (arm,seed),model in nets.items():
            tag=f'{key}_{arm}_{seed}'
            u,line=f.predict(initial,model,n=100)
            archive[tag+'_vol']=energy(v,u)
            archive[tag+'_line']=energy(b,line)
            archive[tag+'_section']=u[SNAP,:,24,:,2].copy()
            archive[tag+'_gather']=line
            del u,line
        print('Scored',key,flush=True)
    np.savez_compressed(EVIDENCE,**archive)

def group(data,arm,start,stop):
    rows,shots,passes={},{},{}
    for k in TEST:
        row=rows[k]={}
        for seed in SEEDS:
            tag=f'{k}_{arm}_{seed}'
            v=data[tag+'_vol']
            l=data[tag+'_line']
            r=dict(volume=relative(v,start,stop),line=relative(l,2*start,2*stop))
            if stop==70:
                r['late']=relative(v,40,stop)
                r['line_late']=relative(l,80,2*stop)
            row[str(seed)]=r
        a=shots[k]={m:float(np.mean([v[m] for v in row.values()])) for m in r}
        passes[k]=int(a['volume']<=.03 and a.get('late',0)<=.05 and a['line']<=.03)
    med={m:float(np.median([x[m] for x in shots.values()])) for m in a}
    return dict(median=med,shots=shots,rows=rows,passes=passes)

def compare(a,b,m):
    gains={k:float(1-a['shots'][k][m]/b['shots'][k][m]) for k in TEST}
    per_seed={s:float(np.median([1-a['rows'][k][str(s)][m]/b['rows'][k][str(s)][m] for k in TEST])) for s in SEEDS}
    # Enumerate all ordered six-shot bootstrap samples. Seeds stay grouped.
    g=np.array(list(gains.values()))
    resampled=g[np.indices((6,)*6).reshape(6,-1)]
    interval=np.percentile(np.median(resampled,axis=0),[2.5,97.5])
    return dict(shots=gains,median=float(np.median(g)),wins=int(sum(g>0)),
                seed_medians={str(k):v for k,v in per_seed.items()},bootstrap=interval.tolist())

def replay():
    with np.load(EVIDENCE) as z:
        data=dict(z)
    with np.load(OUT/'previous.npz') as old:
        for k in TEST:
            for a,s in product(ARMS,SEEDS):
                tag=f'{k}_{a}_{s}'
                for suffix,n in [('vol',100),('line',200)]:
                    e=data[tag+'_'+suffix]
                    if e.shape!=(3,n) or not np.isfinite(e).all() or np.any(e<0):
                        raise ValueError(tag)
                    np.testing.assert_allclose(e[0],old[k+'_jepa_17_'+suffix][0],rtol=1.e-10)
                np.testing.assert_allclose(energy(data[k+'_reference'],data[tag+'_gather']),
                                           data[tag+'_line'],rtol=1.e-10)
    result={name:{arm:group(data,arm,i,j) for arm in ARMS} for name,(i,j) in WINDOWS.items()}
    paired=result['paired']={}
    for window in ['tail','after26','full']:
        table=result[window]
        paired[window]={a:{m:compare(table['jepa'],table[a],m) for m in ('volume','line')}
                        for a in ARMS[1:]}
    result['codec']={k:relative(data[k+'_codec'],0,20) for k in TEST}
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build',action='store_true')
    args=p.parse_args()
    verify()
    if args.build:build()
    data=replay()
    if args.build:RESULTS.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    validate(data,json.loads(RESULTS.read_text()))
    for a in ARMS:
        print(a,'median % base / full / extension / tail / after 2.6 (volume,line)')
        print(*[[round(data[w][a]['median'][m]*100,3) for m in ['volume','line']] for w in WINDOWS])
    for a,r in data['paired']['tail'].items():
        print(a,'paired gains %',*[round(r[m]['median']*100,3) for m in ('volume','line')],
              'wins',r['volume']['wins'],r['line']['wins'])
