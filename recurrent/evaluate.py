"""Frozen test scoring and replay. No checkpoint updates."""
import hashlib
import json
import sys
import time
import numpy as np
from cases import WORK,shot,PRIMARY,OFFSET,RATIO,TEST
from model import OUT,Forecaster,drive
from validate import reference
from score import metrics,block
from arrivals import metrics as modes

SEEDS=(17,43,83)
ARMS={'jepa':[f'jepa30_{s}' for s in SEEDS],'direct':[f'direct30_{s}' for s in SEEDS],
      'dmd':['dmd30_17']}
NAMES=sum(ARMS.values(),[])
MANIFEST=OUT/'frozen.json'

def manifest():
    files=[OUT/(name+'.npz') for name in NAMES]+sorted(OUT.glob('axis*.npy'))+[OUT/'coordinates.npz']
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}

def verify():
    assert manifest()==json.loads(MANIFEST.read_text())

def models():
    verify()
    basis=None
    result={}
    for name in NAMES:
        result[name]=net=Forecaster(name,basis=basis)
        basis=net.basis
    return result

def score():
    nets=models()
    records={}
    samples={}
    for key in TEST:
        q=shot(key)
        if '--wait' in sys.argv:
            for _ in range(240):
                if (WORK/key/'fine.time').exists():break
                time.sleep(2)
        ref,line=reference(key)
        samples[key+'_ref']=line
        iy=round(q.xyz_m[1]/64)
        samples[key+'_slice']=ref[39,:,iy,:,2]
        records[key]=row={}
        for name,net in nets.items():
            tag=key+'_'+name
            pred,gather=net.predict(q)
            e=block(ref,pred)
            row[name]=modes(q,pred,ref)
            samples[tag+'_energy']=e
            samples[tag+'_line']=gather
            if name.endswith('17'):samples[tag+'_slice']=pred[39,:,iy,:,2]
            del pred
        print(time.strftime('%T'),key,*[round(100*metrics(samples[key+'_'+name+'_energy'],line,samples[key+'_'+name+'_line'])['volume'],4) for name in NAMES],flush=True)
    np.savez_compressed(OUT/'observations.npz',**samples)
    write('modes',records)

def write(name,obj):
    (OUT/(name+'.json')).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')

def summarize():
    verify()
    rows=json.loads((OUT/'modes.json').read_text())
    with np.load(OUT/'observations.npz') as z:
        for key,info in rows.items():
            for name in NAMES:
                tag=key+'_'+name
                e=z[tag+'_energy']
                np.testing.assert_array_equal(e[0],z[key+'_'+NAMES[0]+'_energy'][0])
                info[name].update(metrics(e,z[key+'_ref'],z[tag+'_line']))
    keys=list(rows['H1'][NAMES[0]])
    averaged={key:{arm:{m:np.mean([row[n][m] for n in names]) for m in keys}
                       for arm,names in ARMS.items()} for key,row in rows.items()}
    results={}
    for group,cases in [('primary',PRIMARY),('offset',OFFSET),('ratio',RATIO),('pooled',TEST)]:
        table={}
        for arm,names in ARMS.items():
            per=[averaged[key][arm] for key in cases]
            med={m:float(np.median([r[m] for r in per])) for m in keys}
            passes=[r['volume']<=.03 and r['late']<=.05 and r['line']<=.03 for r in per]
            table[arm]=dict(median=med,passed=all(passes),successes=sum(bool(v) for v in passes),
                seed_volume=[np.median([rows[key][n]['volume'] for key in cases]) for n in names])
            print(group,arm,*[round(100*med[m],5) for m in ('volume','late','line','p_error','s_error')],passes)
        results[group]=table
    return dict(groups=results,shots=averaged,rows=rows)

def check(a,b):
    if isinstance(a,dict):
        assert set(a)==set(b)
        for k in a:check(a[k],b[k])
    else:np.testing.assert_allclose(a,b,atol=1e-10,rtol=1e-7)

if __name__=='__main__':
    if '--freeze' in sys.argv:
        if MANIFEST.exists():raise FileExistsError('Use a fresh results folder for regeneration')
        write('frozen',manifest())
    else:
        if '--build' in sys.argv:score()
        x=summarize()
        if '--build' in sys.argv:write('accuracy',x)
        check(x,json.loads((OUT/'accuracy.json').read_text()))
