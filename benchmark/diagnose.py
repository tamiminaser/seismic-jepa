"""Separate reconstruction from the incremental cost of running open loop.
Both diagnostic paths use the reference at inference and cannot serve as forecasts.
"""
import argparse,time
import numpy as np
from benchmark.score import TEST,HERE,csvtext,err,ROSTER
from model import graph as g
from model.train import ref
from geology import roster
from run_study import sums

def step(q,model,z):
    code=np.zeros_like(z)
    drv=g.driver(q)
    h=np.zeros((g.N+1,g.WIDTH),'f')
    last=h[:g.N].copy()
    a,b=g.gates(g.rock(q))
    for t in range(len(z)):
        msg=g.messages(h,g.LINK,model['enc'])
        x=g.features(h[:g.N],last,msg,drv[t],a,b)
        code[t]=x@model['transition']
        last=h[:g.N].copy()
        h[:g.N]=z[t]/model['scale']
    return code*model['scale']

def test(k,model):
    a=ref(k,'vol')
    b=ref(k,'line')
    z=g.pack(a)@model['basis']
    data={}
    for method,u in [('projection',z),('one_step',step(roster.shot(k),model,z))]:
        data[method+'_v']=sums(a,g.unpack(u@model['basis'].T))
        data[method+'_l']=sums(b,g.read_line(u,model['line']))
    with np.load(roster.WORK/k/'scored.npz') as src:
        for p in 'vl':
            data['rollout_'+p]=src['jepa_17_'+p]
            np.testing.assert_array_equal(data['projection_'+p][0],data['rollout_'+p][0])
            np.testing.assert_allclose(data['one_step_'+p][:,0],data['rollout_'+p][:,0],rtol=1e-5)
    return data

def summarize():
    rows=[]
    with np.load(HERE/'diagnostic.npz') as src:
        for k in TEST:
            for m in ('projection','one_step','rollout'):
                v,l=(src[k+'__'+m+'_'+p] for p in 'vl')
                rows.append(dict(case=k,medium=ROSTER[k]['material'],path=m,volume=err(v),
                             late_volume=err(v[:,50:]),line=err(l),late_line=err(l[:,100:])))
    for group in ('VTI','ISO'):
        for m in ('projection','one_step','rollout'):
            print(group,m,np.round(np.median([list(r.values())[3:] for r in rows if r['medium']==group and r['path']==m],0),4))
    return csvtext(rows)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--extract',action='store_true')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--wait',type=int,default=0)
    a=p.parse_args()
    if a.extract:
        model=g.load()
        todo=list(TEST);out={};stop=time.time()+a.wait
        while todo:
            for k in list(todo):
                path=roster.WORK/k/'diagnostic.npz'
                if not (path.parent/'scored.npz').exists():continue
                if not (a.resume and path.exists()):np.savez(path,**test(k,model))
                with np.load(path) as f:
                    for key in f:out[k+'__'+key]=f[key]
                todo.remove(k)
                print(k,len(todo),'left',flush=True)
            if not todo:break
            if time.time()>stop:raise SystemExit('Missing results '+str(todo))
            time.sleep(5)
        np.savez_compressed(HERE/'diagnostic.npz',**out)
        (HERE/'diagnostic.csv').write_text(summarize())
    else:
        assert (HERE/'diagnostic.csv').read_text()==summarize()
