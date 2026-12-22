"""Repeated local forecast timings and independent regeneration of reference fields."""
import argparse,subprocess,platform,json,os,time
from pathlib import Path
import numpy as np
from benchmark.score import HERE, csvtext, err
from run_study import sums,sha
from geology import roster as r
from model import graph
from model.train import ref

PANEL=('B7','Y1','X05','X05i')
def run():
    exe=r.WORK/'fd'
    row=[]
    nets={a:graph.load(a,17) for a in ('jepa','direct')}
    for j,k in enumerate(PANEL):
        q=r.shot(k)
        p=r.WORK/'repeat'/k
        r.c.prepare(q,p)
        def fd():
            dt=float(subprocess.check_output([exe,'fine','repeat'],cwd=p))
            for ext in ('line','vol'):
                x=ref(k,ext)
                y=np.memmap(p/('repeat.'+ext),'<f4','r',shape=x.shape)
                diff=err(sums(x,y))
                same=sha(r.WORK/k/('fine.'+ext))==sha(p/('repeat.'+ext))
                if diff>0.01:raise ValueError(f'Changed reference {k} {ext} {diff}%')
                meta[ext+'_diff_pct']=diff
                meta[ext+'_same_bytes']=same
            meta['fd_s']=dt
        meta=dict(case=k)
        if j%2==0:fd()
        scores={}
        for rep in range(4):
            for a in (('jepa','direct') if (rep+j)%2==0 else ('direct','jepa')):
                before=time.perf_counter()
                x,y,z=graph.predict(q,nets[a])
                dt=time.perf_counter()-before
                if rep>0:meta[a+'_s'+str(rep)]=dt
                if rep==3:
                    with np.load(r.WORK/k/'scored.npz') as src:
                        for t,w in [('vol',x),('line',y)]:
                            ss=sums(ref(k,t),w)
                            np.testing.assert_allclose(ss,src[a+'_17_'+t[0]],rtol=1e-5,atol=1e-13)
                            scores[a+'_'+t]=err(ss)
                            scores[a+'_'+t+'_late']=err(ss[:,50 if t=='vol' else 100:])
                del x,y,z
        if j%2:fd()
        row.append({**meta,**scores})
        print(k,meta,flush=True)
    (HERE/'timing.csv').write_text(csvtext(row))
    (HERE/'host.json').write_text(json.dumps(dict(system=platform.system(),cpu=platform.machine(),logical=os.cpu_count(),
        python=platform.python_version(),numpy=np.__version__,threads={k:os.getenv(k) for k in
        ['VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']}),indent=2)+'\n')

def table():
    import csv
    rows=list(csv.DictReader((HERE/'timing.csv').open()))
    assert tuple(r['case'] for r in rows)==PANEL
    times=[]
    for x in rows:
        for t in ('vol','line'):assert 0<=float(x[t+'_diff_pct'])<=0.01
        a=[np.median([float(x[arm+'_s'+str(j)]) for j in range(1,4)]) for arm in ('jepa','direct')]
        times.append(a+[float(x['fd_s']),float(x['jepa_vol']),float(x['jepa_vol_late'])])
    assert np.all(np.array(times)>0)
    print('median JEPA, direct, FD (s), JEPA full / late (%)',np.round(np.median(times,axis=0),5))

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--run',action='store_true')
    if cli.parse_args().run:run()
    table()
