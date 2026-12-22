"""CPU wall times for fresh shots. The shared training factors are warm."""
import argparse
import json
import platform
import subprocess
from time import perf_counter as clock
import numpy as np
from cases_mobile import ROOT, WORK, TEST, shot
from decoder import Recurrent, Library, OUT
from freeze import verify

ARMS=['jepa','direct','dmd']
PATH=OUT/'timing.json'


def trial(lib,net,q):
    t0=clock()
    w=lib.condition([q])[:,0]
    t1=clock()
    D=lib.readout(q,w)
    t2=clock()
    u,l=net.predict(q,D)
    t3=clock()
    if u.shape!=(70,39,48,48,3) or l.shape!=(140,96) or not np.isfinite(u).all() or not np.isfinite(l).all():
        raise ValueError('invalid output')
    return dict(condition=t1-t0,readout=t2-t1,forecast=t3-t2,seconds=t3-t0)


def benchmark():
    t=clock()
    lib=Library()
    setup=clock()-t
    nets={arm:Recurrent(arm) for arm in ARMS}
    trial(lib,nets['jepa'],shot('M1'))
    runs={k:{a:[] for a in ARMS} for k in TEST}
    for r in range(3):
        for i,k in enumerate(TEST):
            for a in np.roll(ARMS,r+i):
                runs[k][a].append(trial(lib,nets[a],shot(k)))
        print('Finished latent pass',r+1,flush=True)
    for k in TEST:
        p=WORK/k
        raw=json.loads((p/'fine.json').read_text())
        rerun=subprocess.check_output([ROOT/'.runs/recurrent/uniform','fine','-'],cwd=p)
        runs[k]['fd']=[raw['seconds'],float(rerun)]
        print(k,runs[k]['fd'],flush=True)
    return dict(platform=platform.platform(),python=platform.python_version(),numpy=np.__version__,
                setup_seconds=setup,seed=17,runs=runs)


def summarize(runs):
    fd={k:float(np.median(runs[k]['fd'])) for k in TEST}
    summary=dict(fd_seconds=float(np.median(list(fd.values()))))
    for arm in ARMS:
        records={}
        for k in TEST:
            r=runs[k][arm]
            records[k]={key:float(np.median([row[key] for row in r])) for key in r[0]}
            records[k]['speedup']=fd[k]/records[k]['seconds']
        median={m:float(np.median([v[m] for v in records.values()])) for m in records['M1']}
        summary[arm]=dict(median=median,shots=records)
    bank=json.loads((OUT/'bank.json').read_text())
    summary['bank_seconds']=sum(x['seconds'] for x in bank)
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build',action='store_true')
    args=parser.parse_args()
    verify()
    if args.build:
        result=benchmark()
        result['summary']=summarize(result['runs'])
        PATH.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    data=json.loads(PATH.read_text())
    if data['summary']!=summarize(data['runs']):
        raise ValueError('Inconsistent timing summary')
    for arm in ARMS:
        print(arm,data['summary'][arm]['median'])
    print('Homogeneous FD',data['summary']['fd_seconds'])
