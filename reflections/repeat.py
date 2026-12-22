"""Recompute differential traces from each recurrent fit. No live FD run needed."""
import argparse
import numpy as np
import analyze as a
from model import graph


def replicate():
    with np.load(a.HERE/'traces.npz') as d:
        saved=dict(d)
    for seed in (17,43,83):
        traces={k:v for k,v in saved.items() if '_fd_' in k}
        for suffix in a.MEDIA.values():
            for k in a.des.KEYS:
                case=k+suffix
                q=a.shot(case)
                drv=graph.driver(q)
                for arm in ('jepa','direct'):
                    x,y,_=graph.predict(q,graph.load(arm,seed),drv)
                    prefix=f'{case}_{arm}_'
                    for z in a.DEPTHS:
                        plane=x[:,z//64-1,:,:,2]
                        traces[prefix+str(z)]=plane[:,24,24].copy()
                        traces[prefix+f'mean{z}']=plane.mean(axis=(1,2),dtype=float)
                    traces[prefix+str(a.LINE)]=y[:,48].copy()
                    del x,y
                del drv
        if seed==17:
            for name,trace in traces.items():
                np.testing.assert_allclose(trace,saved[name],rtol=1e-5,atol=1e-7)
        for row in a.rows(traces):
            if row['method']!='fd' and row['depth_m'] in (160,832,960):
                yield dict(seed=seed,**row)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write',action='store_true')
    args=parser.parse_args()
    metrics=list(replicate())
    path=a.HERE/'seeds.csv'
    if args.write:
        a.save(metrics,path)
    else:
        a.check_results(metrics,path)
    for medium in a.MEDIA:
        for model in ('jepa','direct'):
            r=[x for x in metrics if x['medium']==medium and x['depth_m']==832 and x['method']==model]
            e=np.array([x['error_pct'] for x in r])
            norm=np.array([x['amplitude_ratio'] for x in r])
            print(medium, model, 'error %', e, 'mean', e.mean(), 'norm ratios', norm)
