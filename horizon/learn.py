"""Fit the matched long-horizon models. All fits use B00-B51 exclusively."""
import argparse
import json
import time
from dynamics import *
from fit import moments,stabilize,training_set
from trajectory import optimize,FutureHead

def learn(arms=ARMS,seeds=SEEDS):
    OUT.mkdir(exist_ok=True,parents=True)
    x=training_set(WIDTH)
    for seed in seeds:
        for family,lagged in [('jepa',True),('direct',True),('fixed',True),('jepa',False)]:
            group=[a for a in arms if BASE[a]==family and (a!='short')==lagged]
            if not group:continue
            tic=time.perf_counter()
            lags=LAGS if lagged else []
            enc=load(family,seed).encoders
            G=moments(x,enc,seed,lags,ridge=.0025,limit=120000)
            start,factors=stabilize(enc,G,lags,seed,penalty=.024)
            del G
            init=time.perf_counter()-tic
            for arm in group:
                tic=time.perf_counter()
                if arm=='onestep':
                    net,log,head=start,[],None
                else:
                    net,log,head=optimize(start,factors,x,seed,beta=0 if arm in ('noenergy','plain') else .3,mode=arm)
                trained=time.perf_counter()-tic
                tag=f'{arm}_{seed}'
                net.save(OUT/(tag+'.npz'))
                stats=dict(init_s=init,rollout_s=trained,objective=log)
                if head is not None:
                    stats['teacher_shift']=float(np.linalg.norm(head.teacher-FutureHead(seed).teacher))
                    stats['min_singular']=float(np.linalg.svd(head.teacher,compute_uv=False).min())
                (OUT/(tag+'.json')).write_text(json.dumps(stats,indent=1,allow_nan=False)+'\n')
                print(time.strftime('%T'),tag,round(init,2),round(trained,2),flush=True)
            del factors

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=SEEDS)
    p.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    args=p.parse_args()
    learn(args.arms,args.seeds)
