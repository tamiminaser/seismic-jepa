"""Run fitted models on signed fields and save norm arrays for the compact replay."""
import time, argparse, json, hashlib
import numpy as np
from geology import roster
from model import graph
from model.train import ref, ARMS, SEEDS
from pathlib import Path

WORK=roster.WORK
OUT=roster.ROOT/'results'
EXTRA=('mute','local-rock')

def sums(a,b):
    x=a.reshape(len(a),-1);y=b.reshape(len(b),-1)
    out=np.zeros((3,len(x)),float)
    for i in range(0,len(x),10):
        j=i+10
        u=x[i:j].astype(float);v=y[i:j].astype(float)
        for n,w in enumerate((u,v-u,v)):
            out[n,i:j]=np.einsum('ij,ij->i',w,w)
    if not np.isfinite(out).all():raise FloatingPointError('Non-finite field')
    return out

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def evaluate(k,models):
    q=roster.shot(k)
    p=WORK/k
    meta=json.loads((p/'complete.json').read_text())
    assert (p/'rock.bin').read_bytes()==q.ids.tobytes()
    np.testing.assert_allclose(np.loadtxt(p/'case.txt',skiprows=1),q.table,rtol=1e-12)
    np.testing.assert_allclose(np.loadtxt(p/'force.txt').reshape(-1),np.r_[q.f,q.M.ravel()],atol=1.e-12)
    first=(p/'case.txt').read_text().splitlines()[0].split()
    assert tuple(32*int(x) for x in first[1:4])==q.xyz_m and float(first[4])==q.hz
    info=dict(key=k,role=roster.role(k),family=roster.family(k),seed=17,
              fd_seconds=meta['seconds'] or np.nan,origin=meta['origin'])
    obs=dict(**info,vol_hash=sha(p/'fine.vol'),line_hash=sha(p/'fine.line'),input_hash=meta['input'])
    a=ref(k,'vol');b=ref(k,'line')
    for seed in SEEDS:
        for arm in ARMS+(EXTRA if seed==17 else ()):
            mod=models[('jepa' if arm in EXTRA else arm,seed)]
            # Full per-query runtime for every seed-17 path. Share forcing only for untimed runs.
            start=time.perf_counter()
            if seed==17:drv=graph.driver(q)
            x,y,z=graph.predict(q,mod,drv,arm if arm in EXTRA else None)
            dt=time.perf_counter()-start
            tag=f'{arm}_{seed}'
            v=sums(a,x);l=sums(b,y)
            obs[tag+'_v']=v;obs[tag+'_l']=l
            if seed==17:
                obs[tag+'_sec']=dt
                if k.startswith('P'):
                    x.tofile(p/(arm+'.vol'));y.tofile(p/(arm+'.line'))
                if arm in ('jepa','direct','mute','isolated'):
                    if k[:3] in ('X01','X05','X09') and 'aux' not in k:
                        y.tofile(p/(arm+'.line'))
                        x.tofile(p/(arm+'.vol'))
                if arm=='jepa':
                    ui=dict(**info,xyz_m=q.xyz_m,hz=q.hz,f=q.f,M=q.M,ids=q.ids,materials=q.table,
                            section=np.stack([a[:,:,24,:,2],x[:,:,24,:,2]]),line=np.stack([b,y]),
                            vol_ss=v[:2],line_ss=l[:2],seconds=dt,
                            latent=np.sqrt(np.mean(z*z,axis=2)).reshape(70,10,12,12))
                    np.savez_compressed(p/'preview.npz',**ui)
                    (p/'preview.npz').replace(p/'ui.npz')
            del x,y,z
    np.savez(p/'parts.npz',**obs)
    (p/'parts.npz').replace(p/'scored.npz')
    v=obs['jepa_17_v']
    print(time.strftime('%T'),k,'full,late %',*(round(100*np.sqrt(w[1].sum()/w[0].sum()),3) for w in (v,v[:,50:])),flush=True)

def collect():
    allscores={}
    for k in roster.keys():
        with np.load(WORK/k/'scored.npz') as d:
            for key in d:allscores[k+'__'+key]=d[key]
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/'measurements.npz',**allscores)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases',nargs='+')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--wait',type=int,default=0,help='Seconds to await outstanding simulations')
    parser.add_argument('--collect',action='store_true')
    args=parser.parse_args()
    models={(a,s):graph.load(a,s) for a in ARMS for s in SEEDS}
    stop=time.time()+args.wait
    todo=list(dict.fromkeys(args.cases or ['P1','P2','P1i','P2i','X05','X05-lens','B1','G1','F1',*roster.keys()]))
    while todo:
        done=[]
        for k in todo:
            if args.resume and (WORK/k/'scored.npz').exists():done.append(k);continue
            if not (WORK/k/'complete.json').exists():continue
            evaluate(k,models)
            done.append(k)
        todo=[k for k in todo if k not in done]
        if not todo:break
        if time.time()>=stop:raise SystemExit('Outstanding FD references '+', '.join(todo))
        if not done:time.sleep(4)
    if args.collect:collect()
