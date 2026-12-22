"""Audit true-history forecasts and how well the four training-only jumps transfer."""
import argparse
import json
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from cases_multi import TEST,shot
from paths_e import OUT,ROOT,LEADS,SEEDS,WIDTH,N,model,previous
from jumps import Jumps,CHANNELS,RIDGE
from dynamics import pack,DIM,resample
from prior import load_fd,energy,relative,validate
from fit import training_set
from lock_e import verify

BFILE=OUT/'deletion.npz'
AFILE=OUT/'diagnostic.npz'
REPORT=OUT/'diagnostic.json'
MODELS=('jepa','free','state','direct','previous')


def fit_audit(x,jumps):
    """Leave a whole source out of the direct fit using partitioned ridge residuals.

    The 1C patch basis is shared. Deletion applies to the jump regression only.
    Validate one deleted block by explicitly fitting to the other 51 shots.
    """
    A=jumps.project(x[:,7:15]).reshape(416,-1).astype(float)
    s=np.linalg.norm(A,axis=1,keepdims=True)
    A/=s
    gram=A@A.T
    gram.flat[::417]+=RIDGE
    inv=cho_solve(cho_factor(gram),np.eye(len(A)))
    norms,inside,outside=[],[],[]
    for i,h in enumerate(LEADS):
        y=jumps.project(x[:,7+h:15+h]).reshape(416,-1).astype(float)/s
        coefs=inv@y
        errors=np.empty_like(y)
        for start in range(0,416,8):
            g=slice(start,start+8)
            errors[g]=np.linalg.solve(inv[g,g],coefs[g])
        if i==0:
            weights=cho_solve(cho_factor(gram[8:,8:]),gram[8:,:8])
            np.testing.assert_allclose(errors[:8],y[:8]-weights.T@y[8:],rtol=1.e-8,atol=1.e-10)
        def squared(u):
            a=(u*s).reshape(52,-1)
            return np.einsum('ij,ij->i',a,a)
        norms.append(squared(y))
        inside.append(squared(RIDGE*coefs))
        outside.append(squared(errors))
    np.savez_compressed(BFILE,ref=norms,fit=inside,deleted=outside)


def decode(tokens,basis):
    y=np.stack(tokens)@basis[DIM//2:].T.copy()
    return y.reshape(-1,8,8,8,2,5,6,6,3).transpose(0,4,1,5,2,6,3,7,8).reshape(-1,40,48,48,3)[:,:39]


def follow(net,tokens,start,r,steps):
    history=[tokens[j] for j in range(start-2*net.depth,start+1,2)]
    for _ in range(steps):
        history.append(net.step(history,r))
    return history[net.depth+1:]


def diagnose(jumps):
    basis=np.load(ROOT/'exchange/results/basis.npy')
    nets={(a,s):previous('jepa',s) if a=='previous' else model(a,s)
          for a in MODELS for s in SEEDS}
    data={}
    projections={}
    for seed in SEEDS:
        with np.load(OUT/f'jepa_{seed}_heads.npz') as z:
            projections[seed]=(z['online'],z['teacher'])
    for k in TEST:
        vp,vs=shot(k).table[0,:2]
        c=vs/1700
        r=(vp/c-3050)/250
        v=load_fd(k,'vol')
        t=(np.arange(92)-19)/c+19
        canonical=(resample(np.eye(100),t).astype('f')@v.reshape(100,-1)).reshape(-1,39,48,48,3)
        tokens={i:pack(canonical[i-4:i])[0]@basis for i in range(36,93,2)}
        # B token j covers frames 32+2j through 35+2j. Match exactly those times.
        starts=range(50,66,2)
        ends=range(82,93,2)
        true=canonical[80:92]
        data[k+'_pod']=energy(true,decode([tokens[i] for i in ends],basis))
        jumps_at={i:jumps.predict(tokens[i]) for i in set(starts)|{b-2*h for b in ends for h in LEADS}}
        for j,h in enumerate(LEADS):
            for tag,sites in [('matched',starts),('late',[b-2*h for b in ends])]:
                target=jumps.project(np.stack([tokens[i+2*h] for i in sites]))
                pred=np.stack([jumps_at[i][j] for i in sites])
                data[f'{k}_jump_{tag}_{h}']=energy(target,pred)
        target=jumps.project(np.stack([tokens[b] for b in ends]))
        # Reuse prefixes across leads without joining predictions from different starts.
        for (a,s),net in nets.items():
            rows={}
            for i in sorted({b-2*h for b in ends for h in LEADS}):
                m=max(h for h in LEADS if i+2*h in ends)
                z=follow(net,tokens,i,r,m)
                for h in LEADS:
                    if i+2*h in ends:
                        rows[i+2*h,h]=z[h-1]
            for j,h in enumerate(LEADS):
                tag=f'{k}_{a}_{s}_{h}_'
                code=[rows[b,h] for b in ends]
                data[tag+'vol']=energy(true,decode(code,basis))
                common=jumps.project(np.stack(code))
                data[tag+'feature']=energy(target,common)
                if a=='jepa':
                    direct=np.stack([jumps_at[b-2*h][j] for b in ends])
                    data[tag+'disagreement']=energy(direct,common)
                    student,teacher=projections[s]
                    rec=common@student[j]
                    jump=direct@student[j]
                    future=target@teacher[j]
                    data[tag+'rec16']=energy(future,rec)
                    data[tag+'jump16']=energy(future,jump)
                    data[tag+'diff16']=energy(jump,rec)
        print('Diagnosed',k,flush=True)
    np.savez_compressed(AFILE,**data)


def training_summary():
    with np.load(BFILE) as d:
        return {a:{str(h):float(np.median(np.sqrt(d[a][j]/d['ref'][j])))
                   for j,h in enumerate(LEADS)} for a in ('fit','deleted')}


def replay():
    with np.load(AFILE) as z:
        d=dict(z)
    def score(tag):
        e=d[tag]
        if e.shape[0]!=3 or (e<0).any() or not np.isfinite(e).all():
            raise ValueError(tag)
        return relative(e,0,e.shape[1])
    shots={}
    for k in TEST:
        row=shots[k]={}
        for h in LEADS:
            w=row[str(h)]={'pod':score(k+'_pod')}
            for when in ('matched','late'):
                w['jump_'+when]=score(f'{k}_jump_{when}_{h}')
            for a in MODELS:
                for space in ('vol','feature'):
                    vals=[]
                    for s in SEEDS:
                        tag=f'{k}_{a}_{s}_{h}_{space}'
                        ref=k+'_pod' if space=='vol' else f'{k}_jump_late_{h}'
                        np.testing.assert_array_equal(d[tag][0],d[ref][0])
                        vals.append(score(tag))
                    w[a+'_'+space]=float(np.mean(vals))
            # Normalize the disagreement by the SAME true future norm as both errors.
            w['difference']=float(np.mean([np.sqrt(d[f'{k}_jepa_{s}_{h}_disagreement'][2].sum()/
                                              d[f'{k}_jump_late_{h}'][0].sum()) for s in SEEDS]))
            # Cosine of the two output-space directions toward the true target
            # and the shortcut, before differentiating through the recurrence.
            align=[]
            err=[]
            for s in SEEDS:
                tag=f'{k}_jepa_{s}_{h}_'
                rec,jump,diff=(d[tag+m] for m in ('rec16','jump16','diff16'))
                np.testing.assert_array_equal(rec[0],jump[0])
                np.testing.assert_array_equal(diff[0],jump[1])
                np.testing.assert_array_equal(diff[1],rec[1])
                rec2,jump2,diff2=(e[2].sum() for e in (rec,jump,diff))
                align.append((rec2+diff2-jump2)/(2*np.sqrt(rec2*diff2)))
                err.append(np.sqrt(np.array([rec2,jump2,diff2])/rec[0].sum()))
            w['alignment']=float(np.mean(align))
            if max(map(abs,align))>1.000001:
                raise ValueError('Invalid output-space direction cosine')
            for label,v in zip(('rec16','jump16','diff16'),np.mean(err,axis=0)):
                w[label]=float(v)
    med={str(h):{m:float(np.median([r[str(h)][m] for r in shots.values()])) for m in w}
         for h in LEADS}
    return dict(training=training_summary(),median=med,shots=shots)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build',action='store_true')
    p.add_argument('--training-only',action='store_true')
    args=p.parse_args()
    if args.training_only or args.build:
        x=training_set(WIDTH)
        jumps=Jumps.fit(x)
        fit_audit(x,jumps)
        del x
        print('B jump errors',training_summary(),flush=True)
        if args.training_only:
            raise SystemExit
        verify()
        diagnose(jumps)
        REPORT.write_text(json.dumps(replay(),indent=2,allow_nan=False)+'\n')
    result=replay()
    validate(result,json.loads(REPORT.read_text()))
    for h,metrics in result['median'].items():
        print(int(h)*80,'ms',metrics)
