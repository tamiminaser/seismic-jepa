"""Post hoc volume projection limits. Never train, select or forecast with FD coefficients."""
import argparse
import json
import numpy as np
from cases_mobile import TEST, EXTENDED, WORK, shot
from decoder import Library, Recurrent, OUT
from evaluate import verify, view, check, OBS
from baseline import SEEDS

EVIDENCE=OUT/'projection.npz'
REPORT=OUT/'projection.json'


def build():
    lib=Library()
    data={}
    for k in TEST:
        q=shot(k)
        D,_=lib.readout(q,lib.condition([q])[:,0])
        D=D.astype(float)
        g=D@D.T
        data[k+'_gram']=g
        for stem,n in [('fine',70)]+([('extension',30)] if k in EXTENDED else []):
            a,_=view(WORK/k,stem,n)
            data[k+'_'+stem]=D@a.reshape(n,-1).astype(float).T
        print('Reduced projection data',k,flush=True)
    np.savez_compressed(EVIDENCE,**data)


def floor(g,cross,energy,proj):
    # Optimize every time step independently, without the recurrence or receiver constraints.
    G=proj@g@proj.T
    Y=proj@cross
    # The training pseudoinverse removes five of the original coordinates.
    # Form a pseudoinverse on the retained eigenspace only.
    eig,U=np.linalg.eigh(G)
    use=eig>eig[-1]*1.e-12
    overlap=float(np.sum((U[:,use].T@Y)**2/eig[use,None]))
    condition=float(eig[-1]/eig[use][0])
    if condition>1.e10 or not 0<=overlap<=energy:
        raise ValueError('Unreliable normal equations')
    return float(np.sqrt(1-overlap/energy)),condition,int(use.sum())


def replay():
    result={}
    with np.load(EVIDENCE) as f,np.load(OBS) as z:
        for k in TEST:
            g=f[k+'_gram']
            results=result[k]={}
            intervals=[('base','fine',70,'_e')]
            if k in EXTENDED:
                intervals.extend([('extension','extension',30,'_tail'),('tail','extension',20,'_tail')])
            for name,stem,n,suffix in intervals:
                cross=f[k+'_'+stem][:,-n:]
                rows={}
                for seed in SEEDS:
                    ref,pred,res=z[f'{k}_jepa_{seed}'+suffix][:,-n:].sum((1,2))
                    d30,cond,rank=floor(g,cross,ref,Recurrent(seed=seed).D)
                    d36,cond36,rank36=floor(g,cross,ref,np.eye(36))
                    if not d36<=d30+1.e-7 or d30>np.sqrt(res/ref)+1.e-6:
                        raise ValueError('Projection bound violated')
                    rows[str(seed)]=dict(floor30=d30,floor36=d36,actual=np.sqrt(res/ref),
                                         outside=d30*d30*ref/res,relative_norm=np.sqrt(pred/ref),
                                         rank=rank,full_rank=rank36,gram_condition=cond,full_condition=cond36)
                results[name]=rows
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build',action='store_true')
    args=parser.parse_args()
    verify()
    if args.build:
        build()
    result=replay()
    if args.build:
        REPORT.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    check(result,json.loads(REPORT.read_text()))
    for k,shots in result.items():
        for window,seeds in shots.items():
            print(k,window,'mean % 36 floor / 30 floor / actual / outside / relative norm',
                  *[round(100*np.mean([r[m] for r in seeds.values()]),4)
                    for m in ('floor36','floor30','actual','outside','relative_norm')])
