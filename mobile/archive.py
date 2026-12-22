"""Compact spatial factors with reproducible parity and no evaluation inputs."""
import json
import numpy as np
from features import OUT,K,dimensions,prolate

def build():
    from bank import design,WORK
    from decoder import Library
    library=Library(count=52)
    lines=np.stack([np.load(WORK/(d['key']+'-v2.npz'))['line'] for d in library.design],axis=1)
    modes={}
    scales=[]
    for k,x in enumerate(library.coef):
        a,b=dimensions(k)
        for n,m in [(52,a),(39,b)]:
            modes[f'P{n}_{m}']=prolate(n,m)
        y=x.view('f')
        step=float(max(np.max(abs(y))/32000,np.sqrt(np.mean(y*y))/280))
        scales.append(step)
        value=np.round(y/step).astype('<i2')
        # Separate byte planes to help the compressor.
        modes[f'c{k}']=value.view('u1').reshape(-1,2).T.copy()
        if k in (10,15,19):
            np.savez_compressed(OUT/f'features{k}.npz',**modes)
            modes={}
    np.savez_compressed(OUT/'decoder.npz',line=lines,scales=scales,radial=library.radial,
                        design=json.dumps(library.design))
    meta=[json.loads((WORK/d['key']/'ready').read_text()) for d in library.design]
    (OUT/'bank.json').write_text(json.dumps(meta,indent=2)+'\n')

def load(folder):
    with np.load(folder/'decoder.npz') as z:
        line,radial,scales=z['line'],z['radial'],z['scales']
        desc=json.loads(str(z['design']))
    coef=[]
    modes={}
    for last in (10,15,19):
        with np.load(folder/f'features{last}.npz') as z:
            for k in range(len(coef),last+1):
                a,b=dimensions(k)
                for n,m in [(52,a),(39,b)]:
                    modes[n,m]=z[f'P{n}_{m}']
                y=z[f'c{k}'].T.copy().reshape(-1).view('<i2').astype('f')
                y*=scales[k]
                coef.append(y.view('complex64').reshape(len(desc),b,a,a,3))
    return desc,coef,line,radial,modes

if __name__=='__main__':build()
