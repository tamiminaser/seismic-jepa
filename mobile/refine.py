"""Post-score numerical sensitivity on the largest primary JEPA error (M6)."""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import numpy as np
from reference import UNIFORM, digest
from cases_mobile import WORK, shot
from cases3d import prepare
from decoder import Library, Recurrent, OUT
from evaluate import view, MODELS, average, block, metrics, verify, check

KEY='M6'
ARCH=OUT/'refined.npz'
REPORT=OUT/'refined.json'


def build():
    q=shot(KEY)
    with TemporaryDirectory(dir=WORK) as tmp:
        d=Path(tmp)
        prepare(q,d)
        if q.ids.any():
            raise ValueError('Expected uniform material zero')
        np.zeros((160,192,192),dtype=np.uint8).tofile(d/'rock.bin')
        text=(d/'case.txt').read_text()
        (d/'case.txt').write_text('2'+text[1:])
        print('M6 FD at 16 m, 1.25 ms',flush=True)
        sec=float(subprocess.check_output([UNIFORM,'refined'],cwd=d))
        a,l=view(d,'check',70)
        b,x=view(WORK/KEY,'fine',70)
        save=dict(seconds=sec,ref=l,fd_line=x,fd_e=block(a,b),
                  volume_sha256=digest(d/'check.vol'),line_sha256=digest(d/'check.line'))
        lib=Library()
        D=lib.readout(q,lib.condition([q])[:,0])
        for arm,seeds in MODELS.items():
            for seed in seeds:
                pred,line=Recurrent(arm,seed=seed).predict(q,D)
                save[f'{arm}{seed}_line']=line
                save[f'{arm}{seed}_e']=block(a,pred)
                del pred
        np.savez_compressed(ARCH,**save)


def replay():
    with np.load(ARCH,allow_pickle=False) as z:
        def score(tag):
            e=z[tag+'_e']
            np.testing.assert_array_equal(e[0],z['fd_e'][0])
            return metrics(e,z['ref'],z[tag+'_line'])
        result={'fd32':score('fd'),'seconds':float(z['seconds'])}
        for arm,seeds in MODELS.items():
            rows={str(seed):score(arm+str(seed)) for seed in seeds}
            result[arm]=dict(mean=average(rows),seeds=rows)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build',action='store_true')
    args=parser.parse_args()
    verify()
    if args.build:
        build()
    a=replay()
    if args.build:
        REPORT.write_text(json.dumps(a,indent=2,allow_nan=False)+'\n')
    check(a,json.loads(REPORT.read_text()))
    for arm,row in [('fd32',a['fd32'])]+[(m,a[m]['mean']) for m in MODELS]:
        print('M6 relative to 16 m',arm,*[round(row[k]*100,4) for k in ('volume','late','line')])
