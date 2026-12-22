"""Offline finite differences for the M-series holdout."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import tempfile
import time
import numpy as np
from cases_mobile import ROOT, WORK, TEST, EXTENDED, shot
from cases3d import prepare

UNIFORM = ROOT/'.runs/recurrent/uniform'
AUX = ROOT/'.runs/recurrent/refinement'
INPUTS = ('force.txt','case.txt','rock.bin')
SHAPES = {'vol': (70,39,48,48,3), 'line': (140,96)}

def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def load(path,shape):
    if path.stat().st_size != 4*np.prod(shape):
        raise ValueError(f'Unexpected output size {path}')
    a=np.memmap(path,'<f4','r',shape=shape)
    if not np.isfinite(a).all() or not np.any(a):
        raise ValueError(f'Invalid signal {path}')
    return a

def generate(key,extended=False,check=False):
    dest=WORK/key
    stem='extension' if extended else 'fine'
    marker=dest/(stem+'.time')
    if extended and not (dest/'fine.time').is_file():
        raise ValueError('Generate the original interval first')
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        stage=Path(tmp)
        prepare(shot(key),stage)
        if marker.is_file():
            for name in INPUTS:
                if (stage/name).read_bytes()!=(dest/name).read_bytes():
                    raise ValueError(f'Stale {key} input {name}. Use a fresh output directory.')
            info=json.loads((dest/(stem+'.json')).read_text())
            if not (0 < float(marker.read_text())==info['seconds'] < np.inf):
                raise ValueError(f'Invalid timing marker for {key}')
            for e,shape in SHAPES.items():
                if extended:
                    shape=(3*shape[0]//7,*shape[1:])
                if tuple(info[e]['shape'])!=shape:
                    raise ValueError(f'Invalid stored dimensions {key} {e}')
                load(dest/(stem+'.'+e),shape)
                if digest(dest/(stem+'.'+e))!=info[e]['sha256']:
                    raise ValueError(f'Corrupt {key} {stem}.{e}')
                if extended and (digest(dest/('fine.'+e))!=info[e]['prefix_sha256']
                                 or not 0<=info[e]['prefix_relative_error']<1.e-4):
                    raise ValueError(f'Bad prefix {key} {e}')
            print('Verified',key,stem,flush=True)
            return info
        if check:
            raise FileNotFoundError(marker)
        print(time.strftime('%T'),'start',key,stem,flush=True)
        if extended:
            start=time.perf_counter()
            subprocess.run([AUX,'extended'],cwd=stage,check=True)
            seconds=time.perf_counter()-start
        else:
            seconds=float(subprocess.check_output([UNIFORM,'fine','fine'],cwd=stage))
        info={'seconds':seconds}
        for e,shape in SHAPES.items():
            path=stage/(stem+'.'+e)
            info[e]={}
            if extended:
                n=shape[0]
                u=load(stage/('check.'+e),(10*n//7,*shape[1:]))
                baseline=dest/('fine.'+e)
                v=load(baseline,shape)
                residual=u[:n].astype(float)-v
                err=float(np.linalg.norm(residual.ravel())/np.linalg.norm(v.astype(float).ravel()))
                if not err<1.e-4:
                    raise ValueError(f'Bad prefix {key} {e} {err}')
                u[n:].tofile(path)
                info[e].update(prefix_relative_error=err,prefix_sha256=digest(baseline))
                shape=(3*n//7,*shape[1:])
            load(path,shape)
            info[e].update(sha256=digest(path),shape=shape)
        (stage/(stem+'.json')).write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
        (stage/(stem+'.time')).write_text(str(seconds)+'\n')
        dest.mkdir(parents=True,exist_ok=True)
        for name in ([] if extended else INPUTS):
            (stage/name).replace(dest/name)
        for e in ['vol','line','json','time']:
            (stage/(stem+'.'+e)).replace(dest/(stem+'.'+e))
        print(time.strftime('%T'),'done',key,stem,seconds,flush=True)
        return info

def build():
    if not UNIFORM.is_file():
        subprocess.run(['sh','recurrent/build_uniform.sh'],cwd=ROOT,check=True)
    if not AUX.is_file():
        apple=platform.system()=='Darwin'
        cmd=['clang++' if apple else 'c++','-std=c++17','-O3','-ffp-contract=fast','-Iscale/src']
        cmd+=['-DACCELERATE_NEW_LAPACK'] if apple else ['-fopenmp']
        cmd+=['recurrent/refinement.cpp','-o',AUX]
        cmd+=['-framework','Accelerate'] if apple else ['-lopenblas']
        subprocess.run(cmd,cwd=ROOT,check=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    WORK.mkdir(parents=True,exist_ok=True)
    if not args.check:
        build()
    for key in TEST:
        generate(key,check=args.check)
    for key in EXTENDED:
        generate(key,extended=True,check=args.check)
