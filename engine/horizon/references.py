"""Generate the Q-series from rest and verify 70-frame and 100-frame agreement."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import runpy
import subprocess
import tempfile
import time
import numpy as np
from cases_long import ROOT, WORK, TEST, CENTER, shot
from cases3d import prepare

INPUTS = ('force.txt','case.txt','rock.bin')
SHAPES = {'vol':(100,39,48,48,3), 'line':(200,96)}
SHORT = WORK/'uniform70'
LONG = WORK/'uniform100'
SOURCE = ROOT/'recurrent/homogeneous.cpp'


def check_roster():
    """Reduce each source to its horizontal symmetry orbit in grid units."""
    def orbit(xyz_m):
        x,y,z=(v//32 for v in xyz_m)
        return (*sorted([abs(2*x-95),abs(2*y-95)]),z)
    bank=json.loads((ROOT/'mobile/results/bank.json').read_text())
    used={orbit([32*v for v in d['design']['xyz']]) for d in bank}
    ratios={d['design']['vp']/1700 for d in bank}
    for path in ['recurrent/cases.py','mobile/cases_mobile.py','exchange/cases_new.py']:
        prev=runpy.run_path(str(ROOT/path))
        used.update(orbit(prev['shot'](k).xyz_m) for k in prev['CONFIG'])
    if TEST!=[f'Q{i}' for i in range(1,9)]:
        raise ValueError('Expected eight evaluation cases')
    for key in TEST:
        q=shot(key)
        location=orbit(q.xyz_m)
        vp,vs=q.table[0,:2]
        c=vs/1700.
        offset=np.asarray(q.xyz_m)-CENTER
        if np.any(offset%32) or np.any(np.abs(offset)>np.array([7,7,5])*32):
            raise ValueError(f'{key} outside source region')
        if not (1688<=vs<=1750 and 2870<=vp/c<=3220 and 1.45<=q.hz/c<=1.96):
            raise ValueError(f'{key} outside velocity or frequency envelope')
        if 2.42*c<=2.40:
            raise ValueError(f'{key} late interval overlaps training time')
        if location in used or vp/vs in ratios:
            raise ValueError(f'{key} overlaps an earlier site or training velocity ratio')
        used.add(location)
        ratios.add(vp/vs)
    print('Verified Q-series site separation, velocity ratios, frequency ranges and late interval.')


def build():
    """Use the same homogeneous kernel. Change sample count and buffer lengths only."""
    text = SOURCE.read_text()
    for before, after in [('k<140;', 'k<200;'), ('line(140*96)', 'line(200*96)'),
                          ('vol(70*39*48*48*3)', 'vol(100*39*48*48*3)')]:
        if text.count(before) != 1:
            raise ValueError(f'Unexpected homogeneous driver, expected one occurrence of {before}')
        text = text.replace(before, after)
    generated = WORK/'uniform100.cpp'
    generated.write_text(text)
    apple = platform.system() == 'Darwin'
    args = ['clang++' if apple else 'c++', '-std=c++17', '-O3', '-ffp-contract=fast', '-Iscale/src']
    args += ['-DACCELERATE_NEW_LAPACK'] if apple else ['-fopenmp']
    libs = ['-framework','Accelerate'] if apple else ['-lopenblas']
    for src, exe in [(SOURCE,SHORT), (generated,LONG)]:
        subprocess.run(args+[src,'-o',exe]+libs,cwd=ROOT,check=True)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def inspect(folder):
    stats = {}
    for suffix, shape in SHAPES.items():
        base = folder / ('base.'+suffix)
        long = folder / ('long.'+suffix)
        if long.stat().st_size != np.prod(shape)*4 or base.stat().st_size != np.prod(shape)*4*7//10:
            raise ValueError(f'Incorrect record size in {folder}')
        x = np.memmap(long,'<f4','r',shape=shape)
        if not np.isfinite(x).all() or not np.any(x[-20:]):
            raise ValueError(f'Invalid waveform in {folder}')
        with long.open('rb') as stream:
            prefix = hashlib.sha256(stream.read(base.stat().st_size)).hexdigest()
        if prefix != digest(base):
            raise ValueError(f'Prefix mismatch for {suffix} in {folder}')
        stats[suffix] = dict(shape=list(shape),sha256=digest(long),prefix_sha256=prefix)
    return stats


def generate(key,check=False):
    dest = WORK/key
    marker = dest/'info.json'
    kernel = {path.name:digest(path) for path in [SOURCE,ROOT/'scale/src/fd.hpp']}
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        stage=Path(tmp)
        prepare(shot(key),stage)
        if marker.exists():
            info=json.loads(marker.read_text())
            for name in INPUTS:
                if (stage/name).read_bytes() != (dest/name).read_bytes():
                    raise ValueError(f'Mismatched {key} input {name}')
            if info['source'] != kernel or info['files'] != inspect(dest):
                raise ValueError(f'Stale files for {key}')
            if not all(0 < info[k] < np.inf for k in ['base_seconds','long_seconds']):
                raise ValueError(f'Invalid timing for {key}')
            print('Verified',key,flush=True)
            return info
        if check:
            raise FileNotFoundError(marker)
        info=dict(source=kernel)
        for stem,exe in [('long',LONG),('base',SHORT)]:
            print(time.strftime('%T'),key,stem,flush=True)
            seconds=float(subprocess.check_output([exe,'fine',stem],cwd=stage))
            info[stem+'_seconds']=seconds
        info['files']=inspect(stage)
        (stage/'info.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
        dest.mkdir(exist_ok=True)
        for name in (*INPUTS,'base.vol','base.line','long.vol','long.line','info.json'):
            (stage/name).replace(dest/name)
        print('Complete',key,info['base_seconds'],info['long_seconds'],flush=True)
        return info


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    check_roster()
    WORK.mkdir(parents=True,exist_ok=True)
    if not args.check:
        build()
    for k in TEST:
        generate(k,args.check)
