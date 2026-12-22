"""Generate the R-series from rest and verify 70-frame and 100-frame agreement."""
import argparse
import hashlib
import json
from itertools import product
from pathlib import Path
import platform
import runpy
import subprocess
import tempfile
import time
import numpy as np
from scipy.spatial import ConvexHull
from cases_multi import ROOT, WORK, TEST, CENTER, shot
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
    if len(bank) != 52:
        raise ValueError('Expected the 52-shot B bank')
    # Joint interpolation in location and canonical P speed. Reflections
    # are about the physical mesh midpoint between nodes 47 and 48.
    points=[]
    for item in bank:
        x,y,z=item['design']['xyz']
        for swap,sx,sy in product((False,True),(-1,1),(-1,1)):
            a,b=(y,x) if swap else (x,y)
            points.append([32*(47.5+sx*(a-47.5)),32*(47.5+sy*(b-47.5)),
                           32*z,item['design']['vp']])
    points=np.asarray(points)
    planes=ConvexHull(points).equations
    used={orbit([32*v for v in d['design']['xyz']]) for d in bank}
    ratios={d['design']['vp']/1700 for d in bank}
    for path in ['recurrent/cases.py','mobile/cases_mobile.py','exchange/cases_new.py','horizon/cases_long.py']:
        prev=runpy.run_path(str(ROOT/path))
        for k in prev['CONFIG']:
            q=prev['shot'](k)
            used.add(orbit(q.xyz_m))
            ratios.add(q.table[0,0]/q.table[0,1])
    if TEST!=[f'R{i}' for i in range(1,9)]:
        raise ValueError('Expected eight evaluation cases')
    rng=np.random.default_rng(551)
    for key in TEST:
        q=shot(key)
        # Reproduce the original site selection from positions alone.
        # The initial draw had three entries and we redrew the depth separately.
        for _ in range(500):
            delta=rng.integers(-7,8,3)
            delta[2]=rng.integers(-5,6)
            xyz=np.asarray(CENTER)+32*delta
            nearest=np.linalg.norm(points[:,:3]-xyz,axis=1).min()
            # Orbit coordinates are in half-cells laterally, full cells vertically.
            distance=np.linalg.norm((np.asarray(list(used))-orbit(xyz))*[16,16,32],axis=1).min()
            if 45<=nearest<=74 and distance>=45:
                break
        else:
            raise ValueError(f'No admissible site for {key}')
        if not np.array_equal(xyz,q.xyz_m):
            raise ValueError(f'{key} differs from seeded site selection')
        location=orbit(q.xyz_m)
        vp,vs=q.table[0,:2]
        c=vs/1700.
        offset=np.asarray(q.xyz_m)-CENTER
        if np.any(offset%32) or np.any(np.abs(offset)>np.array([7,7,5])*32):
            raise ValueError(f'{key} outside source region')
        if not (1688<=vs<=1750 and 2870<=vp/c<=3220 and 1.45<=q.hz/c<=1.96):
            raise ValueError(f'{key} outside velocity or frequency envelope')
        if np.any(planes[:,:4]@np.r_[q.xyz_m,vp/c]+planes[:,4] >= 0):
            raise ValueError(f'{key} outside training hull or on its boundary')
        if 2.42*c<=2.40:
            raise ValueError(f'{key} late interval overlaps training time')
        if location in used or vp/vs in ratios:
            raise ValueError(f'{key} overlaps an earlier site or velocity ratio')
        used.add(location)
        ratios.add(vp/vs)
    print('Verified R-series site separation, training hull, velocity ratios, frequency ranges and late interval.')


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
