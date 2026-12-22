"""Three fresh deep shots. Run after the expanded-depth model has been frozen."""
import argparse
import json
import hashlib
from pathlib import Path
import tempfile
from unittest.mock import patch
import numpy as np
from cases3d import WORK, OUT, ALL, spec, grid, materials, load_input, prepare, wave_limits
from predict import SHAPE, load_model, native, predict
from score import block, metrics
import modal

DESIGN={'Y1':((1152,1888,896),1.45), 'Y2':((2016,1120,1248),1.90),
        'Y3':((1376,1568,1344),2.05)}
OSCILLATORS=['modal_field','modal_ema','modal_future']
METHODS=['base','field','jepa','fno']+OSCILLATORS+['deep_'+m for m in OSCILLATORS]
DEST=OUT/'depth'
ARCHIVE=DEST/'fresh.npz'
REPORT=DEST/'fresh.json'


def sample(key):
    """Three different channel realizations, separate from the development and X families."""
    j=list(DESIGN).index(key)
    xyz,hz=DESIGN[key]
    z,y,x=np.ogrid[:80,:96,:96]
    x=x*.032-1.536
    y=y*.032-1.536
    z=z*.032
    angle=[.31,-.91,1.39][j]
    a,b=np.cos(angle),np.sin(angle)
    r,s=a*x-b*y,b*x+a*y
    base=.085*np.sin(3.1*r+j)*np.cos(2.3*s)+.09*s
    offset=(r-.28*s+.17*j-.25*z>0)*(.14+.037*j)
    h=z-(base+offset)*np.clip((z-.18)/.75,0,1)
    ids=np.array([0,1,3,4,5,1,7,6,8],dtype=np.uint8)[np.digitize(
        h,[.135,.4,.71,.89,1.12,1.32,1.65,2.19])]
    for p in range(3):
        cross=s-.46*np.sin((2.2+.35*p)*r+j+p)-.22*(p-1)
        elevation=h-(.55+.49*p)+.05*np.cos(4*r-j)
        ids[(cross/(.29+.05*j))**2+(elevation/.13)**2<=1]=2
    if j==1:
        ids[((s-.2)/.38)**2+((r+.3+.23*z)/.68)**2+((z-1.73)/.57)**2<1]=9
    table=materials('T1')
    idx=np.arange(len(table))+1
    table[:,0]*=1+.014*np.sin(1.3*idx+j)
    table[:,1]=np.maximum(1280.,table[:,1]*(1+.019*np.cos(.64*idx-j)))
    table[:,2]*=1+.021*np.cos(1.83*idx+j)
    table[:,3:]*=1+.15*np.sin(1.1*idx[:,None]+np.arange(3)+j)
    f=np.array([[2.,-1.,3.],[1.,3.,-2.],[-3.,-2.,1.]])[j]/np.sqrt(14.)
    M=np.zeros((3,3))
    if j==1:
        v=np.cross(f,[.2,1.,.7])
        v/=np.linalg.norm(v)
        M=(np.outer(v,f)+np.outer(f,v))/np.sqrt(2)
        f=np.zeros(3)
    return dict(ids=ids,materials=table,xyz_m=np.array(xyz),hz=np.array(hz),f=f,M=M)


def metadata(key,q):
    d=spec(q)
    assert d['xyz_m'] not in [spec(k)['xyz_m'] for k in ALL]
    assert d['hz'] not in [spec(k)['hz'] for k in ALL]
    assert not any(np.array_equal(grid(q),grid(k)) for k in ALL)
    if np.any(q.M):
        np.testing.assert_allclose(np.linalg.eigvalsh(q.M),[-2**-.5,0,2**-.5],atol=1e-12)
    d.update(family='channel',split='supplement',key=key,
             earth_sha256=hashlib.sha256(grid(q).tobytes()+materials(q).tobytes()).hexdigest(),
             phase_speeds=list(wave_limits(materials(q))))
    return d


def compute():
    models={k:load_model(k) for k in METHODS if not k.startswith('deep_')}
    with patch.object(modal,'OUT',DEST):
        for m in OSCILLATORS:models['deep_'+m]=load_model(m)
    archive={}
    for key in DESIGN:
        folder=WORK/key
        folder.mkdir(parents=True,exist_ok=True)
        np.savez(folder/'input.npz',**sample(key))
        q=load_input(folder/'input.npz')
        metadata(key,q)
        prepare(q,folder)
        with tempfile.TemporaryDirectory(dir=WORK) as cache:
            # Materialize all forecasts first. The reference is computed afterwards.
            for tag in METHODS:
                print(key,tag,flush=True)
                v,line,_=predict(tag.removeprefix('deep_'),models[tag],q,folder)
                if line is not None:archive[key+'_'+tag+'_line']=line
                np.save(Path(cache)/(tag+'.npy'),v)
                del v
            print(key,'reference',flush=True)
            target,sensors,_=native(folder,'fine',None)
            archive[key+'_line']=sensors
            for tag in METHODS:
                v=np.load(Path(cache)/(tag+'.npy'),mmap_mode='r')
                archive[key+'_'+tag+'_energy']=block(target,v)
                del v
    np.savez_compressed(ARCHIVE,**archive)


def report():
    rows={}
    with np.load(ARCHIVE) as data, tempfile.TemporaryDirectory() as tmp:
        for k in DESIGN:
            path=Path(tmp)/(k+'.npz')
            np.savez(path,**sample(k))
            rows[k]=dict(shot=metadata(k,load_input(path)))
            for m in METHODS:
                p=k+'_'+m
                e=data[p+'_energy']
                assert e.shape==(3,70,3) and np.all(e>=0)
                np.testing.assert_array_equal(e[0],data[k+'_base_energy'][0])
                rows[k][m]=metrics(e,data[k+'_line'],None if m=='fno' else data[p+'_line'])
                print(k,m,'volume pct',round(100*rows[k][m]['volume'],3))
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    if args.check:
        previous=json.loads(REPORT.read_text())
        for k,case in report().items():
            for field,v in case['shot'].items():
                if field=='phase_speeds': np.testing.assert_allclose(v,previous[k]['shot'][field])
                else: assert previous[k]['shot'][field]==v
            for m in METHODS:
                for f,x in case[m].items():
                    np.testing.assert_allclose(x,previous[k][m][f],rtol=1e-7,atol=1e-9)
        print('All 30 supplemental entries verified.')
    else:
        compute()
        REPORT.write_text(json.dumps(report(),indent=2,allow_nan=False)+'\n')
