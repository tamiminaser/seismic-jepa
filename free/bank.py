"""Four unseen synthetic families, two independent Earth/shot pairs per family."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
from axes import coordinates

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'transfer/src'))
from cases3d import InputShot, ROOT, WORK, grid, materials, spec, wave_limits, prepare, load_input

DEST=HERE/'bank'
# node coordinates x,y,z, Ricker peak Hz, strike angle, force or normal, slip seed
DESIGN={
    'F1':(48,60,22,1.64,32,(7.,3.,-4.),None),
    'F2':(58,35,33,1.93,-37,(4.,-5.,2.),(1.,4.,7.)),
    'F3':(31,53,39,2.07,75,(-2.,6.,-7.),None),
    'F4':(63,62,16,1.46,12,(3.,1.,-7.),(-3.,6.,2.)),
    'F5':(60,42,31,1.34,126,(3.,-7.,5.),None),
    'F6':(35,63,40,1.84,-53,(-5.,1.,6.),(4.,-6.,3.)),
    'F7':(38,38,13,1.77,-15,(-7.,-2.,4.),None),
    'F8':(54,52,25,2.16,52,(7.,-3.,1.),(3.,5.,-6.))
}
KEYS=tuple(DESIGN)

def family(key):
    return ('folds','valleys','evaporites','pipes')[KEYS.index(key)//2]

def shot(key):
    """Return a source and solid VTI Earth without access to simulation data."""
    i=KEYS.index(key)
    sx,sy,sz,hz,angle,direction,tangent=DESIGN[key]
    z,y,x=np.ogrid[:80,:96,:96]
    z,y,x=.032*z,.032*y-1.536,.032*x-1.536
    a=np.deg2rad(angle)
    u,v=x*np.cos(a)+y*np.sin(a),y*np.cos(a)-x*np.sin(a)
    h=z-np.clip((z-.1)/.55,0,1)*(.063*np.sin(2*u-2.5*v+i)+.045*v)
    def beds(depth,edges,layers):
        return np.array(layers,dtype=np.uint8)[np.digitize(depth,edges)]
    if family(key)=='folds':
        # Two interfering sets of smooth folded strata. Beds remain single-valued.
        contrast=.235*np.cos(5*u+.7*np.sin(2*v+i))*np.cos(2.3*v+i)+.113*np.cos(4*v-.9*u)
        h=h+np.clip((z-.22)/.84,0,1)*contrast
        unit=beds(h,[.19,.44,.73,.89,1.19,1.36,1.65,1.91,2.33],[0,3,4,6,1,5,7,6,7,8])
    elif family(key)=='valleys':
        # Buried erosional network with two tributaries, mud and basal sand.
        center=.24*np.sin(2.6*u+.6*i)+.08
        cut=.83*np.exp(-((v-center)/.34)**2)
        for sign in (-1,1):
            arm=.82*(u+.5*sign)+.12*np.cos(4*u+i)
            cut=np.maximum(cut,.56*np.exp(-((v-center-sign*arm)/.23)**2)*np.clip(1+arm*4,0,1))
        unit=beds(h,[.19,.38,.6,.9,1.08,1.39,1.81,2.14],[0,1,4,6,7,5,7,6,8])
        unit[(h>=.38)&(h<.38+cut)]=1
        unit[(h>=.38+.68*cut)&(h<.38+cut)]=2
    elif family(key)=='evaporites':
        # Multiple tapering bedded salt cycles in a broad sag.
        h=h-.24*np.clip((z-.24)/.8,0,1)*np.exp(-.75*(u*u+v*v))
        unit=beds(h,[.18,.4,.71,1.78,2.03,2.3],[0,3,5,4,6,7,8])
        for j in range(3):
            center=.88+.34*j+.043*np.cos(3*v+i+j)
            half=.104*np.clip(1.35-.56*(u-.45*(j-1))**2-.19*(v+.35*j)**2,0,1)
            unit[np.abs(h-center)<half]=9
    else:
        # Subvertical, slightly tilted collapse pipes with low-speed cores.
        unit=beds(h,[.22,.51,.74,1.22,1.56,1.94,2.26],[0,1,5,6,4,6,7,8])
        for j in range(5):
            center=.76*np.cos(2.5*j+i)+.15*(z-1.4)
            r=np.hypot(u-center,v-.9*np.sin(2.5*j+i)-.07*np.cos(3*z+j))
            ramp=np.clip((z-.32-.055*j)/.38,0,1)
            radius=(.24+.045*np.sin(4*z+j+i))*ramp
            unit[r<radius]=3
            unit[r<.68*radius]=2
    table=materials('T1')
    phi=np.arange(10)*1.31+i*1.12+.46
    table[:,0]*=1+.027*np.sin(phi)
    table[:,1]=np.maximum(1280.,table[:,1]*(1+.024*np.cos(1.13*phi)))
    table[:,2]*=1+.023*np.sin(.87*phi)
    table[:,3:]*=1+.15*np.cos(phi[:,None]+np.arange(3))
    n=direction/np.linalg.norm(direction)
    f,M=n,np.zeros((3,3))
    if tangent is not None:
        s=tangent-np.dot(n,tangent)*n
        s/=np.linalg.norm(s)
        f,M=np.zeros(3),(np.outer(n,s)+np.outer(s,n))/np.sqrt(2)
    return InputShot(key,unit,table,(32*sx,32*sy,32*sz),hz,f,M)

def save_inputs():
    for k in KEYS:
        q, folder = shot(k), WORK/k
        folder.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(folder/'input.npz',ids=q.ids,materials=q.table,xyz_m=q.xyz_m,
                            hz=q.hz,f=q.f,M=q.M)
        prepare(load_input(folder/'input.npz'),folder)


def generate():
    if not (WORK/'run').exists():
        subprocess.run(['sh','transfer/build.sh'],cwd=ROOT,check=True)
    save_inputs()
    for k in KEYS:
        d = WORK/k
        print('Reference',k,flush=True)
        sec = float(subprocess.check_output([WORK/'run','fine','blind-fine'],cwd=d))
        for ext,size in [('vol',70*39*48*48*3),('line',140*96)]:
            path = d/('blind-fine.'+ext)
            if path.stat().st_size!=size*4:
                raise RuntimeError('truncated output')
            path.replace(d/('fine.'+ext))
        (d/'fine.time').write_text(str(sec)+'\n')
        print('Complete',k,sec,flush=True)


METHODS=("field",)

def metadata():
    """Check against prior T/V/X/D/Y/Z/W inputs before reading any waveforms."""
    from cases3d import ALL, force
    import confirm
    from capacity import ORIENTATIONS, basis
    positions, peaks, tensors, old_rocks = [], [], [], []
    for k in ALL:
        positions.append(tuple(spec(k)['xyz_m']))
        peaks.append(spec(k)['hz'])
        tensors.append(np.r_[force(k)[0],force(k)[1].ravel()])
        old_rocks.append(grid(k))
    for key in ORIENTATIONS:
        for v in basis(key)[1:]:
            tensors.append(np.r_[v,np.zeros(9)])
    for parent, depth in [('T1',768),('T2',1184),('T4',1440)]:
        positions.append((*spec(parent)['xyz_m'][:2],depth))
    for k in confirm.DESIGN:
        y = confirm.sample(k)
        positions.append(tuple(y['xyz_m']))
        peaks.append(float(y['hz']))
        tensors.append(np.r_[y['f'],y['M'].ravel()])
        old_rocks.append(y['ids'])
    sys.path.insert(0,str(ROOT/'wave'))
    import blind
    for key in blind.KEYS:
        q = blind.shot(key)
        positions.append(q.xyz_m)
        peaks.append(q.hz)
        tensors.append(np.r_[q.f,q.M.ravel()])
        old_rocks.append(q.ids)
    from importlib.util import spec_from_file_location, module_from_spec
    location=spec_from_file_location('prior_bank',ROOT/'transport/bank.py')
    prior=module_from_spec(location)
    location.loader.exec_module(prior)
    for key in prior.KEYS:
        q=prior.shot(key)
        positions.append(q.xyz_m)
        peaks.append(q.hz)
        tensors.append(np.r_[q.f,q.M.ravel()])
        old_rocks.append(q.ids)
    previous = len(old_rocks)
    reports = {}
    for k in KEYS:
        q = shot(k)
        f,M = q.f,q.M
        tensor = np.r_[f,M.ravel()]
        assert q.xyz_m not in positions and q.hz not in peaks
        assert all(not (np.allclose(tensor,t) or np.allclose(tensor,-t)) for t in tensors)
        assert q.ids.shape==(80,96,96) and q.ids.dtype==np.uint8
        assert not any(np.array_equal(q.ids,a) for a in old_rocks)
        if np.any(M):
            np.testing.assert_allclose(M,M.T)
            np.testing.assert_allclose(np.linalg.eigvalsh(M),np.array([-1.,0.,1.])/np.sqrt(2),atol=1e-14)
            np.testing.assert_allclose(f,0.)
        else:
            np.testing.assert_allclose(np.linalg.norm(f),1.)
        lo,hi = wave_limits(q.table)
        ppw = lo/(2.78*q.hz*32)
        courant = hi*.0025/32*np.sqrt(3)*7/6
        assert ppw>=6 and courant<1
        positions.append(q.xyz_m)
        peaks.append(q.hz)
        tensors.append(tensor)
        old_rocks.append(q.ids)
        d=spec(q)
        # Hash the actual Earth bytes; source and mechanism are recorded in full.
        d.update(split='F', family=family(k),
                 mechanism='double_couple' if M.any() else 'rotated_force',
                 slow=lo, fast=hi, ppw=ppw, courant=courant,
                 earth_sha256=sha256(q.ids.tobytes()+q.table.astype('<f8').round(10).tobytes()).hexdigest(),
                 nearest_previous_change=min(float(np.mean(q.ids!=a)) for a in old_rocks[:previous]),
                 nearest_dev_change=min(float(np.mean(q.ids!=a)) for a in old_rocks[:8]))
        reports[k]=d
    assert len({v['earth_sha256'] for v in reports.values()})==len(KEYS)
    return reports


def controls():
    """Evaluate the earlier frozen reduced solver. Fine fields enter only the scorer."""
    from predict import load_model, predict, SHAPE
    from score import block
    model=load_model('field')
    archive=coordinates()
    for k in KEYS:
        q,d=shot(k),WORK/k
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            p=Path(tmp)
            prepare(q,p)
            for name in ('rock.bin','force.txt','case.txt'):
                if (p/name).read_bytes()!=(d/name).read_bytes():
                    raise ValueError(f'Reference input differs at {k} {name}')
            print('Control',k,flush=True)
            forecast,line,_=predict('field',model,q,p)
            truth=np.memmap(d/'fine.vol','<f4','r',shape=SHAPE)
            archive[k+'_ref']=np.fromfile(d/'fine.line','<f4').reshape(140,96)
            archive[k+'_field_line']=line
            archive[k+'_field_e']=block(truth,forecast)
    DEST.mkdir(exist_ok=True)
    np.savez_compressed(DEST/'observations.npz',**archive)
    (DEST/'controls.json').write_text(json.dumps(replay(),indent=2,allow_nan=False)+'\n')

def replay():
    from score import metrics
    rows={}
    with np.load(DEST/'observations.npz',allow_pickle=False) as a:
        for name,value in coordinates().items():
            np.testing.assert_array_equal(a[name], value)
        for k in KEYS:
            rows[k]={}
            assert a[k+'_ref'].shape==(140,96)
            for m in METHODS:
                e=a[k+'_'+m+'_e']
                assert e.shape==(3,70,3) and np.all(e>=0)
                line=a[k+'_'+m+'_line']
                assert line.shape==(140,96)
                rows[k][m]=metrics(e,a[k+'_ref'],line)
    return rows


def check():
    for name,computed in [('design',metadata()),('controls',replay())]:
        saved=json.loads((DEST/(name+'.json')).read_text())
        def compare(a,b):
            if isinstance(a,dict):
                assert a.keys()==b.keys()
                for key in a:compare(a[key],b[key])
            elif isinstance(a,str):assert a==b
            else:np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-10)
        compare(saved,computed)
    print(f'Verified all {len(KEYS)} designs and {len(KEYS)*len(METHODS)} archived control scores.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['inputs','generate','controls','check'])
    args=parser.parse_args()
    if not __debug__:raise RuntimeError('Run without Python -O to keep validation enabled')
    if args.action in ('inputs','generate'):
        DEST.mkdir(exist_ok=True)
        (DEST/'design.json').write_text(json.dumps(metadata(),indent=2,allow_nan=False)+'\n')
        if args.action=='inputs':save_inputs()
        else:generate()
    elif args.action=='controls':controls()
    else:check()
