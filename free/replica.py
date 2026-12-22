"""Second eight-shot VTI holdout, generated independently of training and scoring."""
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

DEST=HERE/'replica'
# x,y,z in 32 m nodes, Ricker peak in Hz, strike angle, force or normal, slip seed
DESIGN={
    'G1':(41,55,25,1.54,40,(8.,-4.,-3.),None),
    'G2':(52,38,36,1.96,-68,(-3.,7.,5.),(3.,6.,-1.)),
    'G3':(54,57,13,1.75,-11,(3.,-6.,8.),None),
    'G4':(36,47,38,1.42,103,(1.,6.,-8.),(5.,-2.,4.)),
    'G5':(64,39,34,2.11,136,(-5.,2.,-9.),None),
    'G6':(40,66,19,1.68,56,(-4.,-8.,3.),(7.,-3.,3.)),
    'G7':(32,34,15,1.81,-36,(-4.,-3.,9.),None),
    'G8':(47,65,29,2.01,78,(6.,5.,3.),(3.,-4.,8.))
}
KEYS=tuple(DESIGN)

def family(key):
    return ('fans','boudins','slump','tablemounts')[KEYS.index(key)//2]

def shot(key):
    """Analytic solid VTI media. No reference or learned model is consulted."""
    i=KEYS.index(key)
    sx,sy,sz,hz,angle,direction,tangent=DESIGN[key]
    z,y,x=np.ogrid[:80,:96,:96]
    z,y,x=.032*z,.032*y-1.536,.032*x-1.536
    a=np.deg2rad(angle)
    u,v=x*np.cos(a)+y*np.sin(a),y*np.cos(a)-x*np.sin(a)
    h=z-np.clip((z-.16)/.64,0,1)*(.058*np.cos(1.7*u+3.2*v+i)-.052*u)
    def beds(depth,edges,layers):
        return np.array(layers,dtype=np.uint8)[np.digitize(depth,edges)]
    if family(key)=='fans':
        # Stacked fan sectors, triangular in plan, with coarse proximal facies.
        unit=beds(h,[.18,.36,.89,1.6,1.88,2.12,2.37],[0,3,1,4,5,6,7,8])
        for j in range(3):
            along=u+1.23-.13*j
            across=v-.64*(j-1)-.09*np.sin(i+4*u+2*j)
            r=np.hypot(along,across)
            sector=(along>0)&(np.abs(across)<.69*along)&(r<2.26)
            roof=.42+.34*j+.088*r
            base=roof+.29*np.clip(1-(r/2.26)**2,0,1)
            lobe=sector&(h>=roof)&(h<base)
            unit[lobe]=2
            unit[lobe&(r<1.1)]=5
    elif family(key)=='boudins':
        # A stretched competent limestone layer broken into rounded ribbons.
        unit=beds(h,[.15,.45,.84,1.7,2.02,2.29],[0,1,3,7,4,6,8])
        for j in range(5):
            xj=u-.63*(j-2)+.065*np.sin(4*v+j+i)
            center=1.19+.093*np.cos(3*v+i)+.075*u
            width=.258+.034*np.cos(3*v+1.4*j)
            unit[(xj/width)**4+((h-center)/.216)**4<1]=6
    elif family(key)=='slump':
        # Rafts of rotated layered rock embedded in a mud-rich mass flow.
        unit=beds(h,[.2,.54,1.54,1.72,2.10,2.28],[0,4,1,5,6,7,8])
        for j in range(10):
            dx=u-1.05*np.cos(2.42*j+i)*(.4+.08*j)
            dy=v-1.09*np.sin(2.42*j+i)*(.4+.08*j)
            dz=h-1.03-.13*np.cos(2*j+i)
            tilt=.72*np.sin(4.5*j+i)
            p=dx*np.cos(tilt)-dz*np.sin(tilt)
            q=dz*np.cos(tilt)+dx*np.sin(tilt)
            raft=(p/.39)**4+(dy/.29)**4+(q/.174)**4<1
            unit[raft]=3
            unit[raft&(q<0)]=6
    else:
        # Buried flat-topped volcanic edifices on a common fast basement.
        unit=beds(h,[.17,.37,.75,1.03,1.41,1.79,2.12],[0,1,3,5,4,7,1,8])
        for j in range(3):
            r=np.hypot((u-.98*(j-1))/.91,v-.48*np.cos(2.6*j+i))
            height=(1.12+.16*np.sin(j+i))*np.clip((1.03-r)/.78,0,1)
            unit[h>2.12-height]=8
    table=materials('T1')
    phi=np.arange(10)*.93+i*1.37+.17
    table[:,0]*=1+.022*np.cos(phi)
    table[:,1]=np.maximum(1280.,table[:,1]*(1+.021*np.sin(.81*phi)))
    table[:,2]*=1+.026*np.cos(1.14*phi)
    table[:,3:]*=1+.16*np.sin(phi[:,None]+np.arange(3))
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
    """Check against prior T/V/X/D/Y/Z/W/F inputs before reading any waveforms."""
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
    location=spec_from_file_location('f_bank',HERE/'bank.py')
    f_bank=module_from_spec(location)
    location.loader.exec_module(f_bank)
    for key in f_bank.KEYS:
        q=f_bank.shot(key)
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
        d.update(split='G', family=family(k),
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
