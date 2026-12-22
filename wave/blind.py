"""Six separately held-out synthetic VTI cases and immutable earlier-study controls."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'transfer'/'src'))
from cases3d import InputShot, ROOT, WORK, grid, materials, spec, wave_limits, prepare, load_input

DEST = HERE/'blind'
# x, y, depth (nodes), frequency, rotation, force or slip normal, rake seed
DESIGN = {
    'Z1': (39, 64, 13, 1.86,  38, (2., 5., -4.), None),
    'Z2': (62, 32, 37, 1.55, -11, (3., 1., 2.), (-1., 2., 4.)),
    'Z3': (29, 56, 42, 2.13, -54, (-5., 4., 3.), None),
    'Z4': (55, 66, 11, 1.36,  61, (1., -2., 5.), (1., 2., 1.)),
    'Z5': (68, 45, 23, 1.48,  12, (-1., -4., 6.), None),
    'Z6': (32, 31, 31, 2.03, 119, (-4., 6., 1.), (3., 7., -3.))
}
KEYS = tuple(DESIGN)


def family(key):
    return ('carbonate','unconformity','intrusions')[KEYS.index(key)//2]


def shot(key):
    """Input generation only. Axes are x, y, depth; arrays use z, y, x."""
    i = KEYS.index(key)
    sx, sy, sz, hz, angle, direction, tangent = DESIGN[key]
    z, y, x = np.ogrid[:80,:96,:96]
    z, y, x = .032*z, .032*y-1.536, .032*x-1.536
    a = np.deg2rad(angle)
    u, v = x*np.cos(a)+y*np.sin(a), y*np.cos(a)-x*np.sin(a)
    relief = .09*np.sin(2*u+i)*np.cos(3*v) + .04*v
    ids = np.array([0,1,3,4,5,7,6,7,8],dtype='u1')
    beds = [.135,.43,.68,.97,1.17,1.48,1.72,2.15]
    if family(key)=='carbonate':
        # A curved carbonate barrier with patch reefs on its lagoon side.
        rim = u+.24*np.cos(2.4*v+i)+.23*i
        carbonate = .55*np.exp(-(rim/.32)**2)*(1+.19*np.cos(4*v))
        for p in range(4):
            carbonate += .31*np.exp(-((rim-.65-.16*np.sin(p))/.22)**2
                                     -((v+1.14-.74*p)/.28)**2)
        drape = np.clip((z-.13)/1.05,0,1)
        unit = ids[np.digitize(z+(.38*carbonate-relief)*drape,beds)]
        unit[(z>=1.47+relief-carbonate)&(z<1.72+relief)]=6
    elif family(key)=='unconformity':
        # Older, steeply dipping beds truncated by a gently tilted erosional surface.
        roof = .68+.095*v+.11*np.cos(2*u-v+i)
        older = z+(.43+.09*(i-2))*u-.14*v+.09*np.cos(3*v+i)
        lower = np.array([3,5,4,7,6,7,5,6,7,8],dtype='u1')
        unit = lower[np.digitize(older,[.21,.39,.58,.84,1.01,1.26,1.54,1.99,2.25])]
        upper = ids[np.digitize(z-relief,beds)]
        unit = np.where(z>roof,unit,upper)
        unit[(z<=roof)&(z>roof-.12-.08*np.cos(2*u+i))] = 2
    else:
        # Fast sill and steep branching dikes. Rock 8 is a high-velocity solid.
        unit = ids[np.digitize(z-relief,beds)]
        axis = u+.17*np.sin(2*v+i)-.18*(z-1.3)
        sill = 1.2+.21*np.cos(2.3*v+i)+.17*u
        dike = (np.abs(axis)<.087)&(z>sill-.1)
        branch = (np.abs(axis-.63*(1.65-z))<.067)&(z>.53)&(z<1.66)
        unit[dike|branch|((np.abs(z-sill)<.093)&(u*u+.6*v*v<1.75))]=8
    unit[z+.01*np.sin(u+v)<.13] = 0
    table = materials('T1')
    phase = (np.arange(10)+1)*1.47+.73*i
    table[:,0] *= 1+.019*np.sin(phase)
    table[:,1] = np.maximum(1280.,table[:,1]*(1+.025*np.cos(phase)))
    table[:,2] *= 1+.027*np.sin(phase*1.23)
    table[:,3:] *= 1+.19*np.cos(phase[:,None]+np.arange(3))
    n = direction/np.linalg.norm(direction)
    f, M = n, np.zeros((3,3))
    if tangent is not None:
        s = tangent - np.dot(n,tangent)*n
        s /= np.linalg.norm(s)
        f, M = np.zeros(3), (np.outer(n,s)+np.outer(s,n))/np.sqrt(2)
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


METHODS = ('fixed','base','field','jepa','fno')


def metadata():
    """Check against prior T/V/X/D/Y inputs before reading any waveforms."""
    from cases3d import ALL, force
    import confirm
    positions, peaks, tensors, old_rocks = [], [], [], []
    for k in ALL:
        positions.append(tuple(spec(k)['xyz_m']))
        peaks.append(spec(k)['hz'])
        tensors.append(np.r_[force(k)[0],force(k)[1].ravel()])
        old_rocks.append(grid(k))
    for parent, depth in [('T1',768),('T2',1184),('T4',1440)]:
        positions.append((*spec(parent)['xyz_m'][:2],depth))
    for k in confirm.DESIGN:
        y = confirm.sample(k)
        positions.append(tuple(y['xyz_m']))
        peaks.append(float(y['hz']))
        tensors.append(np.r_[y['f'],y['M'].ravel()])
        old_rocks.append(y['ids'])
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
        d.update(split='Z', family=family(k),
                 mechanism='double_couple' if M.any() else 'rotated_force',
                 slow=lo, fast=hi, ppw=ppw, courant=courant,
                 earth_sha256=sha256(q.ids.tobytes()+q.table.astype('<f8').round(10).tobytes()).hexdigest(),
                 nearest_dev_change=min(float(np.mean(q.ids!=a)) for a in old_rocks[:8]))
        reports[k]=d
    assert len({v['earth_sha256'] for v in reports.values()})==len(KEYS)
    return reports


def controls():
    """Evaluate frozen transfer-study methods. Fine fields enter only the scorer."""
    from predict import load_model, predict, SHAPE
    from score import block
    models = {m:load_model(m) for m in METHODS}
    archive = {}
    for k in KEYS:
        q, d = shot(k), WORK/k
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            p=Path(tmp)
            prepare(q,p)
            for name in ('rock.bin','force.txt','case.txt'):
                if (p/name).read_bytes()!=(d/name).read_bytes():
                    raise ValueError(f'Reference input differs at {k} {name}')
            for m in METHODS:
                print('Control',k,m,flush=True)
                forecast,line,_ = predict(m,models[m],q,p)
                np.save(p/(m+'.npy'),forecast)
                if line is not None:
                    archive[k+'_'+m+'_line']=line
                del forecast
            truth=np.fromfile(d/'fine.vol','<f4').reshape(SHAPE)
            archive[k+'_ref']=np.fromfile(d/'fine.line','<f4').reshape(140,96)
            for m in METHODS:
                archive[k+'_'+m+'_e']=block(truth,np.load(p/(m+'.npy'),mmap_mode='r'))
            del truth
    DEST.mkdir(exist_ok=True)
    np.savez_compressed(DEST/'observations.npz',**archive)
    (DEST/'controls.json').write_text(json.dumps(replay(),indent=2,allow_nan=False)+'\n')


def replay():
    from score import metrics
    rows={}
    with np.load(DEST/'observations.npz',allow_pickle=False) as a:
        for k in KEYS:
            rows[k]={}
            assert a[k+'_ref'].shape==(140,96)
            for m in METHODS:
                e=a[k+'_'+m+'_e']
                assert e.shape==(3,70,3) and np.all(e>=0)
                np.testing.assert_array_equal(e[0],a[k+'_fixed_e'][0])
                line=None if m=='fno' else a[k+'_'+m+'_line']
                if line is not None:assert line.shape==(140,96)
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
    print('Verified all six designs and 30 archived control scores.')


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
