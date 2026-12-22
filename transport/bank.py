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

DEST = HERE/'bank'
# x, y, depth (nodes), frequency, rotation, force or slip normal, rake seed
DESIGN = {
    'W1': (51, 61, 18, 1.69, 17, (4., 6., -5.), None),
    'W2': (34, 49, 39, 1.31, -47, (2., -2., 5.), (-3., 1., 4.)),
    'W3': (63, 53, 41, 2.19, 81, (-5., 7., 2.), None),
    'W4': (43, 27, 14, 1.73, -23, (5., 3., 1.), (1., -5., 2.)),
    'W5': (26, 41, 26, 1.58, 43, (3., -4., 7.), None),
    'W6': (54, 64, 31, 1.91, 134, (5., -6., 2.), (2., 4., -3.))
}
KEYS = tuple(DESIGN)


def family(key):
    return ('karst','caldera','clinoforms')[KEYS.index(key)//2]


def shot(key):
    """Analytic solid VTI realizations. Coordinates are in km with depth positive."""
    i = KEYS.index(key)
    sx, sy, sz, hz, angle, direction, tangent = DESIGN[key]
    z, y, x = np.ogrid[:80,:96,:96]
    z, y, x = .032*z, .032*y-1.536, .032*x-1.536
    a = np.deg2rad(angle)
    u, v = x*np.cos(a)+y*np.sin(a), y*np.cos(a)-x*np.sin(a)
    drape = np.clip((z-.12)/.67,0,1)
    datum = .05*np.sin(2.1*u+1.7*v+i)+.04*v
    if family(key)=='karst':
        # Buried limestone pavement. Collapse structures are filled with
        # low-velocity sediment, with local sag of the overburden.
        sink = np.zeros_like(u)
        for j in range(11):
            x0 = 1.32*np.sin(5.13*j+1.65*i)
            y0 = 1.22*np.cos(2.42*j+.39*i)
            radius = .19+.095*np.cos(j+i)**2
            r2 = ((u-x0)**2+1.4*(v-y0)**2)/radius**2
            sink = np.maximum(sink,np.exp(-r2))
        h=z-drape*(datum+.115*sink)
        ids=np.array([0,1,3,4,6,7,5,7,8],dtype='u1')
        unit=ids[np.digitize(h,[.155,.38,.69,.88,1.43,1.66,1.83,2.29])]
        unit[(h>=.88)&(h<.88+.52*sink)] = 2
    elif family(key)=='caldera':
        # Elliptical ring faults offset a fast basement. Low velocity
        # sediments infill the depression around a central resurgent dome.
        r=np.hypot((u+.11*np.sin(v*4+i))/(1.12+.05*(i-2)),v+.12*(i-2))
        depth = .37*(r<.92)+.24*(r<.74)-.46*np.exp(-(r/.33)**2)
        basement=1.33+datum+depth
        h=z-drape*(datum+depth*.45)
        ids=np.array([0,1,3,4,5,7],dtype='u1')
        unit=ids[np.digitize(h,[.14,.42,.66,.93,1.24])]
        unit[(z>.69+datum)&(z<basement-.19)&(r<.75)] = 3
        unit[(z>basement-.19)&(r<.92)] = 5
        unit[z>=basement] = 8
    else:
        # Prograding sigmoidal foresets with along-strike relief. The
        # sandy cores pinch out between the shelf and the distal toes.
        h=z-drape*datum
        ids=np.array([0,1,4,7,6,8],dtype='u1')
        unit=ids[np.digitize(h,[.14,.44,1.79,2.05,2.29])]
        for j in range(5):
            dx=u+.18*np.sin(2*v+i+.37*j)-.46*(j-2)
            center=.71+.073*(4-j)+.70*np.tanh(dx/.49)*.5+.35
            half=.14*np.exp(-((dx-.10)/.71)**2)
            unit[np.abs(h-center)<half]=5 if j%2 else 2
    table=materials('T1')
    phi=np.arange(10)*.89+i*.91+.31
    table[:,0]*=1+.021*np.cos(phi)
    table[:,1]=np.maximum(1280.,table[:,1]*(1+.02*np.sin(1.3*phi)))
    table[:,2]*=1+.028*np.cos(phi*.97)
    table[:,3:]*=1+.18*np.sin(phi[:,None]+np.arange(3))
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
        print('Complete',k,sec,flush=True)


TRANSFER = ('fixed','field','fno')
GRAPH = ('structured_initial','structured_field','structured_jepa')
PATCH = ('tokens_jepa','tokens_pod','tokens_jepa_mean')
METHODS = TRANSFER + GRAPH + PATCH


def metadata():
    """Check against prior T/V/X/D/Y/Z inputs before reading any waveforms."""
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
    sys.path.insert(0,str(ROOT/'wave'))
    import blind
    for key in blind.KEYS:
        q = blind.shot(key)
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
        d.update(split='W', family=family(k),
                 mechanism='double_couple' if M.any() else 'rotated_force',
                 slow=lo, fast=hi, ppw=ppw, courant=courant,
                 earth_sha256=sha256(q.ids.tobytes()+q.table.astype('<f8').round(10).tobytes()).hexdigest(),
                 nearest_previous_change=min(float(np.mean(q.ids!=a)) for a in old_rocks[:previous]),
                 nearest_dev_change=min(float(np.mean(q.ids!=a)) for a in old_rocks[:8]))
        reports[k]=d
    assert len({v['earth_sha256'] for v in reports.values()})==len(KEYS)
    return reports


def coordinates():
    """As sampled by transfer/src/run.cpp. Depth is positive down."""
    return dict(x_m=64*np.arange(48), y_m=64*np.arange(48),
                z_m=64*np.arange(1,40), volume_time_s=(np.arange(70)-19)*.04,
                receiver_x_m=32*np.arange(96), receiver_y_m=1536, receiver_z_m=160,
                receiver_time_s=(np.arange(140)-39)*.02)


def controls():
    """Evaluate frozen transfer and wave-study methods. Fine fields enter only the scorer."""
    from predict import load_model, predict, SHAPE
    from score import block
    sys.path.insert(0,str(ROOT/'wave'))
    from model import rollout
    import tokens
    models = {m:load_model(m) for m in TRANSFER}
    params = json.loads((ROOT/'wave'/'results'/'models.json').read_text())
    graph = {m:params[m.split('_',1)[1]]['weights'] for m in GRAPH}
    patch = {m:tokens.checkpoint(m.split('_',1)[1]) for m in PATCH}
    archive = coordinates()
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
                if m in GRAPH:
                    forecast,line,_,_ = rollout(p,graph[m])
                elif m in PATCH:
                    forecast,_ = tokens.predict(p,patch[m])
                    line=None
                else:
                    forecast,line,_ = predict(m,models[m],q,p)
                if not np.isfinite(forecast).all():
                    raise ValueError(f'Non-finite forecast at {k} {m}')
                np.save(p/(m+'.npy'),forecast)
                if line is not None:
                    archive[k+'_'+m+'_line']=line
                del forecast
            truth=np.fromfile(d/'fine.vol','<f4').reshape(SHAPE)
            archive[k+'_ref']=np.fromfile(d/'fine.line','<f4').reshape(140,96)
            for m in METHODS:
                archive[k+'_'+m+'_e']=block(truth,np.load(p/(m+'.npy'),mmap_mode='r'))
            archive[k+'_reference_energy']=archive[k+'_fixed_e'][0]
            del truth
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
                np.testing.assert_array_equal(e[0],a[k+'_reference_energy'])
                line=None if m in PATCH or m=='fno' else a[k+'_'+m+'_line']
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
