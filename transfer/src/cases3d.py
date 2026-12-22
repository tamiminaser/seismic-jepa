"""Source and geology specification for the joint transfer experiment.

Only inputs are generated here. No wavefield observations or fit parameters.
"""
from dataclasses import dataclass
from pathlib import Path
import sys
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / '.runs' / 'transfer'
OUT = ROOT / 'transfer' / 'results'
sys.path.insert(0, str(ROOT / 'scale' / 'src'))
import earth

TRAIN = [f'T{i}' for i in range(1, 7)]
VALID = ['V1', 'V2']
TEST = [f'X{i:02d}' for i in range(1, 13)]
ALL = TRAIN + VALID + TEST
FAMILIES = ('rift', 'canopy', 'wedge')
# x, y, depth (32 m grid indices), Ricker peak in Hz.
POSITIONS = [
    (23, 39, 12, 1.40), (59, 67, 29, 1.95),
    (48, 37, 40, 2.10), (66, 22, 22, 1.50),
    (60, 25, 18, 1.95), (35, 70, 43, 1.40),
    (27, 53, 30, 1.50), (54, 43, 14, 2.10),
    (50, 61, 46, 1.50), (70, 49, 11, 1.40),
    (30, 26, 15, 1.95), (40, 52, 32, 2.10),
]


@dataclass(frozen=True, eq=False, repr=False)
class InputShot:
    """A supplied shot is separate from all named training and test cases."""
    name: str
    ids: np.ndarray
    table: np.ndarray
    xyz_m: tuple[int, int, int]
    hz: float
    f: np.ndarray
    M: np.ndarray

    def __str__(self):
        return self.name


def load_input(path):
    """Read a numeric Earth model and shot from NPZ, without any waveform data."""
    path = Path(path)
    shapes = dict(ids=(80,96,96), materials=(10,6), xyz_m=(3,), hz=(), f=(3,), M=(3,3))
    archive = np.load(path, allow_pickle=False)
    if not isinstance(archive, np.lib.npyio.NpzFile):
        raise ValueError('Expected an NPZ archive')
    with archive:
        if sorted(archive.files) != sorted(shapes):
            raise ValueError('Expected exactly these NPZ arrays: ' + ', '.join(shapes))
        data = {}
        for name, shape in shapes.items():
            a = archive[name]
            if a.shape != shape or a.dtype.kind not in 'iuf' or not np.isfinite(a).all():
                raise ValueError(f'{name} must contain finite real values with shape {shape}')
            if name == 'ids':
                if a.dtype != np.uint8 or a.max() > 9:
                    raise ValueError('ids must have dtype uint8 and values 0 to 9')
            elif np.max(np.abs(a.astype(float))) > np.finfo(np.float32).max:
                raise ValueError(f'{name} exceeds floating-point range')
            else:
                a = a.astype(float, copy=False)
            a.flags.writeable = False
            data[name] = a

    xyz, hz = data['xyz_m'], float(data['hz'])
    f, M, table = data['f'], data['M'], data['materials']
    if not np.allclose(M, M.T, atol=1.e-12, rtol=1.e-7):
        raise ValueError('M must be symmetric')
    if not (np.any(f) or np.any(M)):
        raise ValueError('Provide a nonzero force or moment')
    # Each active moment column uses two translated sources in the modal encoder.
    margin = 40*np.any(M, axis=0)
    if np.any(xyz%32) or np.any(xyz < margin) or np.any(xyz+margin > [3040,3040,2528]):
        raise ValueError('Place xyz_m on the 32 m grid with room for active moment translations')
    if not 1.3 <= hz <= 2.35:
        raise ValueError('Ricker peak must be 1.3 to 2.35 Hz for this implementation')
    if np.any(table[:,0] <= table[:,1]) or np.any(table[:,1:3] <= 0):
        raise ValueError('Require Vp0 > Vs0 > 0 and positive density in all ten rows')
    try:
        with np.errstate(invalid='raise', over='raise', divide='raise'):
            slow, fast = wave_limits(table)
    except FloatingPointError as exc:
        raise ValueError('Invalid VTI material table') from exc
    if slow/(32*2.78*hz) < 6 or fast*.0025/32*np.sqrt(3)*7/6 >= 1:
        raise ValueError('Input fails the reference sampling or Courant screen')
    return InputShot(path.name, data['ids'], table, tuple(map(int,xyz)), hz, f, M)


def force(key):
    """f and symmetric M for (f + M @ r / sigma) exp(-|r|²/(2 sigma²))."""
    if isinstance(key, InputShot):
        return key.f, key.M
    if key not in TEST:
        source = earth.SHOTS[key][-1]
        if source == 'e':
            return np.zeros(3), np.eye(3)
        return np.eye(3)['xyz'.index(source)], np.zeros((3, 3))
    j = TEST.index(key)
    # Angles in the numerical x,y,z frame with positive depth.
    az = np.deg2rad(23 + 137*j)
    dip = np.deg2rad(19 + 41*j % 53)
    s, c = np.sin(az), np.cos(az)
    u = np.array([c*np.cos(dip), s*np.cos(dip), np.sin(dip)])
    if j % 2 == 0:
        return u, np.zeros((3, 3))
    rake = np.deg2rad(31 + 47*j)
    v = np.cos(rake)*np.array([-s,c,0.]) + np.sin(rake)*np.array(
        [-c*np.sin(dip),-s*np.sin(dip),np.cos(dip)])
    return np.zeros(3), (np.outer(u,v) + np.outer(v,u))/np.sqrt(2)


def spec(key):
    if isinstance(key, InputShot):
        mechanism = ('mixed' if np.any(key.f) else 'moment') if np.any(key.M) else 'force'
        return dict(key=key.name, split='custom', family='custom', xyz_m=list(key.xyz_m),
                    hz=key.hz, mechanism=mechanism, f=key.f.tolist(), M=key.M.tolist())
    if key not in ALL:
        raise KeyError(key)
    if key in TEST:
        j = TEST.index(key)
        x,y,z,hz = POSITIONS[j]
        family = FAMILIES[j//4]
        mechanism = 'double_couple' if j % 2 else 'rotated_force'
        split = 'test'
    else:
        x,y,z,hz,src = earth.SHOTS[key][4:]
        family = 'basin'
        mechanism = 'radial' if src == 'e' else src+'_force'
        split = 'train' if key in TRAIN else 'validation'
    f, M = force(key)
    return dict(key=key, split=split, family=family, xyz_m=[32*x,32*y,32*z],
                hz=hz, mechanism=mechanism, f=f.tolist(), M=M.tolist())


def materials(key):
    """Vertical speeds, density and Thomsen parameters in the order of earth.ROCK."""
    if isinstance(key, InputShot):
        return key.table
    table = np.array([r[1:] for r in earth.ROCK], dtype=float)
    if key in TEST:
        j = TEST.index(key)
        # Deterministic per-unit perturbations. Preserve isotropic salt, and
        # cushion the reference angular speed and sampling limits.
        phase = (j+1)*2.39 + np.arange(10)*1.09
        table[:,0] *= 1 + .024*np.cos(phase)
        table[:,1] *= 1 + .033*np.sin(phase+.54)
        table[:,1] = np.maximum(table[:,1],1280)
        table[:,2] *= 1 + .035*np.sin(phase*1.7)
        table[:,3] *= 1 + .23*np.sin(phase-.1)
        table[:,4] *= 1 + .21*np.cos(phase*.8)
        table[:,5] *= 1 + .24*np.cos(phase+.72)
    return table


def prepare(key, folder):
    """Write fixed-format solver inputs. The source kind in case.txt is unused."""
    q = spec(key)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rock = grid(key)
    if rock.shape != (80,96,96) or rock.dtype != np.uint8 or rock.max()>9:
        raise ValueError('Invalid material map')
    rock.tofile(folder/'rock.bin')
    x,y,z = (v//32 for v in q['xyz_m'])
    with (folder/'case.txt').open('w') as data:
        print(1,x,y,z,q['hz'],'z',file=data)
        np.savetxt(data,materials(key),fmt='%.17g')
    f,M = force(key)
    np.savetxt(folder/'force.txt',np.r_[f,M.ravel()][None,:],fmt='%.17g')
    return rock


def grid(key):
    if isinstance(key, InputShot):
        return key.ids
    if key not in TEST:
        return earth.earth(earth.SHOTS[key])
    family, v = divmod(TEST.index(key),4)
    # Geometric coordinates are in km. Rotate about the center of the block.
    z, yy, xx = np.ogrid[:80,:96,:96]
    z, x, y = z*.032, xx*.032-1.536, yy*.032-1.536
    theta = np.deg2rad([-34, 12, 53, 111][v]+family*16)
    u = x*np.cos(theta) + y*np.sin(theta)
    w = y*np.cos(theta) - x*np.sin(theta)
    shift = [-.27,.19,-.16,.23][v]
    axis = u - shift + .13*np.sin(2*w + v)
    base = .07*np.sin(3*w-v)+.05*u
    load = np.clip((z-.19)/.68,0,1)
    if family == 0:
        # Tilted basin bounded by converging normal faults, plus a cross fault.
        a = axis + .62+.07*v - .255*z
        b = axis - .68+.23*z + .04*np.sin(w)
        throw = (.26+.058*v)*((a>0)&(b<0))
        rollover = .17*np.exp(-((axis+.21)/.54)**2)
        cross = .125*(w>.33-.21*z+.08*axis)
        burial = base+load*(throw+rollover+cross)
    elif family == 1:
        # Erosion and drape above a lateral salt sheet and offset feeder.
        dome = np.exp(-(.85*axis**2+1.5*w**2))
        burial = base - .37*load*dome + .09*np.sin(2*u+v)
    else:
        # An imbricate stack with a regional dip and repeated thrust slices.
        s = axis + (1.12+.16*v)*z+.12*np.sin(2*w-v)
        relief = .21*(s>1.00) + .31*(s>2.12) + .24*(s>3.38)
        burial = base+load*(.27*u + .25*z-relief+.10*np.sin(4*s))
    depth = z-burial
    # Variable-thickness beds pinch out at a shallow erosional unconformity.
    unit = np.full(depth.shape,8,dtype=np.uint8)
    for roof,code in [(2.28,7),(1.86,6),(1.59,7),(1.31,1),(1.15,5),(.94,4),(.68,3),(.47,1)]:
        unit[depth<roof+.052*np.sin(roof*3+2*w+u)] = code
    surface = .28+.038*np.cos(3*w+v)+.043*np.sin(3*u)
    unit[z<surface] = 1
    unit[z<.135+.024*np.cos(2*x-y)] = 0
    if family == 0:
        unit[(z>.36)&(z<.77+.05*np.cos(w))&(np.abs(axis-.11*w)<.27)] = 2
    elif family == 1:
        top = .71+.088*v+.09*np.cos(3*axis+2*w)
        radius = ((axis+.12)/(.88+.08*v))**2+((w+.07*v)/.82)**2
        sheet = (radius<1)&(z>top)&(z<top+.48*(1-radius))
        stem = ((axis-.27-.13*np.sin(3*z))/.32)**2+((w+.19)/(.26+.04*v))**2
        unit[sheet|((z>top+.12)&(stem<1))] = 9
    else:
        unit[(z>surface)&(z<surface+.22)&(w<-.22+.18*np.sin(3*u))] = 2
    return unit


def wave_limits(table):
    """Christoffel phase speeds over the VTI quadrant, after scale/src/sampling.py."""
    angle = np.linspace(0,np.pi/2,9001)
    s,c = np.sin(angle),np.cos(angle)
    slow,fast = np.inf,0.
    for vp,vs,rho,eps,delta,gamma in table:
        c33,c44 = vp**2,vs**2
        c11,c66 = c33*(1+2*eps),c44*(1+2*gamma)
        c13 = np.sqrt((c33-c44)*(c33-c44+2*delta*c33))-c44
        if not (rho>0 and c44>0 and c66>0 and (c11-c66)*c33>c13**2):
            raise ValueError('Non-positive VTI stiffness')
        x,y = c11*s*s+c44*c*c,c33*c*c+c44*s*s
        b = np.hypot(x-y,2*(c13+c44)*s*c)
        fast = max(fast,np.sqrt(((x+y+b)/2).max()))
        slow = min(slow,np.sqrt(np.minimum((x+y-b)/2,c66*s*s+c44*c*c).min()))
    return float(slow),float(fast)


def audit():
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    ids = {k:grid(k) for k in ALL}
    assert len(set(tuple(spec(k)['xyz_m']) for k in ALL))==len(ALL)
    assert not set(spec(k)['hz'] for k in TEST) & set(spec(k)['hz'] for k in TRAIN+VALID)
    assert len(set(materials(k).tobytes() for k in TEST))==len(TEST)
    for k in ALL:
        assert ids[k].dtype==np.uint8 and ids[k].shape==(80,96,96) and ids[k].max()<10
        assert all(not np.array_equal(ids[k],ids[j]) for j in ALL if k!=j)
        meta = spec(k)
        lo,hi = wave_limits(materials(k))
        assert lo>=1280-1.e-7 and hi<=5400
        ppw = lo/(32*2.78*meta['hz'])
        courant = hi*.0025/32*np.sqrt(3)*7/6
        assert ppw >= 6. and courant<1.
        f,M = force(k)
        np.testing.assert_allclose(M,M.T,atol=1e-12)
        if k in TEST:
            x,y,z = meta['xyz_m']
            assert min(x,y,3040-x,3040-y)>=550 and 320<=z<=1550
            if meta['mechanism']=='double_couple':
                np.testing.assert_allclose(f,0.)
                np.testing.assert_allclose(np.linalg.eigvalsh(M),np.array([-1.,0,1.])/np.sqrt(2),atol=1e-12)
                assert np.linalg.norm(M-np.diag(np.diag(M)))>.1
            else:
                np.testing.assert_allclose(M,0.)
                np.testing.assert_allclose(np.linalg.norm(f),1.,atol=1e-12)
                assert np.min(np.abs(f))>1e-3
            changed = min(float(np.mean(ids[k]!=ids[j])) for j in TRAIN+VALID)
        else:
            changed = None
        yield dict(**meta, slow=lo,fast=hi,ppw=ppw,courant=float(courant),
                   changed_fraction=changed)


if __name__=='__main__':
    print(json.dumps(list(audit()),indent=2,allow_nan=False))
