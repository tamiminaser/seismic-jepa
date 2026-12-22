"""Offline direct-motion fit from training responses only.

For a force f and radial direction n, estimate
   u(t, r) = A(t,r) f + B(t,r) (n.f) n .
The two orthogonal regressors f - (n.f)n and (n.f)n give independent
least-squares statistics at each exact radius. Smooth the transverse and
radial amplitudes with even cubic splines and tie their value at r=0.
A compact cosine window limits leakage from later reflections. No speed or
arrival time is used in the fit. This is a local component, not a separated
physical P or S field.
"""
from pathlib import Path
import json
import numpy as np

WORK = Path(__file__).resolve().parents[1]/'.runs'/'mobile'
T = (np.arange(80)-19)*.04
R = np.arange(321)*8.
DX = 32
MAX_RADIUS = 2048
NSHELL = (MAX_RADIUS//DX)**2 + 1
NMODES = MAX_RADIUS//DX + 2


def _geometry(d):
    x, y, z = d['xyz']
    # Training volume starts at (-256, -256, 64) m, spacing 64 m.
    kz, jy, ix = np.ogrid[2:80:2, -8:104:2, -8:104:2]
    return np.stack(np.broadcast_arrays(ix-x, jy-y, kz-z), axis=-1).reshape(-1,3)


def _accumulate(d, weights, rhs):
    offset = _geometry(d)
    shell = np.einsum('ij,ij->i',offset,offset)
    retain = np.flatnonzero(shell < NSHELL)
    shell = shell[retain]
    f = np.asarray(d['f'])
    # Define the radial projection as zero at r=0.
    n = offset[retain]/np.sqrt(np.maximum(1,shell))[:,None]
    radial = n*(n@f)[:,None]
    history = np.memmap(WORK/d['key']/'train.vol','<f4','r',shape=(80,39*56*56,3))
    regressors = (f-radial, radial)
    for i,b in enumerate(regressors):
        weights[i] += np.bincount(shell, np.einsum('ij,ij->i',b,b), minlength=NSHELL)
    for t,u in enumerate(history):
        v = u[retain]
        for i,b in enumerate(regressors):
            rhs[i,:,t] += np.bincount(shell, np.einsum('ij,ij->i',v,b), minlength=NSHELL)


def _basis(r):
    # Cardinal cubic B-spline, 32 m knots, even continuation through r=0.
    u = np.minimum(r,MAX_RADIUS)/DX
    j = np.floor(u).astype(int)
    a = u-j
    out = np.zeros((len(r),NMODES))
    for k,v in enumerate([(1-a)**3, 4-6*a*a+3*a**3, 1+3*a+3*a*a-3*a**3, a**3]):
        out[np.arange(len(r)),np.minimum(abs(j+k-1),NMODES-1)] += v/6
    return out


def _taper(v):
    return .5*(1+np.cos(np.pi*np.clip(v,0,1)))


def fit(indices):
    """Return float64 A and B of shape (80,321), t=-0.76:0.04:2.4 s, r=0:8:2560 m."""
    indices = list(map(int,indices))
    if not indices or min(indices)<0 or len(set(indices))!=len(indices):
        raise ValueError('Pass a nonempty sequence of distinct training indices')
    weights = np.zeros((2,NSHELL))
    rhs = np.zeros((2,NSHELL,len(T)))
    vp = None
    for i in indices:
        key = f'B{i:02d}'
        d = json.loads((WORK/key/'ready').read_text())['design']
        if d['key']!=key or (vp is not None and vp != d['vp']):
            raise ValueError('Expected a single Vp and matching training IDs')
        vp = d['vp']
        _accumulate(d,weights,rhs)

    b = _basis(DX*np.sqrt(np.arange(NSHELL)))
    # Interior smoothness penalty is negligible where observations are dense.
    regularizer = np.diff(np.eye(NMODES),n=2,axis=0)
    penalty = len(indices)*(1e-4*regularizer.T@regularizer + 1e-11*np.eye(NMODES))
    mat = np.zeros((2*NMODES+1,2*NMODES+1))
    target = np.zeros((len(mat),len(T)))
    for i in (0,1):
        s = slice(i*NMODES,(i+1)*NMODES)
        mat[s,s] = b.T@(weights[i,:,None]*b) + penalty
        target[s] = b.T@rhs[i]
        mat[-1,s] = mat[s,-1] = (1-2*i)*b[0]
    params = np.linalg.solve(mat,target)[:-1].reshape(2,NMODES,len(T))
    a, longitudinal = (params.transpose(0,2,1)@_basis(R).T)
    window = _taper((R-1000)/1000)*_taper((T[:,None]-.32-.00055*R)/.26)
    b = (longitudinal-a)*window
    b[:,0] = 0.
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError('Nonfinite radial fit')
    return a*window,b
