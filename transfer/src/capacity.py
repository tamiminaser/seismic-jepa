"""Projection diagnostics. No extra targets enter training or prediction."""
import argparse
import json
import time

import numpy as np
from cases3d import OUT, WORK, TEST, force, prepare, spec
from predict import SHAPE, native

ORIENTATIONS = ['X01','X05','X09']
METHODS = ('modal_field','modal_ema')
NT = SHAPE[0]
N = int(np.prod(SHAPE[1:4]))
KEPT = slice(1,17)


def spectrum(y):
    """One-sided isometric DFT of a real trace, time along its last axis."""
    if y.shape[-1] != NT or not np.isrealobj(y):
        raise ValueError('Expected real 70-frame traces')
    ft = np.fft.rfft(y.astype('d',copy=False),axis=-1,norm='ortho')
    ft[...,1:-1] *= np.sqrt(2.)  # conjugate pairs, excluding DC and Nyquist
    return ft


def bands(ft):
    power = ft.real**2 + ft.imag**2
    return np.stack((power[...,0],power[...,KEPT].sum(-1),
                     power[...,17:].sum(-1)),axis=-1)


def blocks(y):
    return bands(spectrum(y))


def complete_basis(f):
    """Rows are three force directions in Cartesian coordinates."""
    f = np.asarray(f,dtype=float)
    u = np.cross(f,[0.,0.,1.])
    if np.linalg.norm(u) < 1e-12:
        u = np.cross(f,[1.,0.,0.])
    u /= np.linalg.norm(u)
    F = np.stack([f,u,np.cross(f,u)])
    np.testing.assert_allclose(F@F.T,np.eye(3),rtol=0,atol=1e-12)
    return F


def basis(key):
    return complete_basis(force(key)[0])


def extra(key):
    if key not in ORIENTATIONS:
        raise ValueError(key)
    f = basis(key)
    times = []
    for i in (1,2):
        d = WORK/(key+'-aux'+str(i))
        prepare(key,d)
        np.savetxt(d/'force.txt',np.r_[f[i],np.zeros(9)])
        print(time.strftime('%H:%M:%S'),key,i,flush=True)
        _,_,t = native(d,'fine',None)
        times.append(t)
    return times


def rotations(x,y):
    """Map Cartesian components into local radial, transverse, depth axes."""
    phi = np.arctan2(y,x)
    R = np.zeros((len(x),3,3))
    R[:,0,0] = R[:,1,1] = np.cos(phi)
    R[:,0,1] = np.sin(phi)
    R[:,1,0] = -np.sin(phi)
    R[:,2,2] = 1
    return R,(x==0)&(y==0)


def coordinates(samples,F,R):
    # Input [time, site, displacement, shot]. Y = G F^T, so G = Y F.
    g = R @ (samples @ F) @ R.swapaxes(-1,-2)
    return spectrum(g.transpose(1,2,3,0))


def angular_projection(g,on_axis):
    """Orthogonal projection in [site, displacement, force, frequency]."""
    a = g.copy()
    a[:,[0,1,1,2],[1,0,2,1],:] = 0
    mean = (g[on_axis,0,0]+g[on_axis,1,1])*.5
    a[on_axis,0,0] = a[on_axis,1,1] = mean
    a[on_axis,0,2] = a[on_axis,2,0] = 0
    return a


def reference_projection(samples,F,R,on_axis):
    g = coordinates(samples,F,R)
    a = angular_projection(g,on_axis)
    energy = np.stack([bands(x).sum(axis=(0,1,2)) for x in (a,g-a)])
    return energy,a[...,KEPT].copy()


def direction_energy(x):
    return np.einsum('tijk,tijk->k',x,x,dtype='d')


def norm2(x):
    return float(np.vdot(x.ravel(),x.ravel()).real)


def forecast_errors(pred,samples,F,R,on_axis,target):
    """Evaluate error directly and inside the joint subspace independently."""
    g = coordinates(pred,F,R)
    a = angular_projection(g[...,KEPT],on_axis)
    excess = norm2(a-target)
    g[...,KEPT] -= a
    # Store the complement energy too, to check membership at float32 accuracy.
    return np.r_[direction_energy(pred-samples),excess,norm2(g),norm2(a)]


def statistics(totals,energy):
    total = float(energy.sum())
    err = totals[:3]
    excess,leak,represented = totals[3:]
    row = dict(error_energy=err.tolist(),excess_energy=float(excess),
               pooled=float(np.sqrt(err.sum()/total)),excess=float(np.sqrt(excess/total)),
               leakage_fraction=float(leak/(leak+represented)) if leak+represented else 0.)
    verify_statistics(row,energy)
    return row


def verify_statistics(row,energy):
    total = energy.sum()
    e = np.array(row['error_energy'])
    v = np.r_[e,row['excess_energy'],row['pooled'],row['excess'],row['leakage_fraction']]
    if e.shape!=(3,) or not np.isfinite(v).all() or (v<0).any():
        raise ValueError('Invalid tensor diagnostics')
    if row['leakage_fraction']>1e-11:
        raise ValueError('Predicted energy outside the modal subspace')
    np.testing.assert_allclose(row['pooled']**2,e.sum()/total,rtol=1e-11)
    np.testing.assert_allclose(row['excess']**2,row['excess_energy']/total,rtol=1e-11)
    # Predicted samples are float32. The identity is exact in real arithmetic.
    np.testing.assert_allclose(row['pooled']**2,1-energy[0,1]/total+row['excess']**2,
                               rtol=1e-6,atol=2e-7)


def tensor(key,models):
    """Score all three directions, streaming points to limit peak memory."""
    import modal
    paths = [WORK/key/'fine.vol']+[WORK/(key+'-aux'+str(i))/'out.vol' for i in (1,2)]
    refs = [np.memmap(p,'<f4','r',shape=(NT,N,3)) for p in paths]
    xyz = modal.points()
    x0,y0,_ = spec(key)['xyz_m']
    R,on = rotations(xyz[:,0].astype('d')-x0,xyz[:,1].astype('d')-y0)
    F = basis(key)
    for p,f in zip(paths[1:],F[1:]):
        np.testing.assert_allclose(np.loadtxt(p.parent/'force.txt').ravel(),
                                   np.r_[f,np.zeros(9)],rtol=0,atol=1e-12)
    energy = np.zeros((2,3))
    raw = np.zeros(3)
    totals = {mode:np.zeros(6) for mode in models}
    for i in range(0,N,4096):
        sl = slice(i,i+4096)
        frame = F,R[sl],on[sl]
        samples = np.stack([u[:,sl,:] for u in refs],axis=-1).astype('d')
        q,target = reference_projection(samples,*frame)
        energy += q
        raw += direction_energy(samples)
        for mode,model in models.items():
            # The original shot retains the default public mechanism. Only
            # the auxiliary shots override the force. No reference inputs.
            pred = np.stack([modal._infer(model,key,xyz[sl],False,force_override=f)
                             for f in (None,F[1],F[2])],axis=-1)
            totals[mode] += forecast_errors(pred,samples,*frame,target)
    np.testing.assert_allclose(energy.sum(),raw.sum(),rtol=1e-9)
    return energy,raw,{m:statistics(t,energy) for m,t in totals.items()}


def time_bands(key):
    u = np.memmap(WORK/key/'fine.vol','<f4','r',shape=(NT,N*3))
    energy = np.zeros(3)
    for i in range(0,u.shape[1],16384):
        energy += blocks(u[:,i:i+16384].T).sum(axis=0)
    return energy


def compute():
    import modal
    import torch
    torch.set_num_threads(2)
    models = {m:modal.load_model(m) for m in METHODS}
    data = {}
    for k in TEST:
        data[k] = time_bands(k).tolist()
    for k in ORIENTATIONS:
        print('Tensor projections and predictions',k,flush=True)
        energy,raw,rows = tensor(k,models)
        data[k+'_joint'] = energy.tolist()
        data[k+'_energy'] = raw.tolist()
        for m,row in rows.items():
            data[k+'_'+m] = row
    (OUT/'capacity.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    return data


def synthetic_audit():
    """Two sites, one oblique and one axial, with known energies and phases."""
    n = np.arange(NT)
    phase = 2*np.pi*n/NT
    g = np.zeros((NT,2,3,3))
    g[:,0,0,2] = np.cos(3*phase+.37)         # RZ
    g[:,0,1,2] = 2*np.sin(3*phase-.51)       # TZ, forbidden
    g[:,0,2,0] = 2+3*np.cos(16*phase)        # upper retained bin and DC
    g[:,0,1,1] = 4*np.cos(17*phase)
    g[:,0,0,1] = -1+2*(-1.)**n               # forbidden DC and Nyquist
    g[:,1,0,0] = np.cos(7*phase)
    g[:,1,1,1] = 3*np.cos(7*phase)
    g[:,1,2,0] = 2*np.sin(7*phase)           # ZR forbidden on axis
    g[:,1,2,2] = 2*np.sin(3*phase)
    # Construct a valid prediction by hand with one quarter-cycle RZ error.
    p = np.zeros_like(g)
    p[:,0,0,2] = np.cos(3*phase+.37+np.pi/2)
    p[:,0,2,0] = 3*np.cos(16*phase)
    p[:,1,0,0] = p[:,1,1,1] = 2*np.cos(7*phase)
    p[:,1,2,2] = 2*np.sin(3*phase)
    # Generate lab-frame observations independently of the rotation code.
    axes = np.array([[[.6,.8,0],[-.8,.6,0],[0,0,1]],np.eye(3)])
    R,on = rotations(np.array([3.,0.]),np.array([4.,0.]))
    np.testing.assert_allclose(R,axes,atol=1e-15)
    for F in (np.eye(3),complete_basis(np.array([2.,-3.,6.])/7)):
        def observe(a):
            return np.einsum('pri,tprs,psj,kj->tpik',axes,a,axes,F)
        samples = observe(g)
        energy,target = reference_projection(samples,F,R,on)
        np.testing.assert_allclose(energy,[[280,770,560],[70,350,280]],atol=1e-10,rtol=0)
        np.testing.assert_allclose(target[0,0,2,2],np.sqrt(35)*np.exp(.37j),atol=1e-12,rtol=0)
        np.testing.assert_allclose(target[1,0,0,6],2*np.sqrt(35),atol=1e-12,rtol=0)
        np.testing.assert_allclose(target[1,2,0],0,atol=1e-12)
        np.testing.assert_allclose(target[0,1,2],0,atol=1e-12)
        totals = forecast_errors(observe(p),samples,F,R,on,target)
        row = statistics(totals,energy)
        np.testing.assert_allclose([sum(row['error_energy']),row['excess_energy']],
                                   [1610,70],rtol=0,atol=1e-10)
        np.testing.assert_allclose(row['leakage_fraction'],0,atol=1e-25)
    print('Synthetic orientation, axial regularity, phase and projection checks passed.')


def audit():
    synthetic_audit()
    archive = json.loads((OUT/'capacity.json').read_text())
    with np.load(OUT/'observations.npz') as all_data:
        for k in TEST:
            e = np.array(archive[k])
            ref = all_data[k+'_fixed_e'][0].sum()
            np.testing.assert_allclose(e.sum(),ref,rtol=1e-8)
            for mode in ['modal_field','modal_ema','modal_jepa','modal_future']:
                if all_data[k+'_'+mode+'_e'][2].sum()<e[0]+e[2]-1.e-5*ref:
                    raise ValueError('Time floor violation: '+k+' '+mode)
        for k in ORIENTATIONS:
            g = np.array(archive[k+'_joint'])
            np.testing.assert_allclose(g.sum(),sum(archive[k+'_energy']),rtol=1e-9)
            np.testing.assert_allclose(archive[k+'_energy'][0],sum(archive[k]),rtol=1e-8)
            print(k,'Temporal, angular, joint floors (%)',
                  100*np.sqrt(np.array([g[:,[0,2]].sum(),g[1].sum(),g.sum()-g[0,1]])/g.sum()))
            for mode in METHODS:
                row = archive[k+'_'+mode]
                verify_statistics(row,g)
                np.testing.assert_allclose(row['error_energy'][0],all_data[k+'_'+mode+'_e'][2].sum(),
                                           rtol=2e-6,atol=0)
                print(k,mode,'pooled and in-subspace excess (%)',
                      100*row['pooled'],100*row['excess'])
    print('12 temporal projections and 3 full tensor decompositions checked.')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    p.add_argument('--extra',action='store_true')
    p.add_argument('--wait',action='store_true')
    p.add_argument('--synthetic',action='store_true')
    args = p.parse_args()
    if args.synthetic:
        synthetic_audit()
    elif args.extra:
        times = {}
        for k in ORIENTATIONS:
            if args.wait:
                while not (WORK/k/'fixed.time').exists():
                    time.sleep(3)
            times[k] = extra(k)
        (OUT/'extra_seconds.json').write_text(json.dumps(times,indent=2)+'\n')
    elif args.check:
        audit()
    else:
        compute()
