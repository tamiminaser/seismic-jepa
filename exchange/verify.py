"""Graph locality, linearity, feature-only transfer and end-to-end inference."""
import json
import numpy as np
from cases_new import shot
from propagate import Forecaster,load,lift
from blocks import OUT, N, DIM, pack, unpack, geometry
from graph import ARMS, SEEDS, WIDTH

def verify():
    rng=np.random.default_rng(1005)
    basis=np.load(OUT/'basis.npy')
    np.testing.assert_allclose(basis.T@basis,np.eye(WIDTH),rtol=2.e-6,atol=2.e-6)
    # Check the latent-to-latent contraction against explicitly decoding four
    # random frames, which is used here as a unit test only.
    D=rng.normal(size=(5,39*48*48*3)).astype('f')
    z=rng.normal(size=(4,5)).astype('f')
    v=(z@D).reshape(4,39,48,48,3)
    np.testing.assert_array_equal(v,unpack(pack(v)))
    actual=lift(z,D,basis)
    expected=pack(v)[0]@basis
    assert np.linalg.norm(actual-expected)/np.linalg.norm(expected)<1.e-5
    # Perturb exactly one interior token. The directed graph can move
    # information by at most one block along any axis per update.
    xyz=geometry()
    i=3*64+3*8+3
    d=np.max(abs(xyz-xyz[:,i:i+1]),axis=0)
    state=np.zeros((N,WIDTH),'f')
    state[i]=rng.normal(size=WIDTH)
    probe=rng.normal(size=state.shape).astype('f')
    growth=json.loads((OUT/'growth.json').read_text())
    for arm in ARMS:
        for s in SEEDS:
            net=load(arm,s)
            a=net.step(state,.15)
            a2=net.step(a,.15)
            np.testing.assert_array_equal(a[d>1],0.)
            np.testing.assert_array_equal(a2[d>2],0.)
            if arm=='isolated':
                np.testing.assert_array_equal(a[d>0],0.)
            elif not np.all(np.linalg.norm(a[d==1],axis=1)>0):
                raise ValueError('Missing neighbor exchange')
            b=net.step(probe,.15)
            e=net.step(state+probe,.15)-a-b
            assert np.linalg.norm(e)<1.e-5*np.linalg.norm(b)
            for trace in growth[f'{arm}_{s}'].values():
                assert len(trace)==100 and np.isfinite(trace).all()
    print('Verified transition locality and linearity, basis and global-to-local transfer.')
    f=Forecaster()
    q=shot('P1')
    init=f.initialize(q)
    net=load()
    u,b=f.predict(init,net,100)
    with np.load(OUT/'observations.npz') as data:
        for y,key in [(b,'gather'),(u[89,:,24,:,2],'section')]:
            target=data['P1_jepa_17_'+key]
            assert np.linalg.norm(y-target)/np.linalg.norm(target)<1.e-4
    print('Verified the P1 forecast from packaged weights and shot input.')

if __name__=='__main__':verify()
