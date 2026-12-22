"""Verify the training recurrence, source dependence and independent deployment."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import numpy as np
import torch
from fit import rollout
from evaluate import OUT, models,write,check
from model import drive
from cases import shot
from dataclasses import replace

def test():
    nets=models()
    result={}
    for name,net in nets.items():
        u=drive(1.56,100)
        z=net.sequence(u)
        assert np.array_equal(z[:70],net.sequence(u[:70]))
        late=u.copy()
        late[46:]=0.
        assert np.array_equal(net.sequence(late)[:46],z[:46])
        np.testing.assert_array_equal(net.sequence(u*0),0)
        parallel=rollout(*map(torch.tensor,(net.A,net.B,u[None])))[0].numpy()
        np.testing.assert_allclose(z,parallel,rtol=1e-8,atol=1e-12)
        np.testing.assert_allclose(net.D@net.D.T,np.eye(len(net.D)),atol=1e-11)
        rad=max(abs(np.linalg.eigvals(net.A)))
        assert rad<1
        # Stability alone says nothing about the unseen tail of the record.
        response=net.sequence(drive(1.56,1000))
        assert np.isfinite(response).all()
        result[name]=dict(radius=rad,peak_1000=float(np.linalg.norm(response,axis=1).max()),
                          final_1000=float(np.linalg.norm(response[-1])))
    net=nets['jepa30_17']
    q=shot('H1')
    basis_forces=[net.predict(replace(q,f=f),n=40)[0] for f in np.eye(3)]
    x=net.predict(q,n=40)[0]
    residual=sum(y*a for a,y in zip(q.f,basis_forces))-x
    result['linearity']=np.linalg.norm(residual.ravel())/float(np.linalg.norm(x.ravel()))
    assert result['linearity']<1e-5
    with tempfile.TemporaryDirectory() as d:
        # Only NumPy, model.py, the three bases and A, B, D enter deployment.
        tmp=Path(d)
        (tmp/'results').mkdir()
        shutil.copyfile(OUT.parent/'model.py',tmp/'model.py')
        for i in range(3):
            shutil.copy(OUT/f'axis{i}.npy',tmp/'results')
        np.savez(tmp/'results'/'jepa.npz',A=net.A,B=net.B,D=net.D)
        s=shot('H3')
        np.savez(tmp/'case.npz',xyz_m=s.xyz_m,ids=s.ids,table=s.table,f=s.f,hz=s.hz,M=s.M)
        subprocess.run([sys.executable,'-E','-c',"""from types import SimpleNamespace
import numpy as np
from model import Forecaster
with np.load("case.npz") as z:
    q=SimpleNamespace(**z)
u,l=Forecaster("jepa").predict(q)
np.savez("run.npz",line=l,energy=np.square(u.astype(float)).sum((1,2,3)),section=u[39,:,24,:,2])"""],cwd=d,check=True)
        with np.load(tmp/'run.npz') as z,np.load(OUT/'observations.npz') as r:
            for label,expected in [('line',r['H3_jepa30_17_line']),('energy',r['H3_jepa30_17_energy'][1]),
                                   ('section',r['H3_jepa30_17_slice'])]:
                np.testing.assert_allclose(z[label],expected,rtol=1e-4,atol=2.e-5)
    result['linearity']=float(result['linearity'])
    return result

if __name__=='__main__':
    tests=test()
    if '--build' in sys.argv:write('checks',tests)
    archived=json.loads((OUT/'checks.json').read_text())
    # Floating-point superposition residuals can differ across BLAS builds.
    for row in (archived,tests):assert row.pop('linearity')<1e-5
    check(tests,archived)
    print('Verified causal recurrence, 1,000-step boundedness, superposition and isolated deployment')
