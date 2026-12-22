"""Archive one value per temporal DFT bin and shot for retrospective basis tests."""
import argparse
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT/'paper'/'results'
TRANSFER = ROOT/'transfer'/'results'
WORK = ROOT/'.runs'/'transfer'
SHOTS = ['X%02d'%i for i in range(1,13)]
SOURCE = RESULTS/'spectra.json'


def collect():
    """Sum squared norms over the 89,856 sites and three displacement components."""
    out={}
    for k in SHOTS:
        file=WORK/k/'fine.vol'
        assert file.stat().st_size==70*39*48*48*3*4
        x=np.memmap(file,'<f4','r',shape=(70,39*48*48*3))
        energy=np.zeros(36)
        for i in range(0,x.shape[1],8192):
            a=np.fft.rfft(x[:,i:i+8192].T.astype('d'),axis=-1,norm='ortho')
            energy+=(a.real**2+a.imag**2).sum(axis=0)
        energy[1:-1]*=2
        out[k]=energy.tolist()
    validate(out)
    SOURCE.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


def validate(data):
    capacity=json.loads((TRANSFER/'capacity.json').read_text())
    assert list(data)==SHOTS
    with np.load(TRANSFER/'observations.npz') as archive:
        arr=np.array([data[k] for k in SHOTS])
        assert arr.shape==(12,36) and np.isfinite(arr).all() and (arr>=0).all()
        for k,e in zip(SHOTS,arr):
            np.testing.assert_allclose([e[0],e[1:17].sum(),e[17:].sum()],capacity[k],rtol=1e-9)
            np.testing.assert_allclose(e.sum(),archive[k+'_fixed_e'][0].sum(),rtol=1e-9)
    return arr


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--collect',action='store_true',help='Re-extract from full FD volumes')
    a=p.parse_args()
    if a.collect:collect()
    validate(json.loads(SOURCE.read_text()))
    print('Verified every temporal spectrum against the archived three bands and total energy.')
