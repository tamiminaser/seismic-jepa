"""Optional independent spatial round trip from regenerated FD output."""
import argparse
import numpy as np
from model.graph import load, pack, unpack
from model.train import ref
from reconstruction.analyze import ROOT, error
from run_study import sums

def replay(key, basis, archive):
    field = ref(key,'vol')
    # Scale by 5 and its inverse cancel in an immediate round trip.
    decoded = unpack((pack(field) @ basis) @ basis.T)
    computed = error(sums(field,decoded))
    original = error(archive[key+'__projection_v'])
    components = [error(sums(field[...,i],decoded[...,i])) for i in range(3)]
    print(key,*(f'{v:.6f}' for v in [computed,original,*components]),flush=True)
    np.testing.assert_allclose(computed,original,atol=0.005,rtol=0)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases',nargs='+')
    args = parser.parse_args()
    basis = load()['basis']
    np.testing.assert_allclose(basis.T @ basis,np.eye(48),atol=2e-6)
    print('case replay_pct archive_pct ux_pct uy_pct uz_pct')
    with np.load(ROOT/'results/diagnostic.npz') as archive:
        for k in args.cases:
            replay(k,basis,archive)
