"""Exercise custom input in a temporary deployment with one inference checkpoint."""
from pathlib import Path
import subprocess
import tempfile
import sys
import shutil

import numpy as np
from replica import shot
from axes import coordinates

ROOT = Path(__file__).resolve().parents[1]
FILES = ('free/graph.py', 'free/axes.py', 'free/results/jepa17.pt',
         'transfer/src/cases3d.py', 'scale/src/earth.py')


def isolated():
    s = shot('G4')
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        for name in FILES:
            (work/name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT/name, work/name)
        np.savez(work/'shot.npz', ids=s.ids, materials=s.table, xyz_m=s.xyz_m,
                 f=s.f, M=s.M, hz=s.hz)
        # Ignore user Python paths. No generation script, solver, target head,
        # training bank, or archived output is installed in this deployment.
        subprocess.run([sys.executable, '-E', 'free/graph.py', '--input', 'shot.npz',
                        '--out', 'prediction.npz'], cwd=work, check=True)
        with np.load(work/'prediction.npz') as p, np.load(ROOT/'free/results/replication.npz') as z:
            for name, axis in coordinates().items():
                np.testing.assert_array_equal(p[name], axis)
            np.testing.assert_allclose(p['uz'], z['G4_jepa17_line'], rtol=2e-4, atol=1e-5)
            u = p['u_xyz']
            assert u.shape == (70, 39, 48, 48, 3)
            energy = np.square(u.astype(float)).sum((1, 2, 3))
            np.testing.assert_allclose(energy, z['G4_jepa17_e'][1], rtol=2e-4, atol=1e-5)
            iy = round(s.xyz_m[1] / 64)
            np.testing.assert_allclose(u[39, :, iy, :, 2], z['G4_jepa17_slice'], rtol=2e-4, atol=1e-5)
    print('Replayed G4 from six input arrays, four Python files and one checkpoint.')


if __name__ == '__main__':
    isolated()
