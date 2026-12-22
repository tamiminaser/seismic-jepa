"""Predict M6 in an isolated directory with only the minimal inference assets."""
from pathlib import Path
from tempfile import TemporaryDirectory
from shutil import copyfile
import subprocess
import sys
import numpy as np
from cases_mobile import shot

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        path=Path(tmp)
        (path/'results').mkdir()
        for f in ['archive.py','features.py','kernel.py','decoder.py']:
            copyfile(HERE/f,path/f)
        for f in ['decoder','coordinates','features10','features15','features19','jepa30_17']:
            copyfile(OUT/(f+'.npz'),path/'results'/(f+'.npz'))
        q=shot('M6')
        np.savez(path/'input.npz',table=q.table,ids=q.ids,M=q.M,f=q.f,xyz_m=q.xyz_m,hz=q.hz)
        (path/'forecast.py').write_text('''
from types import SimpleNamespace
import sys
import numpy as np
sys.path.insert(0,'.')
from decoder import Library,Recurrent
with np.load('input.npz') as z:
    q=SimpleNamespace(**dict(z))
lib=Library()
D=lib.readout(q,lib.condition([q])[:,0])
v,b=Recurrent().predict(q,D)
np.savez('prediction.npz',line=b,section=v[39,:,24,:,2])
''')
        subprocess.run([sys.executable,'-I','forecast.py'],cwd=path,check=True)
        with np.load(path/'prediction.npz') as pred, np.load(OUT/'observations.npz') as obs:
            for k,tag in [('line','l'),('section','slice')]:
                ref=obs['M6_jepa_17_'+tag]
                r=np.linalg.norm(pred[k]-ref)/np.linalg.norm(ref)
                if not r<1.e-4:
                    raise ValueError(f'Unexpected {k} discrepancy {r}')
                print('Isolated inference verified',k,'relative difference',r)
