"""Run from the repository root with the scale project's environment."""
from pathlib import Path
import sys,subprocess,time
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scale'/'src'))
from earth import SHOTS,prepare
import numpy as np
OUT=ROOT/'latent/results'
WORK=ROOT/'.runs/latent'
TRAIN=[k for k in SHOTS if k[0]=='T']
VALID=[k for k in SHOTS if k[0]=='V']
TEST=[k for k in SHOTS if k[0] in 'NR']
def reference(key):
    dest=WORK/key
    prepare(dest,key)
    print(time.strftime('%H:%M:%S'), 'reference',key,flush=True)
    subprocess.run([WORK/'reference','train' if key in TRAIN else 'evaluate'],cwd=dest,check=True)
    samples=np.fromfile(dest/'line.f32','<f4').reshape(140,96)
    assert np.isfinite(samples).all()
    if key in VALID+TEST:
        with np.load(ROOT/'scale/results/lines.npz') as data:
            np.testing.assert_allclose(samples[81::2],data[key+'_reference'],rtol=1e-5,atol=1e-6)
    assert (dest/'volume.f32').stat().st_size==70*39*48*48*3*4
    (dest/'ok').write_text('complete\n')
if __name__=='__main__':
    for key in (sys.argv[1:] or TRAIN+VALID+TEST):
        reference(key)
    print('references complete')
