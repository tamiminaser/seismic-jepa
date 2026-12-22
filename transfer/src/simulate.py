"""Offline only. Source-position and material inputs are shared, targets are separate."""
import sys,time,subprocess
from cases3d import *

def run(key,mode):
    folder=WORK/key
    prepare(key,folder)
    print(time.strftime('%H:%M:%S'),key,mode,flush=True)
    prefix='tmp-'+mode
    t=float(subprocess.check_output([WORK/'run',mode,prefix],cwd=folder))
    for what,length in [('line',140*96),('vol',70*39*48*48*3)]:
        path=folder/(prefix+'.'+what)
        if path.stat().st_size!=length*4:raise ValueError('truncated data')
        path.replace(folder/(mode+'.'+what))
    (folder/(mode+'.time')).write_text(str(t)+'\n')
    if key in TRAIN+VALID and mode=='fine':
        old=ROOT/'.runs/latent'/key/'line.f32'
        if old.exists():np.testing.assert_allclose(np.fromfile(old,'<f4'),np.fromfile(folder/'fine.line','<f4'),atol=1e-6,rtol=1e-5)
    print('completed',key,mode,t,flush=True)
if __name__=='__main__':
    for key in (sys.argv[1:] or ALL):
        if key not in ALL:raise ValueError(key)
        for mode in ['base','fine','fixed']:run(key,mode)
