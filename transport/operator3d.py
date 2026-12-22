"""Input-only interface for learned, material-controlled rotation layers."""
from pathlib import Path
import subprocess, sys, tempfile, json
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT/'transfer/src'))
from cases3d import WORK, TRAIN, VALID, TEST, load_input, prepare, spec
CACHE=ROOT/'.runs/transport'
OUT=HERE/'results'
DEV=TRAIN+['D1','D2','D3']
N=16
SHAPE=(70,39,48,48,3)
TICKS=4

def forecast(path, weights, ticks=TICKS, check=False):
    if not (CACHE/'circuit').exists():
        subprocess.run(['sh',HERE/'build.sh'],check=True)
    if len(weights)!=N or not np.isfinite(weights).all() or np.max(np.abs(weights))>1:
        raise ValueError('expected 16 bounded weights')
    with tempfile.TemporaryDirectory() as tmp:
        f=Path(tmp)/'y'
        p=subprocess.run([CACHE/'circuit',f,str(ticks),str(int(check)),*map(str,weights)],
                         cwd=path,capture_output=True,text=True)
        if p.returncode:raise ValueError(p.stderr.strip() or f"circuit failed ({p.returncode})")
        setup,elapsed=map(float,p.stdout.split())
        u=np.fromfile(f.with_suffix('.vol'),'<f4').reshape(SHAPE)
        line=np.fromfile(f.with_suffix('.line'),'<f4').reshape(140,96)
    return u,line,setup,elapsed,p.stderr.strip()

def input_case(key):
    if key.startswith('W'):
        if __package__: from . import bank
        else: import bank
        return bank.shot(key)
    return key

def predict(shot,model='D'):
    fits=json.loads((OUT/'frozen.json').read_text())
    with tempfile.TemporaryDirectory() as tmp:
        prepare(shot,Path(tmp))
        return forecast(tmp,fits[model]['weights'])

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--input',type=Path)
    group.add_argument('--case',choices=TRAIN+VALID+TEST+['W'+str(i) for i in range(1,7)])
    p.add_argument('--model',default='D')
    p.add_argument('--out',required=True,type=Path)
    args=p.parse_args()
    if args.out.suffix!='.npz' or args.out.exists():p.error('choose a new .npz output path')
    key=load_input(args.input) if args.input else input_case(args.case)
    v,y,setup,elapsed,_=predict(key,args.model)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    np.savez(args.out,u_xyz=v,uz=y,x_m=64*np.arange(48),y_m=64*np.arange(48),z_m=64*np.arange(1,40),
             volume_time_s=.04*(np.arange(70)-19),receiver_time_s=.02*(np.arange(140)-39),
             receiver_x_m=32*np.arange(96),receiver_y_m=1536,receiver_z_m=160,
             model=args.model,metadata=json.dumps(spec(key)))
    print(args.out,setup,'s setup,',elapsed,'s total internal')
