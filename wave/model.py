"""Input-only API for a learned recurrent, lattice-structured model."""
import sys, tempfile, subprocess, json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'transfer/src'))
from cases3d import WORK, TRAIN, VALID, TEST, prepare, load_input, spec
CACHE=ROOT/'.runs/wave'
OUT=HERE/'results'
SHAPE=(70,39,48,48,3)
DEV=TRAIN+['D1','D2','D3']
Z=['Z'+str(j) for j in range(1,7)]
Y=['Y1','Y2','Y3']

def load(d,tag='fine'):
    return (np.memmap(d/(tag+'.vol'),'<f4','r',shape=SHAPE),
            np.fromfile(d/(tag+'.line'),'<f4').reshape(140,96))

def run(d,w,stem='-',steps=700):
    if not (CACHE/'network').exists():
        subprocess.run(['sh',str(HERE/'build.sh')],check=True)
    t,e=map(float,subprocess.check_output([CACHE/'network',stem,str(steps),*map(str,w)],cwd=d).split())
    return t,e

def rollout(d,w,steps=700):
    with tempfile.TemporaryDirectory() as tmp:
        t,tail=run(d,w,str(Path(tmp)/'p'),steps)
        a,b=load(Path(tmp),'p')
        return a.copy(),b,t,tail

def filters():
    # Fit the phase symbol of a projected fully resolved translation on
    # nonzero wavenumbers. The DC slope is constrained to preserve translation.
    k=np.linspace(.0001,1.65,1024)
    B=2*np.sin(np.outer(k,[.5,1.5,2.5]))
    target=2*(1.125*np.sin(k/4)-np.sin(3*k/4)/24)
    null=np.array([[-3.,-5.],[1.,0.],[0.,1.]])
    return np.array([.5,0.,0.])+null@np.linalg.lstsq(B@null,target-B[:,0]*.5,rcond=None)[0]

def weights(p):
    a,b,c=filters()
    def bank(i):
        j=b+.003*p[i];l=c+.00075*p[i+1]
        return [.5-3*j-5*l,j,l]
    return np.array([*bank(0),*bank(2),.155,.002*p[4],.003*p[5],
        -3/64+.012*p[6],.01*p[7],*(.28+.2*p[8:13]),.65*p[13],
        .025*p[14],.03*p[15],.38*p[16],.32*p[17],.002*p[18],
        .48*p[19],.003*p[20]])

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--case',choices=TEST+TRAIN+VALID+Z)
    group.add_argument('--input',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--architecture',choices=['tokens','structured'],default='tokens')
    p.add_argument('--method',default='jepa')
    a=p.parse_args()
    if a.out.exists() or a.out.suffix!='.npz':p.error('choose a new .npz output')
    if a.input is not None:key=load_input(a.input)
    elif a.case in Z:
        import blind
        key=blind.shot(a.case)
    else:key=a.case
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        prepare(key,d)
        if a.architecture=='structured':
            weights_file=json.loads((OUT/'models.json').read_text())
            if a.method not in weights_file:p.error('unknown checkpoint')
            v,b,t,_=rollout(d,weights_file[a.method]['weights'])
        else:
            import tokens
            try:params=tokens.checkpoint(a.method)
            except KeyError:p.error('unknown token checkpoint')
            v,t=tokens.predict(d,params)
            b=None
    if not np.isfinite(v).all():raise FloatingPointError('nonfinite output')
    a.out.parent.mkdir(exist_ok=True,parents=True)
    data=dict(u_xyz=v,method=a.method,architecture=a.architecture,metadata=json.dumps(spec(key)),
              x_m=64*np.arange(48),y_m=64*np.arange(48),z_m=64*np.arange(1,40),
              volume_time_s=(np.arange(70)-19)*.04)
    if b is not None:
        data.update(uz=b,receiver_time_s=(np.arange(140)-39)*.02,
                    receiver_x_m=32*np.arange(96),receiver_y_m=1536,receiver_z_m=160)
    np.savez(a.out,**data)
    print(a.out,t,'seconds')
