"""Predict from geology and forcing alone. No waveform cache is read."""
import argparse,subprocess,tempfile,time,json
from pathlib import Path
from zipfile import BadZipFile
import numpy as np
from cases3d import ROOT,OUT,WORK,ALL,spec,prepare,load_input

PROJECTION=['field','pod','jepa','future','metric','no_memory']
MODAL=['modal_field','modal_jepa','modal_ema','modal_future']
METHODS=['fixed','base',*PROJECTION,'fno',*MODAL]
SHAPE=(70,39,48,48,3)

def load_model(method):
    if method in MODAL:
        import modal,torch
        torch.set_num_threads(2)
        return modal.load_model(method)
    if method=='fno':
        import fno
        return fno.load_model()
    if method in PROJECTION or method in ('jepa29','jepa47','jepa71'):
        return json.loads((OUT/'parameters.json').read_text())[method]['theta']
    if method not in ['fixed','base','fine']:raise ValueError('unknown method')

def native(folder,method,weights,write=True):
    cmd=[WORK/'run',method if weights is None else 'predict','out' if write else '-']
    if weights is not None:cmd.extend(map(str,weights))
    sec=float(subprocess.check_output(cmd,cwd=folder))
    if not write:return None,None,sec
    vol=np.fromfile(folder/'out.vol','<f4').reshape(SHAPE)
    line=np.fromfile(folder/'out.line','<f4').reshape(140,96)
    return vol,line,sec

def predict(method,model,key,folder=None):
    if method in MODAL:
        import modal
        start=time.perf_counter()
        volume=modal.predict(model,key)
        line=modal.predict_line(model,key)
        return volume,line,time.perf_counter()-start
    if folder is None:
        WORK.mkdir(exist_ok=True,parents=True)
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            prepare(key,tmp)
            return predict(method,model,key,Path(tmp))
    if method=='fno':
        import fno
        volume,_,sec=native(folder,'base',None)
        start=time.perf_counter()
        result=fno.predict(model,key,volume)
        return result,None,sec+time.perf_counter()-start
    return native(folder,method,model)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    source=p.add_mutually_exclusive_group()
    source.add_argument('--case',choices=ALL,help='Named example (default X01)')
    source.add_argument('--input',type=Path,help='Earth and source NPZ file, see transfer/CUSTOM.md')
    p.add_argument('--method',choices=METHODS,default='modal_ema')
    p.add_argument('--out',type=Path,default=WORK/'forecast.npz')
    args=p.parse_args()
    if args.out.suffix!='.npz' or OUT.resolve() in args.out.resolve().parents:
        p.error('Choose an .npz path outside the results archive')
    key=args.case or 'X01'
    if args.input is not None:
        try:
            if args.input.resolve()==args.out.resolve() or (args.out.exists() and args.input.samefile(args.out)):
                p.error('Choose an output path different from the supplied input')
            key=load_input(args.input)
        except (ValueError, OSError, BadZipFile, EOFError) as exc:
            p.error(f'Cannot load {args.input}: {exc}')
    if args.method not in MODAL and not (WORK/'run').is_file():
        subprocess.run(['sh','transfer/build.sh'],cwd=ROOT,check=True)
    u,z,t=predict(args.method,load_model(args.method),key)
    if not np.isfinite(u).all() or (z is not None and not np.isfinite(z).all()):
        raise FloatingPointError('invalid forecast')
    data=dict(u_xyz=u,volume_time_s=(np.arange(70)-19)*.04,x_m=np.arange(48)*64,
              y_m=np.arange(48)*64,z_m=np.arange(1,40)*64,method=args.method,
              metadata=json.dumps(spec(key)))
    if z is not None:
        data.update(uz=z,receiver_x_m=np.arange(96)*32,receiver_y_m=1536,
                    receiver_z_m=160,receiver_time_s=(np.arange(140)-39)*.02)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    np.savez(args.out,**data)
    print(args.method,key,'seconds',round(t,4),args.out)
if __name__=='__main__':main()
