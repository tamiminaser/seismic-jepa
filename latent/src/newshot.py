"""Run the transferred reduced elastic model without a calibration at the new site."""
import argparse,subprocess,tempfile
from pathlib import Path
import numpy as np
from cases import SHOTS,prepare,OUT,WORK,TEST

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',default='R1',choices=TEST)
    p.add_argument('--source',choices=['x','y','z','e'])
    p.add_argument('--hz',type=float,choices=(1.6,1.7,1.8))
    opts=dict(width=(0,900),throw=(0,350),fold=(0,500),channel=(180,720),
              x=(480,2592),y=(480,2592),z=(256,1792))
    for key,(lo,hi) in opts.items():p.add_argument('--'+key,type=int,help=f'{lo} through {hi} m')
    p.add_argument('--out',type=Path,default=WORK/'newshot.npz')
    args=p.parse_args()
    if args.out.suffix!='.npz' or OUT.resolve() in args.out.resolve().parents:
        p.error('Choose an .npz path outside the calibration archive')
    if not (WORK/'portable').exists():p.error('Run sh latent/build.sh portable')
    spec=list(SHOTS[args.model])
    for i,(key,(lo,hi)) in enumerate(opts.items()):
        val=getattr(args,key)
        if val is not None:
            if not lo<=val<=hi:p.error(f'--{key} must be between {lo} and {hi}')
            if i>=4 and val%32:p.error('Coordinates must be multiples of 32 m')
            spec[i]=val if i<4 else val//32
    spec[-1]=args.source or spec[-1]
    spec[-2]=args.hz if args.hz is not None else spec[-2]
    with tempfile.TemporaryDirectory(dir=WORK) as d:
        folder=Path(d)
        SHOTS['custom']=spec
        rock=prepare(folder,'custom')
        c=(OUT/'portable.txt').read_text().split()
        subprocess.run([WORK/'portable','prediction',*c],cwd=folder,check=True,stdout=subprocess.DEVNULL)
        line=np.fromfile(folder/'prediction.line','<f4').reshape(140,96)
        volume=np.fromfile(folder/'prediction.vol','<f4').reshape(70,39,48,48,3)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    np.savez(args.out,uz=line,x_m=np.arange(96)*32,time_s=(np.arange(1,141)-40)*.02,
             y_m=1536,z_m=160,hz=spec[-2],source_xyz_m=np.array(spec[4:7])*32,
             force=spec[-1],lithology_32m=rock,parameters_m=spec[:4],
             volume_times_s=(np.arange(1,71)-20)*.04,volume_x_m=np.arange(48)*64,
             volume_y_m=np.arange(48)*64,volume_z_m=np.arange(1,40)*64,u_xyz=volume)
    print('Reduced-grid shot written to',args.out)
if __name__=='__main__':main()
