"""Run the trained system from a known source wavelet. NumPy only."""
import argparse
from pathlib import Path
import numpy as np
from cases import OUT,TEST,WORK,SHOTS
from transition import drive,roll,NT,DT,M

def load(key, volume=False):
    with np.load(OUT/'models.npz') as archive:
        a,b,c=(archive[key+'_'+s] for s in ('a','b','decoder'))
    spatial=None
    if volume:
        path=OUT/'R1-decoder.npy' if key=='R1' else WORK/key/'decoder.npy'
        if not path.exists():
            raise FileNotFoundError(f'{path} requires the offline calibration. R1 ships with a spatial decoder.')
        spatial=np.load(path)
    return a,b,c,spatial

def predict(model,hz,delay=0.,second=None):
    """second is an optional (amplitude, frequency, delay_s) tuple."""
    a,b,c,spatial=model
    if not 0<=delay<=.25:raise ValueError('Delay must be between 0 and 250 ms.')
    w=drive(hz,delay)
    if second is not None:
        gain,hz2,delay2=second
        if not np.isfinite(gain) or not 0<=delay2<=.25:raise ValueError('Invalid secondary pulse')
        w+=gain*drive(hz2,delay2)
    states=roll(a,b,w)
    line=states@c
    field=None if spatial is None else (states[1::2].astype('f')@spatial).reshape(70,39,48,48,3)
    return line,field

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',choices=TEST,default='R1')
    p.add_argument('--hz',type=float,help='Ricker peak between 1.6 and 1.8 Hz')
    p.add_argument('--delay-ms',type=float,default=0)
    p.add_argument('--second',type=float,nargs=3,metavar=('AMP','HZ','DELAY_MS'))
    p.add_argument('--volume',action='store_true',help='Also decode 3D samples. R1 is included.')
    p.add_argument('--out',type=Path,default=WORK/'prediction.npz')
    args=p.parse_args()
    if args.out.suffix!='.npz':p.error('Use an .npz output')
    if OUT.resolve() in args.out.resolve().parents:p.error('Choose an output outside the calibration archive')
    second=args.second
    if second:second[2]/=1000
    hz=SHOTS[args.case][7] if args.hz is None else args.hz
    try:
        model=load(args.case,args.volume)
        line,field=predict(model,hz,args.delay_ms/1000,second)
    except (FileNotFoundError,ValueError) as e:p.error(str(e))
    data=dict(uz=line,x_m=np.arange(96)*32,time_s=(np.arange(1,141)-40)*DT,
              y_m=1536,z_m=160,case=args.case,hz=hz,delay_s=args.delay_ms/1000,
              secondary=np.array(second or []),source_xyz_m=np.array(SHOTS[args.case][4:7])*32)
    if field is not None:
        data.update(u_xyz=field,volume_times_s=data['time_s'][1::2],
                    volume_x_m=np.arange(48)*64,volume_y_m=np.arange(48)*64,volume_z_m=np.arange(1,40)*64)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    np.savez(args.out,**data)
    print('Wrote',args.out,'receiver shape',line.shape,'volume',None if field is None else field.shape)

if __name__=='__main__':main()
