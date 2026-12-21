"""Run a full sector shot and write a standalone comparison. All distances are metres."""
import argparse,tempfile
from viewer import *
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=work/'Custom.html',
                   help='Offline viewer path (default .runs/Custom.html)')
    p.add_argument('--model',choices=list(SHOTS),default='R1')
    for name,limits in [('width',(0,900)),('throw',(0,350)),('fold',(0,500)),('channel',(180,720)),
                        ('x',(480,2592)),('y',(480,2592)),('z',(256,1792))]:
        p.add_argument('--'+name,type=int,help=f'{limits[0]} to {limits[1]} m')
    p.add_argument('--hz',type=float,choices=[1.6,1.7,1.8],help='Ricker peak in Hz')
    p.add_argument('--source',choices=['x','y','z','e'])
    t=p.parse_args()
    if t.output.suffix.lower() != '.html' or not t.output.parent.is_dir():
        p.error('Choose an HTML file in an existing directory')
    if t.output.resolve() == (ROOT.parent/'Wavefield-Guided.html').resolve():
        p.error('Choose a separate output for custom data to preserve the study viewer')
    args=list(SHOTS[t.model])
    for i,(name,lo,hi) in enumerate([('width',0,900),('throw',0,350),('fold',0,500),('channel',180,720),
                        ('x',480,2592),('y',480,2592),('z',256,1792),('hz',1.6,1.8)]):
        v=getattr(t,name)
        if v is None:continue
        if not lo<=v<=hi:p.error(f'{name} outside [{lo}, {hi}]')
        if i in [4,5,6]:
            if v%32:p.error('Use multiples of 32 m for x, y and z')
            v//=32
        args[i]=v
    args[-1]=t.source or args[-1]
    if not (work/'runner').exists():p.error('Run sh scale/build.sh first')
    print('Source in metres',np.array(args[4:7])*32,'Hz',args[7],'type',args[8])
    with tempfile.TemporaryDirectory(dir=work) as path:
        key=Path(path).name
        SHOTS[key]=args
        for task in ['ref','zero','learned','fixed']:run(key,task)
        build({'Custom':panels(key,Path(path),args)},t.output)
if __name__=='__main__':main()
