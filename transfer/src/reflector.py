"""Controlled test of locality. A lens is hidden below all measured ray paths."""
from pathlib import Path
import json, argparse, time
import numpy as np
from cases3d import grid, spec, prepare, OUT, WORK, materials
from predict import native
from tangents import load
from capacity import ORIENTATIONS


def lens(k):
    x0,y0,z0=spec(k)['xyz_m']
    z,y,x = np.ogrid[:80,:96,:96]
    z,y,x=z*32,y*32,x*32
    radius=((x-x0)/992)**2+((y-y0)/832)**2+((z-z0-672)/160)**2
    mask=(radius<=1)&(x>=128)&(x<=2912)&(y>=128)&(y<=2912)
    rock=grid(k)
    rock[mask]=9
    assert np.all(rock[:z0//32+16]==grid(k)[:z0//32+16])
    return rock


def pair(a,b):
    a,b=a.astype('d'),b.astype('d')
    energy=lambda u:float(np.einsum('i,i->',u.ravel(),u.ravel()))
    contrast=energy(a-b)
    total=energy(a)+energy(b)
    residual=energy(a-(a+b)/2)+energy(b-(a+b)/2)
    np.testing.assert_allclose(residual,contrast/2,rtol=1e-9)
    return dict(first=energy(a),second=energy(b),difference=contrast,
                floor=float(np.sqrt(contrast/(2*total))))


def compute(k):
    from modal import points,features
    meta=spec(k)
    src=np.array(meta['xyz_m'],'f')
    f=np.array(meta['f'],'f')
    assert np.linalg.norm(f)>0
    folder=WORK/(k+'-lens')
    original=prepare(k,folder)
    changed=lens(k)
    changed.tofile(folder/'rock.bin')
    n=int((original!=changed).sum())
    assert n>0
    # All output points at or above the source and all receivers.
    nz=int(src[2]//64)
    line=np.column_stack((np.arange(96)*32,np.full(96,1536),np.full(96,160)))
    xyz=np.vstack([points()[:nz*48*48],line]).astype('f')
    assert xyz[:,2].max()<=src[2]
    ctx=[features(k,xyz,src,f,r,materials(k).astype('f')) for r in (original,changed)]
    for x,y in zip(*ctx):np.testing.assert_array_equal(x.numpy(),y.numpy())
    print(time.strftime('%H:%M:%S'),k,n,'changed cells',len(xyz),'identical features',flush=True)
    u,r,sec=native(folder,'fine',None)
    a,b=load(k,'fine')
    out=dict(changed=n,nz=nz,seconds=sec)
    for field,A,B,j in [('line',b,r,80),('upper',a[:,:nz],u[:,:nz],40)]:
        out[field]=pair(A,B)
        out[field+'_late']=pair(A[j:],B[j:])
    return out


def check(rows):
    assert list(rows)==ORIENTATIONS
    for k,row in rows.items():
        assert row['changed']==int((grid(k)!=lens(k)).sum())
        for name in ('upper','upper_late','line','line_late'):
            d=row[name]
            np.testing.assert_allclose(d['floor']**2,d['difference']/(2*(d['first']+d['second'])))
            print(k,name,round(d['floor']*100,4))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    output=OUT/'reflector.json'
    if not args.check:
        import torch
        torch.set_num_threads(1)
        rows={k:compute(k) for k in ORIENTATIONS}
        output.write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    check(json.loads(output.read_text()))
