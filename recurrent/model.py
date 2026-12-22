"""Causal latent recurrence. No wave solver, teacher or wavefield input."""
import numpy as np
from pathlib import Path

OUT=Path(__file__).resolve().parent/'results'
CENTER=np.array([1536.,1536.,960.])
V=39*48*48*3

def drive(hz,n):
    # Four prescribed source samples in the current 40 ms interval.
    u=(np.pi*hz*(np.arange(n*4)*.01-.8))**2
    return ((1-2*u)*np.exp(-u)).reshape(n,4)

def resample(x,t):
    """Finite window sinc readout at fractional sample coordinates."""
    index=np.floor(t).astype(int)[:,None]+np.arange(-7,9)
    d=t[:,None]-index
    weight=np.sinc(d)*np.sinc(d/8)
    weight/=weight.sum(1,keepdims=True)
    a=x[np.clip(index,0,len(x)-1)]
    return np.einsum('ti,ti...->t...',weight*((index>=0)&(index<len(x))),a)

def interpolation(n,t):
    # Shift the global spatial decoder with the source. Constant extension
    # outside its footprint is a deliberate limitation of the offset test.
    j=np.floor(t).astype(int)[:,None]+np.arange(-2,4)
    d=t[:,None]-j
    w=np.sinc(d)*np.sinc(d/3)
    M=np.zeros((len(t),n),'f')
    np.add.at(M,(np.arange(len(t))[:,None],np.clip(j,0,n-1)),w/w.sum(1,keepdims=True))
    return M

def shift(volume,offset):
    dx,dy,dz=offset/64
    # Sample the centered spatial readout at translated receiver coordinates.
    x=interpolation(48,np.arange(96)/2-dx)
    y=interpolation(48,np.array([24-dy]))
    z=interpolation(39,np.array([1.5-dz]))
    line=np.einsum('tzyx,az,by,cx->tc',volume[...,2],z,y,x,optimize=True)
    t=np.arange(2*len(volume))*.5-.5
    line=resample(line,t).astype('f')
    for ax,d in enumerate((dz,dy,dx),1):
        if d==0:continue
        n=volume.shape[ax]
        mat=interpolation(n,np.arange(n)-d)
        v=np.moveaxis(volume,ax,0)
        volume=np.moveaxis((mat@v.reshape(n,-1)).reshape(v.shape),0,ax)
    return volume,line

class Forecaster:
    def __init__(self,name,folder=OUT,basis=None):
        with np.load(folder/(name+'.npz'),allow_pickle=False) as ck:
            self.A,self.B,self.D=(ck[k] for k in ('A','B','D'))
        self.basis=(basis if basis is not None else
                    [np.load(folder/f'axis{i}.npy',allow_pickle=False).astype('f') for i in range(3)])

    def step(self,h,u):
        """One recurrent step. h is a row vector, u has four time samples."""
        return h@self.A+u@self.B

    def sequence(self,inputs):
        state=np.zeros(len(self.A))
        code=[]
        for u in inputs:
            state=self.step(state,u)
            code.append(state)
        return np.stack(code)

    def predict(self,q,n=70):
        if np.any(q.M) or not np.all(q.ids==q.ids.flat[0]):
            raise ValueError('Expected a single homogeneous material and force source')
        vp,vs,rho,*anis=q.table[q.ids.flat[0]]
        if any(anis) or min(vs,rho,q.hz)<=0 or vp**2<=4/3*vs**2 or n<1:
            raise ValueError('Expected stable, isotropic material and positive frequency and length')
        # Only common velocity dilation is supported. Out-of-ratio tests
        # intentionally project to the training family using the shear speed.
        c=vs/1700
        t=np.arange(n)-19
        tv=t*c+19
        extra=8 if c!=1 else 0
        size=int(np.ceil(tv[-1]))+1+extra
        codes=self.sequence(drive(q.hz/c,size))@self.D
        # A constant force orientation lets the three linear latent paths
        # share a recurrent trajectory. The readout combines the 3 load bases.
        D=sum(np.float32(a*2300/(rho*c*c))*b for a,b in zip(q.f,self.basis))
        z=codes if c==1 else resample(codes,tv)
        volume=(z.astype('f')@D[:,:V]).reshape(n,39,48,48,3)
        offset=np.array(q.xyz_m)-CENTER
        if np.any(offset):
            return shift(volume,offset)
        line=(codes.astype('f')@D[:,V:]).reshape(-1,96)
        if c!=1:
            line=resample(line,(np.arange(2*n)-39)*c+39).astype('f')
        return volume,line

if __name__=='__main__':
    import argparse
    from cases import shot,CONFIG
    from cases3d import load_input
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--case',choices=CONFIG)
    g.add_argument('--input',type=Path)
    p.add_argument('--model',default='jepa30_17')
    p.add_argument('--steps',type=int,default=70)
    p.add_argument('--out',required=True,type=Path)
    args=p.parse_args()
    q=shot(args.case) if args.case else load_input(args.input)
    if q.table[q.ids.flat[0],:2]@[1700.,-3000.]!=0:
        print('Warning: unsupported Vp/Vs. This stress test uses the shear speed alone.')
    if np.any(q.xyz_m!=CENTER):print('Warning: source offset uses approximate spatial translation.')
    u,l=Forecaster(args.model).predict(q,args.steps)
    assert np.isfinite(u).all() and np.isfinite(l).all()
    with args.out.open('xb') as f:
        np.savez(f,u_xyz=u,uz=l,volume_time_s=(np.arange(len(u))-19)*.04,
                 x_m=np.arange(48)*64,y_m=np.arange(48)*64,z_m=np.arange(1,40)*64,
                 receiver_time_s=(np.arange(len(l))-39)*.02,receiver_x_m=32*np.arange(96),
                 receiver_y_m=1536,receiver_z_m=160)
    print(args.out,u.shape,l.shape)
