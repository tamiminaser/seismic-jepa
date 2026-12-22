"""Two-stage latent inference from a prescribed source. No numerical solver."""
import sys
import numpy as np
from blocks import ROOT, OUT, NT, N, DIM, unpack
from graph import Dynamics, ARMS, SEEDS, WIDTH
from gather import vertical
sys.path.insert(0,str(ROOT/'mobile'))
from decoder import Library, Recurrent, resample

CUT=60  # Last common canonical sample at +1.60 s.


def lift(z,D,basis):
    """Map recent global codes to local tokens by contraction in feature space."""
    # D contains feature maps, never a time sequence of reference fields.
    f=D.reshape(-1,39,48,48,3)
    f=np.concatenate((f,f[:,-1:]),axis=1)
    maps=f.reshape(-1,8,5,8,6,8,6,3).transpose(1,3,5,0,2,4,6,7).reshape(N,-1)
    Q=basis.reshape(NT,-1)
    coefficients=(z[-NT:].T@Q).reshape(maps.shape[1],-1)
    return maps@coefficients


class Forecaster:
    def __init__(self):
        self.lib=Library()
        self.start=Recurrent('dmd')
        self.basis=np.load(OUT/'basis.npy')
        if self.basis.shape!=(DIM,WIDTH):
            raise ValueError('Incompatible local basis')

    def initialize(self,q,cut=CUT):
        z,_,c=self.start.code(q,cut)
        # Canonical clock only. No states after the cut enter the graph.
        if len(z)<cut:
            raise ValueError('Unsupported speed')
        z=z[:cut]
        w=self.lib.condition([q])[:,0]
        D,L=self.lib.readout(q,w)
        h=lift(z,D,self.basis)
        early=z@D
        line=(z@L).reshape(-1,96)
        ratio=(q.table[int(q.ids.flat[0]),0]/c-3050.)/250.
        return h,early,line,float(ratio),float(c)

    def predict(self,initial,model,n=100):
        h,early,line,r,c=initial
        cut=len(early)
        # Extra samples only provide support for offline clock interpolation.
        end=int(np.ceil((n-20)*c+20))+9
        code=[]
        for i in range(max(1,(end-cut+1)//2)):
            h=model.step(h,r)
            code.append(h)
        # Decode just the new half of each overlapping token after propagation.
        out=np.stack(code)@self.basis[DIM//2:].T.copy()
        u=out.reshape(-1,8,8,8,2,5,6,6,3).transpose(0,4,1,5,2,6,3,7,8).reshape(-1,40,48,48,3)[:,:39]
        late=vertical(u)
        uz=resample(np.vstack((line[1::2],late)),.5*(np.arange(2*len(late))-1)+cut)
        samples=np.vstack((line,uz))
        v=np.concatenate([early,u.reshape(len(u),-1)])
        if c!=1:
            # Apply one small interpolation matrix to all volume channels.
            times=(np.arange(n)-19)*c+19
            v=resample(np.eye(len(v)),times).astype('f')@v
            samples=resample(samples,(np.arange(2*n)-39)*c+39)
        return v[:n].reshape(n,39,48,48,3),samples[:2*n].astype('f')


def load(arm='jepa',seed=17):
    if arm not in ARMS or seed not in SEEDS:
        raise ValueError('Unknown training arm or seed')
    return Dynamics.load(OUT/f'{arm}_{seed}.npz')
