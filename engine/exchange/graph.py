"""Linear latent messages between non-overlapping 3D regions."""
from itertools import product
import numpy as np
from blocks import GRID, N, geometry

def degree(d):
    return sum(abs(i) for i in d)

DIRS=sorted(product((-1,0,1),repeat=3),key=degree)[1:]
def links(d):
    p=geometry()+np.array(d)[:,None]
    row=p[0]*64+p[1]*8+p[2]
    row[np.any((p<0)|(p>7),axis=0)]=N
    return row
LINKS=[links(d) for d in DIRS]

def regions():
    z,y,x=geometry()
    boundary=(x==0)|(x==7)|(y==0)|(y==7)
    label=(z==0).astype(int)+(z==7)*2+boundary*3
    return [np.flatnonzero(label==j) for j in range(6)]
REGIONS=regions()
ORDER=np.argsort(np.concatenate(REGIONS))

class Dynamics:
    def __init__(self,encoders,weights,speed):
        self.encoders=encoders
        self.weights=weights
        self.speed=speed
        self.width=weights[0].shape[1]
        self.independent=not len(encoders)
        self.rows=np.array(LINKS) if len(encoders) else []
        self.faces=self.width+sum(e.shape[1] for e in encoders[:6])

    def features(self,h,r):
        x=np.vstack((h,np.zeros((1,self.width),'f')))
        context=np.concatenate([h]+[x[j]@e for j,e in zip(self.rows,self.encoders)],axis=1)
        if self.speed:
            context=np.concatenate([context,context[:,:self.faces]*(r*self.speed)],axis=1)
        return context

    def step(self,h,r):
        context=self.features(h,r)
        return np.concatenate([context[g]@w for g,w in zip(REGIONS,self.weights)],axis=0)[ORDER]

    def save(self,path):
        np.savez_compressed(path,number=len(self.encoders),speed=self.speed,
                            **{f'w{i}':w.astype('f2') for i,w in enumerate(self.weights)},
                            **{f'e{i}':e.astype('f2') for i,e in enumerate(self.encoders)})

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:
            return cls([f[f'e{i}'].astype('f') for i in range(int(f['number']))],
                       [f[f'w{i}'].astype('f') for i in range(len(REGIONS))],float(f['speed']))


WIDTH=224
FACE=112
DIAGONAL=24
SEEDS=(17,43,83)
ARMS=('jepa','direct','white','frozen','fixed','isolated')
