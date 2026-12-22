"""Learned spatial transition with a delay buffer of compressed block states."""
import sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
WORK=ROOT/'.runs/horizon'
OUT=HERE/'results'
sys.path.insert(0,str(ROOT/'exchange'))
from graph import REGIONS, ORDER, N, WIDTH, FACE, LINKS, SEEDS
from blocks import pack,DIM
from propagate import Forecaster,load,CUT,lift
from decoder import resample
from gather import vertical

class Transition:
    def __init__(self,encoders,weights,lags=(),speed=.3):
        self.encoders,self.weights=encoders,weights
        self.lags=tuple(lags)
        self.speed=speed
        self.faces=WIDTH+6*FACE
        self.depth=max([0]+[int(t) for t,width,scale in self.lags])
        self.width=WIDTH
        self.neighbor=WIDTH+sum(e.shape[1] for e in self.encoders)

    def features(self,hs,r):
        h=hs[-1]
        x=np.vstack([h,np.zeros((1,WIDTH),'f')])
        first=np.concatenate([h]+[x[j]@e for j,e in zip(LINKS,self.encoders)],axis=1)
        extra=[hs[-1-int(t)][:,:int(w)]*a for t,w,a in self.lags]
        if self.speed:extra.append(first[:,:self.faces]*(self.speed*r))
        return np.concatenate([first]+extra,axis=1)

    def step(self,hs,r):
        x=self.features(hs,r)
        return np.concatenate([x[g]@w for g,w in zip(REGIONS,self.weights)])[ORDER]

    def save(self,path):
        np.savez_compressed(path,lags=np.array(self.lags),speed=self.speed,
                            **{f'w{i}':w.astype('f2') for i,w in enumerate(self.weights)})

    @classmethod
    def restore(cls,path,encoders):
        with np.load(path) as z:
            lags=[(int(t),int(w),float(a)) for t,w,a in z['lags']]
            return cls(encoders,[z[f'w{i}'].astype('f') for i in range(6)],lags,float(z['speed']))

def inputs(f,q,depth):
    z,_,c=f.start.code(q,CUT)
    z=z[:CUT]
    if len(z)<CUT:raise ValueError('Canonical clock is too short')
    D,L=f.lib.readout(q,f.lib.condition([q])[:,0])
    r=(q.table[int(q.ids.flat[0]),0]/c-3050.)/250.
    # Linear global-to-local state transfer for a stack of overlapping histories.
    frames=D.reshape(-1,39,48,48,3)
    frames=np.concatenate([frames,frames[:,-1:]],axis=1)
    maps=frames.reshape(-1,8,5,8,6,8,6,3).transpose(1,3,5,0,2,4,6,7).reshape(N,-1)
    Q=f.basis.reshape(4,-1)
    states=[]
    for t in range(CUT-2*depth,CUT+1,2):
        states.append(maps@(z[t-4:t].T@Q).reshape(maps.shape[1],-1))
    return states,z@D,(z@L).reshape(-1,96),float(r),float(c)

def forecast(f,initial,net,n=100,return_state=False):
    seeds,early,line,r,c=initial
    if len(seeds)<net.depth+1:raise ValueError('Insufficient history')
    history=list(seeds)
    end=int(np.ceil((n-20)*c+20))+9
    for _ in range(max(1,(end-CUT+1)//2)):
        history.append(net.step(history,r))
    if return_state:return np.stack(history[len(seeds):])
    a=np.stack(history[len(seeds):])@f.basis[DIM//2:].T.copy()
    u=a.reshape(-1,8,8,8,2,5,6,6,3).transpose(0,4,1,5,2,6,3,7,8).reshape(-1,40,48,48,3)[:,:39]
    late=vertical(u)
    uz=resample(np.vstack((line[1::2],late)),.5*(np.arange(2*len(late))-1)+CUT)
    samples=np.vstack((line,uz))
    v=np.concatenate([early,u.reshape(len(u),-1)])
    if c!=1:
        v=resample(np.eye(len(v)),(np.arange(n)-19)*c+19).astype('f')@v
        samples=resample(samples,(np.arange(2*n)-39)*c+39)
    return v[:n].reshape(n,39,48,48,3),samples[:2*n].astype('f')

# Every method starts with the same global DMDc prefix. Only the two
# end-to-end non-JEPA comparisons use different, pre-trained messages.
ARMS=('jepa','frozen','state','direct','fixed','noenergy','onestep','short','plain')
BASE={arm:arm if arm in ('direct','fixed') else 'jepa' for arm in ARMS}
LAGS=[(1,96,.15),(2,96,.12),(3,80,.10),(4,64,.06)]
def model(arm='jepa',seed=17):
    if arm not in ARMS or seed not in SEEDS:raise ValueError('Unknown model or seed')
    return Transition.restore(OUT/f'{arm}_{seed}.npz',load(BASE[arm],seed).encoders)
