"""Low-rank spatial readout. Basis and geometry only, no FD or training imports."""
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy import fft

OUT=Path(__file__).resolve().parent/'results'
PEAK=2.05
N=80
K=20
FREQ=np.arange(K)/(N*.04)
# Raised cosine to soften the edge of the temporal analysis interval.
WINDOW=(.5+.5*np.cos(np.pi*np.clip((np.arange(N)-73)/7,0,1))).astype('f')
def dimensions(k):
    return min(34,10+int(4.1*FREQ[k])),min(30,9+int(3.2*FREQ[k]))

@lru_cache(None)
def prolate(n,m):
    # Principal spatial modes of a uniform band of sinusoids with definite parity.
    g=np.arange(n)-(n-1)*.5
    arg=np.outer(g,np.linspace(0,((m-6)/n)*np.pi,256))
    C=np.cos(arg)
    S=np.sin(arg)
    B=np.empty((n,m))
    for j,M in enumerate((C,S)):
        U,s,_=np.linalg.svd(M,full_matrices=False)
        W=U[:,:B[:,j::2].shape[1]]
        W=(W+(-1)**j*W[::-1])*.5
        B[:,j::2]=W*np.sign(W[abs(W).argmax(0),np.arange(W.shape[1])])
    return B.astype('f')

def lanczos(x,n):
    d=np.asarray(x)[:,None]-np.arange(n)
    y=np.sinc(d)*np.sinc(d/4)*(abs(d)<4)
    return (y/y.sum(1,keepdims=True)).astype('f')

@lru_cache(None)
def horizontal():
    # Canonical latent lattice has its center halfway between the grid nodes.
    # Add a two-node margin for the final fractional translation.
    return lanczos(np.arange(52)+2.25,56),lanczos(np.arange(48)+1.75,52)

def apply(x,m,axis):
    a=np.moveaxis(x,axis,0)
    b=m@a.reshape(len(a),-1)
    return np.moveaxis(b.reshape(len(m),*a.shape[1:]),0,axis)

def compress(x,k):
    a,b=dimensions(k)
    R=prolate(52,a).T@horizontal()[0]
    Z=prolate(39,b).T
    return apply(apply(apply(x,Z,0),R,1),R,2)
def expand(x,k,modes=None):
    a,b=dimensions(k)
    R=horizontal()[1]@(prolate(52,a) if modes is None else modes[52,a])
    Z=prolate(39,b) if modes is None else modes[39,b]
    return apply(apply(apply(x,Z,0),R,1),R,2)
def points(training=False):
    v=np.arange(-8,104,2) if training else np.arange(0,96,2)
    return np.stack(np.meshgrid(np.arange(2,80,2),v,v,indexing='ij'),-1)[...,::-1].reshape(-1,3)*32.
def local(table,pts,source,f):
    # Empirical radial response with no prescribed arrival or phase.
    dr=pts-source
    r=np.linalg.norm(dr,axis=1)
    unit=dr/np.maximum(r[:,None],.001)
    w=np.minimum(r/8,319.9999)
    idx=w.astype(int)
    t=(w-idx).astype('f')
    out=[]
    for item in table:
        out.append(item[:,idx]*(1-t)+item[:,idx+1]*t)
    return (out[0][:,:,None]*np.array(f,dtype='f')+out[1][:,:,None]*(unit*(unit@f)[:,None]).astype('f'))

def decode_code(x,k,swap,sx,sy):
    a=x.shape[2]
    if swap:x=x.transpose(0,2,1,3)[...,[1,0,2]]
    signs=((sx**(np.arange(a)%2))[None,None,:,None]*
           (sy**(np.arange(a)%2))[None,:,None,None]*np.array([sx,sy,1]))
    return x*signs.astype('f')
