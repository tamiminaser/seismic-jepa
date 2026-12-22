"""Kernel over force locations. No wavefield or spatial differential operator required."""
import numpy as np
from scipy.special import spherical_jn
from scipy.linalg import cho_factor, cho_solve
from itertools import product

# Signed permutations of horizontal axes around the center of the finite box.
GROUP=tuple(product((False,True),(1,-1),(1,-1)))
CENTER=np.array([47.5,47.5,30.])*32
def transform(g):
    swap,x,y=g
    return np.diag([x,y,1])@np.eye(3)[[1,0,2] if swap else [0,1,2]]
def orbit(design):
    result=[]
    for g in GROUP:
        R=transform(g)
        for a in design:
            result.append(np.r_[R@(np.array(a['xyz'])*32-CENTER),R@a['f'],a['vp']])
    return np.stack(result)
def vector(q):
    vp,vs=q.table[int(q.ids.flat[0]),:2]
    return np.r_[np.array(q.xyz_m)-CENTER,q.f,vp*1700/vs]

def covariance(samples,vals,freqs,width=.06,ratio=.4,alpha=.5):
    dp=vals[:,None,:3]-samples[None,:,:3]
    r=np.linalg.norm(dp,axis=-1)
    d=dp/np.maximum(r[...,None],1.e-8)
    iso=vals[:,3:6]@samples[:,3:6].T
    nd=np.sum(d*vals[:,None,3:6],axis=2)*np.sum(d*samples[None,:,3:6],axis=2)
    aniso=nd-iso/3
    dr=(vals[:,6:7]-samples[None,:,6])/250
    for freq in freqs:
        w=2*np.pi*max(freq,.25)
        s=r*(w/1700)
        y=r*(w/3050)
        P=iso*spherical_jn(0,y)/3-aniso*spherical_jn(2,y)
        S=iso*(2./3.)*spherical_jn(0,s)+aniso*spherical_jn(2,s)
        # Common smoothness term for imperfect finite-window data.
        filt=np.exp(-.5*(s*width)**2)
        yield (S+alpha*P)*filt*np.exp(-.5*(dr*ratio)**2)

class SourceKernel:
    """Share the training Gram factorizations across new queries."""
    def __init__(self,samples,freqs,ridge=2e-5,**kwargs):
        self.samples,self.freqs,self.kwargs=samples,freqs,kwargs
        self.factors=[]
        for K in covariance(samples,samples,freqs,**kwargs):
            K.flat[::len(samples)+1]+=ridge
            self.factors.append(cho_factor(K,lower=True,check_finite=False))

    def __call__(self,queries):
        cov=covariance(self.samples,np.asarray(queries),self.freqs,**self.kwargs)
        return np.stack([cho_solve(f,k.T,check_finite=False).T for f,k in zip(self.factors,cov)])
