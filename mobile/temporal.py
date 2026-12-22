"""Joint predictive state training on spatial subsamples of the offline bank."""
import numpy as np
from scipy.linalg import toeplitz
import sys
from features import OUT,PEAK,N
from bank import WORK,ROOT
sys.path.insert(0,str(ROOT/'recurrent'))
import fit

def analysis(count=28):
    cov=np.zeros((N,N))
    for i in range(count):
        p=WORK/f'B{i:02d}'
        data=np.memmap(p/'train.vol','<f4','r',shape=(N,39*56*56*3))
        x=data[:,i%53::53].astype(float)
        cov+=x@x.T
    # Create a second narrower input by Gaussian pulse convolution. Zero
    # padding approximates the unknown weak tail only at the training edge.
    lo=1.4
    var=PEAK**-2
    tau=np.sqrt(lo**-2-var)/np.pi
    h=np.exp(-(np.arange(N)*.04/tau)**2)
    h*=(PEAK/lo)**3/(2*h.sum()-h[0])
    smooth=toeplitz(h)
    stack=np.vstack([np.eye(N),smooth])
    s,U=np.linalg.eigh(stack@cov@stack.T)
    norm=np.sqrt(s.sum()/(2*N))
    dim=36
    u=U[:,:-dim-1:-1]
    u*=np.sign(u[abs(u).argmax(0),np.arange(dim)])
    x=u*np.sqrt(s[:-dim-1:-1])/norm
    proj=np.linalg.pinv(x,rcond=.0007)@stack
    np.savez(OUT/'coordinates.npz',snapshots=x.reshape(2,N,dim),projection=proj,gram=cov)

if __name__=='__main__':
    count=int(sys.argv[1]) if len(sys.argv)>1 else 28
    analysis(count)
    # Reuse the same JEPA objective and DMDc control on the new training set.
    for seed in [17,43,83]:
        for arm in (['dmd','jepa','direct'] if seed==17 else ['jepa','direct']):
            fit.train(30,seed,arm,1800,ridge=1e-6,folder=OUT,peaks=(PEAK,1.4))
