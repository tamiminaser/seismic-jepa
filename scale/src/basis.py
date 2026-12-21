"""Fit independent orthogonal line bases to sampled lines of training contexts."""
from run import *

def fit(keys):
    sizes=[128,128,96]
    gs=[np.zeros((n,n)) for n in sizes]
    for key in keys:
        a=np.memmap(work/key/'state.bin',dtype='f',mode='r',shape=(4,2,2,3,96,128,128))
        for snap in a[:,0]:
            for dim,n in enumerate(sizes):
                pair=np.moveaxis(snap,-dim-1,-1)[:,:,::5,::5,:]
                for x in (pair[0],pair[0]-pair[1]):
                    x=np.ascontiguousarray(x,dtype=float).reshape(-1,n)
                    m=x.T@x
                    gs[dim]+=m/np.trace(m)
    with open(ROOT/'results/basis.bin','wb') as out:
        for dim,(g,n,rank) in enumerate(zip(gs,sizes,[48,48,36])):
            sl=slice(0 if dim==2 else 2,n-2)
            gram=g[sl,sl]/np.trace(g)
            diff=np.diff(np.eye(len(gram)),axis=0)
            vec=np.linalg.eigh(gram-1e-5*(diff.T@diff))[1][:,::-1][:,:rank]
            b=np.zeros((n,rank),dtype='f')
            b[sl,:]=vec
            assert np.max(abs(b.T@b-np.eye(rank)))<2e-6
            b.tofile(out)
            print(dim,'retained',np.trace(b.T@g@b)/np.trace(g))
if __name__=='__main__':fit(sys.argv[1:] or ['T1','T2','T3','T4'])
