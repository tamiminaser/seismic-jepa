"""Fit a shared POD dictionary on training simulations. No held-out inputs."""
from blocks import *
import time
def train():
    rng=np.random.default_rng(13)
    cov=np.zeros((DIM,DIM))
    for i in range(52):
        v=pack(raw(i)[32:80])
        # Fit the basis to both higher-amplitude and later, weaker motion.
        a=v.reshape(-1,DIM)
        a=a[rng.choice(len(a),1600,replace=False)]
        a/=np.sqrt(np.mean(a*a,axis=1,keepdims=True)+.003)
        cov+=a.T@a
    val,vec=np.linalg.eigh(cov)
    for n in (32,48,64,80,96,128,160,192,224,256):
        print(n,round(100*np.sqrt(val[:-n].sum()/val.sum()),5),flush=True)
    basis=vec[:,-256:][:,::-1].copy().astype('f')
    np.save(WORK/'basis.npy',basis)
    for i in range(52):
        v=raw(i)
        series=[]
        for offset in [0,2]:
            a=pack(v[32+offset:80-offset])
            series.append(a@basis)
        x=np.empty((23,N,256),'f')
        x[::2],x[1::2]=series
        np.save(WORK/f'x{i}.npy',x)
        if i%10==0:print(time.strftime('%T'),i,flush=True)
if __name__=='__main__':
    train()
