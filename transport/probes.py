"""Shared training sensitivities from complete forced trajectories. No W input."""
from operator3d import CACHE,DEV,VALID,WORK,SHAPE,N,forecast,np
import time

def packets(key):
    assert key in DEV+VALID
    rng=np.random.default_rng(776+(DEV+VALID).index(key))
    k=rng.integers(39,size=2048)
    x=rng.integers(47,size=len(k))
    y=rng.integers(47,size=len(k))
    flat=(k*48+y)*48+x
    index=np.stack((flat,flat+np.where(np.arange(len(flat))%2,1,48)),axis=1)
    def read(vol):
        return vol.reshape(70,-1,3)[:,index].transpose(1,0,2,3).reshape(-1,70,6).copy()
    d=WORK/key
    ref=read(np.memmap(d/'fine.vol','<f4','r',shape=SHAPE))
    samples=[]
    secs=[]
    for n in range(N+1):
        weights=np.zeros(N)
        if n:weights[n-1]=.2
        v,_,_,t,_=forecast(d,weights)
        samples.append(read(v))
        secs.append(t)
        print(time.strftime('%T'),key,n,t,flush=True)
    path=CACHE/(key+'.npz')
    np.savez(CACHE/'writing.npz',ref=ref,base=samples[0],J=(np.stack(samples[1:],-1)-samples[0][...,None])/.2,seconds=secs)
    (CACHE/'writing.npz').replace(path)
if __name__=='__main__':
    CACHE.mkdir(exist_ok=True,parents=True)
    for k in [*VALID,*DEV]:packets(k)
