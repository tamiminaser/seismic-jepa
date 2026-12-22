"""Shared training probes of the nonlinear rollout map. Never sees test shots."""
from model import *
import time

def probe(k):
    assert k in DEV+VALID
    d=WORK/k
    rng=np.random.default_rng(140+(DEV+VALID).index(k))
    # Each training pair contains two horizontally adjacent sites, alternating axes.
    a=rng.choice(39*47*47,2048,replace=False)
    ix=(a%47)+48*((a//47)%47)+48*48*(a//(47*47))
    idx=np.stack([ix,ix+np.where(np.arange(len(a))%2,1,48)],axis=1)
    def sample(v,b):
        return (v.reshape(70,-1,3)[:,idx].transpose(1,0,2,3).reshape(len(a),70,6).copy(),b.T.copy())
    y,r=sample(*load(d))
    def predict(p):
        v,b,t,_=rollout(d,weights(p))
        return *sample(v,b),t
    u,l,t=predict(np.zeros(21))
    durations=[t];a0=[];a1=[]
    for i in range(21):
        p=np.zeros(21)
        p[i]=.45
        v,b,t=predict(p)
        a0.append((v-u)/p[i]);a1.append((b-l)/p[i]);durations.append(t)
        print(k,i,round(t,3),time.strftime('%T'),flush=True)
    dest=CACHE/(k+'.npz')
    np.savez(CACHE/'stage.npz',ix=idx,y=y,u=u,r=r,l=l,J=np.stack(a0,-1).astype('f'),K=np.stack(a1,-1).astype('f'),times=durations)
    (CACHE/'stage.npz').replace(dest)
if __name__=='__main__':
    for k in sys.argv[1:] or DEV+VALID:probe(k)
