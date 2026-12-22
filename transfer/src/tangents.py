"""Shared training set for every target objective. Only development trajectories."""
import time,subprocess
from cases3d import *

D=12
SHAPE=(70,39,48,48,3)
PROBE=np.array([.5,.5,-.5,-.5,-.5,-.5,-.5,.6,.6,.5,.35,.35])
def simulation(key,theta,name):
    if len(theta)!=D:raise ValueError('operator parameter count')
    return float(subprocess.check_output([WORK/'run','predict',name,*map(str,theta)],cwd=WORK/key))

def load(key,tag):
    p=WORK/key/tag
    return np.memmap(str(p)+'.vol','<f4','r',shape=SHAPE),np.fromfile(str(p)+'.line','<f4').reshape(140,96)

def sample(key):
    if key not in TRAIN+VALID:raise ValueError('development only')
    folder=WORK/key
    rng=np.random.default_rng(3701+(TRAIN+VALID).index(key))
    ids=rng.choice(39*48*48,4096,replace=False)
    def observations(tag):
        v,s=load(key,tag)
        return v.reshape(70,-1,3)[:,ids,:].reshape(70,-1).T.copy(),s.T.copy()
    y,r=observations('fine')
    zero=np.zeros(D)
    timings=[simulation(key,zero,'linear')]
    y0,r0=observations('linear')
    derivative=[];receivers=[]
    for j,delta in enumerate(PROBE):
        print(time.strftime('%H:%M:%S'),key,'direction',j,flush=True)
        t=zero.copy();t[j]=delta
        timings.append(simulation(key,t,'linear'))
        u,l=observations('linear')
        derivative.append((u-y0)/delta)
        receivers.append((l-r0)/delta)
    for suf in ['.vol','.line']:(folder/('linear'+suf)).unlink()
    np.savez(folder/'sens.npz',ids=ids,target=y,context=y0,jac=np.stack(derivative,axis=2),
             sensor=r,line=r0,line_jac=np.stack(receivers,axis=2),seconds=timings)
if __name__=='__main__':
    for key in (sys.argv[1:] or TRAIN+VALID):
        sample(key)
