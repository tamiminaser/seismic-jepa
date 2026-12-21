"""Train a separable spatial encoder on 3D elastic wavefields."""
import subprocess,json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
def experiments(n,count=12):
    rng=np.random.default_rng(606+n)
    base=json.loads((root/'default.json').read_text())
    rows=[]
    for k in range(count):
        cfg=dict(base,n=n,dx=640/n,kind=['uniform','flat','dip','dome'][k%4],depth=float(rng.uniform(.53,.75)),
                 sx=int(rng.uniform(.27,.73)*n),sy=int(rng.uniform(.27,.73)*n),sz=int(rng.uniform(.23,.48)*n),
                 speed=int(rng.integers(1900,2601)),vs=int(rng.integers(940,1341)),
                 other=int(rng.integers(2650,3141)),vsB=int(rng.integers(1330,1641)),
                 freq=int(rng.choice([10,12,15,17,19])),eps=float(rng.uniform(.08,.26)),delta=float(rng.uniform(.01,.08)),
                 gamma=float(rng.uniform(.02,.25)),epsB=float(rng.uniform(.01,.18)),deltaB=float(rng.uniform(.0,.06)),
                 gammaB=float(rng.uniform(.01,.16)),source=['vertical','explosion','x','y'][(k+k//4)%4])
        rows.append(cfg)
    return rows

def covariance(n):
    cfg=experiments(n)
    gen=subprocess.Popen(['node','snapshots.js'],cwd=root,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    gen.stdin.write(json.dumps(cfg).encode());gen.stdin.close()
    gram=np.zeros((n-1,n-1))
    for j,row in enumerate(cfg):
        for _ in range(20):
            b=gen.stdout.read(12*(n+1)**3)
            a=np.frombuffer(b,np.float32).reshape(3,n+1,n+1,n+1)[:,1:-1,1:-1,1:-1].astype(float)
            cov=np.zeros_like(gram)
            for axis in (1,2,3):
                x=np.moveaxis(a,axis,-1).reshape(-1,n-1)
                cov+=x.T@x
            gram+=cov/np.trace(cov)
        print(n,j+1,row['kind'],row['source'],flush=True)
    assert gen.wait()==0
    gram/=np.trace(gram)
    return gram,cfg

def dst(n,r):
    return np.sqrt(2/n)*np.sin(np.outer(np.arange(1,n),np.arange(1,r+1))*np.pi/n)

def build(n,r,method,g):
    G=g+.001*(np.eye(n-1,k=1)+np.eye(n-1,k=-1)-2*np.eye(n-1))
    v=np.linalg.eigh(G)[1][:,::-1][:,:r] if method=='pod' else dst(n,r)
    cardinal=dst(n,r)@dst(r+1,r).T
    l,_,rt=np.linalg.svd(v.T@cardinal)
    d=v@(l@rt)
    assert np.allclose(d.T@d,np.eye(r),atol=1e-10)
    D=np.pad(d,((1,1),(0,0)))
    b=D-np.roll(D,1,axis=0)
    X=b.T@b
    T=D.T@b
    R=X-T.T@T
    J=X-T@T.T
    assert np.linalg.eigvalsh(R)[0]>-1e-12 and np.linalg.eigvalsh(J)[0]>-1e-12
    return dict(n=n,r=r,method=method,d=D.ravel().tolist(),t=T.ravel().tolist(),R=R.ravel().tolist(),J=J.ravel().tolist(),
       norm=float(np.linalg.eigvalsh(X)[-1]),loss=1-float(np.trace(d.T@g@d)))

if __name__=='__main__':
    import sys
    if '--cached' in sys.argv:
        data=json.loads((root/'covariance.json').read_text())
    else:
        data={}
        for n in (32,40,48):
            gram,rows=covariance(n)
            data[str(n)]=dict(gram=gram.tolist(),shots=rows)
            (root/'covariance.json').write_text(json.dumps(data))
    bank={n:{method+str(r):build(int(n),r,method,np.array(row['gram']))
             for r in (16,20,24) for method in ['pod','sin']} for n,row in data.items()}
    # Additional high-detail levels use the same training covariance.
    for n,row in data.items():
        for r in [28,32,36]:
            if r<int(n):
                bank[n]['pod'+str(r)]=build(int(n),r,'pod',np.array(row['gram']))
    (root/'basis.json').write_text(json.dumps(bank,separators=(',',':')))
