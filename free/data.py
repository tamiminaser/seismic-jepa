"""Development bank only. No new test examples."""
from graph import *
TRAIN=[f'T{i}' for i in range(1,7)]+[f'D{i}' for i in range(1,4)]+[f'X{i:02d}' for i in range(1,13)]+[f'Z{i}' for i in range(1,7)]+['W1','W2','W5','W6']
VALID=['V1','V2','W3','W4']
def history(k):
    assert k in TRAIN+VALID
    d=ROOT/'.runs/transfer'/k
    rock=np.fromfile(d/'rock.bin','u1').reshape(80,96,96)
    with (d/'case.txt').open() as f:
        _,x,y,z,hz,_=f.readline().split()
        table=np.loadtxt(f)
    b=np.loadtxt(d/'force.txt')
    return InputShot(k,rock,table,tuple(32*int(i) for i in (x,y,z)),float(hz),b[:3],b[3:].reshape(3,3))

def build(keys,count):
    q=locations()
    rows=[]
    for k in keys:
        s=history(k)
        rng=np.random.default_rng(1221+(TRAIN+VALID).index(k))
        idx=rng.choice(len(q),count,replace=False)
        points=q[idx]
        g,rock,f,R=features(s,points)
        x,y,z=np.moveaxis((points/64).astype(int),-1,0)
        v=np.memmap(ROOT/'.runs/transfer'/k/'fine.vol','<f4','r',shape=SHAPE)
        obs=torch.from_numpy(v[:,z-1,y,x].transpose(1,2,3,0).copy())/scale(g)[...,None]
        norm=obs.square().mean().sqrt()
        print(k,float(norm),flush=True)
        rows.append((g,rock,f,R,obs,norm.expand(len(g),1,1,1)))
    return tuple(torch.cat(c) for c in zip(*rows))
if __name__=='__main__':
    CACHE.mkdir(parents=True,exist_ok=True)
    torch.save((build(TRAIN,2304),build(VALID,768)),CACHE/'inputs.pt')
