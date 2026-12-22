"""Offline, training-only shared spatial basis. Rows pack all three force responses."""
from cases import TRAIN, WORK
from pathlib import Path
import numpy as np

OUT=Path(__file__).resolve().parent/'results'
V=39*48*48*3
L=192
LINE_WEIGHT=6.
RANK=36

def dataset():
    assert TRAIN==[f'T{i}' for i in range(1,7)]
    pairs=[]
    for group in (TRAIN[:3],TRAIN[3:]):
        rows=[]
        for k in group:
            vol=np.memmap(WORK/k/'fine.vol','<f4','r',shape=(70,V))
            line=np.fromfile(WORK/k/'fine.line','<f4').reshape(70,L)
            rows.append((vol,line))
        pairs.append(rows)
    for i in range(3):
        for j in range(0,V,8192):
            yield (i,slice(j,min(j+8192,V)),np.concatenate([p[i][0][:,j:j+8192] for p in pairs]).astype(float))
        yield i,slice(V,V+L),LINE_WEIGHT*np.concatenate([p[i][1] for p in pairs]).astype(float)

def build():
    gram=sum(x@x.T for _,_,x in dataset())
    s,U=np.linalg.eigh(gram)
    norm=np.sqrt(s.sum()/140)
    sv=np.sqrt(s[:-RANK-1:-1])
    proj=U[:,:-RANK-1:-1]
    snapshots=(proj*sv/norm).reshape(2,70,RANK)
    # Fix sign to make the training coordinates reproducible.
    signs=np.sign(proj[abs(proj).argmax(0),np.arange(RANK)])
    snapshots*=signs
    read=(proj*(signs*norm/sv)).T
    basis=np.empty((3,RANK,V+L),'f')
    for i,ix,x in dataset():
        basis[i,:,ix]=read@x
    basis[:,:,V:]/=LINE_WEIGHT
    OUT.mkdir(exist_ok=True)
    np.savez(OUT/'coordinates.npz',snapshots=snapshots,singular=sv/norm,norm=norm)
    for i in range(3):
        np.save(OUT/f'axis{i}.npy',basis[i].astype('f2'),allow_pickle=False)
    print('rms',norm,'truncation',np.sqrt(s[:-RANK].sum()/s.sum()))
if __name__=='__main__':build()
