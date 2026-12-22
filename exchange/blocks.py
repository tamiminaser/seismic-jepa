"""Shared local space-time representation of an elastic displacement field."""
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
WORK=ROOT/'.runs/exchange'
BANK=ROOT/'.runs/mobile'
OUT=Path(__file__).resolve().parent/'results'
NT=4
SZ=(5,6,6)
GRID=(8,8,8)
N=512
DIM=NT*5*6*6*3
def pack(v):
    u=np.concatenate([v,v[:,-1:]],axis=1)
    return u.reshape(-1,NT,8,5,8,6,8,6,3).transpose(0,2,4,6,1,3,5,7,8).reshape(-1,N,DIM)
def unpack(u):
    return u.reshape(-1,8,8,8,NT,5,6,6,3).transpose(0,4,1,5,2,6,3,7,8).reshape(-1,40,48,48,3)[:,:39]
def raw(i):
    v=np.memmap(BANK/f'B{i:02d}/train.vol','<f4','r',shape=(80,39,56,56,3))
    return v[:,:,4:52,4:52]
def geometry():
    return np.indices(GRID).reshape(3,-1)
