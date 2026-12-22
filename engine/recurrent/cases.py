"""Homogeneous elastic benchmarks in SI units. All shots use a force, no tensor."""
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT/'.runs'/'recurrent'
sys.path.insert(0,str(ROOT/'transfer'/'src'))
from cases3d import InputShot

CENTER = (1536,1536,960)
TRAIN = [f'T{i}' for i in range(1,7)]
VALID = ['V1','V2']
PRIMARY = ['H1','H2','H3','H4']
OFFSET = ['O1','O2']
RATIO = ['R1','R2']
TEST = PRIMARY + OFFSET + RATIO
# Vp, Vs, density, peak Hz, direction before normalization, grid offsets from center
CONFIG = {
    **{k:(3000,1700,2300,2.2 if i<3 else 1.4,tuple(np.eye(3)[i%3]),(0,0,0))
       for i,k in enumerate(TRAIN)},
    'V1': (3000,1700,2200,1.78,(3,-2,4),(0,0,0)),
    'V2': (2850,1615,2400,1.61,(1,2,-3),(0,0,0)),
    'H1': (3000,1700,2310,1.56,(2,3,-1),(0,0,0)),
    'H2': (3000,1700,2420,2.06,(-3,1,3),(0,0,0)),
    'H3': (2700,1530,2180,1.71,(1,3,2),(0,0,0)),
    'H4': (3150,1785,2440,1.91,(-1,-2,5),(0,0,0)),
    'O1': (3000,1700,2280,1.68,(4,-2,1),(5,-4,0)),
    'O2': (3000,1700,2370,1.94,(2,1,-4),(-6,7,-5)),
    'R1': (3150,1700,2460,1.82,(-1,3,1),(0,0,0)),
    'R2': (3000,1600,2250,1.75,(1,-1,-2),(0,0,0)),
}

def shot(key):
    vp,vs,rho,hz,direction,offset = CONFIG[key]
    xyz=tuple(c+32*d for c,d in zip(CENTER,offset))
    f=np.array(direction,dtype=float)/np.linalg.norm(direction)
    table=np.tile([float(vp),vs,rho,0,0,0],(10,1))
    return InputShot(key,np.zeros((80,96,96),dtype=np.uint8),table,xyz,hz,f,np.zeros((3,3)))
