"""Q-series evaluation inputs in SI units with positive depth downward."""
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / '.runs' / 'horizon'
sys.path.insert(0, str(ROOT / 'transfer' / 'src'))
from cases3d import InputShot

CENTER = (1536, 1536, 960)
# Vp, Vs, density, peak Hz, unnormalized force, grid offset in x,y,z.
CONFIG = {
    'Q1': (2870, 1688, 2220, 1.72, (-3,1,5), (-7,3,4)),
    'Q2': (3290, 1745, 2490, 1.51, (2,-5,-4), (-2,-1,-3)),
    'Q3': (3120, 1705, 2350, 1.96, (5,3,1), (5,1,-4)),
    'Q4': (3040, 1730, 2320, 1.86, (1,4,-2), (3,-6,1)),
    'Q5': (3030, 1695, 2390, 1.48, (-4,3,-5), (-4,-2,5)),
    'Q6': (3050, 1750, 2280, 1.66, (6,-2,3), (1,2,-5)),
    'Q7': (3160, 1690, 2470, 1.85, (-2,-5,4), (5,-7,3)),
    'Q8': (3080, 1725, 2300, 1.61, (3,2,-6), (-4,6,0)),
}
TEST = list(CONFIG)


def shot(key):
    vp, vs, rho, hz, direction, offset = CONFIG[key]
    xyz = tuple(c + 32*d for c,d in zip(CENTER,offset))
    f = np.asarray(direction,dtype=float) / np.linalg.norm(direction)
    table = np.tile([float(vp),vs,rho,0,0,0],(10,1))
    return InputShot(key,np.zeros((80,96,96),dtype=np.uint8),table,xyz,hz,f,np.zeros((3,3)))
