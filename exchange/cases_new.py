"""P-series evaluation inputs in SI units with positive depth downward."""
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / '.runs' / 'exchange'
sys.path.insert(0, str(ROOT / 'transfer' / 'src'))
from cases3d import InputShot

CENTER = (1536, 1536, 960)
# Vp, Vs, density, peak Hz, unnormalized force, grid offset in x,y,z.
CONFIG = {
    'P1': (2960, 1740, 2240, 1.62, (4,-1,2), (2,-3,-5)),
    'P2': (3140, 1690, 2360, 1.86, (-5,2,1), (-6,4,2)),
    'P3': (3210, 1710, 2480, 1.48, (1,3,-6), (7,-4,4)),
    'P4': (2990, 1695, 2290, 1.95, (-2,-6,3), (-4,-6,-2)),
    'P5': (3180, 1750, 2440, 1.79, (3,5,2), (1,5,5)),
    'P6': (3010, 1720, 2310, 1.69, (-1,2,5), (-2,3,0)),
}
TEST = list(CONFIG)


def shot(key):
    vp, vs, rho, hz, direction, offset = CONFIG[key]
    xyz = tuple(c + 32*d for c,d in zip(CENTER,offset))
    f = np.asarray(direction,dtype=float) / np.linalg.norm(direction)
    table = np.tile([float(vp),vs,rho,0,0,0],(10,1))
    return InputShot(key,np.zeros((80,96,96),dtype=np.uint8),table,xyz,hz,f,np.zeros((3,3)))
