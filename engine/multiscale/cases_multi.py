"""R-series evaluation inputs in SI units with positive depth downward."""
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / '.runs' / 'multiscale'
sys.path.insert(0, str(ROOT / 'transfer' / 'src'))
from cases3d import InputShot

CENTER = (1536, 1536, 960)
# Vp, Vs, density, peak Hz, unnormalized force, grid offset in x,y,z.
CONFIG = {
    'R1': (3220, 1715, 2430, 1.77, (-5,2,6), (-5,7,-3)),
    'R2': (2960, 1690, 2300, 1.94, (1,-4,-5), (2,4,-4)),
    'R3': (3080, 1705, 2330, 1.54, (4,1,-3), (7,-1,-5)),
    'R4': (3200, 1740, 2470, 1.89, (3,6,1), (2,2,3)),
    'R5': (2980, 1720, 2250, 1.66, (-2,5,-6), (2,-7,-1)),
    'R6': (3110, 1750, 2390, 1.52, (4,-3,2), (-5,-5,5)),
    'R7': (3170, 1695, 2360, 1.81, (-5,-4,2), (-1,-7,1)),
    'R8': (3020, 1735, 2290, 1.73, (2,1,6), (3,-1,4)),
}
TEST = list(CONFIG)


def shot(key):
    vp, vs, rho, hz, direction, offset = CONFIG[key]
    xyz = tuple(c + 32*d for c,d in zip(CENTER,offset))
    f = np.asarray(direction,dtype=float) / np.linalg.norm(direction)
    table = np.tile([float(vp),vs,rho,0,0,0],(10,1))
    return InputShot(key,np.zeros((80,96,96),dtype=np.uint8),table,xyz,hz,f,np.zeros((3,3)))
