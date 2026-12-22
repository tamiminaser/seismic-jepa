"""Held-out homogeneous isotropic inputs. SI units, positive z downward."""
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / '.runs' / 'mobile'
sys.path.insert(0, str(ROOT/'transfer'/'src'))
from cases3d import InputShot

CENTER = (1536, 1536, 960)
# P and S speeds, density, Ricker frequency, direction, displacement in grid cells.
CONFIG = {
    'M1': (3000, 1700, 2340, 1.53, (2,-5,3), (-5,7,0)),
    'M2': (3000, 1700, 2210, 1.87, (-3,4,5), (7,-6,5)),
    'M3': (3100, 1700, 2410, 1.67, (5,2,-3), (0,0,0)),
    'M4': (2860, 1650, 2260, 1.73, (3,-4,-2), (-7,-3,-4)),
    'M5': (3240, 1740, 2490, 1.49, (-4,1,-5), (4,5,3)),
    'M6': (3190, 1770, 2390, 1.92, (-2,-3,4), (6,-7,-5)),
}
TEST = list(CONFIG)
EXTENDED = ['M1','M6']

def shot(key):
    vp, vs, rho, hz, direction, offset = CONFIG[key]
    xyz = tuple(c+32*d for c,d in zip(CENTER,offset))
    f = np.array(direction, dtype=float) / np.linalg.norm(direction)
    table = np.tile([float(vp),vs,rho,0,0,0],(10,1))
    return InputShot(key,np.zeros((80,96,96),dtype=np.uint8),table,xyz,hz,f,np.zeros((3,3)))
