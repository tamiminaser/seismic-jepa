"""Controlled three-layer reflection pair. Coordinates in metres, z positive down."""
import numpy as np
from cases3d import InputShot

KEYS = ('P1', 'P2')
SOURCE = (1536, 1536, 448)
PROBE = (1536, 1536, 832)
FIRST_LIMESTONE = (46, 66)
FIRST_LOWER_SHALE = 72
HZ = 2.15
# Same ten lithologies as the basin. Only marine shale (1), limestone (6)
# and lower shale (7) enter either of these two layered grids.
ROCK = np.array([
    [2400,1280,2140,.05,.02,.04], [2750,1410,2290,.18,.07,.16],
    [2590,1380,2200,.04,.01,.04], [3100,1670,2370,.09,.03,.08],
    [3240,1680,2390,.21,.08,.18], [2930,1570,2270,.06,.02,.04],
    [4370,2410,2650,.04,.02,.03], [3650,1940,2490,.16,.06,.14],
    [5100,2920,2720,.02,.01,.02], [4500,2530,2160,0.,0.,0.],
], dtype=float)


def shot(key):
    ids = np.full((80, 96, 96), 1, dtype=np.uint8)
    ids[FIRST_LIMESTONE[KEYS.index(key)]:FIRST_LOWER_SHALE] = 6
    ids[FIRST_LOWER_SHALE:] = 7
    return InputShot(key, ids, ROCK.copy(), SOURCE, HZ,
                     np.array([0., 0., 1.]), np.zeros((3,3)))


def shots():
    return {k: shot(k) for k in KEYS}
