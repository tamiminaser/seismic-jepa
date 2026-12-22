"""Six separately held-out synthetic VTI cases and immutable earlier-study controls."""
import numpy as np
from cases3d import InputShot, materials

DESIGN = {
    'Z1': (39, 64, 13, 1.86,  38, (2., 5., -4.), None),
    'Z2': (62, 32, 37, 1.55, -11, (3., 1., 2.), (-1., 2., 4.)),
    'Z3': (29, 56, 42, 2.13, -54, (-5., 4., 3.), None),
    'Z4': (55, 66, 11, 1.36,  61, (1., -2., 5.), (1., 2., 1.)),
    'Z5': (68, 45, 23, 1.48,  12, (-1., -4., 6.), None),
    'Z6': (32, 31, 31, 2.03, 119, (-4., 6., 1.), (3., 7., -3.))
}
KEYS = tuple(DESIGN)


def family(key):
    return ('carbonate','unconformity','intrusions')[KEYS.index(key)//2]


def shot(key):
    """Input generation only. Axes are x, y, depth; arrays use z, y, x."""
    i = KEYS.index(key)
    sx, sy, sz, hz, angle, direction, tangent = DESIGN[key]
    z, y, x = np.ogrid[:80,:96,:96]
    z, y, x = .032*z, .032*y-1.536, .032*x-1.536
    a = np.deg2rad(angle)
    u, v = x*np.cos(a)+y*np.sin(a), y*np.cos(a)-x*np.sin(a)
    relief = .09*np.sin(2*u+i)*np.cos(3*v) + .04*v
    ids = np.array([0,1,3,4,5,7,6,7,8],dtype='u1')
    beds = [.135,.43,.68,.97,1.17,1.48,1.72,2.15]
    if family(key)=='carbonate':
        # A curved carbonate barrier with patch reefs on its lagoon side.
        rim = u+.24*np.cos(2.4*v+i)+.23*i
        carbonate = .55*np.exp(-(rim/.32)**2)*(1+.19*np.cos(4*v))
        for p in range(4):
            carbonate += .31*np.exp(-((rim-.65-.16*np.sin(p))/.22)**2
                                     -((v+1.14-.74*p)/.28)**2)
        drape = np.clip((z-.13)/1.05,0,1)
        unit = ids[np.digitize(z+(.38*carbonate-relief)*drape,beds)]
        unit[(z>=1.47+relief-carbonate)&(z<1.72+relief)]=6
    elif family(key)=='unconformity':
        # Older, steeply dipping beds truncated by a gently tilted erosional surface.
        roof = .68+.095*v+.11*np.cos(2*u-v+i)
        older = z+(.43+.09*(i-2))*u-.14*v+.09*np.cos(3*v+i)
        lower = np.array([3,5,4,7,6,7,5,6,7,8],dtype='u1')
        unit = lower[np.digitize(older,[.21,.39,.58,.84,1.01,1.26,1.54,1.99,2.25])]
        upper = ids[np.digitize(z-relief,beds)]
        unit = np.where(z>roof,unit,upper)
        unit[(z<=roof)&(z>roof-.12-.08*np.cos(2*u+i))] = 2
    else:
        # Fast sill and steep branching dikes. Rock 8 is a high-velocity solid.
        unit = ids[np.digitize(z-relief,beds)]
        axis = u+.17*np.sin(2*v+i)-.18*(z-1.3)
        sill = 1.2+.21*np.cos(2.3*v+i)+.17*u
        dike = (np.abs(axis)<.087)&(z>sill-.1)
        branch = (np.abs(axis-.63*(1.65-z))<.067)&(z>.53)&(z<1.66)
        unit[dike|branch|((np.abs(z-sill)<.093)&(u*u+.6*v*v<1.75))]=8
    unit[z+.01*np.sin(u+v)<.13] = 0
    table = materials('T1')
    phase = (np.arange(10)+1)*1.47+.73*i
    table[:,0] *= 1+.019*np.sin(phase)
    table[:,1] = np.maximum(1280.,table[:,1]*(1+.025*np.cos(phase)))
    table[:,2] *= 1+.027*np.sin(phase*1.23)
    table[:,3:] *= 1+.19*np.cos(phase[:,None]+np.arange(3))
    n = direction/np.linalg.norm(direction)
    f, M = n, np.zeros((3,3))
    if tangent is not None:
        s = tangent - np.dot(n,tangent)*n
        s /= np.linalg.norm(s)
        f, M = np.zeros(3), (np.outer(n,s)+np.outer(s,n))/np.sqrt(2)
    return InputShot(key,unit,table,(32*sx,32*sy,32*sz),hz,f,M)
