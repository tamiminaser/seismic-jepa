"""Six separately held-out synthetic VTI cases and immutable earlier-study controls."""
import numpy as np
from cases3d import InputShot, materials

DESIGN = {
    'W1': (51, 61, 18, 1.69, 17, (4., 6., -5.), None),
    'W2': (34, 49, 39, 1.31, -47, (2., -2., 5.), (-3., 1., 4.)),
    'W3': (63, 53, 41, 2.19, 81, (-5., 7., 2.), None),
    'W4': (43, 27, 14, 1.73, -23, (5., 3., 1.), (1., -5., 2.)),
    'W5': (26, 41, 26, 1.58, 43, (3., -4., 7.), None),
    'W6': (54, 64, 31, 1.91, 134, (5., -6., 2.), (2., 4., -3.))
}
KEYS = tuple(DESIGN)


def family(key):
    return ('karst','caldera','clinoforms')[KEYS.index(key)//2]


def shot(key):
    """Analytic solid VTI realizations. Coordinates are in km with depth positive."""
    i = KEYS.index(key)
    sx, sy, sz, hz, angle, direction, tangent = DESIGN[key]
    z, y, x = np.ogrid[:80,:96,:96]
    z, y, x = .032*z, .032*y-1.536, .032*x-1.536
    a = np.deg2rad(angle)
    u, v = x*np.cos(a)+y*np.sin(a), y*np.cos(a)-x*np.sin(a)
    drape = np.clip((z-.12)/.67,0,1)
    datum = .05*np.sin(2.1*u+1.7*v+i)+.04*v
    if family(key)=='karst':
        # Buried limestone pavement. Collapse structures are filled with
        # low-velocity sediment, with local sag of the overburden.
        sink = np.zeros_like(u)
        for j in range(11):
            x0 = 1.32*np.sin(5.13*j+1.65*i)
            y0 = 1.22*np.cos(2.42*j+.39*i)
            radius = .19+.095*np.cos(j+i)**2
            r2 = ((u-x0)**2+1.4*(v-y0)**2)/radius**2
            sink = np.maximum(sink,np.exp(-r2))
        h=z-drape*(datum+.115*sink)
        ids=np.array([0,1,3,4,6,7,5,7,8],dtype='u1')
        unit=ids[np.digitize(h,[.155,.38,.69,.88,1.43,1.66,1.83,2.29])]
        unit[(h>=.88)&(h<.88+.52*sink)] = 2
    elif family(key)=='caldera':
        # Elliptical ring faults offset a fast basement. Low velocity
        # sediments infill the depression around a central resurgent dome.
        r=np.hypot((u+.11*np.sin(v*4+i))/(1.12+.05*(i-2)),v+.12*(i-2))
        depth = .37*(r<.92)+.24*(r<.74)-.46*np.exp(-(r/.33)**2)
        basement=1.33+datum+depth
        h=z-drape*(datum+depth*.45)
        ids=np.array([0,1,3,4,5,7],dtype='u1')
        unit=ids[np.digitize(h,[.14,.42,.66,.93,1.24])]
        unit[(z>.69+datum)&(z<basement-.19)&(r<.75)] = 3
        unit[(z>basement-.19)&(r<.92)] = 5
        unit[z>=basement] = 8
    else:
        # Prograding sigmoidal foresets with along-strike relief. The
        # sandy cores pinch out between the shelf and the distal toes.
        h=z-drape*datum
        ids=np.array([0,1,4,7,6,8],dtype='u1')
        unit=ids[np.digitize(h,[.14,.44,1.79,2.05,2.29])]
        for j in range(5):
            dx=u+.18*np.sin(2*v+i+.37*j)-.46*(j-2)
            center=.71+.073*(4-j)+.70*np.tanh(dx/.49)*.5+.35
            half=.14*np.exp(-((dx-.10)/.71)**2)
            unit[np.abs(h-center)<half]=5 if j%2 else 2
    table=materials('T1')
    phi=np.arange(10)*.89+i*.91+.31
    table[:,0]*=1+.021*np.cos(phi)
    table[:,1]=np.maximum(1280.,table[:,1]*(1+.02*np.sin(1.3*phi)))
    table[:,2]*=1+.028*np.cos(phi*.97)
    table[:,3:]*=1+.18*np.sin(phi[:,None]+np.arange(3))
    n = direction/np.linalg.norm(direction)
    f, M = n, np.zeros((3,3))
    if tangent is not None:
        s = tangent - np.dot(n,tangent)*n
        s /= np.linalg.norm(s)
        f, M = np.zeros(3), (np.outer(n,s)+np.outer(s,n))/np.sqrt(2)
    return InputShot(key,unit,table,(32*sx,32*sy,32*sz),hz,f,M)
