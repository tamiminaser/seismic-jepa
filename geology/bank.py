"""Four unseen synthetic families, two independent Earth/shot pairs per family."""
import numpy as np
from cases3d import InputShot, materials

DESIGN={
    'F1':(48,60,22,1.64,32,(7.,3.,-4.),None),
    'F2':(58,35,33,1.93,-37,(4.,-5.,2.),(1.,4.,7.)),
    'F3':(31,53,39,2.07,75,(-2.,6.,-7.),None),
    'F4':(63,62,16,1.46,12,(3.,1.,-7.),(-3.,6.,2.)),
    'F5':(60,42,31,1.34,126,(3.,-7.,5.),None),
    'F6':(35,63,40,1.84,-53,(-5.,1.,6.),(4.,-6.,3.)),
    'F7':(38,38,13,1.77,-15,(-7.,-2.,4.),None),
    'F8':(54,52,25,2.16,52,(7.,-3.,1.),(3.,5.,-6.))
}
KEYS=tuple(DESIGN)

def family(key):
    return ('folds','valleys','evaporites','pipes')[KEYS.index(key)//2]

def shot(key):
    """Return a source and solid VTI Earth without access to simulation data."""
    i=KEYS.index(key)
    sx,sy,sz,hz,angle,direction,tangent=DESIGN[key]
    z,y,x=np.ogrid[:80,:96,:96]
    z,y,x=.032*z,.032*y-1.536,.032*x-1.536
    a=np.deg2rad(angle)
    u,v=x*np.cos(a)+y*np.sin(a),y*np.cos(a)-x*np.sin(a)
    h=z-np.clip((z-.1)/.55,0,1)*(.063*np.sin(2*u-2.5*v+i)+.045*v)
    def beds(depth,edges,layers):
        return np.array(layers,dtype=np.uint8)[np.digitize(depth,edges)]
    if family(key)=='folds':
        # Two interfering sets of smooth folded strata. Beds remain single-valued.
        contrast=.235*np.cos(5*u+.7*np.sin(2*v+i))*np.cos(2.3*v+i)+.113*np.cos(4*v-.9*u)
        h=h+np.clip((z-.22)/.84,0,1)*contrast
        unit=beds(h,[.19,.44,.73,.89,1.19,1.36,1.65,1.91,2.33],[0,3,4,6,1,5,7,6,7,8])
    elif family(key)=='valleys':
        # Buried erosional network with two tributaries, mud and basal sand.
        center=.24*np.sin(2.6*u+.6*i)+.08
        cut=.83*np.exp(-((v-center)/.34)**2)
        for sign in (-1,1):
            arm=.82*(u+.5*sign)+.12*np.cos(4*u+i)
            cut=np.maximum(cut,.56*np.exp(-((v-center-sign*arm)/.23)**2)*np.clip(1+arm*4,0,1))
        unit=beds(h,[.19,.38,.6,.9,1.08,1.39,1.81,2.14],[0,1,4,6,7,5,7,6,8])
        unit[(h>=.38)&(h<.38+cut)]=1
        unit[(h>=.38+.68*cut)&(h<.38+cut)]=2
    elif family(key)=='evaporites':
        # Multiple tapering bedded salt cycles in a broad sag.
        h=h-.24*np.clip((z-.24)/.8,0,1)*np.exp(-.75*(u*u+v*v))
        unit=beds(h,[.18,.4,.71,1.78,2.03,2.3],[0,3,5,4,6,7,8])
        for j in range(3):
            center=.88+.34*j+.043*np.cos(3*v+i+j)
            half=.104*np.clip(1.35-.56*(u-.45*(j-1))**2-.19*(v+.35*j)**2,0,1)
            unit[np.abs(h-center)<half]=9
    else:
        # Subvertical, slightly tilted collapse pipes with low-speed cores.
        unit=beds(h,[.22,.51,.74,1.22,1.56,1.94,2.26],[0,1,5,6,4,6,7,8])
        for j in range(5):
            center=.76*np.cos(2.5*j+i)+.15*(z-1.4)
            r=np.hypot(u-center,v-.9*np.sin(2.5*j+i)-.07*np.cos(3*z+j))
            ramp=np.clip((z-.32-.055*j)/.38,0,1)
            radius=(.24+.045*np.sin(4*z+j+i))*ramp
            unit[r<radius]=3
            unit[r<.68*radius]=2
    table=materials('T1')
    phi=np.arange(10)*1.31+i*1.12+.46
    table[:,0]*=1+.027*np.sin(phi)
    table[:,1]=np.maximum(1280.,table[:,1]*(1+.024*np.cos(1.13*phi)))
    table[:,2]*=1+.023*np.sin(.87*phi)
    table[:,3:]*=1+.15*np.cos(phi[:,None]+np.arange(3))
    n=direction/np.linalg.norm(direction)
    f,M=n,np.zeros((3,3))
    if tangent is not None:
        s=tangent-np.dot(n,tangent)*n
        s/=np.linalg.norm(s)
        f,M=np.zeros(3),(np.outer(n,s)+np.outer(s,n))/np.sqrt(2)
    return InputShot(key,unit,table,(32*sx,32*sy,32*sz),hz,f,M)
