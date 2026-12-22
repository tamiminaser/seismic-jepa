"""Second eight-shot VTI holdout, generated independently of training and scoring."""
import numpy as np
from cases3d import InputShot, materials

DESIGN={
    'G1':(41,55,25,1.54,40,(8.,-4.,-3.),None),
    'G2':(52,38,36,1.96,-68,(-3.,7.,5.),(3.,6.,-1.)),
    'G3':(54,57,13,1.75,-11,(3.,-6.,8.),None),
    'G4':(36,47,38,1.42,103,(1.,6.,-8.),(5.,-2.,4.)),
    'G5':(64,39,34,2.11,136,(-5.,2.,-9.),None),
    'G6':(40,66,19,1.68,56,(-4.,-8.,3.),(7.,-3.,3.)),
    'G7':(32,34,15,1.81,-36,(-4.,-3.,9.),None),
    'G8':(47,65,29,2.01,78,(6.,5.,3.),(3.,-4.,8.))
}
KEYS=tuple(DESIGN)

def family(key):
    return ('fans','boudins','slump','tablemounts')[KEYS.index(key)//2]

def shot(key):
    """Analytic solid VTI media. No reference or learned model is consulted."""
    i=KEYS.index(key)
    sx,sy,sz,hz,angle,direction,tangent=DESIGN[key]
    z,y,x=np.ogrid[:80,:96,:96]
    z,y,x=.032*z,.032*y-1.536,.032*x-1.536
    a=np.deg2rad(angle)
    u,v=x*np.cos(a)+y*np.sin(a),y*np.cos(a)-x*np.sin(a)
    h=z-np.clip((z-.16)/.64,0,1)*(.058*np.cos(1.7*u+3.2*v+i)-.052*u)
    def beds(depth,edges,layers):
        return np.array(layers,dtype=np.uint8)[np.digitize(depth,edges)]
    if family(key)=='fans':
        # Stacked fan sectors, triangular in plan, with coarse proximal facies.
        unit=beds(h,[.18,.36,.89,1.6,1.88,2.12,2.37],[0,3,1,4,5,6,7,8])
        for j in range(3):
            along=u+1.23-.13*j
            across=v-.64*(j-1)-.09*np.sin(i+4*u+2*j)
            r=np.hypot(along,across)
            sector=(along>0)&(np.abs(across)<.69*along)&(r<2.26)
            roof=.42+.34*j+.088*r
            base=roof+.29*np.clip(1-(r/2.26)**2,0,1)
            lobe=sector&(h>=roof)&(h<base)
            unit[lobe]=2
            unit[lobe&(r<1.1)]=5
    elif family(key)=='boudins':
        # A stretched competent limestone layer broken into rounded ribbons.
        unit=beds(h,[.15,.45,.84,1.7,2.02,2.29],[0,1,3,7,4,6,8])
        for j in range(5):
            xj=u-.63*(j-2)+.065*np.sin(4*v+j+i)
            center=1.19+.093*np.cos(3*v+i)+.075*u
            width=.258+.034*np.cos(3*v+1.4*j)
            unit[(xj/width)**4+((h-center)/.216)**4<1]=6
    elif family(key)=='slump':
        # Rafts of rotated layered rock embedded in a mud-rich mass flow.
        unit=beds(h,[.2,.54,1.54,1.72,2.10,2.28],[0,4,1,5,6,7,8])
        for j in range(10):
            dx=u-1.05*np.cos(2.42*j+i)*(.4+.08*j)
            dy=v-1.09*np.sin(2.42*j+i)*(.4+.08*j)
            dz=h-1.03-.13*np.cos(2*j+i)
            tilt=.72*np.sin(4.5*j+i)
            p=dx*np.cos(tilt)-dz*np.sin(tilt)
            q=dz*np.cos(tilt)+dx*np.sin(tilt)
            raft=(p/.39)**4+(dy/.29)**4+(q/.174)**4<1
            unit[raft]=3
            unit[raft&(q<0)]=6
    else:
        # Buried flat-topped volcanic edifices on a common fast basement.
        unit=beds(h,[.17,.37,.75,1.03,1.41,1.79,2.12],[0,1,3,5,4,7,1,8])
        for j in range(3):
            r=np.hypot((u-.98*(j-1))/.91,v-.48*np.cos(2.6*j+i))
            height=(1.12+.16*np.sin(j+i))*np.clip((1.03-r)/.78,0,1)
            unit[h>2.12-height]=8
    table=materials('T1')
    phi=np.arange(10)*.93+i*1.37+.17
    table[:,0]*=1+.022*np.cos(phi)
    table[:,1]=np.maximum(1280.,table[:,1]*(1+.021*np.sin(.81*phi)))
    table[:,2]*=1+.026*np.cos(1.14*phi)
    table[:,3:]*=1+.16*np.sin(phi[:,None]+np.arange(3))
    n=direction/np.linalg.norm(direction)
    f,M=n,np.zeros((3,3))
    if tangent is not None:
        s=tangent-np.dot(n,tangent)*n
        s/=np.linalg.norm(s)
        f,M=np.zeros(3),(np.outer(n,s)+np.outer(s,n))/np.sqrt(2)
    return InputShot(key,unit,table,(32*sx,32*sy,32*sz),hz,f,M)
