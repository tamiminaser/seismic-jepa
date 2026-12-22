import numpy as np
from cases3d import materials
DESIGN={'Y1':((1152,1888,896),1.45), 'Y2':((2016,1120,1248),1.90),
        'Y3':((1376,1568,1344),2.05)}
def sample(key):
    """Three different channel realizations, separate from the development and X families."""
    j=list(DESIGN).index(key)
    xyz,hz=DESIGN[key]
    z,y,x=np.ogrid[:80,:96,:96]
    x=x*.032-1.536
    y=y*.032-1.536
    z=z*.032
    angle=[.31,-.91,1.39][j]
    a,b=np.cos(angle),np.sin(angle)
    r,s=a*x-b*y,b*x+a*y
    base=.085*np.sin(3.1*r+j)*np.cos(2.3*s)+.09*s
    offset=(r-.28*s+.17*j-.25*z>0)*(.14+.037*j)
    h=z-(base+offset)*np.clip((z-.18)/.75,0,1)
    ids=np.array([0,1,3,4,5,1,7,6,8],dtype=np.uint8)[np.digitize(
        h,[.135,.4,.71,.89,1.12,1.32,1.65,2.19])]
    for p in range(3):
        cross=s-.46*np.sin((2.2+.35*p)*r+j+p)-.22*(p-1)
        elevation=h-(.55+.49*p)+.05*np.cos(4*r-j)
        ids[(cross/(.29+.05*j))**2+(elevation/.13)**2<=1]=2
    if j==1:
        ids[((s-.2)/.38)**2+((r+.3+.23*z)/.68)**2+((z-1.73)/.57)**2<1]=9
    table=materials('T1')
    idx=np.arange(len(table))+1
    table[:,0]*=1+.014*np.sin(1.3*idx+j)
    table[:,1]=np.maximum(1280.,table[:,1]*(1+.019*np.cos(.64*idx-j)))
    table[:,2]*=1+.021*np.cos(1.83*idx+j)
    table[:,3:]*=1+.15*np.sin(1.1*idx[:,None]+np.arange(3)+j)
    f=np.array([[2.,-1.,3.],[1.,3.,-2.],[-3.,-2.,1.]])[j]/np.sqrt(14.)
    M=np.zeros((3,3))
    if j==1:
        v=np.cross(f,[.2,1.,.7])
        v/=np.linalg.norm(v)
        M=(np.outer(v,f)+np.outer(f,v))/np.sqrt(2)
        f=np.zeros(3)
    return dict(ids=ids,materials=table,xyz_m=np.array(xyz),hz=np.array(hz),f=f,M=M)
