"""Independent spatial eigendecomposition and FD checks for the JS implementation."""
from train import *
weights=np.array(json.loads((ROOT/'model.json').read_text())['weights'])
def check(n,kind,depth,speed,other,freq,sx,sz,receivers,modal):
    speedmap=np.where(geometry(n,kind,depth),other,speed)
    H=handoff(freq)
    if modal:q,V,r=eigensystem(speedmap)
    rows=[]
    for t,p in enumerate(reference(speedmap,freq,sx,sz,360)):
        if modal and t==H-1:prev=V.T@(p.ravel()/r)
        if modal and t==H:
            u=V.T@(p.ravel()/r)
            _,v=encode(u,(u-prev)/q,q,weights[:3])
            a,b,d=weights[3:]
            theta=q*(a+b*q**2+d*q**4)
        if t%4:continue
        hat=p
        if modal and t>H:
            arg=(t-H)*theta
            hat=(r*(V@(u*np.cos(arg)+v*np.sin(arg)))).reshape(p.shape)
        rows.append([t,np.linalg.norm(p),*[p[z-1,x-1] for x,z in receivers],
            *([hat[z-1,x-1] for x,z in receivers] if modal else [])])
    return dict(config=dict(kind=kind,depth=depth,speed=speed,other=other,freq=freq,sx=sx,sz=sz),
        n=n,receivers=receivers,modal=modal,rows=rows)
if __name__=='__main__':
    cases=[check(32,k,19,1850,2850,22,14,9,[(16,14),(23,26),(19,20)],True) for k in ['flat','dip','fold','lens']]
    cases+= [check(192,k,112,1800,2800,22,96,74,[(121,74),(146,148)],False) for k in ['flat','dip','fold','lens']]
    (ROOT/'checks.json').write_text(json.dumps(cases))
