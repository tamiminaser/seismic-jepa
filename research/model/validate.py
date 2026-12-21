"""Check separate dense assembly and independent Python stress divergence."""
from train import *
weights=np.array(json.loads((ROOT/'model.json').read_text())['weights'])
base=json.loads((ROOT/'default.json').read_text())
def get(cfg):
    n=cfg['n'];modal=n<16;rows=[];H=handoff(cfg['freq'])
    if modal:
        K=matrix(cfg)
        lam,V=np.linalg.eigh(K);assert lam.min()>0 and lam.max()<4
        q=np.sqrt(lam)
        src=force(cfg).ravel()
        a,b=np.zeros_like(src),np.zeros_like(src)
        for t in range(-H,0):
            j=(np.pi*t*.001*cfg['freq'])**2
            a,b=b,2*b-a-K@b+src*(1-2*j)*np.exp(-j)
    probes=[(n//2,n//2,n//2),(n//4,3*n//4,n//2),(n//2,n//2,3*n//4)]
    for t,p in enumerate(reference(cfg,320)):
        if modal and t==0:np.testing.assert_allclose(b,p.ravel(),atol=1e-9)
        if modal and t==H-1:prev=V.T@p.ravel()
        if modal and t==H:
            u=V.T@p.ravel()
            _,v=encode(u,(u-prev)/q,q,weights[:3])
            w0,w1,w2=weights[3:];theta=q*(w0+w1*q**2+w2*q**4)
        if t%8:continue
        if modal and t>H:
            angle=(t-H)*theta
            hat=(V@(np.cos(angle)*u+np.sin(angle)*v)).reshape(p.shape)
        else:hat=p
        def trace(a):return [a[k,z-1,y-1,x-1] for x,y,z in probes for k in range(3)]
        rows.append([t,np.linalg.norm(p),*trace(p),*(trace(hat) if modal else [])])
    return dict(cfg=cfg,probes=probes,modal=modal,rows=rows)
if __name__=='__main__':
    cases=[get(dict(base,n=8,sx=4,sy=3,sz=3,kind=k,source=f)) for k,f in zip(['uniform','flat','dip','dome','lens'],['x','explosion','vertical','y','explosion'])]
    cases.append(get(base))
    (ROOT/'checks.json').write_text(json.dumps(cases))
