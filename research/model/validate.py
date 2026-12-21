"""Generate independent Python reference fixtures for JavaScript tests."""
from train import *
from train import ROOT
weights=np.array(json.loads((ROOT/'model.json').read_text())['weights'])
base=json.loads((ROOT/'default.json').read_text())
def checks(cfg):
    n=cfg['n']; modal=n<20
    H=handoff(cfg['freq'])
    if modal:q,P,Q=eigensystem(cfg)
    probes=[(n//2,n//2,n//2),(n//4,3*n//4,n//2),(n//2,n//2,3*n//4)]
    rows=[]
    for t,p in enumerate(reference(cfg)):
        if modal and t==H-1:prev=P@p.ravel()
        if modal and t==H:
            u=P@p.ravel()
            _,v=encode(u,(u-prev)/q,q,weights[:3])
            w0,w1,w2=weights[3:]
            theta=q*(w0+w1*q**2+w2*q**4)
        if t%8:continue
        hat=p
        if modal and t>H:
            angle=(t-H)*theta
            hat=(Q@(np.cos(angle)*u+np.sin(angle)*v)).reshape(p.shape)
        rows.append([t,np.linalg.norm(p),*[p[z-1,y-1,x-1] for x,y,z in probes],
            *([hat[z-1,y-1,x-1] for x,y,z in probes] if modal else [])])
    return dict(cfg=cfg,probes=probes,modal=modal,rows=rows)
if __name__=='__main__':
    cases=[checks(dict(base,n=10,sx=4,sy=6,sz=3,kind=k)) for k in ['uniform','flat','dip','dome','lens']]
    cases.append(checks(base))
    cases.append(checks(dict(base,kind='lens',sx=24,sy=38,sigma=0)))
    (ROOT/'checks.json').write_text(json.dumps(cases))
