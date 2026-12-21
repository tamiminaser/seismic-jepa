"""Independent full-grid FD fixtures and small-grid dense modal forecasts."""
from train import *
weights=np.array(json.loads((ROOT/'model.json').read_text())['weights'])
base=json.loads((ROOT/'cases.json').read_text())
def checks(cfg,n):
    modal=n<192
    H=handoff(cfg['freq'])
    if modal:
        q,P,Q=eigensystem(cfg,n)
        assert q.min()>1e-8
    probes=[(5,11),(14,15),(18,6)] if modal else [(156,96),(96,156),(144,132),(120,146)]
    rows=[]
    for t,p in enumerate(reference(cfg,n)):
        if modal and t==H-1:prev=P@p.ravel()
        if modal and t==H:
            u=P@p.ravel()
            _,v=encode(u,(u-prev)/q,q,weights[:3])
            w0,w1,w2=weights[3:]
            theta=q*(w0+w1*q**2+w2*q**4)
        if t%4:continue
        hat=p
        if modal and t>H:
            angle=(t-H)*theta
            hat=(Q@(np.cos(angle)*u+np.sin(angle)*v)).reshape(p.shape)
        rows.append([t,np.linalg.norm(p[1]),*[p[1,z-1,x-1] for x,z in probes],
            *([hat[1,z-1,x-1] for x,z in probes] if modal else [])])
    return dict(cfg=cfg,n=n,probes=probes,modal=modal,rows=rows)
if __name__=='__main__':
    cases=[]
    for k in ['uniform','flat','dip','fold','lens']:
        cases.append(checks(dict(base,kind=k,depth=14,sx=9,sz=8),20))
        cases.append(checks(dict(base,kind=k),192))
    (ROOT/'checks.json').write_text(json.dumps(cases))
