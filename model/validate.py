from model.train import *
from model.graph import predict
import time
model,z,local=data()
design=designs(z,17)
buf=[(roster.shot(k),driver(roster.shot(k)),ref(k,'vol'),ref(k,'line')) for k in ('V1','V2','V3')]
def err(a,b):return round(float(np.linalg.norm(a-b)/np.linalg.norm(a))*100,2)
for p in (.06,.015,.003,.15,.5,1.,3.):
 net={**model,**fit(z,local,design,17,'jepa',p)}
 for q,d,a,b in buf:
    t=time.time();x,y,h=predict(q,net,d)
    print(p,q.name,round(time.time()-t,3),err(a,x),err(a[50:],x[50:]),err(b,y),err(b[100:],y[100:]),np.abs(h[-1]).max(),flush=True)
