"""Post hoc oracle decomposition on F. Never feeds a fit or a forecast."""
from graph import *
from evaluate import KEYS,check
from probe import sample
from statistics_free import verify
import json

@torch.inference_mode()
def collect():
    archive={}
    C=clock().double()
    # All possible readouts without the learned six-packet constraint.
    U,S,_=torch.linalg.svd(C.T,full_matrices=False)
    wide=U[:,S>1.e-5*S[0]]
    for k in KEYS:
        g,l,f,R,y=sample(k)
        for arm in ('jepa','direct','wave'):
            net=load(arm,17)
            capture=[]
            handle=net.rate.register_forward_hook(lambda m,inp,out:capture.append(out))
            z=net(g,l,f,R)
            handle.remove()
            lengths=torch.cat([g[...,:1].expand(-1,-1,4),g[...,11:12].expand(-1,-1,2)],-1)
            delay=(.13+.8*capture[0].sigmoid())*lengths
            arg=delay[...,None]*(2*torch.pi*net.freq)
            cs,sn=arg.cos(),arg.sin()
            band=(net.freq/(1.75+.5*g[...,3:4])).square()
            pulse=(band*(1-band).exp())[...,None,:]
            packets=torch.cat([torch.cat([pulse*cs,pulse*sn],-1),torch.cat([pulse*sn,-pulse*cs],-1)],-2)
            B=packets.double()@C
            # Independent amplitudes per receiver and component. Keep the
            # deployed incoming neighbor message fixed. Project the residual.
            _,sig,Q=torch.linalg.svd(B,full_matrices=False)
            Q=Q*(sig>1.e-5*sig[...,:1])[...,None]
            r=y.double()-(z@clock()*scale(g)[...,None]).double()
            p=(r@Q.transpose(-2,-1))@Q
            Q100=Q*(sig>.01*sig[...,:1])[...,None]
            p100=(r@Q100.transpose(-2,-1))@Q100
            t=(r@wide)@wide.T
            e=lambda a:a.square().sum((1,2,3))
            torch.testing.assert_close(e(r),e(p)+e(r-p),atol=1.e-9,rtol=1.e-9)
            archive[k+'_'+arm]=torch.stack([e(y.double()),e(r),e(p),e(r-p),e(r-t),e(r-p100)]).numpy()
    np.savez_compressed(OUT/'span.npz',**archive)

def replay():
    out={}
    with np.load(OUT/'span.npz') as file:
        for arm in ('jepa','direct','wave'):
            a,b,c,d,e,f=np.stack([file[k+'_'+arm].sum(1) for k in KEYS],axis=1)
            np.testing.assert_allclose(b,c+d)
            out[arm]=dict(error=np.sqrt(b/a).tolist(),free_amplitudes=np.sqrt(d/a).tolist(),
                          retained100=np.sqrt(f/a).tolist(),free_spectrum=np.sqrt(e/a).tolist(),outside=(d/b).tolist())
    return out

if __name__=='__main__':
    check()
    path=OUT/'span.json'
    if '--build' in sys.argv:
        collect()
        path.write_text(json.dumps(replay(),indent=2)+'\n')
    result=replay()
    verify(result,json.loads(path.read_text()))
    for name,d in result.items():print(name,{k:float(np.median(v)) for k,v in d.items()})
