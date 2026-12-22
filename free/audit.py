"""Control checks for the archived networks. No reference bank needed for live tests."""
from train import Joint,ARMS,SEEDS
from graph import *
from bank import shot
from evaluate import check
from dataclasses import replace
import json

@torch.inference_mode()
def live():
    check()
    trainable=lambda m:sum(p.numel() for p in m.parameters() if p.requires_grad)
    counts={k:trainable(Joint(k)) for k in ARMS if k!='wave'}
    assert len(set(counts.values()))==1
    base=shot('F1')
    moment=shot('F2').M
    a=replace(base,f=np.zeros(3),M=moment)
    c=replace(base,f=base.f*.73,M=moment*(-.57))
    zero=replace(base,f=np.zeros(3))
    q=locations()
    # Check the trace ordering and the cell mapping separately.
    np.testing.assert_array_equal(unpack(locations(True).repeat(140,axis=-1).reshape(48,8,3,140)[:,:, [1,2,0],:],True)[0],np.arange(96)*32)
    test=np.broadcast_to(q[...,None],(len(q),8,3,70))
    z,y,x=np.indices((39,48,48))
    np.testing.assert_array_equal(unpack(test)[0],np.stack([x,y,z+1],-1)*64)
    points=q[::43]
    examples=[features(e,points) for e in (base,a,c,zero)]
    def relative(a,b):
        return float((a-b).norm()/b.norm())
    errors=[]
    for i in SEEDS:
        for arm in ARMS:
            net=load(arm,i)
            z1,z2,z3,z0=[net(*ex) for ex in examples]
            assert torch.count_nonzero(z0)==0
            errors.append(relative(z3@clock(),(.73*z1-.57*z2)@clock()))
    # Closed form real readout vs explicit phase recurrence of the codes.
    re,im=z1.double().chunk(2,-1)
    freq=net.freq.double()
    state=torch.complex(re,-im)*torch.exp(-1.6j*torch.pi*freq)
    phase=torch.exp(.08j*torch.pi*freq)
    trace=[]
    for _ in range(70):
        state=state*phase
        trace.append(state.real.sum(-1))
    rotation=relative(torch.stack(trace,-1),z1@clock())
    assert max(errors)<1e-5 and rotation<1e-5
    return dict(parameters=trainable(net),auxiliary=counts,max_superposition=max(errors),readout_error=rotation)

@torch.inference_mode()
def embeddings():
    # Is the EMA target nonconstant and predictable? Permute within
    # validation shots, moving all eight points of a cell together.
    _,val=torch.load(CACHE/'inputs.pt',weights_only=True,mmap=True)
    reports={}
    C=clock()
    for seed in SEEDS:
        model=load('jepa',seed)
        head=Joint('jepa')
        head.load_state_dict(torch.load(OUT/f'jepa{seed}_head.pt',weights_only=True)['joint'])
        pred,truth=[],[]
        for ids in torch.arange(len(val[0])).split(48):
            g,r,f,R,y,w=[a[ids] for a in val]
            x=model(g,r,f,R)
            a=(x/(w+.03))@(C@C.T/35.)
            b=(y/(w+.03))@(C.T/35.)
            pred.append(head.head(head.encoder(3*a)))
            t=head.teacher(3*b)
            truth.append(t)
        p,t=torch.cat(pred),torch.cat(truth)
        raw=t.flatten(0,2)
        eig=torch.linalg.eigvalsh(torch.cov(raw.double().T))
        eff=float(eig.sum().square()/eig.square().sum())
        t=(t-raw.mean(0))/(raw.std(0,unbiased=False)+1e-4)
        t2=t.unflatten(0,(4,-1)).roll(187,1).flatten(0,1)
        reports[str(seed)]=dict(participation=eff,relative_mse=float((p-t).square().sum()/t.square().sum()),
            shifted_mse=float((p-t2).square().sum()/t.square().sum()))
    return reports

def buried():
    from data import history
    result={}
    for k in ('X01','X05','X09'):
        s=history(k)
        folder=ROOT/'.runs/transfer'
        d=folder/(k+'-lens')
        for filename in ('force.txt','case.txt'):
            assert (d/filename).read_bytes()==(folder/k/filename).read_bytes()
        q=replace(s,ids=np.fromfile(d/'rock.bin','u1').reshape(80,96,96))
        obs=np.fromfile(d/'out.line','<f4').astype(float)-np.fromfile(folder/k/'fine.line','<f4')
        result[k]={}
        for arm in ['wave','direct','jepa']:
            for seed in SEEDS:
                net=load(arm,seed)
                diff=(predict(net,q,True)-predict(net,s,True)).astype(float).ravel()
                result[k][arm+str(seed)]=dict(error=np.linalg.norm(diff-obs)/np.linalg.norm(obs),
                    amplitude=np.linalg.norm(diff)/np.linalg.norm(obs),cosine=np.dot(diff,obs)/np.linalg.norm(diff)/np.linalg.norm(obs))
    return result

if __name__=='__main__':
    result=live()
    print(result)
    if '--build' in sys.argv:
        result.update(embeddings=embeddings(),buried=buried())
        (OUT/'audit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print(result['embeddings'])
