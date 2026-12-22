"""Full held-out predictions, checksums and signal diagnostics. No fitting."""
from train import ARMS, SEEDS, STEPS, AUX
from graph import OUT, ROOT, HERE, SHAPE, np, torch, predict, load, features, locations, scale, unpack, clock
from bank import KEYS, shot, WORK
from score import block, metrics
import hashlib, json, time, sys

def manifest():
    hashes={}
    for seed in SEEDS:
        for arm in ARMS:
            name=f'{arm}{seed}'
            record=json.loads((OUT/(name+'.json')).read_text())
            assert record['arm']==arm and record['seed']==seed and record['steps']==STEPS and record['aux']==AUX
            h=record['history']
            assert [a['step'] for a in h]==list(range(250,STEPS+1,250))
            assert record['chosen']==min(h,key=lambda a:np.mean(a['validation']))['step']
            for suffix in ['.pt','.json']+([] if arm=='wave' else ['_head.pt']):
                path=OUT/(name+suffix)
                hashes[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes

def check():
    assert manifest()==json.loads((OUT/'frozen.json').read_text())

def extract(q):
    points=locations()
    return [features(q,points[j:j+512]) for j in range(0,len(points),512)]

@torch.inference_mode()
def full(net,geo,isolated=False):
    c=clock()
    return unpack(np.concatenate([((net(*a,isolated=isolated)@c)*scale(a[0])[...,None]).numpy() for a in geo]))

def test():
    check()
    nets={f'{a}{i}':load(a,i) for i in SEEDS for a in ARMS}
    obs={}
    for k in KEYS:
        print(time.strftime('%T'),k,flush=True)
        s=shot(k)
        geo=extract(s)
        v=np.memmap(WORK/k/'fine.vol','<f4','r',shape=SHAPE)
        trace=np.fromfile(WORK/k/'fine.line','<f4').reshape(140,96)
        obs[k+'_ref']=trace
        iy=int(np.rint(s.xyz_m[1]/64))
        obs[k+'_slice']=v[39,:,iy,:,2].copy()
        for name,net in nets.items():
            tag=k+'_'+name
            forecast=full(net,geo)
            obs[tag+'_e']=block(v,forecast)
            obs[tag+'_line']=predict(net,s,line=True)
            if name.endswith(str(SEEDS[0])):
                obs[tag+'_slice']=forecast[39,:,iy,:,2].copy()
            del forecast
        # Fixed ablations, first seed only. No change to checkpoints.
        from dataclasses import replace
        other=shot(KEYS[(KEYS.index(k)+2)%len(KEYS)])
        wrong=extract(replace(s,ids=other.ids,table=other.table))
        for a in ('wave','direct','jepa'):
            net=nets[a+str(SEEDS[0])]
            obs[k+'_'+a+'_isolated']=block(v,full(net,geo,True))
            obs[k+'_'+a+'_wrong']=block(v,full(net,wrong))
        del wrong,geo
    np.savez_compressed(OUT/'observations.npz',**obs)
    check()

if __name__=='__main__':
    if '--freeze' in sys.argv:(OUT/'frozen.json').write_text(json.dumps(manifest(),indent=2)+'\n')
    check()
    if '--test' in sys.argv:test()
