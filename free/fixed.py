"""Single-change target ablation. Use exactly the JEPA path with a frozen teacher."""
from train import Joint,fit,OUT,CACHE,STEPS,SEEDS,AUX,torch
import argparse,json,hashlib
from pathlib import Path

EXTRA=OUT/'fixed'
def build(seed):
    # The teacher is already initialized as a detached copy of the student.
    # Isolate the effect of tracking the online encoder after each step.
    EXTRA.mkdir(exist_ok=True)
    train,val=torch.load(CACHE/'inputs.pt',weights_only=True,mmap=True)
    original=Joint.update
    try:
        Joint.update=lambda self:None
        fit(train,val,'jepa',seed,STEPS,AUX,EXTRA)
    finally:
        Joint.update=original
    for ext in ['.json','.pt','_head.pt']:
        (EXTRA/f'jepa{seed}{ext}').replace(EXTRA/f'fixed{seed}{ext}')
    p=EXTRA/f'fixed{seed}.json'
    r=json.loads(p.read_text())
    r.update(arm='fixed',ema=0)
    p.write_text(json.dumps(r,indent=2)+'\n')

def fingerprint():
    from graph import Spatial
    hashes={}
    for seed in SEEDS:
        torch.manual_seed(seed)
        net=Spatial()
        joint=Joint('jepa')
        p=EXTRA/f'fixed{seed}_head.pt'
        head=torch.load(p,weights_only=True)['joint']
        for key,t in joint.teacher.state_dict().items():
            assert torch.equal(t,head['teacher.'+key])
            assert not torch.equal(t,head['encoder.'+key])
        tracked=torch.load(OUT/f'jepa{seed}_head.pt',weights_only=True)['joint']
        assert not torch.equal(tracked['teacher.0.weight'],head['teacher.0.weight'])
        for ext in ['.json','.pt','_head.pt']:
            p=EXTRA/f'fixed{seed}{ext}'
            hashes[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
    return hashes

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,choices=SEEDS)
    p.add_argument('--freeze',action='store_true')
    args=p.parse_args()
    if args.seed:build(args.seed)
    else:
        path=EXTRA/'manifest.json'
        if args.freeze:path.write_text(json.dumps(fingerprint(),indent=2)+'\n')
        assert fingerprint()==json.loads(path.read_text())
        print('Verified frozen nonlinear targets for all paired seeds.')
