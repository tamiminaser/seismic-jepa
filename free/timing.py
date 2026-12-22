"""Wall time from in-memory input, including feature construction and readout."""
from graph import OUT,ROOT,SHAPE,load,predict,np,torch
from evaluate import check
from bank import shot
from cases3d import prepare
from predict import native, load_model
import tempfile,time,json,sys,platform
from pathlib import Path

CASES=['F1','F4','F5','F8']
METHODS=['wave','direct','jepa','field']
def bench():
    nets={m:load(m,17) for m in METHODS[:-1]}
    weights=load_model('field')
    samples={}
    for i,key in enumerate(CASES):
        s=shot(key)
        def run(m):
            if m=='field':
                with tempfile.TemporaryDirectory() as tmp:
                    prepare(s,Path(tmp))
                    return native(tmp,m,weights,False)[2]
            net=nets[m]
            t=time.perf_counter()
            x,b=predict(net,s),predict(net,s,True)
            elapsed=time.perf_counter()-t
            assert x.shape==SHAPE and b.shape==(140,96)
            return elapsed
        if i==0:warm={m:run(m) for m in METHODS}
        order=METHODS[i:]+METHODS[:i]
        row=samples[key]={m:[] for m in METHODS}
        for m in order+order[::-1]:row[m].append(run(m))
        print(key,row,flush=True)
    return dict(system=platform.system(),machine=platform.machine(),threads=torch.get_num_threads(),
                warmup=warm,cases=samples,medians=summary(samples))

def summary(samples):
    assert list(samples)==CASES
    for row in samples.values():
        assert set(row)==set(METHODS)
        assert all(len(v)==2 and np.min(v)>0 for v in row.values())
    return {m:np.median([np.mean(row[m]) for row in samples.values()]) for m in METHODS}

if __name__=='__main__':
    check()
    path=OUT/'timing.json'
    if '--run' in sys.argv:path.write_text(json.dumps(bench(),indent=2)+'\n')
    result=json.loads(path.read_text())
    assert summary(result['cases'])==result['medians']
    print(result['medians'])
