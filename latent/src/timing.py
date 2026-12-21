"""R1 CPU benchmark. Run after the native benchmark, without other jobs."""
import math,json,time,platform
import numpy as np
from cases import ROOT,WORK,OUT
from predict import load,predict
from study import train,probe,truth,metrics,energies,subspace
from transition import taps,drive

def measure(fn,batch=1):
    t=time.perf_counter()
    for _ in range(batch):fn()
    return (time.perf_counter()-t)/batch

def main():
    folder=WORK/'R1'
    native={k:[] for k in ('fd','portable','base','hybrid')}
    for row in (folder/'bench.log').read_text().splitlines():
        i,k,t=row.split()
        assert int(i)==len(native[k])
        native[k].append(float(t))
    assert all(len(r)==3 for r in native.values())
    h,l=probe('R1')
    y,g=truth('R1')
    hybrid=np.fromfile(folder/'hybrid.line','<f4').reshape(g.shape)
    hv=np.memmap(folder/'hybrid.vol','<f4','r',shape=y.shape)
    with np.load(ROOT/'scale/results/lines.npz') as old:
        np.testing.assert_allclose(hybrid[81::2],old['R1_learned_detail'],rtol=1e-5,atol=1e-6)
    # Resident arrays and trained operators. Include source-time expansion
    # and prediction. Keep disk output, error scoring and setup separate.
    model=load('R1',True)
    _=float(h.sum())
    fit=[]
    for _ in range(3):
        t=time.perf_counter()
        trained,gram=train(h,l,len(model[0]))
        spatial=trained['v'].T.astype('f')@h
        fit.append(time.perf_counter()-t)
    # Same rank, ordinary POD of the joint receiver + volume pulse samples.
    r=len(model[0])
    v=subspace(gram,lookahead=0,trace_weight=.5,taper=0)[0][:,:r].copy()
    pod_line=v.T@l
    pod_vol=v.T.astype('f')@h
    def conv(vol):
        q=taps(drive(1.6))
        return q@l, q[1::2].astype('f')@h if vol else None
    def pod(vol):
        q=taps(drive(1.6))@v
        return q@pod_line, q[1::2].astype('f')@pod_vol if vol else None
    short=(*model[:3],None)
    def latent(vol):
        return predict(model if vol else short,1.6)
    methods={'latent':latent,'conv':conv,'pod_conv':pod}
    with np.load(OUT/'measurements.npz') as data:
        for k in ('latent','conv'):
            np.testing.assert_allclose(methods[k](False)[0],data['R1_'+k],rtol=1e-7,atol=1e-8)
    results={'native':native,'fit_s':fit,'platform':platform.system()+' '+platform.machine(),
        'numpy':np.__version__,'probe_s':np.loadtxt(folder/'probe.seconds').tolist(),
        'full':{},'line':{},'accuracy':{}}
    for k,line,vol in [('hybrid',hybrid,hv),*[(k,*fn(True)) for k,fn in methods.items()]]:
        results['accuracy'][k]=metrics(line,g,energies(vol.reshape(y.shape),y))
    for mode,batch,n in [('line',50,15),('full',1,15)]:
        fns=list(methods.items())
        for k,fn in fns:
            results[mode][k]=[]
            fn(mode=='full')
        for i in range(n):
            for j in range(len(fns)):
                k,fn=fns[(i+j)%len(fns)]
                results[mode][k].append(measure(lambda:fn(mode=='full'),batch))
    m={k:float(np.median(times)) for group in ['native','full'] for k,times in results[group].items()}
    setup=results['probe_s'][1]+float(np.median(fit))
    results.update(median_seconds=m,setup_seconds=setup,
        repeats_to_pay_back=math.floor(setup/(m['fd']-m['latent']))+1,
        note='R1. Native constructor, stepping and outputs. Reuse begins with arrays resident. Wall seconds. Line uses batches of 50. Full includes 70 decoded volumes and 140 receiver samples. Setup includes probe generation plus fit, excluding model serialization.')
    print(json.dumps(results,indent=2,allow_nan=False))
    (OUT/'timings.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
