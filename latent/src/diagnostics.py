"""Compare spatial derivatives, waveform timing and a matched-rank POD control."""
import argparse,json
import numpy as np
from cases import WORK,OUT,TEST,SHOTS
from transition import DT,M,drive,taps,subspace,relative
from study import truth,probe,energies,ratio
from predict import load,predict

def derivatives(u):
    """Centered on common 64 m lattice interior. No differences across boundary."""
    x=u.reshape(-1,39,48,48,3)
    dx=(x[:,1:-1,1:-1,2:]-x[:,1:-1,1:-1,:-2])/128
    dy=(x[:,1:-1,2:,1:-1]-x[:,1:-1,:-2,1:-1])/128
    dz=(x[:,2:,1:-1,1:-1]-x[:,:-2,1:-1,1:-1])/128
    return (dx[...,0]+dy[...,1]+dz[...,2],
            np.stack([dy[...,2]-dz[...,1],dz[...,0]-dx[...,2],dx[...,1]-dy[...,0]],axis=-1))

def compare_gradients(p,q):
    def frame(a):return a.reshape(len(a),-1)
    results=[]
    for s in range(0,70,5):
        sl=slice(s,s+5)
        results.append([energies(frame(x),frame(y)) for x,y in zip(derivatives(p[sl]),derivatives(q[sl]))])
    return np.concatenate(results,axis=2)

def shifts(p,q):
    # A single scale and linearized lag per trace: p(t) ~ a q(t) - a tau q'(t).
    # These are whole-trace sensitivities, not event time picks.
    t=(q[2:]-q[:-2])/(2*DT)
    def estimate(i):
        m=np.stack([q[1:-1,i],-t[:,i]],axis=1)
        a,b=np.linalg.lstsq(m,p[1:-1,i],rcond=None)[0]
        if abs(a)<.1:raise ValueError('inadequate scale for the timing linearization')
        return 1.e3*b/a
    return np.array([estimate(i) for i in range(q.shape[1])])

def compute():
    rows={}
    with np.load(OUT/'measurements.npz') as meas:
        for k in TEST:
            print(k,flush=True)
            h,l=probe(k)
            y,g=truth(k)
            model=load(k,True)
            hz=SHOTS[k][7]
            line,vol=predict(model,hz)
            raw=np.memmap(WORK/k/'portable-fitted.vol','<f4','r',shape=(70,M))
            # POD convolution is given the same sensor weighting, spatial
            # decoder size and Gaussian calibration as the learned recurrence.
            v=subspace(meas[k+'_gram'])[0][:,:len(model[0])].copy()
            q=taps(drive(hz))@v
            rows[k+'_pod_line']=q@(v.T@l)
            rows[k+'_pod_energy']=energies(q[1::2].astype('f')@(v.T.astype('f')@h),y)
            rows[k+'_latent']=compare_gradients(vol, y)
            rows[k+'_portable']=compare_gradients(raw, y)
    np.savez_compressed(OUT/'diagnostics.npz',**rows)

def collect():
    result={}
    with np.load(OUT/'measurements.npz') as meas,np.load(OUT/'portable.npz') as portable, \
         np.load(OUT/'diagnostics.npz') as d,np.load(OUT/'models.npz') as models:
        for k in TEST:
            truth=meas[k+'_truth'].astype(float)
            np.testing.assert_array_equal(truth,portable[k+'_gathers'][0])
            l=meas[k+'_probe'].astype(float)
            v=subspace(meas[k+'_gram'])[0][:,:len(models[k+'_a'])].copy()
            z=taps(drive(SHOTS[k][7]))@v
            np.testing.assert_allclose(z@(v.T@l),d[k+'_pod_line'],rtol=1e-5,atol=1.e-6)
            stats=dict(pod_line=relative(d[k+'_pod_line'],truth),pod_volume=ratio(d[k+'_pod_energy']))
            for name,p in [('latent',meas[k+'_latent']),('portable',portable[k+'_gathers'][2])]:
                t=shifts(p.astype(float),truth)
                stats[name+'_median_abs_shift_ms']=float(np.median(abs(t)))
                a=d[k+'_'+name]
                assert a.shape==(2,2,70) and (a>=0).all()
                stats[name+'_div']=ratio(a[0])
                stats[name+'_curl']=ratio(a[1])
            result[k]=stats
    return dict(cases=result,medians={field:float(np.median([x[field] for x in result.values()])) for field in stats})

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    check=parser.parse_args().check
    if not check:compute()
    report=collect()
    path=OUT/'diagnostics.json'
    if check:
        saved=json.loads(path.read_text())
        for k,row in report['cases'].items():
            for name,value in row.items():np.testing.assert_allclose(value,saved['cases'][k][name],rtol=1.e-6)
        for name,value in report['medians'].items():np.testing.assert_allclose(value,saved['medians'][name],rtol=1.e-6)
    else:path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(report['medians'])
