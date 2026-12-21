"""Audit saved subspaces, recurrences and scores without another FD run."""
import csv,json
import numpy as np
from cases import ROOT,OUT,SHOTS,TEST,VALID
from study import HORIZON,TAPER,source,metrics,energies
from transition import subspace,operator,roll,relative,taps,N
from predict import load,predict

def close(x,y,tol=3e-7):
    np.testing.assert_allclose(x,y,rtol=tol,atol=1e-10,equal_nan=False)

def read(name):return json.loads((OUT/name).read_text())

def main():
    if not __debug__:raise RuntimeError('Run with Python assertions enabled.')
    report=read('scores.json')
    ranks=read('ranks.json')
    r=int(ranks['rank'])
    assert set(VALID).isdisjoint(TEST) and report['tests']==TEST
    for d in ranks['grid'].values():
        assert set(d)==set(VALID)
    assert min(int(k) for k,d in ranks['grid'].items() if np.max(list(d.values()))<=ranks['limit'])==r==report['rank']
    with (OUT/'scores.csv').open() as f: rows=list(csv.DictReader(f))
    assert len(rows)==26 and len({(i['shot'],i['method']) for i in rows})==26
    for row in rows:
        for name,value in report['records'][row['shot']][row['method']].items():close(float(row[name]),value)
    with np.load(OUT/'measurements.npz') as data,np.load(OUT/'models.npz') as model, \
        np.load(OUT/'sections.npz') as sections,np.load(ROOT/'scale/results/lines.npz') as earlier:
        for key in TEST:
            a,b,c,v=[model[key+'_'+n] for n in ['a','b','decoder','v']]
            assert a.shape==(r,r) and b.shape==(r,) and c.shape==(r,96)
            close(v.T@v,np.eye(r))
            close(a,operator(v)[0]);close(b,v[0])
            assert np.linalg.svd(a,compute_uv=False)[0]<1+1.e-10
            h=data[key+'_probe']
            g=data[key+'_gram']
            close(g[1],h.astype(float)@h.astype(float).T)
            # Compare projectors, invariant to sign changes of individual modes.
            q=subspace(g,HORIZON,.5,TAPER)[0][:,:r]
            assert np.linalg.norm(v@v.T-q@q.T)<1e-5
            close(c,v.T@h)
            instant=subspace(g,0,.5,TAPER)[0][:,:r]
            naive=roll(*operator(instant),source(key))@(instant.T@h)
            close(relative(naive,data[key+'_truth']),report['records'][key]['instant_line'],1e-5)
            close(data[key+'_truth'][81::2],earlier[key+'_reference'],1.e-5)
            for tag in ([key,'doublet'] if key=='R1' else [key]):
                w=source(key,tag=='doublet')
                # A full, uncompressed delay line must agree with explicit
                # convolution. This independently checks the input/output offsets.
                delay=np.eye(N)
                close(roll(*operator(delay),w),taps(w))
                truth=data[tag+'_truth']
                for name,pred in [('latent',roll(a,b,w)@c),('conv',taps(w)@h)]:
                    close(pred,data[tag+'_'+name])
                    e=data[tag+'_'+name+'_energy']
                    assert e.shape==(2,70) and (e>=0).all() and np.isfinite(e).all()
                    score=metrics(pred,truth,e)
                    for field,x in score.items():close(report['records'][tag][name][field],x)
            for kind in ('prediction','reference'):
                panel=sections[key+'_'+kind]
                assert panel.shape==(70,39,48) and np.isfinite(panel).all()
        z,u=predict(load('R1',True),1.6)
        close(z,data['R1_latent'])
        # Float32 accumulation order varies across BLAS libraries. Check the whole section.
        assert relative(u[:,:,29,:,2],sections['R1_prediction']) < 1e-6
        x,_=predict(load('R1'),1.7,.037,(-.55,1.8,.217))
        close(x,data['doublet_latent'])
    for method,fields in report['medians'].items():
        for field,x in fields.items():close(np.median([report['records'][key][method][field] for key in TEST]),x)
    print('Verified all 12 temporal subspaces, 26 output records, independent doublet and R1 spatial decoder.')
    timing=read('timings.json')
    for group in ('native','full','line'):
        for name,d in timing[group].items():
            assert len(d)==(3 if group=='native' else 15) and np.min(d)>0
            if group!='line':close(np.median(d),timing['median_seconds'][name])
    for method in ('latent','conv'):
        for name,val in timing['accuracy'][method].items():
            close(val,report['records']['R1'][method][name],1e-5)
    t=timing['median_seconds']
    close(timing['setup_seconds'],timing['probe_s'][1]+np.median(timing['fit_s']))
    assert int(timing['setup_seconds']/(t['fd']-t['latent']))+1==timing['repeats_to_pay_back']
    print('Verified matched output timings, archived speed ratios and integer amortization threshold.')
if __name__=='__main__':main()
