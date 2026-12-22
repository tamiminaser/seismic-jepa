"""Blind free-run evaluation and lightweight replay of the reported statistics."""
import csv, json, argparse, time, sys
from pathlib import Path
import numpy as np
from cases3d import TRAIN,VALID,TEST,OUT,WORK,spec
from predict import METHODS, MODAL, PROJECTION, SHAPE, predict, load_model
from tangents import load

SNAP=39                  # 0.80 s; no restart
EXAMPLES=['X01','X08','X10']
REPORT=OUT/'scores.csv'
CACHE=WORK/'audit'
ENERGY=OUT/'observations.npz'

def block(a,b):
    if a.shape!=b.shape or a.shape!=SHAPE:raise ValueError('shape mismatch')
    e=np.empty((3,70,3))
    for j in range(70):
        obs=a[j].reshape(-1,3).astype(float)
        pred=b[j].reshape(-1,3).astype(float)
        for l,d in enumerate((obs,pred,pred-obs)):
            e[l,j]=np.einsum('ij,ij->j',d,d)
    if not np.isfinite(e).all():raise ValueError('non-finite volume')
    return e

def metrics(e,obs,pred):
    a,b,r=e.sum(axis=1)
    row=dict(volume=np.sqrt(r.sum()/a.sum()),
             late=np.sqrt(e[2,40:].sum()/e[0,40:].sum()),
             ux=np.sqrt(r[0]/a[0]),uy=np.sqrt(r[1]/a[1]),uz=np.sqrt(r[2]/a[2]),
             rms_ratio=np.sqrt(b.sum()/a.sum()))
    if pred is not None:
        obs=obs.astype(float);pred=pred.astype(float)
        err=pred-obs
        row['line']=np.linalg.norm(err)/np.linalg.norm(obs)
        row['line_late']=np.linalg.norm(err[80:])/np.linalg.norm(obs[80:])
        y=np.fft.rfft(obs,axis=0);p=np.fft.rfft(pred,axis=0)
        freq=np.fft.rfftfreq(140,.02)
        band=(freq>=.5)&(freq<=5)
        angle=np.angle(p[band]*y[band].conj())
        row['phase_deg']=np.rad2deg(np.sqrt(np.average(angle**2,weights=abs(y[band])**2)))
        row['line_rms_ratio']=np.linalg.norm(pred)/np.linalg.norm(obs)
    if not np.isfinite(list(row.values())).all():raise ValueError('undefined metrics')
    return row

def record(key,tag,model):
    # Native controls were also computed from rest. FNO only gets the coarse record.
    if tag in ('base','fixed'):
        pred,line=load(key,tag)
    elif tag=='fno':
        import fno
        base,_=load(key,'base')
        pred=fno.predict(model,key,np.array(base))
        line=None
    else:
        pred,line,_=predict(tag,model,key)
    truth,sensors=load(key,'fine')
    prefix=key+'_'+tag
    archive={prefix+'_e':block(truth,pred)}
    if line is not None:archive[prefix+'_line']=line
    if key in EXAMPLES:
        y=round(spec(key)['xyz_m'][1]/64)
        archive[prefix+'_slice']=pred[SNAP,:,y,:,2].copy()
    np.savez(CACHE/(prefix+'.npz'),**archive)

def forecast(methods,keys,wait=False):
    CACHE.mkdir(parents=True,exist_ok=True)
    models={m:load_model(m) for m in methods}
    for key in keys:
        if wait:
            for _ in range(600):
                if (WORK/key/'fixed.time').exists():break
                time.sleep(2)
        for m in methods:
            print(time.strftime('%H:%M:%S'),key,m,flush=True)
            record(key,m,models[m])

def collect():
    archive={}
    for k in TEST:
        vol,line=load(k,'fine')
        archive[k+'_ref']=line
        if k in EXAMPLES:archive[k+'_ref_slice']=vol[SNAP,:,round(spec(k)['xyz_m'][1]/64),:,2].copy()
        for m in METHODS:
            with np.load(CACHE/(k+'_'+m+'.npz')) as record:archive.update(dict(record))
    np.savez_compressed(ENERGY,**archive)

def replay():
    records=[]
    with np.load(ENERGY) as archive:
        for k in TEST:
            sample=spec(k)
            for m in METHODS:
                q=k+'_'+m
                e=archive[q+'_e']
                if e.shape!=(3,70,3) or not np.all(e>=0):raise ValueError('invalid energy')
                np.testing.assert_allclose(e[0],archive[k+'_fixed_e'][0],atol=0,rtol=1e-12)
                rec=metrics(e,archive[k+'_ref'],None if m=='fno' else archive[q+'_line'])
                records.append(dict(case=k,method=m,family=sample['family'],mechanism=sample['mechanism'],hz=sample['hz'],**rec))
    return records

def summary(records):
    data={}
    for m in METHODS:
        rows=[r for r in records if r['method']==m]
        data[m]={n:float(np.median([r[n] for r in rows])) for n in rows[0] if n not in ('case','method','family','mechanism','hz')}
    return data

def pairs(records,method,baseline,field='volume'):
    rows=lambda m:np.array([r[field] for r in records if r['method']==m])
    gain=100*(1-rows(method)/rows(baseline))
    by_family=np.median(gain.reshape(3,4),axis=1)
    rng=np.random.default_rng(5116)
    sample=rng.integers(0,4,(10000,3,4))+np.arange(3)[None,:,None]*4
    bounds=np.percentile(np.median(gain[sample],axis=(1,2)),[2.5,97.5])
    return dict(median=float(np.median(gain)),win=int((gain>0).sum()),families=by_family.tolist(),
                conditional_interval=bounds.tolist())

def report(check=False):
    records=replay()
    if check:
        with REPORT.open() as handle:
            rows=list(csv.DictReader(handle))
            assert len(rows)==len(TEST)*len(METHODS)==len(records)
            for a,b in zip(rows,records):
                for k,v in b.items():
                    if isinstance(v,str):assert a[k]==v
                    else:np.testing.assert_allclose(float(a[k]),v,rtol=1e-7,atol=1e-10)
    else:
        with REPORT.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=records[0].keys(),lineterminator='\n');w.writeheader();w.writerows(records)
    stats=summary(records)
    for m,row in stats.items():print(m,*[round(row.get(k,0)*100,4) if k in row else '-' for k in ('volume','late','line','line_late')])
    contrasts={a+'-vs-'+b:pairs(records,a,b) for a,b in [('jepa',x) for x in ['field','base','metric','pod','future','fno','no_memory']]+[('modal_ema',x) for x in ['modal_field','modal_future','modal_jepa','fno']]}
    full={'medians':stats,'paired_percent':contrasts}
    archive=OUT/'summary.json'
    if check:
        saved=json.loads(archive.read_text())
        for k,entry in full.items():
            for method,row in entry.items():
                for name,value in row.items():np.testing.assert_allclose(saved[k][method][name],value,rtol=1e-6,atol=1e-9)
    else:archive.write_text(json.dumps(full,indent=2,allow_nan=False)+'\n')
    print('Matched nonlinear representation contrasts',contrasts['jepa-vs-field'],contrasts['modal_ema-vs-modal_field'])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    p.add_argument('--collect',action='store_true')
    p.add_argument('--wait',action='store_true')
    p.add_argument('--methods',nargs='+',choices=METHODS)
    args=p.parse_args()
    if not args.check:
        if not args.collect:forecast(args.methods or METHODS,TEST,args.wait)
        if args.methods:sys.exit()
        collect()
    report(args.check)
