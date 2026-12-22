"""Frozen structured and strictly learned forecast archives and matched timings."""
from model import *
from score import metrics, block
import time, shutil
import tokens
sys.path.insert(0,str(HERE))
from report import NEW,LENS
from hashlib import sha256

def truth(k):
    return load(WORK/k,'out' if (k in Y or k.endswith('-lens')) else 'fine')
def clean(k,d):
    # Only the three input files are reachable through the working directory.
    for name in ('case.txt','force.txt','rock.bin'):
        shutil.copyfile(WORK/k/name, d/name)

def structured():
    models=json.loads((OUT/'models.json').read_text())
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        archive={}
        for k in [*Z,*TEST,*Y,*[key+'-lens' for key in LENS]]:
            clean(k,d)
            for m in NEW if k in Z else ['field','jepa']:
                print(time.strftime('%T'),k,m,flush=True)
                prefix=k+'_'+m
                dest=CACHE/(prefix+'.npz')
                sig=sha256((HERE/'network.cpp').read_bytes()+str(models[m]['weights']).encode()+
                         b''.join(p.read_bytes() for p in sorted(d.iterdir()))).hexdigest()
                if dest.exists():
                    with np.load(dest) as record:
                        if str(record['hash'])==sig:
                            archive.update({a:record[a] for a in record.files if a!='hash'})
                            continue
                vol,line,t,_=rollout(d,models[m]['weights'])
                ref,z=truth(k)
                e=block(ref,vol)
                row={prefix+'_e':e,prefix+'_line':line,k+'_ref':z}
                if k in ('Z1','Z4','Z6') and m in ['field','jepa']:
                    y=round(float((d/'case.txt').read_text().split()[2])/2)
                    row[k+'_ref_slice']=np.array(ref[39,:,y,:,2])
                    row[prefix+'_slice']=vol[39,:,y,:,2]
                np.savez(dest,hash=sig,**row)
                archive.update(row)
        np.savez_compressed(OUT/'forecast.npz',**archive)

def token_forecast():
    with np.load(tokens.O/'basis.npz') as a:names=a.files
    archive={}
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        for k in [*Z,*TEST,*Y,*[x+'-lens' for x in LENS]]:
            clean(k,d)
            for m in names if k in Z else ['jepa','pod','future','jepa_mean']:
                print(time.strftime('%T'),k,m,flush=True)
                p=tokens.checkpoint(m)
                vol,t=tokens.predict(d,p)
                ref,_=truth(k)
                archive[k+'_'+m+'_e']=block(ref,vol)
                if k in LENS or k.endswith('-lens'):
                    # Only volumes sampled at depths up to source depth.
                    nz=int((d/'case.txt').read_text().split()[3])//2
                    if k in LENS:
                        np.save(CACHE/(k+m+'.npy'),vol[:,:nz])
                    else:
                        orig=truth(k[:3])[0]
                        pred0=np.load(CACHE/(k[:3]+m+'.npy'))
                        archive[k+'_'+m+'_diff']=block_partial(ref[:,:nz]-orig[:,:nz],vol[:,:nz]-pred0)
                if k in ('Z1','Z4','Z6') and m in ['jepa','pod','jepa_mean']:
                    y=round(float((d/'case.txt').read_text().split()[2])/2)
                    archive[k+'_'+m+'_slice']=vol[39,:,y,:,2]
    np.savez_compressed(tokens.O/'measurements.npz',**archive)
def block_partial(a,b):
    return np.array([np.sum(x.astype('d')**2) for x in [a,b,b-a]])
def token_stats(check=False):
    with np.load(tokens.O/'measurements.npz') as a,np.load(tokens.O/'basis.npz') as b:
        data={}
        for name,keys in [('Z',Z),('X',TEST),('Y',Y)]:
            rows={}
            for k in keys:
                rows[k]={}
                for m in b.files if name=='Z' else ['jepa','pod','future','jepa_mean']:
                    rows[k][m]=metrics(a[k+'_'+m+'_e'],None,None)
            medians={m:{metric:float(np.median([rows[k][m][metric] for k in keys]))
                        for metric in rows[keys[0]][m]} for m in rows[keys[0]]}
            pairs={}
            for m in rows[keys[0]]:
                gain=[100*(1-rows[k]['jepa']['volume']/rows[k][m]['volume']) for k in keys]
                pairs[m]=dict(pct=gain,median_pct=float(np.median(gain)),wins=int(np.sum(np.array(gain)>0)))
            data[name]=dict(rows=rows,medians=medians,jepa_vs=pairs)
        data['lens']={}
        for k in LENS:
            data['lens'][k]={}
            for m in ['jepa','pod','future','jepa_mean']:
                ref,pred,err=a[k+'-lens_'+m+'_diff']
                data['lens'][k][m]=dict(error=np.sqrt(err/ref),gain=np.sqrt(pred/ref))
    file=tokens.O/'scores.json'
    if check:
        from report import compare
        compare(data,json.loads(file.read_text()))
    else:file.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')

def benchmark():
    from predict import load_model,native
    from score import EXAMPLES
    models=json.loads((OUT/'models.json').read_text())
    m0=load_model('field')
    tc=tokens.checkpoint('jepa')
    def trial(m,k):
        d=WORK/k
        if m=='token':return tokens.predict(d,tc)[1]
        if m in ['fixed','control']:return native(d,'field' if m=='control' else m,m0 if m=='control' else None,False)[2]
        return run(d,models[m]['weights'])[0]
    names=['field','jepa','fixed','token','control']
    saved={}
    for m in names:trial(m,EXAMPLES[0])
    for i,k in enumerate(EXAMPLES):
        record={m:[] for m in names}
        for rep in range(2):
            order=names[i:]+names[:i]
            for m in reversed(order) if rep else order:
                t=trial(m,k)
                record[m].append(t)
                print(time.strftime('%T'),m,k,t,flush=True)
        saved[k]=record
    prefix=ROOT/'transfer/results/bench.json'
    original=json.loads(prefix.read_text())['cases']
    for k in saved:saved[k]['archived_fd']=original[k]['fine']
    (OUT/'timing.json').write_text(json.dumps(saved,indent=2)+'\n')

if __name__=='__main__':
    if '--token' in sys.argv:token_forecast();token_stats()
    if '--check' in sys.argv:token_stats(True)
    if '--graph' in sys.argv:structured()
    if '--bench' in sys.argv:benchmark()
