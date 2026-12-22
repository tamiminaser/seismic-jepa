"""Independent G replication with fixed nonlinear target controls on both banks."""
from evaluate import (ARMS,SEEDS,KEYS,OUT,HERE,SHAPE,WORK,extract,full,load,shot,check,
                      block,metrics,np,torch,predict,sys,time,json)
from statistics_free import verify
from fixed import EXTRA,fingerprint
from graph import Spatial
from itertools import product
import replica

METHODS=(*ARMS,'fixed')
G=replica.KEYS

def verify_models():
    check()
    assert fingerprint()==json.loads((EXTRA/'manifest.json').read_text())

def collect():
    verify_models()
    frozen={}
    for i in SEEDS:
        net=Spatial()
        net.load_state_dict(torch.load(EXTRA/f'fixed{i}.pt',weights_only=True))
        frozen['fixed'+str(i)]=net.eval()
    allnets={**frozen,**{f'{a}{i}':load(a,i) for a in ARMS for i in SEEDS}}
    data={}
    for k in KEYS+G:
        print(time.strftime('%T'),k,flush=True)
        pilot=k in KEYS
        q=shot(k) if pilot else replica.shot(k)
        geo=extract(q)
        if '--wait' in sys.argv:
            for _ in range(600):
                if (WORK/k/'fine.time').exists():break
                time.sleep(1)
        v=np.memmap(WORK/k/'fine.vol','<f4','r',shape=SHAPE)
        data[k+'_ref']=np.fromfile(WORK/k/'fine.line','<f4').reshape(140,96)
        iy=int(np.rint(q.xyz_m[1]/64))
        if not pilot:data[k+'_slice']=v[39,:,iy,:,2].copy()
        for name,net in (frozen if pilot else allnets).items():
            tag=k+'_'+name
            u=full(net,geo)
            data[tag+'_e']=block(v,u)
            data[tag+'_line']=predict(net,q,True)
            if name.endswith('17'):data[tag+'_slice']=u[39,:,iy,:,2].copy()
            del u
        del geo
    np.savez_compressed(OUT/'replication.npz',**data)
    verify_models()

def table():
    rows=json.loads((OUT/'summary.json').read_text())['rows']
    with np.load(OUT/'replication.npz') as z,np.load(HERE/'replica/observations.npz') as r,np.load(HERE/'bank/observations.npz') as f:
        for k in KEYS+G:
            ref=r if k in G else f
            line=z[k+'_ref']
            np.testing.assert_array_equal(line,ref[k+'_ref'])
            if k in G:
                rows[k]={'field':metrics(r[k+'_field_e'],line,r[k+'_field_line'])}
            for a in METHODS if k in G else ('fixed',):
                for seed in SEEDS:
                    name=a+str(seed)
                    tag=k+'_'+name
                    e=z[tag+'_e']
                    np.testing.assert_allclose(e[0],ref[k+'_field_e'][0],rtol=1.e-10)
                    rows[k][name]=metrics(e,line,z[tag+'_line'])
    return rows

def analysis(rows,keys):
    def matrix(m,col='volume'):
        return np.array([[rows[k][m+str(i)][col] for i in SEEDS] for k in keys])
    def gain(m):
        x=100*(1-matrix('jepa')/matrix(m))
        shots=x.mean(1)
        g=shots.reshape(-1,2)
        fam=g.mean(1)
        perm=np.array(list(product([-1,1],repeat=len(fam))))@fam/len(fam)
        p=np.mean(abs(perm)>=abs(fam.mean())-1e-12)
        d=dict(median=np.median(shots),wins=int(sum(shots>0)),seeds=np.median(x,axis=0).tolist(),
               families=fam.tolist(),shots=shots.tolist(),force_dc=np.median(g,axis=0).tolist(),
               mean=np.mean(fam),sign_flip_p=p)
        if len(fam)==4:
            boot=[np.median(g[list(ix)]) for ix in product(range(4),repeat=4)]
            d['interval']=np.percentile(boot,[2.5,97.5]).tolist()
        return d
    contrasts={m:gain(m) for m in METHODS if m!='jepa'}
    med={m:{j:np.median(matrix(m,j).mean(1) if m!='field' else [rows[k][m][j] for k in keys])
            for j in rows['G1']['field']} for m in (*METHODS,'field')}
    gates=[]
    for m in ['wave','direct']:
        c=contrasts[m]
        gates.extend([c['median']>=5,min(c['families'])>0,min(c['seeds'])>0,
                      med['jepa']['late']<=med[m]['late'],med['jepa']['line']<=med[m]['line']])
    gates.extend(contrasts[m]['median']>0 for m in ['pod','random'])
    return dict(medians=med,contrasts=contrasts,passed=all(gates))

if __name__=='__main__':
    verify_models()
    if '--build' in sys.argv:
        collect()
        if '--wait' in sys.argv:
            for _ in range(600):
                if (HERE/'replica/controls.json').exists():break
                time.sleep(1)
    rows=table()
    result={'rows':rows}
    for name,keys in [('F',KEYS),('G',G),('combined',KEYS+G)]:
        r=result[name]=analysis(rows,keys)
        print(name,'passed',r['passed'])
        for a,v in r['medians'].items():
            c=r['contrasts'].get(a)
            print(a,*(round(100*v[m],3) for m in ['volume','late','line']),'' if not c else
                  [round(c['median'],3),c['wins'],round(c['sign_flip_p'],4)])
    path=OUT/'replication.json'
    if '--build' in sys.argv:path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    verify(result,json.loads(path.read_text()))
    prior=json.loads((OUT/'summary.json').read_text())
    for m,v in prior['contrasts'].items():
        for k,u in v.items():verify(u,result['F']['contrasts'][m][k])
