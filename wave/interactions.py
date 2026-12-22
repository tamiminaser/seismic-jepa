"""Secondary ablation of actual spatial exchange in the empirical model.

Refit all remaining parameters and select the ridge afresh after removing
the 26 incoming token vectors and their 6 speed-modulated copies.
"""
from tokens import *
from score import block,metrics
from evaluate import truth,block_partial

def isolated():
    mask=np.r_[0:20,280:300,360:440]
    with np.load(O/'statistics.npz') as s:
        g=s['jepa'][np.ix_(mask,mask)]
    enc,dec,_=checkpoint('jepa')
    trials=json.loads((O/'validation.json').read_text())['jepa']['grid']
    best=np.inf;history=[]
    for reg in trials:
        w=np.zeros((430,10),'f')
        w[mask[:-R]]=regress(g,reg)
        vals=[]
        for k in VALID:
            try:
                v=predict(WORK/k,(enc,dec,w),1000)[0]
                y=load(WORK/k)[0]
                vals.append(float(np.linalg.norm(v-y)/np.linalg.norm(y)))
            except FloatingPointError:vals.append(1.e5)
        history.append(vals)
        if np.mean(vals)<best:
            best=np.mean(vals);best_w=w;penalty=reg
    print('chosen',penalty,best,flush=True)
    np.savez(O/'isolated.npz',weights=best_w,validation=history,grid=trials,penalty=penalty)
    return enc,dec,best_w

def run_ablation():
    params=isolated();archive={}
    for k in Z:
        d=WORK/k
        y=truth(k)[0]
        v=predict(d,params)[0]
        archive[k]=block(y,v)
    for k in ('X01','X05','X09'):
        d=WORK/k
        nz=int((d/'case.txt').read_text().split()[3])//2
        v=[predict(WORK/name,params)[0][:,:nz] for name in (k,k+'-lens')]
        dy=truth(k+'-lens')[0][:,:nz]-truth(k)[0][:,:nz]
        archive[k]=block_partial(dy,v[1]-v[0])
    np.savez(O/'isolated_errors.npz',**archive)

def check():
    with np.load(O/'isolated.npz') as a,np.load(O/'statistics.npz') as s:
        mask=np.r_[0:20,280:300,360:440]
        reg=a['grid'][np.argmin(a['validation'].mean(1))]
        assert reg==a['penalty'] and not np.any(a['weights'][20:280]) and not np.any(a['weights'][300:360])
        np.testing.assert_allclose(a['weights'][mask[:-R]],regress(s['jepa'][np.ix_(mask,mask)],reg),atol=1e-7)
    with np.load(O/'isolated_errors.npz') as a,np.load(O/'measurements.npz') as b:
        x=[];y=[]
        for k in Z:
            np.testing.assert_allclose(a[k][0],b[k+'_jepa_e'][0])
            x.append(metrics(a[k],None,None)['volume'])
            y.append(metrics(b[k+'_jepa_e'],None,None)['volume'])
        print('independent, spatial, paired gain (%)',np.median(x),np.median(y),100*np.median(1-np.array(y)/x))
        print('independent upper changes',[np.sqrt(a[k][1]/a[k][0]) for k in ['X01','X05','X09']])
if __name__=='__main__':
    if '--run' in sys.argv:run_ablation()
    check()
