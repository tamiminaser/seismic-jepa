"""Audit the saved measurements on a laptop without propagating a new wavefield."""
import csv,json
import numpy as np
from earth import ROOT,SHOTS,earth
from sampling import angular,survey

out=ROOT/'results'
def load(file):
    return json.loads((out/file).read_text())
def check(x,y,tol=1.e-9):
    np.testing.assert_allclose(x,y,rtol=tol,atol=1.e-12)
def relative(x,y):
    return np.linalg.norm(x.astype(float)-y)/np.linalg.norm(y.astype(float))
def physical_checks():
    # Check nested material coordinates independently of the simulation.
    for patch in (False,True):
        a=earth(SHOTS['R1'],patch=patch)
        assert np.array_equal(a,earth(SHOTS['R1'],2,patch=patch)[::2,::2,::2])
    a=earth(SHOTS['R1'])
    assert np.where(a==9)[0].min()*32==640
    assert max(np.ptp(np.where(x==9)[1]) for x in a if (x==9).any())*32==1344
    assert set(np.unique(a))==set(range(10))
    speeds=angular()
    check(min(s['min_phase'] for s in speeds),1280)
    fastest=max(s['max_phase'] for s in speeds)
    assert fastest*.0025/32*np.sqrt(3)*7/6<1
    sampling=load('sampling.json')
    for d,r in zip(sampling['rock'],speeds,strict=True):
        assert d['rock']==r['rock']
        for f in ['min_phase','max_phase']:check(d[f],r[f])
    for d,r in zip(sampling['dispersion'],survey(),strict=True):
        assert d['case']==r['case']
        check(d['ppw_edge'],r['ppw_edge'])
        for f in ('edge','peak'):
            if r[f] is None:assert d[f] is None
            else:check(list(r[f].values()),list(d[f].values()))
        if d['case'].startswith(('sector','fine','patch')):
            assert d['ppw_edge']>=6 and abs(d['edge']['phase_error_pct'])<.25
    print('Material grids, VTI speeds, Courant and dispersion checks passed')
def fit_check():
    basis=np.fromfile(out/'basis.bin','<f4')
    for n,q in [(128,48),(128,48),(96,36)]:
        b=basis[:n*q].reshape(n,q).astype(float)
        basis=basis[n*q:]
        np.testing.assert_allclose(b.T@b,np.eye(q),atol=2e-6)
    assert not basis.size
    record=load('fit.json')
    assert record['keys']==[f'T{k}' for k in range(1,13)]
    X=np.load(out/'gram.npy')
    assert X.shape==(12,4,9,9)
    check(X,X.swapaxes(-1,-2))
    G=X.mean(axis=(0,1));H=G[1:,1:]
    ridge=.01*np.trace(H)/8
    w=np.linalg.solve(H+ridge*np.eye(8),-G[1:,0])
    check(ridge,record['ridge']);check(w,record['weights'])
    check(w,np.loadtxt(out/'weights.txt'))
    for name,v in [('fixed',np.ones(8)),('zero',np.zeros(8)),('learned',w)]:
        b=np.r_[1,v]
        check(np.sqrt(b@G@b),record[name])
    print('POD factors and all eight coefficients verified from 48 training pairs')
def scores_check():
    scores=load('scores.json')
    assert list(scores)==[k for k in SHOTS if not k.startswith('T')]
    lines=np.load(out/'lines.npz')
    with (out/'scores.csv').open() as file:
        rows={(row['case'],row['method']):row for row in csv.DictReader(file)}
    assert len(rows)==66 and len([k for k in scores if not k.startswith('V')])==12
    names=['zero','fixed','learned','fixed_detail','learned_detail']
    evaluation=[]
    for k,run in scores.items():
        methods=names if k[0]!='V' else ['learned','learned_detail']
        assert sorted(run)==sorted(methods)
        E=lines[k+'_energy']
        assert E.shape==(30,) and (E>0).all()
        for m,d in run.items():
            curve=np.array(d['curve'])
            assert curve.shape==(30,) and np.isfinite(curve).all()
            # Frame errors are archived to six significant figures.
            check(np.sqrt(np.average(curve**2,weights=E)),d['volume'],6e-6)
            check(max(curve),d['worst'],6e-6)
            check(curve[-1],d['last'],6e-6)
            check(relative(lines[k+'_'+m],lines[k+'_reference']),d['line'],2e-6)
            check(d['latent'],run[m.split('_')[0]]['latent'])
            for field,heading in zip(['volume','line','last','worst','latent'],
                            ['volume','line','final','max_frame','embedding_displacement']):
                assert abs(d[field]*100-float(rows[k,m][heading+'_pct']))<5.1e-8
        if k[0]!='V':evaluation.append([run[m]['volume'] for m in names])
    print('Checked 66 volume scores and receiver gathers')
    print('Evaluation medians (%)',dict(zip(names,(np.median(evaluation,axis=0)*100).round(5).tolist())))
def grid_check():
    d=load('grid.json');g=np.load(out/'grid.npz')
    blocks=g['sums'].sum(axis=1)
    for name,i,j in [('base_fine',0,4),('learned_base',1,3),('learned_fine',2,4),
                      ('base_halfdt',5,6),('halfdt_fine',7,4)]:
        check(np.sqrt(blocks[i]/blocks[j]),d['volume'][name])
    x,y,l,t=g['line']
    for name,a,b in [('base_fine',x,y),('learned_base',l,x),('learned_fine',l,y),
                     ('base_halfdt',x,t),('halfdt_fine',t,y)]:
        check(relative(a,b),d['line'][name])
    check(np.corrcoef(x.ravel(),y.ravel())[0,1],d['line']['correlation'])
    with np.load(out/'lines.npz') as lines:
        check(x,lines['R1_reference']);check(l,lines['R1_learned_detail'])
    print('Full-sector grid test verified',d['volume'])
    with np.load(out/'patch.npz') as patch:
        for f in (12,16):
            x,y=patch[f'coarse{f}'],patch[f'fine{f}']
            assert x.shape==y.shape==(61,48) and np.isfinite(x+y).all()
            print(f,'Hz local grid difference (%)',100*relative(x,y),'late',100*relative(x[26:],y[26:]))
if __name__=='__main__':
    if not __debug__:raise SystemExit('Enable Python assertions to run this audit.')
    physical_checks();fit_check();scores_check();grid_check()
