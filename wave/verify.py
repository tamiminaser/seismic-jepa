"""Training-free consistency checks. The optional --smoke uses no solver files."""
from model import *
import tokens
sys.path.insert(0,str(HERE))
from report import compare
import blind

def training_checks():
    with np.load(tokens.O/'basis.npz') as a, np.load(tokens.O/'statistics.npz') as s:
        val=json.loads((tokens.O/'validation.json').read_text())
        for m in a.files:
            e,d,w=tokens.checkpoint(m)
            item=val[m]
            assert item['ridge']==item['grid'][np.argmin(np.mean(item['validation'],axis=1))]
            np.testing.assert_allclose(w,tokens.regress(s[m],item['ridge']),atol=2e-6)
            expected=tokens.decode(a[m],s['cov'])
            np.testing.assert_allclose(e.T@d,expected[0].T@expected[1],atol=1e-5)
            np.testing.assert_allclose(d@d.T,np.eye(tokens.R),atol=1e-5)
    with np.load(tokens.O/'measurements.npz') as a,np.load(OUT/'forecast.npz') as b:
        for k in Z+Y+TEST:
            for tag in a.files:
                if tag.startswith(k+'_') and tag.endswith('_e'):
                    np.testing.assert_allclose(a[tag][0],b[k+'_field_e'][0],rtol=1e-10)
    with np.load(tokens.O/'refit.npz') as f,np.load(tokens.O/'refit_measures.npz') as r,np.load(tokens.O/'measurements.npz') as t:
        for m,data in json.loads((tokens.O/'refit.json').read_text()).items():
            assert data['grid'][np.argmin(np.mean(data['validation'],axis=1))]==data['selected']
            if data['selected'] is None:
                np.testing.assert_allclose(f[m+'_W'],tokens.checkpoint(m)[2])
                for k in Z:np.testing.assert_allclose(r[k+'_'+m],t[k+'_'+m+'_e'],atol=1e-9)
    print('Token regressions, orthogonal readouts, validation choices, refit and cross-study energies checked.')

def smoke():
    from dataclasses import replace
    from cases3d import force
    from score import block
    w=json.loads((OUT/'models.json').read_text())['jepa']['weights']
    pt=tokens.checkpoint('jepa')
    a=blind.shot('Z1')
    b=replace(a,f=np.zeros(3),M=blind.shot('Z2').M)
    total=replace(a,M=b.M)
    out={}
    with tempfile.TemporaryDirectory() as t:
        d=Path(t)
        for m in ['tokens','structured']:
            def launch(q):
                prepare(q,d)
                assert {x.name for x in d.iterdir()}=={'case.txt','rock.bin','force.txt'}
                if m=='tokens':return tokens.predict(d,pt)[0]
                return rollout(d,w)[0]
            x=launch(a)
            path=tokens.O/'measurements.npz' if m=='tokens' else OUT/'forecast.npz'
            with np.load(path) as r:
                np.testing.assert_allclose(block(x,x)[0],r['Z1_jepa_e'][1],rtol=3e-4,atol=1e-8)
            if m=='tokens':
                slow=tokens.predict(d,pt,fast=False)[0]
                np.testing.assert_allclose(np.linalg.norm(x-slow)/np.linalg.norm(x),0,atol=.0001)
            y=launch(b)
            z=launch(total)
            error=float(np.linalg.norm(x+y-z)/np.linalg.norm(z))
            print(m,'superposition relative error',error,flush=True)
            assert error<.001
            out[m]=error
        # Continue free propagation to 5.6 s total, no further injections.
        prepare(a,d)
        sec,tail=run(d,w,steps=1400)
        print('Relative peak sampled state norm in second half',tail)
        out['structured_tail_ratio']=tail
    if '--record' in sys.argv:(OUT/'smoke.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':
    if '--smoke' in sys.argv:smoke()
    else:training_checks()
