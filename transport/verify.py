"""Live, reference-free checks on the deployed propagator and its training maps."""
from dataclasses import replace
from fit import normalize, encode
from operator3d import OUT, HERE, np, json, input_case, forecast, prepare, Path, tempfile
import sys

def maps():
    rng=np.random.default_rng(8)
    x=rng.normal(size=(31,60))
    j=rng.normal(size=(31,60,4))
    with np.load(HERE/'teachers/weights.npz') as w:
        for m in ['jepa2','direct3','pod','random']:
            z,jz=normalize(x,j)
            y,jy=encode(z,w,m,jz)
            step=1.e-5
            for i in range(4):
                f=lambda a:encode(normalize(x+a*j[:,:,i]),w,m)
                np.testing.assert_allclose((f(step)-f(-step))/(2*step),jy[:,:,i],rtol=1.e-5,atol=1.e-6)

def live():
    weights=json.loads((OUT/'frozen.json').read_text())['D']['weights']
    a=input_case('W1')
    b=replace(a,M=input_case('W2').M,f=np.zeros(3))
    c=replace(a,M=-.64*b.M,f=.37*a.f)
    def go(shot,check=False):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            prepare(shot,d)
            assert {f.name for f in d.iterdir()}=={'force.txt','rock.bin','case.txt'}
            return forecast(d,weights,check=check)
    v,w,y=go(a,True),go(b),go(c)
    out={}
    for i,m in enumerate(('volume','line')):
        expected=.37*v[i].astype(float)-.64*w[i].astype(float)
        out[m]=np.linalg.norm(expected-y[i])/np.linalg.norm(expected)
        assert out[m]<.00005
    log=v[-1].split()
    out['tail_over_peak']=float(log[3])
    out['max_rise_over_peak']=float(log[-1])
    assert out['max_rise_over_peak']<.00005
    return out

if __name__=='__main__':
    maps()
    path=OUT/'checks.json'
    if '--live' in sys.argv or '--write' in sys.argv:
        out=live()
        if '--write' in sys.argv:path.write_text(json.dumps(out,indent=2)+'\n')
    else:out=json.loads(path.read_text())
    assert all(0<=out[k]<.00005 for k in ['volume','line','max_rise_over_peak'])
    assert 0<=out['tail_over_peak']<=1
    print('Feature derivatives and superposition checks',out)
