"""Link every diagnostic to its primary score. Verify selected actual predictions."""
import hashlib
from pathlib import Path
import csv
import numpy as np
from benchmark.score import HERE, TEST, ROSTER, load
from geology import roster as r
from model import graph

def main():
    scores=load()
    assert len(scores)==168
    for key,x in scores.items():
        for h in ('vol_hash','line_hash','input_hash'):assert len(str(x[h]))==64
        assert set(ROSTER[key]['input_sha256'])<=set('0123456789abcdef')
        assert str(x['origin']) in ('fresh','archived-legacy','archived-out','archived-fine')
        assert bool(np.isfinite(x['fd_seconds'])) == (str(x['origin']) in ['fresh','archived-fine'])
    with np.load(HERE/'diagnostic.npz') as d:
        for k in TEST:
            for p in ('v','l'):
                np.testing.assert_allclose(d[k+'__rollout_'+p],scores[k]['jepa_17_'+p],rtol=1e-9)
    with np.load(HERE/'contrast.npz') as first,np.load(HERE/'anisotropy.npz') as allseeds:
        for k in TEST:
            if k.endswith('i'): continue
            for arm in ('jepa','direct'):
                for tag in ('v','l'):
                    np.testing.assert_array_equal(first[f'anisotropy_{k}i__{arm}_{tag}'],
                                                  allseeds[f'{k}__{arm}_17_{tag}'])
    with (HERE/'validation.csv').open() as f:
        rows=list(csv.DictReader(f))
        for row in rows:
            if float(row['penalty'])==.06:
                arr=scores[row['case']]['jepa_17_v']
                assert abs(float(row['volume'])-100*np.sqrt(arr[1].sum()/arr[0].sum()))<.011
        dev={float(k):np.median([float(r['volume']) for r in rows if r['penalty']==k])
             for k in set(r['penalty'] for r in rows)}
        assert len(dev)==7 and min(dev,key=dev.get)==.06
    model=graph.load()
    with np.load(r.ROOT/'paper/sections.npz') as d:
        for k in ['X05','G3','F2','N1']:
            x,y,z=graph.predict(r.shot(k),model)
            np.testing.assert_allclose(x[:,:,24,:,2],d[k+'_section'][1],atol=1e-5,rtol=2e-4)
            np.testing.assert_allclose(y,d[k+'_line'][1],atol=1e-5,rtol=2e-4)
            for p,v in [('vol','v'),('line','l')]:
                np.testing.assert_array_equal(d[k+'_'+p+'_ss'],scores[k]['jepa_17_'+v][:2])
            assert hashlib.sha256(d[k+'_line'][0].astype('<f4').tobytes()).hexdigest()==str(scores[k]['line_hash'])
    print('Verified 168 score records, 98 trajectory diagnostics, validation choice and four figure replays.')

if __name__=='__main__':main()
