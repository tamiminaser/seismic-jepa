"""Build the self-contained HTML. Uses compact measurement archives without a solver."""
from pathlib import Path
import sys
import base64
import json

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ENGINE = ROOT/'engine' if (ROOT/'engine').is_dir() else ROOT
RESULTS = ENGINE/'multiscale/results'
sys.path.insert(0, str(ENGINE/'multiscale'))
from cases_multi import TEST, shot


def data(name):
    return json.loads((RESULTS/(name+'.json')).read_text())


def encode(values, dtype):
    if not np.isfinite(values).all():
        raise ValueError('Unexpected nonfinite value')
    return base64.b64encode(values.astype(dtype, copy=False).tobytes()).decode('ascii')


def error(s, start=0):
    if not np.isfinite(s).all() or s.min() < 0:
        raise ValueError('Invalid sum of squares')
    a, _, c = s[:, start:].sum(axis=1, dtype=float)
    return float(np.sqrt(c/a)*100)


def build():
    scores = data('scores')
    timing = data('timing')
    with (np.load(RESULTS/'observations.npz') as samples, np.load(HERE/'sections.npz') as cuts,
          np.load(HERE/'latent.npz') as graph):
        fields = cuts['uz']
        assert fields.shape == (8,2,100,39,48)
        assert cuts['shots'].tolist() == TEST and cuts['seed'] == timing['seed'] == 17
        assert cuts['paths'].tolist() == ['FD','JEPA'] and cuts['y_m']==1536
        np.testing.assert_allclose(cuts['time_s'], (np.arange(100)-19)*.04)
        np.testing.assert_allclose(cuts['x_m'], np.arange(48)*64)
        np.testing.assert_allclose(cuts['z_m'], np.arange(1,40)*64)
        d = dict(shots={}, directions=graph['directions'].tolist(),
                 timings=timing['summary'], results={})
        for arm in ('jepa','free','frozen','plain','state','direct','fixed'):
            d['results'][arm] = [100*scores[w][arm]['median'][m]
                                 for w,m in (('full','volume'),('tail','volume'),('tail','line'))]
        for i,key in enumerate(TEST):
            q = shot(key)
            vp,vs,rho = q.table[0,:3]
            v = samples[f'{key}_jepa_17_vol'].astype(float)
            g = samples[f'{key}_jepa_17_line'].astype(float)
            lines = np.stack([samples[key+'_reference'],samples[key+'_jepa_17_gather']])
            assert lines.shape == (2,200,96)
            np.testing.assert_allclose(100*np.linalg.norm(lines[0]-lines[1])/np.linalg.norm(lines[0]),
                                       error(g), rtol=1e-5)
            for a,tag in enumerate(('_section','_jepa_17_section')):
                ref = samples[key+tag]
                assert np.linalg.norm(fields[i,a,89]-ref) < 1e-4*np.linalg.norm(ref)
            h = graph[key+'_state']
            m = graph[key+'_messages']
            assert h.shape[1:] == (512,) and m.shape == (*h.shape,26)
            assert 1.6 + len(h)*.08 <= 3.20*vs/1700 + 1e-8
            b = v.reshape(3,10,10).sum(axis=-1)
            t = timing['runs'][key]
            d['shots'][key]=dict(xyz=q.xyz_m, vp=int(vp), vs=int(vs), rho=int(rho), hz=q.hz,
                force=q.f.tolist(), field=encode(fields[i],'<f4'), line=encode(lines,'<f4'),
                hs=encode(h,'<u2'), ms=encode(m,'<u2'), count=len(h),
                hp=float(graph[key+'_state_peak']), mp=float(graph[key+'_messages_peak']),
                bins=[error(v[:,j:j+10]) for j in range(0,100,10)],
                shares=(100*b[0]/b[0].sum()).tolist(), full=error(v), late=error(v,80),
                efrac=float(v[2,80:].sum()/v[2].sum()*100), lateLine=error(g,160),
                wall=float(np.median([row['seconds'] for row in t['jepa']])), fd=t['fd'][0])
    page=(HERE/'template.html').read_text()
    for name,value in [('STYLE',(HERE/'style.css').read_text()), ('SCRIPT',(HERE/'explore.js').read_text()),
                       ('PAYLOAD',json.dumps(d, allow_nan=False, separators=(',',':')))]:
        assert page.count('@@'+name+'@@') == 1
        page=page.replace('@@'+name+'@@',value)
    path=HERE/'Seismic-Explorer.html'
    path.write_text(page)
    print(f'{path.name} · {len(TEST)} shots · {len(page):,} characters')


if __name__ == '__main__':
    build()
