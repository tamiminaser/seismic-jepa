"""Evaluate frozen forecasts, or replay scores from the compact signed-error records."""
import argparse
import json

import numpy as np
from cases_multi import TEST, shot
from paths_e import OUT, SEEDS, ARMS, Forecaster, model, inputs, forecast
from prior import energy, relative, load_fd, WINDOWS, validate
from lock_e import verify


def motion(x):
    delta = np.diff(x[80:], axis=0).reshape(19, -1)
    return np.einsum('ij,ij->', delta, delta, dtype=float)


def build():
    x = Forecaster()
    nets = {(a,s): model(a,s) for a in ARMS for s in SEEDS}
    records = {}
    for k in TEST:
        init = inputs(x, shot(k), 4)
        v, b = load_fd(k,'vol'), load_fd(k,'line')
        records[k+'_reference'] = b.copy()
        records[k+'_section'] = v[89,:,24,:,2].copy()
        records[k+'_motion'] = motion(v)
        for (a,s), net in nets.items():
            u, l = forecast(x, init, net, n=100)
            tag = f'{k}_{a}_{s}_'
            records[tag+'vol'] = energy(v,u)
            records[tag+'line'] = energy(b,l)
            records[tag+'motion'] = motion(u)
            records[tag+'gather'] = l.copy()
            records[tag+'section'] = u[89,:,24,:,2].copy()
            del u, l
        print('Recorded', k, flush=True)
    np.savez_compressed(OUT/'observations.npz', **records)


def lag(ref, est):
    """Delay of the prediction in ms. Correlations share 34 reference samples."""
    x = ref[163:197].astype(float).ravel()
    y = np.stack([est[163+i:197+i].ravel() for i in range(-3,4)]).astype(float)
    c = (y@x)/(np.linalg.norm(x)*np.linalg.norm(y,axis=1))
    i = int(c.argmax())
    frac = 0
    if 0 < i < 6 and c[i-1]+c[i+1] < 2*c[i]:
        frac = .5*(c[i-1]-c[i+1])/(c[i-1]+c[i+1]-2*c[i])
    return float(20*(i-3+frac))


def scores(z, arm, window):
    a,b = WINDOWS[window]
    rows, shots, passes = {}, {}, {}
    for k in TEST:
        part = rows[k] = {}
        for s in SEEDS:
            tag = f'{k}_{arm}_{s}_'
            v, l = z[tag+'vol'], z[tag+'line']
            r = part[str(s)] = dict(volume=relative(v,a,b), line=relative(l,2*a,2*b))
            if window == 'base':
                r.update(late=relative(v,40,70), line_late=relative(l,80,140))
            if window == 'tail':
                f,p,e = v[:,80:].sum(1)
                ratio = np.sqrt(p/f)
                shape = np.sqrt(max(0, 2-(p+f-e)/np.sqrt(p*f)))
                np.testing.assert_allclose(e/f, (ratio-1)**2+ratio*shape**2, atol=1e-12)
                kinetic = z[tag+'motion']/z[k+'_motion']
                delay = lag(z[k+'_reference'], z[tag+'gather'])
                r.update(norm=ratio, shape=shape, kinetic=kinetic, kinetic_error=abs(kinetic-1),
                         lag_ms=delay, abs_lag_ms=abs(delay),
                         worst4=max(relative(v,i,i+4) for i in range(80,100,4)))
        m = shots[k] = {j:float(np.mean([p[j] for p in part.values()])) for j in part['17']}
        if window in ('base','tail'):
            passes[k] = bool(m['volume'] <= .03 and m['line'] <= .03 and m.get('late',0) <= .05)
    median = {j:float(np.median([p[j] for p in shots.values()])) for j in shots[TEST[0]]}
    return dict(median=median, shots=shots, rows=rows, passes=passes)


def paired(t, control, metric):
    def gains(where):
        def errors(r):
            return np.array([where(r,k)[metric] for k in TEST])
        return 1-errors(t)/errors(control)
    g = gains(lambda r,k:r['shots'][k])
    seeds = {str(s):float(np.median(gains(lambda r,k:r['rows'][k][str(s)]))) for s in SEEDS}
    ids = np.random.default_rng(123).integers(0,len(TEST),size=(20000,len(TEST)))
    ci = np.percentile(np.median(g[ids],axis=1),[2.5,97.5]).tolist()
    return dict(gain=float(np.median(g)), wins=int((g>0).sum()), ci=ci, seeds=seeds,
                shots=dict(zip(TEST,g.tolist())))


def replay():
    with np.load(OUT/'observations.npz') as data, np.load(OUT/'prior.npz') as former:
        z = dict(data)
        for k in TEST:
            for a in ARMS:
                for s in SEEDS:
                    tag = f'{k}_{a}_{s}_'
                    for field in ('vol','line'):
                        e = z[tag+field]
                        np.testing.assert_array_equal(e[0], former[f'{k}_jepa_17_{field}'][0])
                        if not np.isfinite(e).all() or (e<0).any() or e.shape[0]!=3:
                            raise ValueError(tag+field)
                    np.testing.assert_allclose(energy(z[k+'_reference'],z[tag+'gather']),z[tag+'line'])
    old = json.loads((OUT/'prior.json').read_text())
    data = {w:{a:scores(z,a,w) for a in ARMS} for w in WINDOWS}
    pairs = [('jepa',a) for a in (*ARMS,'previous') if a!='jepa']
    pairs += [('plain','state'), ('plain','direct'), ('frozen','state'), ('free','state'),
              ('state','previous_state'), ('jepa','previous_state'), ('direct','previous_direct'), ('fixed','previous_fixed')]
    comparisons = {}
    for w in WINDOWS:
        r = dict(data[w], previous=old[w]['jepa'], previous_state=old[w]['state'],
                 previous_direct=old[w]['direct'], previous_fixed=old[w]['fixed'])
        comparisons[w] = {a+'_'+b:{m:paired(r[a],r[b],m) for m in ('volume','line')}
                          for a,b in pairs}
    gate = [comparisons['tail']['jepa_'+a]['volume'] for a in ('direct','fixed','state','frozen','plain')]
    data['attribution'] = all(p['gain']>=.05 and p['wins']>=7 for p in gate)
    free = comparisons['tail']['jepa_free']['volume']
    data['consistency'] = free['gain']>=.05 and free['wins']>=7
    data['comparisons'] = comparisons
    return data


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', action='store_true')
    args = parser.parse_args()
    verify()
    if args.build:
        build()
    result = replay()
    path = OUT/'scores.json'
    if args.build:
        path.write_text(json.dumps(result,indent=1,allow_nan=False)+'\n')
    validate(result, json.loads(path.read_text()))
    for a in ARMS:
        print(a, result['tail'][a]['median'])
    print('Attribution criterion met', result['attribution'], 'Consistency criterion met', result['consistency'])
