"""Retrospective only. How fast does error grow from true local histories?"""
import argparse
import json
import numpy as np
from cases_long import TEST, shot
from dynamics import OUT, SEEDS, CUT, model, pack, DIM, resample, Forecaster
from replay1c import energy, relative, load_fd, validate

METHODS = ('jepa','onestep','short')
LEADS = (1,2,4,8,10)
ARCHIVE = OUT/'reset.npz'
REPORT = OUT/'reset.json'


def decode(tokens, basis):
    y = np.stack(tokens) @ basis[DIM//2:].T.copy()
    return y.reshape(-1,8,8,8,2,5,6,6,3).transpose(0,4,1,5,2,6,3,7,8).reshape(-1,40,48,48,3)[:,:39]


def advance(net, tokens, start, end, r):
    h = [tokens[j] for j in range(start-2*net.depth,start+1,2)]
    for j in range(start,end,2):
        h.append(net.step(h,r))
    return h[net.depth+1:]


def compute():
    basis = Forecaster().basis
    nets = {(a,s):model(a,s) for a in METHODS for s in SEEDS}
    data = {}
    for k in TEST:
        v = load_fd(k,'vol')
        vp,vs = shot(k).table[0,:2]
        c = vs/1700
        r = (vp/c-3050)/250
        t = (np.arange(92)-19)/c+19
        # Offline resampling and true histories make these oracle experiments.
        ref = (resample(np.eye(100),t).astype('f') @ v.reshape(100,-1)).reshape(-1,39,48,48,3)
        tokens = {i:pack(ref[i-4:i])[0] @ basis for i in range(52,93,2)}
        target = ref[80:92]
        ends = range(82,93,2)
        data[k+'_pod'] = energy(target,decode([tokens[i] for i in ends],basis))
        for (a,s),net in nets.items():
            tag = f'{k}_{a}_{s}_'
            u = advance(net,tokens,CUT,92,r)[-6:]
            data[tag+'single'] = energy(target,decode(u,basis))
            for n in LEADS:
                z = [advance(net,tokens,i-2*n,i,r)[-1] for i in ends]
                data[tag+str(n)] = energy(target,decode(z,basis))
        print('Diagnosed',k,flush=True)
    np.savez_compressed(ARCHIVE,**data)


def summarize():
    with np.load(ARCHIVE) as z:
        data = dict(z)
    result = {}
    for arm in METHODS:
        shots = {}
        for k in TEST:
            e = data[k+'_pod']
            row = shots[k] = dict(pod=relative(e,0,12))
            for n in (*LEADS,'single'):
                trials = [data[f'{k}_{arm}_{s}_{n}'] for s in SEEDS]
                for trial in trials:
                    np.testing.assert_array_equal(trial[0],e[0])
                row[str(n)] = float(np.mean([relative(t,0,12) for t in trials]))
        result[arm] = dict(shots=shots,median={m:float(np.median([s[m] for s in shots.values()])) for m in row})
    return result


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build',action='store_true')
    if p.parse_args().build:
        compute()
        REPORT.write_text(json.dumps(summarize(),indent=2,allow_nan=False)+'\n')
    result = summarize()
    validate(result,json.loads(REPORT.read_text()))
    for a in METHODS:
        print(a, result[a]['median'])
