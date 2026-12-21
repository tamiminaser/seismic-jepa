"""Individual receiver diagnostics. Report the distribution, not an IID test."""
import json
import numpy as np
from earth import ROOT

OUT = ROOT/'results'
keys = [f'N{i}' for i in range(1,4)] + [f'R{i}' for i in range(1,10)]


def receiver_metrics():
    records = {}
    with np.load(OUT/'lines.npz') as data:
        truth = np.stack([data[k+'_reference'] for k in keys]).astype(float)
        norm = np.linalg.norm(truth, axis=1)
        if not np.isfinite(norm).all() or norm.min() <= 0:
            raise ValueError('Trace L2 denominators must be positive and finite')
        for group, suffix in [('linear',''), ('detail','_detail')]:
            summary = {}
            per_trace = []
            for name in ['fixed', 'learned']:
                estimate = np.stack([data[k+'_'+name+suffix] for k in keys]).astype(float)
                ratio = np.linalg.norm(estimate-truth, axis=1)/norm
                assert ratio.shape == (12,96) and np.isfinite(ratio).all()
                per_trace.append(ratio)
                i, j = np.unravel_index(np.argmax(ratio), ratio.shape)
                summary[name] = dict(median=float(np.median(ratio)), p90=float(np.percentile(ratio,90)),
                                     worst=float(ratio[i,j]), worst_shot=keys[i], worst_x_m=int(j*32))
            wins = per_trace[1] < per_trace[0]
            summary['improved'] = int(wins.sum())
            summary['improved_by_shot'] = dict(zip(keys, wins.sum(axis=1).tolist()))
            records[group] = summary
    return dict(receivers=96, shots=len(keys), total=int(norm.size),
                metric='Per trace L2 divided by the corresponding direct L2 across 30 samples. Fractions.',
                **records)


def table(data):
    rows=[]
    for key, label in [('linear','Linear'), ('detail','With detail')]:
        item=data[key]
        values=[f"{item[m][q]*100:.3f}" for q in ('median','p90','worst') for m in ('fixed','learned')]
        rows.append(' & '.join([label, f"{item['improved']:,}", *values])+r' \\')
    return '\n'.join(rows)+'\n'


def check_traces():
    fresh=receiver_metrics()
    saved=json.loads((OUT/'receivers.json').read_text())
    assert table(fresh)==(OUT/'receivers.tex').read_text()
    for name in ('linear','detail'):
        a,b=fresh[name],saved[name]
        for key in ('improved','improved_by_shot'):
            assert a[key]==b[key]
        for key in ('fixed','learned'):
            for metric in a[key]:
                x,y=a[key][metric],b[key][metric]
                if isinstance(x,float):
                    np.testing.assert_allclose(x,y,rtol=1e-10)
                else:
                    assert x==y
    print('Verified 1,152 per-trace comparisons for each readout')


if __name__ == '__main__':
    data=receiver_metrics()
    (OUT/'receivers.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    (OUT/'receivers.tex').write_text(table(data))
    print(table(data))
