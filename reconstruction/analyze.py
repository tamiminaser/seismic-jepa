"""Recompute paired reconstruction statistics from unrounded per-frame norms."""
from pathlib import Path
import argparse
import csv
import io
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent


def read(name):
    with (ROOT / name).open() as f:
        return list(csv.DictReader(f))


def error(a):
    ref, residual, _ = a.sum(axis=1)
    if not np.isfinite(a).all() or ref <= 0 or (a < 0).any():
        raise ValueError("Invalid energy")
    return 100 * np.sqrt(residual / ref)


def paired():
    records = {r['case']: r for r in read('geology/manifest.csv') if r['split']=='test'}
    check = {r['case']: r for r in read('results/diagnostic.csv') if r['path']=='projection'}
    assert records.keys() == check.keys() and len(records)==98
    pairs = []
    with np.load(ROOT/'results/diagnostic.npz') as data:
        for k, m in records.items():
            if m['material'] != 'VTI':
                continue
            row = dict(pair=k)
            for name in ('map_id','family','source','peak_hz','x_m','y_m','depth_m','map_sha256'):
                assert m[name] == records[k+'i'][name]
                row[name] = m[name]
            for key, medium in [(k,'VTI'), (k+'i','ISO')]:
                assert records[key]['material']==medium
                a = data[key+'__projection_v']
                assert a.shape == (3,70)
                for tag, v in [('volume',a),('late_volume',a[:,50:])]:
                    val = error(v)
                    np.testing.assert_allclose(val,float(check[key][tag]),rtol=1e-6)
                    row[medium+'_'+tag] = val
            row['ISO_minus_VTI_pp'] = row['ISO_volume']-row['VTI_volume']
            pairs.append(row)
    assert len(pairs)==49 and len({r['map_sha256'] for r in pairs})==43
    return pairs


def summary(rows):
    for group in ('all','family','source','map_id'):
        for label in sorted({r.get(group,'All') for r in rows}):
            subset = [r for r in rows if r.get(group,'All')==label]
            s = dict(group=group,label=label,pairs=len(subset),grids=len({r['map_sha256'] for r in subset}))
            for med in ('ISO','VTI'):
                vals = [r[med+'_volume'] for r in subset]
                for q in (0,50,90,100):
                    s[f'{med}_p{q}'] = np.percentile(vals,q)
                s[med+'_late_median'] = np.median([r[med+'_late_volume'] for r in subset])
            d = [r['ISO_minus_VTI_pp'] for r in subset]
            s['paired_median_pp'] = np.median(d)
            s['ISO_higher'] = sum(x>0 for x in d)
            yield s


def save(name,rows,check):
    stream = io.StringIO()
    writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    for row in rows:
        writer.writerow({k:f'{v:.7f}' if isinstance(v,float) else v for k,v in row.items()})
    if check:
        assert stream.getvalue()==(OUT/name).read_text(),name
    else:
        (OUT/name).write_text(stream.getvalue())


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    rows = paired()
    save('pairs.csv',rows,args.check)
    save('summary.csv',list(summary(rows)),args.check)
