"""Test the PP response to a 640 m downward shift of a buried reflector.

From the project root:
    python reflections/analyze.py --extract --packets
    python reflections/analyze.py --check

--extract reads fresh FD and model results. --check reproduces all measurements
from saved time series, with no numerical propagation or model fitting.
"""
import argparse
import csv
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / 'geology'), str(ROOT)]
from reflections import design as des
from roster import shot

DEPTHS = list(range(640, 1089, 64))
LINE = 160
PROBE = des.PROBE[-1]
MEDIA = {'VTI': '', 'isotropic': 'i'}
H1, H2 = [(i-.5)*32 for i in des.FIRST_LIMESTONE]
Z0 = des.SOURCE[2]
VP = des.ROCK[1, 0]
A, B = (des.ROCK[i, 0]*des.ROCK[i, 2] for i in (1, 6))
RU = (A-B)/(A+B)


def validate():
    """A valid pair differs solely in host cells switched to limestone."""
    if not __debug__:
        raise RuntimeError("Enable Python checks")
    for suffix in MEDIA.values():
        a, b = [shot(k+suffix) for k in des.KEYS]
        for q in (a,b):
            if (tuple(q.xyz_m) != des.SOURCE or q.hz != des.HZ
                    or np.any(q.M) or not np.array_equal(q.f,[0,0,1])):
                raise ValueError(f'{q.name}: unexpected forcing')
            rock = des.ROCK.copy()
            if suffix:
                rock[:,3:] = 0
            np.testing.assert_array_equal(q.table, rock)
            np.testing.assert_array_equal(np.unique(q.ids), [1, 6, 7])
        assert np.all(a.ids[:46]==1) and np.all(b.ids[:66]==1)
        assert np.all(a.ids[46:72]==6) and np.all(b.ids[66:72]==6)
        assert np.all(a.ids[72:]==7) and np.all(b.ids[72:]==7)
        assert np.count_nonzero(a.ids!=b.ids)==20*96*96


def measured(path, shape):
    if path.stat().st_size != np.prod(shape)*4:
        raise ValueError(f'{path}: expected little-endian float32, shape {shape}')
    return np.memmap(path, mode='r', dtype='<f4', shape=shape)


def extract(work, raw, packets=False):
    traces = {}
    for suf in MEDIA.values():
        for k in des.KEYS:
            case = k+suf
            folder = work / case
            for model, stem in raw.items():
                v = measured(folder / (stem+'.vol'), (70,39,48,48,3))
                g = measured(folder / (stem+'.line'), (140,96))
                for z in DEPTHS:
                    plane = v[:,z//64-1,:,:,2]
                    traces[f'{case}_{model}_{z}'] = plane[:,24,24].copy()
                    traces[f'{case}_{model}_mean{z}'] = plane.mean(axis=(1,2), dtype=float)
                traces[f'{case}_{model}_{LINE}'] = g[:,48].copy()
                for trim in (2,4,6):
                    plane = v[:,14,trim:-trim,trim:-trim,2]
                    traces[f'{case}_{model}_trim{trim}'] = plane.mean(axis=(1,2),dtype=float)
            if packets:
                with np.load(folder / 'matched.npz') as d:
                    for arm in ('jepa', 'direct'):
                        for product, z in (('vol',PROBE),('line',LINE)):
                            traces[f'{case}_packet-{arm}_{z}'] = d[f'{arm}_{product}']
    return traces


def clock(z):
    step = .02 if z == LINE else .04
    return np.arange(1, 1+round(2.8/step))*step-.8


def expected(z, interface=H1):
    return (2*interface-Z0-z)/VP


def difference(traces, suffix, method, z, plane=False):
    leaf = f'mean{z}' if plane else str(z)
    a,b = [traces[f'{k}{suffix}_{method}_{leaf}'].astype(float) for k in des.KEYS]
    if not (a.shape == b.shape == clock(z).shape and np.isfinite([a,b]).all()):
        raise ValueError(f'Invalid pair of traces for {suffix} {method} {z} m')
    return a-b


def score(model, ref, z):
    """Signed time-series comparison on the original grid, with no alignment."""
    t = clock(z)
    center = expected(z)
    halfwidth = .1 if z == LINE else .12
    window = np.abs(t-center)<=halfwidth+1e-10
    early = t<=center-.3
    fd = ref[window]
    pred = model[window]
    norm = np.linalg.norm
    if not norm(fd)>0:
        raise ValueError("Missing reflected FD response")
    index = np.argmax(np.abs(pred))
    amp = pred[index]
    peak_time = t[window][index] if abs(amp)>0 else None
    return dict(expected_s=center, half_width_s=halfwidth,
                signed_peak=amp, peak_s=peak_time,
                offset_ms=1000*(peak_time-center) if peak_time is not None else None,
                signed_peak_ratio=amp/fd[np.argmax(np.abs(fd))],
                error_pct=100*norm(pred-fd)/norm(fd),
                amplitude_ratio=norm(pred)/norm(fd),
                cosine=float(pred@fd)/(norm(pred)*norm(fd)) if norm(pred)>0 else None,
                early_peak_ratio=np.max(np.abs(model[early]))/np.max(np.abs(fd)))


def plane_metrics(traces, suffix, method, z):
    """Use a single downcrossing in a short gate. Ambiguous or absent is left blank."""
    blank = dict(plane_crossing_s=None, crossing_error_ms=None,
                 plane_response_pct_error=None, effective_coefficient=None)
    if z == LINE or method.startswith('packet-'):
        return blank
    t = clock(z)
    sel = np.where(np.abs(t-expected(z))<=.08+1e-10)[0]
    y = difference(traces, suffix, method, z, plane=True)[sel]
    fd = difference(traces, suffix, 'fd', z, plane=True)[sel]
    blank['plane_response_pct_error'] = 100*np.linalg.norm(y-fd)/np.linalg.norm(fd)
    ids = np.flatnonzero((y[:-1] > 0) & (y[1:] <= 0))
    if len(ids)==1:
        i = ids[0]
        at = t[sel[i]] + .04*y[i]/(y[i]-y[i+1])
        blank.update(plane_crossing_s=at,crossing_error_ms=1000*(at-expected(z)))
    if z==960:
        # Fixed geometry sets a nine-sample shift (360.7 ms, rounded to 360).
        steps = round(2*(H1-z)/(VP*.04))
        assert steps==9 and np.array_equal(sel, np.arange(31,35))
        d = traces[f'P1{suffix}_fd_mean{z}'][sel-steps]
        blank['effective_coefficient'] = float(d@y)/float(d@d)
    return blank


def rows(traces):
    methods = sorted({name.split('_')[1] for name in traces})
    for medium,suffix in MEDIA.items():
        for z in DEPTHS+[LINE]:
            fd = difference(traces, suffix, 'fd', z)
            for m in methods:
                if m.startswith('packet-') and z not in (LINE, PROBE):
                    continue
                q = difference(traces, suffix, m, z)
                yield dict(medium=medium, method=m, depth_m=z, **score(q,fd,z),
                           **plane_metrics(traces,suffix,m,z))


def aperture_rows(traces):
    """Sensitivity to trimming the lateral aperture of the z=960 m mean."""
    for medium,suffix in MEDIA.items():
        for trim in (0,2,4,6):
            leaf = f'trim{trim}' if trim else 'mean960'
            a,b=[traces[f'{k}{suffix}_fd_{leaf}'] for k in des.KEYS]
            d=a[22:26]
            y=(a-b)[31:35]
            yield dict(medium=medium, width_samples=48-2*trim,
                       nominal_width_m=64*(48-2*trim), target=RU,
                       fd_effective_coefficient=(d@y)/(d@d),
                       relative_waveform_discrepancy_pct=100*np.linalg.norm(y-RU*d)/np.linalg.norm(y))


def save(records, target):
    with target.open('w', newline='') as stream:
        table=csv.DictWriter(stream,fieldnames=list(records[0]),lineterminator='\n')
        table.writeheader()
        table.writerows(records)


def check_results(records, csvpath):
    with csvpath.open() as f:
        archived = list(csv.DictReader(f))
    if len(archived) != len(records):
        raise ValueError("Unexpected number of measurements")
    for actual,row in zip(records, archived):
        if actual.keys()!=row.keys():
            raise ValueError('Incompatible metric columns')
        for k,v in actual.items():
            if isinstance(v,str) or v is None:
                assert row[k] == (v or '')
            else:
                np.testing.assert_allclose(v,float(row[k]),rtol=1e-7,atol=1e-10)


def report(records):
    print(f'Normal-incidence vertical displacement coefficient {RU:+.4f}')
    for q in records:
        if q['depth_m'] not in (PROBE,LINE):
            continue
        peak='absent' if q['peak_s'] is None else f"{q['peak_s']:.2f} s"
        print(f"{q['medium']:9s} {q['method']:15s} {q['depth_m']:4d} m   "
              f"peak {q['signed_peak']:+.6g} at {peak}, "
              f"error {q['error_pct']:.2f}%, response norm ratio {q['amplitude_ratio']:.4f}")
    for medium in MEDIA:
        test=[q for q in records if q['method']=='fd' and
              q['depth_m'] in DEPTHS and q['medium']==medium]
        ok=sum(q['signed_peak']<0 and abs(q['offset_ms'])<=40 for q in test)
        print(f'{medium}: {ok}/{len(test)} down-positive FD differential traces '
              'have a negative peak within 40 ms of the kinematic return.')
        crossing = [abs(x['crossing_error_ms']) for x in test if x['crossing_error_ms'] is not None]
        if crossing:
            print(f'{len(crossing)}/{len(test)} have a unique falling crossing after plane averaging, '
                  f'max delay discrepancy {max(crossing):.3f} ms on 40 ms samples.')
    for q in records:
        if q['effective_coefficient'] is not None:
            print(q['medium'],q['method'], 'effective PP coefficient',
                  round(q['effective_coefficient'],5), 'plane error %',round(q['plane_response_pct_error'],3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--extract',action='store_true',help='Refresh trace and score files from raw volumes')
    mode.add_argument('--check',action='store_true',help='Verify saved scores from stored traces (default)')
    mode.add_argument('--fd-only',action='store_true',help='Read only the four FD cases without writing files')
    parser.add_argument('--work',type=Path,default=ROOT/'.runs'/'layers')
    parser.add_argument('--arms', nargs='+', choices=('jepa','direct','mute','isolated','frozen'),
                        default=('jepa','direct','mute','isolated'),
                        help='Forecast stems read for extraction')
    parser.add_argument('--packets', action='store_true',help='Include frozen packet model center traces')
    args = parser.parse_args()
    validate()
    saved=HERE/'traces.npz'
    csvpath=HERE/'metrics.csv'
    if args.extract or args.fd_only:
        raw = {'fd':'fine'}
        if args.extract:
            raw.update({arm:arm for arm in args.arms})
        traces = extract(args.work,raw,args.packets)
    else:
        with np.load(saved) as data:
            traces = dict(data)
    records = list(rows(traces))
    for q in records:
        if q['method'] in ('mute','isolated'):
            assert abs(q['error_pct']-100)<1e-9 and q['amplitude_ratio']==0.0
        if q['method']=='fd' and q['depth_m']==960:
            if abs(q['effective_coefficient']-RU)>.01:
                raise ValueError("FD plane amplitude differs from recorded tolerance")
    report(records)
    if args.extract:
        np.savez_compressed(saved, **traces)
        save(records,csvpath)
        save(list(aperture_rows(traces)),HERE/'aperture.csv')
    elif not args.fd_only:
        check_results(records,csvpath)
        check_results(list(aperture_rows(traces)),HERE/'aperture.csv')
        print(f'Verified {len(records)} paired measurements from {len(traces)} signed traces.')


if __name__=='__main__':
    main()
