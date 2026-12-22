"""Fixed coarse-FD positive controls for four reflector and twelve lens shots.

Use --run to simulate, --collect to measure against existing reference fields
and --check to replay the tables from the compact per-frame measurements.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from geology import roster
from reflections import analyze as pp

WORK = roster.WORK
COARSE = WORK / 'coarse'
P = ('P1', 'P2', 'P1i', 'P2i')
PAIRS = [(k+s, k+'-lens'+s) for s in ('', 'i') for k in ('X01', 'X05', 'X09')]
CASES = P + tuple(k for pair in PAIRS for k in pair)
SHAPES = {'vol': (70, 39, 48, 48, 3), 'line': (140, 96)}
INPUTS = ('rock.bin', 'case.txt', 'force.txt')


def digest(path):
    return hashlib.sha256(b''.join((path/f).read_bytes() for f in INPUTS)).hexdigest()


def simulate():
    """The coarse simulation never opens a reference wavefield."""
    if sys.byteorder != 'little':
        raise RuntimeError('This binary writer requires a little-endian host')
    for k in CASES:
        q = roster.shot(k)
        path = COARSE / k
        roster.c.prepare(q, path)
        timing = path / 'coarse.time'
        timing.unlink(missing_ok=True)
        seconds = float(subprocess.check_output([COARSE/'solve'], cwd=path))
        for ext, shape in SHAPES.items():
            pp.measured(path/('coarse.'+ext), shape)
        timing.write_text(str(seconds)+'\n')
        print(f'{k} coarse FD {seconds:.3f} s', flush=True)


def data(k, stem, ext):
    folder = WORK if stem == 'fine' else COARSE
    return pp.measured(folder/k/(stem+'.'+ext), SHAPES[ext])


def energies(ref, pred):
    """Squared norms per frame of reference, residual and predicted fields."""
    if ref.shape != pred.shape:
        raise ValueError('Mismatched field shapes')
    e = np.empty((3, len(ref)))
    for i in range(0, len(ref), 10):
        a = np.asarray(ref[i:i+10], dtype=float)
        b = np.asarray(pred[i:i+10], dtype=float)
        for j, x in enumerate((a, b-a, b)):
            u = x.reshape(len(x), -1)
            e[j, i:i+10] = np.einsum('ij,ij->i', u, u)
    return e


def measure(keys):
    pp.validate()
    series = {}
    for k in keys:
        folder = WORK/k
        meta = json.loads((folder/'complete.json').read_text())
        sig = digest(folder)
        if sig != meta['input'] or sig != digest(COARSE/k):
            raise ValueError(f'{k} input mismatch')
        series[k+'_input'] = sig
        series[k+'_ref_origin'] = meta['origin']
        series[k+'_seconds'] = float((COARSE/k/'coarse.time').read_text())
        for ext in SHAPES:
            series[k+'_'+ext] = energies(data(k, 'fine', ext), data(k, 'coarse', ext))

    for base, lens in PAIRS:
        if lens not in keys:
            continue
        q, l = roster.shot(base), roster.shot(lens)
        for field in ('xyz_m', 'hz', 'f', 'M', 'table'):
            np.testing.assert_array_equal(getattr(q, field), getattr(l, field))
        if np.array_equal(q.ids, l.ids):
            raise ValueError(f'No material change for {lens}')
        nz = q.xyz_m[2]//64
        for ext in SHAPES:
            def delta(stem):
                x, y = data(lens, stem, ext), data(base, stem, ext)
                if ext == 'vol':
                    x, y = x[:, :nz], y[:, :nz]
                return np.subtract(x, y, dtype=float)
            series[base+'_delta_'+ext] = energies(delta('fine'), delta('coarse'))

    for folder, stem, tag in ((WORK, 'fine', 'fd'), (COARSE, 'coarse', 'coarse')):
        traces = pp.extract(folder, {tag: stem})
        for name, t in traces.items():
            if name.endswith(('_832', '_160', '_mean832', '_mean960')):
                series[name] = t
    return series


def score(e, n):
    if e.shape != (3, n) or not np.isfinite(e).all() or e.min() < 0:
        raise ValueError('Invalid squared norms')
    a, b, c = np.sum(e, axis=1)
    if a <= 0 or abs(a+c-b) > 2.0000001*np.sqrt(a*c)+1.e-14:
        raise ValueError('Inconsistent reference, residual and prediction')
    return 100*np.sqrt(b/a), np.sqrt(c/a)


def tables(d, keys):
    shots, reflection, lens = [], [], []
    for k in keys:
        v, g = d[k+'_vol'], d[k+'_line']
        secs = float(d[k+'_seconds'])
        if not np.isfinite(secs) or secs <= 0:
            raise ValueError('Invalid time')
        shots.append(dict(case=k, volume_pct=score(v, 70)[0],
                          late_volume_pct=score(v[:, 50:], 20)[0],
                          line_pct=score(g, 140)[0], late_line_pct=score(g[:, 100:], 40)[0],
                          coarse_s=secs, reference=str(d[k+'_ref_origin']),
                          input_sha256=str(d[k+'_input'])))
    for medium, suffix in pp.MEDIA.items():
        def at(z):
            pred, ref = (pp.difference(d, suffix, m, z) for m in ('coarse', 'fd'))
            return pp.score(pred, ref, z)
        primary, receiver = at(832), at(160)
        plane = pp.plane_metrics(d, suffix, 'coarse', 832)
        coeffs = [pp.plane_metrics(d, suffix, m, 960)['effective_coefficient']
                  for m in ('coarse', 'fd')]
        reflection.append(dict(medium=medium, probe832_pct=primary['error_pct'],
                               probe832_norm_ratio=primary['amplitude_ratio'],
                               probe832_cosine=primary['cosine'],
                               probe160_pct=receiver['error_pct'],
                               probe160_norm_ratio=receiver['amplitude_ratio'],
                               plane832_crossing_s=plane['plane_crossing_s'],
                               plane960_coarse_coeff=coeffs[0], plane960_fine_coeff=coeffs[1]))
    for base, variant in PAIRS:
        if variant not in keys:
            continue
        v, vr = score(d[base+'_delta_vol'], 70)
        g, gr = score(d[base+'_delta_line'], 140)
        lens.append(dict(base=base, variant=variant, upper_m=roster.shot(base).xyz_m[2],
                         upper_pct=v, upper_norm_ratio=vr, line_pct=g, line_norm_ratio=gr))
    return {'shots': shots, 'reflection': reflection, 'lens': lens}


def csvtext(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator='\n')
    writer.writeheader()
    for row in rows:
        writer.writerow({k: format(v, '.9g') if isinstance(v, (float, np.floating)) else v
                         for k, v in row.items()})
    return buf.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true', help='Run all 16 coarse FD cases first')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--collect', action='store_true', help='Write complete measurements and CSV files')
    mode.add_argument('--check', action='store_true', help='Replay published results without a solver')
    mode.add_argument('--preview', action='store_true', help='Score completed pairs in scratch only')
    args = parser.parse_args()
    if args.run:
        if args.check:
            parser.error('--check uses the saved measurements only')
        simulate()
    if not (args.check or args.collect or args.preview):
        if not args.run:
            parser.print_help()
        return
    out = COARSE if args.preview else HERE
    keys = CASES
    if args.preview:
        keys = P + tuple(k for pair in PAIRS
                         if all((WORK/m/'complete.json').exists() for m in pair) for k in pair)
    archive = out/'measurements.npz'
    if args.check:
        with np.load(archive, allow_pickle=False) as saved:
            d = dict(saved)
    else:
        d = measure(keys)
    result = tables(d, keys)
    if not args.check:
        np.savez_compressed(archive, **d)
    for name, rows in result.items():
        if not rows:
            continue
        text = csvtext(rows)
        target = out/(name+'.csv')
        if args.check:
            if target.read_text() != text:
                raise ValueError(f'Replay mismatch for {name}')
        else:
            target.write_text(text)
        print(name, len(rows), 'rows')
        if name != 'shots':
            print(text, end='')


if __name__ == '__main__':
    main()
