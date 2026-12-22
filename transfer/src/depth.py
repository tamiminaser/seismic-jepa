"""Exploratory depth intervention, designed after the primary transfer evaluation."""
import argparse
from contextlib import contextmanager
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from time import perf_counter
from unittest.mock import patch

# Keep the same single-thread PyTorch configuration as the seed replications.
import replicate
import numpy as np
import torch
import cases3d as cases
import modal
import predict
from cases3d import TRAIN, VALID, TEST, WORK, OUT, ROOT

EXTRA = {'D1': ('T1', 768), 'D2': ('T2', 1184), 'D3': ('T4', 1440)}
EXPANDED = TRAIN + list(EXTRA)
DEST = OUT/'depth'
REPORT = DEST/'study.json'
METHODS = replicate.METHODS


def training_shots():
    data = {}
    for k,(parent,depth) in EXTRA.items():
        if parent not in TRAIN or depth % 32:
            raise ValueError(k)
        q = cases.spec(parent)
        xyz = (*q['xyz_m'][:2], depth)
        data[k] = cases.InputShot(k, cases.grid(parent), cases.materials(parent),
                                  xyz, q['hz'], *cases.force(parent))
    return data


def generate():
    if not (WORK/'run').is_file():
        subprocess.run(['sh', 'transfer/build.sh'], cwd=ROOT, check=True)
    for k,q in training_shots().items():
        print('Generating extra training volume', k, q.xyz_m, flush=True)
        d = WORK/k
        cases.prepare(q, d)
        _, _, seconds = predict.native(d, 'fine', None)
        for ext in ('line', 'vol'):
            (d/('out.'+ext)).replace(d/('fine.'+ext))
        (d/'fine.time').write_text(str(seconds)+'\n')


@contextmanager
def expand(shots):
    # Keep the immutable public case registry and the primary weights untouched.
    def adapter(func):
        return lambda k: func(shots.get(k,k))
    with patch.object(modal, "spec", adapter(cases.spec)), patch.multiple(
            modal, TRAIN=EXPANDED, materials=adapter(cases.materials), grid=adapter(cases.grid)):
        yield


def comparison(run):
    with (OUT/'scores.csv').open() as f:
        primary = {(r['method'], r['case']):r for r in csv.DictReader(f)}
    # Descriptive split at the deepest ORIGINAL training source.
    cutoff = max(cases.spec(k)['xyz_m'][2] for k in TRAIN)
    deep = [k for k in TEST if cases.spec(k)['xyz_m'][2] > cutoff]
    shallow = [k for k in TEST if k not in deep]
    result = dict(cutoff_m=cutoff)
    for name,keys in [('all',TEST),('deeper',deep),('within_depth_range',shallow)]:
        data = dict(cases=keys)
        result[name] = data
        for metric in replicate.METRICS:
            bucket = {}
            data[metric] = bucket
            series = {}
            for m in METHODS:
                old = np.array([float(primary[m,k][metric]) for k in keys])
                new = np.array([run[m]['test'][k][metric] for k in keys])
                if not np.all(np.isfinite(new) & (new>0) & (old>0)):
                    raise ValueError('Invalid errors')
                series[m] = new
                bucket[m] = dict(primary=float(np.median(old)),expanded=float(np.median(new)),
                                 paired_pct=float(np.median(100*(1-new/old))),
                                 wins=int((new<old).sum()))
            for baseline in ('modal_field','modal_future'):
                gain = 100*(1-series['modal_ema']/series[baseline])
                bucket['ema_vs_'+baseline] = dict(paired_pct=float(np.median(gain)),
                                                   wins=int((gain>0).sum()))
    return result


def run_study():
    shots = training_shots()
    times = {k:float((WORK/k/'fine.time').read_text()) for k in shots}
    for k,shot in shots.items():
        d = WORK/k
        if (d/'fine.vol').stat().st_size != np.prod(modal.SHAPE)*4:
            raise ValueError('Missing or truncated training volume '+k)
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            cases.prepare(shot, tmp)
            for f in ('case.txt','rock.bin','force.txt'):
                if (d/f).read_bytes() != (Path(tmp)/f).read_bytes():
                    raise ValueError('Stale inputs for '+k)
    with tempfile.TemporaryDirectory(dir=WORK) as temp:
        folder = Path(temp)/'depth'
        with expand(shots):
            run, models = replicate.fit(folder, 753, 29)
        print('All supplemental checkpoints frozen.', flush=True)
        start = perf_counter()
        replicate.evaluate([run], [models])
        result = dict(status='Exploratory. Designed after inspecting the original X outcomes.',
                      extra={k:dict(parent=EXTRA[k][0],shot=cases.spec(q)) for k,q in shots.items()},
                      generation_s=times, evaluation_s=perf_counter()-start,
                      teachers_sha256=hashlib.sha256((OUT/'teachers.npz').read_bytes()).hexdigest(),
                      run=run, comparison=comparison(run))
        DEST.mkdir(exist_ok=True)
        for m in METHODS:
            shutil.copyfile(folder/(m+'.pt'),DEST/(m+'.pt'))
        REPORT.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


def check():
    report = json.loads(REPORT.read_text())
    run = report['run']
    assert run['train']==EXPANDED and run['valid']==VALID and run['seed']==753
    assert run['steps']==2400 and run['teacher_seed']==29
    assert report['teachers_sha256']==hashlib.sha256((OUT/'teachers.npz').read_bytes()).hexdigest()
    assert report['extra']=={k:dict(parent=EXTRA[k][0],shot=cases.spec(q))
                             for k,q in training_shots().items()}
    cmp = comparison(run)
    assert cmp==report['comparison']
    for m in METHODS:
        assert list(run[m]['test'])==TEST
        assert run[m]['selected_step']==200*(1+int(np.argmin(run[m]['history'])))
        with patch.object(modal,'OUT',DEST):
            assert replicate.fingerprint(modal.load_model(m))==run[m]['state_sha256']
        for field in replicate.METRICS:
            block = cmp['all'][field]
            assert run['summary'][field]['median'][m]==block[m]['expanded']
            if m!='modal_ema':
                assert run['summary'][field]['ema_wins'][m]==block['ema_vs_'+m]['wins']
    print('Depth archive checked. Full-volume errors are fractions.')
    for group in ('all','deeper','within_depth_range'):
        print(group, cmp[group]['volume'])


def forecast(args):
    if args.out.suffix!='.npz' or OUT.resolve() in args.out.resolve().parents:
        raise ValueError('Choose an NPZ output outside the results archive')
    if args.out.exists():
        raise FileExistsError(args.out)
    key = cases.load_input(args.input) if args.input is not None else args.case
    with patch.object(modal,'OUT',DEST):
        weights = modal.load_model(args.method)
    u,z,dt = predict.predict(args.method, weights, key)
    if not np.isfinite(u).all() or not np.isfinite(z).all():
        raise FloatingPointError('Non-finite prediction')
    args.out.parent.mkdir(exist_ok=True, parents=True)
    np.savez(args.out, u_xyz=u, volume_time_s=(np.arange(70)-19)*.04,
             x_m=np.arange(48)*64, y_m=np.arange(48)*64, z_m=np.arange(1,40)*64,
             uz=z, receiver_x_m=np.arange(96)*32, receiver_y_m=1536, receiver_z_m=160,
             receiver_time_s=(np.arange(140)-39)*.02, method=args.method,
             training='expanded_depth', metadata=json.dumps(cases.spec(key)))
    print(key, args.method, dt, args.out)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group()
    group.add_argument('--check',action='store_true')
    group.add_argument('--generate-only',action='store_true')
    group.add_argument('--fit-only',action='store_true')
    group.add_argument('--input',type=Path)
    group.add_argument('--case',choices=cases.ALL)
    cli.add_argument('--out',type=Path,default=WORK/'depth_forecast.npz')
    cli.add_argument('--method',choices=METHODS,default='modal_ema')
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.input is not None or args.case is not None:
        forecast(args)
    elif args.check:
        check()
    else:
        if not args.fit_only:
            generate()
        if not args.generate_only:
            run_study()
            check()
