"""Lightweight checks on seed repeats, custom shot inputs and archived energies."""
from pathlib import Path
import tempfile
import json
from hashlib import sha256
import numpy as np

import cases3d as cases
from cases3d import OUT, TRAIN, VALID, TEST
from score import EXAMPLES
from predict import METHODS, load_model
from replicate import PAIRS, METHODS as MODES, METRICS
import modal


def seeds():
    archive=json.loads((OUT/'replicates.json').read_text())
    assert archive['teachers_sha256']==sha256((OUT/'teachers.npz').read_bytes()).hexdigest()
    assert [(r['seed'],r['teacher_seed']) for r in archive['runs']]==list(PAIRS)
    for run in archive['runs']:
        assert run['train']==TRAIN and run['valid']==VALID and run['steps']==2400
        for m in MODES:
            fit=run[m]
            assert fit['selected_step']==200*(1+np.argmin(fit['history']))
            assert list(fit['test'])==TEST and len(fit['state_sha256'])==64
        for metric in METRICS:
            s=run['summary'][metric]
            v={m:np.array([run[m]['test'][k][metric] for k in TEST]) for m in MODES}
            for m,x in v.items():
                assert np.isfinite(x).all() and np.all(x>0)
                np.testing.assert_allclose(np.median(x),s['median'][m],rtol=1.e-10)
                if m!='modal_ema':
                    assert (v['modal_ema']<x).sum()==s['ema_wins'][m]
    print('All six additional training histories and 72 shot score records checked.')


def inputs():
    net=load_model('modal_ema')
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        for k in ['T1','T3',*EXAMPLES]:
            q=cases.spec(k)
            a=dict(ids=cases.grid(k),materials=cases.materials(k),xyz_m=q['xyz_m'],
                   hz=q['hz'],f=q['f'],M=q['M'])
            np.savez(tmp/'case.npz',**a)
            shot=cases.load_input(tmp/'case.npz')
            cases.prepare(k,tmp/'preset')
            cases.prepare(shot,tmp/'custom')
            for f in ('force.txt','rock.bin','case.txt'):
                assert (tmp/'preset'/f).read_bytes()==(tmp/'custom'/f).read_bytes()
            np.testing.assert_array_equal(modal.predict_line(net,k),modal.predict_line(net,shot))
        for bad in [dict(hz=np.inf),dict(xyz_m=[0,0,0]),dict(ids=np.float32(a['ids'])),
                    dict(M=np.ones((3,3)),f=[np.nan,0,0]),dict(ground_truth=1)]:
            np.savez(tmp/'bad.npz',**(a|bad))
            try:cases.load_input(tmp/'bad.npz')
            except ValueError:continue
            raise AssertionError('bad input accepted')
    print('Custom and named inputs agree for five sources. Invalid files rejected.')


def energies():
    # Per-frame norms of reference, forecast and residual must form triangles.
    with np.load(OUT/'observations.npz') as data:
        for k in TEST:
            for m in METHODS:
                a,b,r=np.sqrt(data[k+'_'+m+'_e'])
                tol=1e-6*(a+b)+1e-15
                assert np.all(abs(a-b)<=r+tol) and np.all(r<=a+b+tol)
                if k in EXAMPLES:
                    for tag,j in [('ref',0),(m,1)]:
                        section=data[k+'_'+tag+'_slice']
                        assert np.sum(section.astype('d')**2)<=data[k+'_'+m+'_e'][j,39,2]*(1+1e-7)
    print('All frame, component and section energy consistency tests passed.')


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable Python assertions')
    inputs()
    seeds()
    energies()
