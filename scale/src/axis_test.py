"""Swap horizontal axes of the R1 medium, source and vector components.

This controlled symmetry diagnostic does not add an independent geology to the
study. First keep the fitted encoder in its original coordinate order. Then exchange
its two horizontal factors to test how much of the difference the basis explains.
"""
import argparse
import json
import subprocess

import numpy as np
from earth import ROOT, SHOTS, ROCK, earth
from summarize import work, harvest, frame_energy, read, rel

OUT = ROOT/'results'
folder = work/'XY'
methods = ['zero', 'fixed', 'learned', 'fixed_detail', 'learned_detail']


def run_swapped():
    folder.mkdir(parents=True, exist_ok=True)
    args = SHOTS['R1']
    assert args[8] == 'z'
    x, y, z, hz, source = args[4:]
    earth(args).swapaxes(1, 2).copy().tofile(folder/'rock.bin')
    (folder/'case.txt').write_text(f'1 {y} {x} {z} {hz} {source}\n' +
        '\n'.join(' '.join(map(str, row[1:])) for row in ROCK)+'\n')
    for mode in ('ref', 'learned', 'fixed', 'zero'):
        cmd = [str(work/'runner'), mode]
        if mode != 'ref':
            cmd.append(str(OUT/'basis.bin'))
        if mode == 'learned':
            cmd.append(str(OUT/'weights.txt'))
        subprocess.run(cmd, cwd=folder, check=True)


def exchange_basis():
    """Repeat prediction on the same swapped inputs, co-transforming the basis."""
    aligned = work/'XY-basis'
    aligned.mkdir(parents=True, exist_ok=True)
    for filename in ('rock.bin', 'case.txt', 'state.bin', 'fields.bin'):
        link = aligned/filename
        if link.is_symlink():
            link.unlink()
        link.symlink_to(folder/filename)
    factors = np.fromfile(OUT/'basis.bin', dtype='<f4')
    n = 128*48
    if factors.size != 2*n + 96*36:
        raise ValueError('Unexpected basis layout')
    np.concatenate([factors[n:2*n], factors[:n], factors[2*n:]]).tofile(aligned/'basis.bin')
    subprocess.run([str(work/'runner'), 'learned', 'basis.bin', str(OUT/'weights.txt')],
                   cwd=aligned, check=True)


def compare(field, count, other=folder):
    def unpack(path):
        return read(path/(field+'.bin'), (count, 39, 48, 48, 3))[-30:]
    ref = unpack(work/'R1')
    # [time,z,y,x,component], after x <-> y and ux <-> uy.
    swapped = unpack(other).swapaxes(2, 3)[..., [1, 0, 2]]
    def energy(a):
        return np.sum(a*a, axis=(1, 2, 3, 4))
    return np.stack([energy(swapped.astype(float)-ref), energy(ref.astype(float))])


def nearest():
    a = earth(SHOTS['R1']).swapaxes(1, 2)
    return min((float(np.mean(a != earth(SHOTS[k]))), k) for k in SHOTS if k.startswith('T'))


def summarize():
    metrics, panels = harvest('XY')
    norm = frame_energy('XY')
    saved = {name: a[:, -1] for name, a in panels.items()}
    fd, fitted = compare('common', 31), compare('learned-common', 30)
    aligned = compare('learned-common', 30, work/'XY-basis')
    np.savez_compressed(OUT/'axis.npz', fd=fd, fitted=fitted, aligned=aligned, energy=norm, **saved)
    mismatch, key = nearest()
    score = dict(nearest=key, different_fraction=mismatch, metrics=metrics,
        fd_symmetry=ratio(fd), fitted_symmetry=ratio(fitted), aligned_symmetry=ratio(aligned),
        note='Relative L2 fractions. Symmetry is assessed on common 64 m nodes after reversing the permutation. Each volume score uses its own native physical region.')
    (OUT/'axis.json').write_text(json.dumps(score, indent=2, allow_nan=False)+'\n')
    print('Axis interchange, FD, original and swapped basis (%)', 100*ratio(fd), 100*ratio(fitted), 100*ratio(aligned))
    print('Axis interchange, physical volume (%)', {k:100*m['volume'] for k,m in metrics.items()})


def ratio(pair):
    return float(np.sqrt(pair[0].sum()/pair[1].sum()))


def check_axis():
    score = json.loads((OUT/'axis.json').read_text())
    mismatch, key = nearest()
    assert key == score['nearest'] and abs(mismatch-score['different_fraction']) < 1e-12
    with np.load(OUT/'axis.npz') as a:
        for k in ('fd', 'fitted', 'aligned'):
            assert a[k].shape == (2,30) and np.isfinite(a[k]).all()
            np.testing.assert_allclose(ratio(a[k]), score[k+'_symmetry'], rtol=1e-10)
        if ratio(a['fd']) > .001:
            raise ValueError('VTI direct solver fails the 0.1% axis interchange check')
        if ratio(a['aligned']) > .001:
            raise ValueError('Co-transformed predictor fails the 0.1% axis interchange check')
        assert set(methods) == set(score['metrics'])
        for method in methods:
            row = score['metrics'][method]
            np.testing.assert_allclose(rel(a[method], a['reference']), row['line'], rtol=1e-7)
            volume = np.sqrt(np.average(np.square(row['curve']), weights=a['energy']))
            np.testing.assert_allclose(volume, row['volume'], rtol=1e-7)
    print('Horizontal permutation check passed')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--collect', action='store_true', help='Reuse saved outputs without rerunning the solver')
    if not p.parse_args().collect:
        run_swapped()
        exchange_basis()
    summarize()
    check_axis()
