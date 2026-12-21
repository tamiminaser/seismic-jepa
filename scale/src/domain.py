"""Paired R1 domain sensitivity. The wider runs are diagnostic, not ground truth."""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from earth import ROOT, prepare
from summarize import read, rel

work = ROOT.parent / '.runs'
out = ROOT / 'results'
# For each boundary, move only the terminating treatment. Use identical material
# continuation in the additional cells. Only the old boundary uses a sponge.
RUNS = ('R1-buffer0', 'R1-buffer48', 'R1', 'R1-out48')
PAIRS = {'sponge_extension':(0, 1), 'outgoing_extension':(2, 3),
         'sponge_vs_wide_outgoing':(0, 3), 'wide_vs_wide':(1, 3)}


def simulate(key, buffer, outgoing=0, exe='domain'):
    folder = work / (key + ('-out' if outgoing else '-buffer') + str(buffer))
    prepare(folder, key)
    subprocess.run([str(work / exe), str(buffer), str(int(outgoing))], cwd=folder, check=True)
    return folder


def metrics(lines, norms, residuals):
    if lines.shape != (4, 30, 96) or norms.shape != (4, 30) or residuals.shape != (4, 30):
        raise ValueError('Incomplete R1 domain study')
    if not all(np.isfinite(x).all() for x in (lines, norms, residuals)):
        raise ValueError('Invalid numerical outputs')
    if np.any(norms <= 0) or np.any(residuals < 0):
        raise ValueError('Invalid squared norms')
    records = {}
    for row, (label, (i, j)) in enumerate(PAIRS.items()):
        def difference(s):
            return float(np.sqrt(residuals[row, s].sum() / norms[j, s].sum()))
        records[label] = dict(volume=difference(slice(None)), line=rel(lines[i], lines[j]),
                              volume_by_third=[difference(slice(t, t+10)) for t in range(0, 30, 10)])
    return dict(order=list(RUNS), extra_extension_m=1536, spacing_m=32, step_ms=2.5,
                units='relative L2 fractions, second field is denominator',
                pairs=records)


def collect():
    data, lines = [], []
    for name in RUNS:
        folder = work / name
        for f in ('case.txt', 'rock.bin'):
            if (folder / f).read_bytes() != (work / 'R1' / f).read_bytes():
                raise ValueError(f'Inconsistent geometry or source for {name}')
        data.append(read(folder/'common.bin', (31, 39, 48, 48, 3))[1:])
        lines.append(read(folder/'ref.bin', (31, 80, 96))[1:, -1])
    def energy(x):
        return np.sum(x*x, axis=(1, 2, 3, 4))
    lines = np.array(lines)
    norms = np.array([energy(a.astype(float)) for a in data])
    residuals = np.array([energy(data[i].astype(float)-data[j]) for i, j in PAIRS.values()])
    result = metrics(lines, norms, residuals)
    np.savez_compressed(out/'domain.npz', lines=lines, norms=norms, residuals=residuals)
    (out/'domain.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(result['pairs'])


def check_domain():
    with np.load(out/'domain.npz') as arrays:
        result = metrics(arrays['lines'], arrays['norms'], arrays['residuals'])
        with np.load(out/'grid.npz') as grid:
            np.testing.assert_array_equal(arrays['lines'][2], grid['line'][0])
            np.testing.assert_allclose(arrays['norms'][2], grid['sums'][3], rtol=1e-10)
    saved = json.loads((out/'domain.json').read_text())
    for key in ('order', 'extra_extension_m', 'spacing_m', 'step_ms', 'units'):
        assert result[key] == saved[key]
    for name, values in result['pairs'].items():
        for key, value in values.items():
            np.testing.assert_allclose(value, saved['pairs'][name][key], rtol=1e-9)
    print('Domain-extension controls and standard R1 footprint checked')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--collect', action='store_true', help='Reuse direct-simulation buffers')
    args = p.parse_args()
    if not args.collect:
        simulate('R1', 0)
        simulate('R1', 48)
        simulate('R1', 48, True)
    collect()
