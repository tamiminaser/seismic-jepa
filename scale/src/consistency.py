"""Check the fitted one-step loss using actual propagated pairs and decoded fields."""
import io
import subprocess

import numpy as np

from basis import TRAIN_IDS
from earth import ROOT
from run import work

OUT = ROOT / 'results'


def run():
    rows = []
    for name in TRAIN_IDS:
        print('Replaying training contexts', name, flush=True)
        raw = subprocess.check_output(
            [work/'check', '--loss', OUT/'basis.bin', OUT/'weights.txt'], cwd=work/name, text=True)
        rows.append(np.loadtxt(io.StringIO(raw)).reshape(4, 2, 3))
    # Shot, context, component of state (u or backward difference), metric.
    values = np.stack(rows)
    np.save(OUT/'consistency.npy', values)
    check_consistency()


def check_consistency():
    values = np.load(OUT/'consistency.npy')
    if (values.shape != (12, 4, 2, 3) or not np.isfinite(values).all() or
            np.any(values <= 0)):
        raise ValueError('Expected positive normalized squared errors for all training pairs')
    # Each term uses the same projected target norm as its denominator.
    latent, omitted, decoded = np.moveaxis(values, -1, 0)
    np.testing.assert_allclose(decoded, latent + omitted, rtol=1.e-4, atol=0)
    gram = np.load(OUT/'gram.npy')
    w = np.r_[1., np.loadtxt(OUT/'weights.txt')]
    direct = np.sqrt(latent.mean(axis=2))
    regression = np.sqrt(w @ gram @ w)
    # In single precision, recombining eight wavefields and propagating the
    # combined field are numerically close but not bitwise identical.
    np.testing.assert_allclose(direct, regression, rtol=1.e-3, atol=0)
    print('Maximum relative discrepancy, decoded error decomposition',
          abs((latent + omitted)/decoded - 1).max())
    print('Maximum relative discrepancy, one-step RMS vs Gram',
          abs(direct/regression - 1).max())


if __name__ == '__main__':
    run()
