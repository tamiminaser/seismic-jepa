"""Solve the normalized latent objective using all 12 training shots."""
import json
import sys

import numpy as np
from basis import TRAIN_IDS, basis_record, fit_record, training_ids
from earth import ROOT
from run import gram_record, work


def fit(keys):
    keys = training_ids(keys, require_all=True)
    out = ROOT / 'results'
    path = out / 'basis.json'
    metadata = json.loads(path.read_text())
    encoder = metadata['encoder']
    if encoder != basis_record(encoder['keys'], out):
        raise ValueError('The POD factors do not match basis.json. Rebuild the encoder and Gram matrices.')

    for key in keys:
        folder = work / key
        manifest = folder / 'gram.inputs.json'
        if not manifest.is_file() or json.loads(manifest.read_text()) != gram_record(folder, encoder['basis_sha256']):
            raise ValueError(f'Missing or stale regression input. Rerun python3 scale/src/run.py gram {key}.')
    samples = np.stack([np.loadtxt(work / key / 'gram.txt').reshape(4, 9, 9) for key in keys])
    if not np.isfinite(samples).all():
        raise ValueError('Training Gram matrices contain nonfinite values.')
    G = samples.mean(axis=(0, 1))
    A = G[1:, 1:]
    beta = .01 * np.trace(A) / 8
    w = np.linalg.solve(A + np.eye(8)*beta, -G[1:, 0])

    def err(theta):
        v = np.r_[1., theta]
        return float(np.sqrt(v @ G @ v))

    record = dict(keys=keys, weights=w.tolist(), ridge=beta, relative_penalty=.01,
                  zero=err(w*0), fixed=err(w*0+1), learned=err(w), condition=np.linalg.cond(A))
    serialized = json.dumps(record, indent=2, allow_nan=False)
    print(record)
    np.save(out / 'gram.npy', samples)
    (out / 'fit.json').write_text(serialized + '\n')
    np.savetxt(out / 'weights.txt', w)
    metadata['correction'] = fit_record(keys, out)
    path.write_text(json.dumps(metadata, indent=2) + '\n')


if __name__ == '__main__':
    fit(sys.argv[1:] or TRAIN_IDS)
