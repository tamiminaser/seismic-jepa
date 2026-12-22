"""Project B00–B51 onto the frozen 1C basis for 1D training."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'exchange'))
from blocks import BANK, DIM, N, OUT, ROOT, WORK, pack, raw
from graph import WIDTH
from lock import verify


def project(i, basis):
    volume = raw(i)
    # Interleave four-frame windows with a two-frame stride, as in exchange/prep.py.
    x = np.empty((23, N, WIDTH), dtype=np.float32)
    x[::2] = pack(volume[32:80]) @ basis
    x[1::2] = pack(volume[34:78]) @ basis
    if not np.isfinite(x).all() or not np.any(x):
        raise ValueError(f'Invalid projected field for B{i:02d}')
    return x


def prepare():
    verify()
    basis = np.load(OUT / 'basis.npy')
    if basis.shape != (DIM, WIDTH) or basis.dtype != np.float32:
        raise ValueError('Unexpected 1C basis dimensions or precision')
    roster = json.loads((ROOT / 'mobile/results/bank.json').read_text())
    WORK.mkdir(parents=True, exist_ok=True)
    created = 0
    for i in range(52):
        key = f'B{i:02d}'
        folder = BANK / key
        design = json.loads((folder / 'ready').read_text())['design']
        expected = roster[i]['design']
        if (design['key'] != key or design['xyz'] != expected['xyz']
                or design['vp'] != expected['vp']
                or not np.allclose(design['f'], expected['f'], rtol=0, atol=1e-12)):
            raise ValueError(f'Unexpected training shot for {key}')
        if (folder / 'train.vol').stat().st_size != 80 * 39 * 56 * 56 * 3 * 4:
            raise ValueError(f'Incorrect training volume size for {key}')
        x = project(i, basis)
        path = WORK / f'x{i}.npy'
        if path.exists():
            # 1C prepared 256 columns. training_set(WIDTH) reads only the first 224.
            old = np.load(path, mmap_mode='r')
            if (old.dtype != x.dtype or old.shape not in (x.shape, (23, N, 256))
                    or not np.allclose(old[:, :, :WIDTH], x, rtol=1e-5, atol=1e-6)):
                raise ValueError(f'Incompatible cached tokens in {path}')
        else:
            with path.open('xb') as stream:
                np.save(stream, x)
            created += 1
    print(f'B00–B51 training tokens: {created} created, {52-created} verified.')


if __name__ == '__main__':
    prepare()
