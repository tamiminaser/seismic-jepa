#!/bin/sh
# Verify the saved experiments without generating reference waveforms.
set -eu
cd "$(dirname "$0")/.."
PYTHONPATH=transfer/src python - <<'PY'
import json, numpy as np
from cases3d import OUT, audit
actual=list(audit())
saved=json.loads((OUT/'cases.json').read_text())
assert len(saved)==len(actual)==20
for a,b in zip(actual,saved):
    assert a.keys()==b.keys()
    for k,v in a.items():
        if isinstance(v,str) or v is None: assert v==b[k]
        else: np.testing.assert_allclose(v,b[k],rtol=1e-9,atol=1e-10)
print('All 20 materials, source geometries and numerical screens verified.')
PY
python transfer/src/verify.py
for model in fit_operator modal fno score capacity reflector bench depth confirm;do
    python transfer/src/$model.py --check
done
