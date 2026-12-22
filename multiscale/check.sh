#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python multiscale/prior.py
python multiscale/score_e.py
python multiscale/audit_fits.py
python multiscale/gradcheck_e.py
python multiscale/verify_e.py --require-observations
python multiscale/diagnose_e.py
python multiscale/span.py
python multiscale/timing.py
python multiscale/stress_e.py
if command -v node >/dev/null && node -e 'process.exit(Number(process.versions.node.split(".")[0])>=18 ? 0 : 1)'; then
  node multiscale/test_viewer.cjs
fi
