#!/bin/sh
# Replays the locked benchmark, tests a fresh forecast and checks the training graph.
set -eu
cd "$(dirname "$0")"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python engine/multiscale/lock_e.py
python engine/multiscale/audit_fits.py
python engine/multiscale/gradcheck_e.py
python engine/multiscale/verify_e.py --require-observations
python benchmark/score.py
python method/inventory.py --check
