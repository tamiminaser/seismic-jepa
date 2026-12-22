#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python exchange/previous.py
python exchange/evaluate.py
python exchange/diagnose.py
python exchange/verify.py
python exchange/timing.py
