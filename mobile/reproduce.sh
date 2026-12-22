#!/bin/sh
# In a disposable checkout. Replaces tracked model files and measured results.
set -eu
cd "$(dirname "$0")/.."
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sh recurrent/build_uniform.sh
sh mobile/build.sh
python mobile/reference.py
python mobile/reference.py --check
python mobile/bank.py 52
python mobile/pack.py
python mobile/temporal.py 28
python mobile/archive.py
python mobile/freeze.py --record
python mobile/check.py
python mobile/baseline.py --build
python mobile/evaluate.py --build
python mobile/timing.py --build
python mobile/diagnose.py --build
python mobile/refine.py --build
sh mobile/check.sh
python mobile/report.py
