#!/bin/sh
# Use a disposable checkout. This replaces 1E artifacts.
set -eu
cd "$(dirname "$0")/.."
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sh mobile/build.sh
python mobile/bank.py 52
python horizon/prepare.py
python multiscale/references.py
python multiscale/record_fd.py --build
python multiscale/prior.py --build
python multiscale/train_e.py
python multiscale/lock_e.py --record
python multiscale/score_e.py --build
python multiscale/diagnose_e.py --build
python multiscale/span.py --build
python multiscale/stress_e.py --build
python multiscale/timing.py --build
python multiscale/viewer.py
sh multiscale/check.sh
python multiscale/report.py
