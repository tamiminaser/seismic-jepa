#!/bin/sh
# Run only in a disposable clone. Replaces the 1C weights and summaries.
set -eu
cd "$(dirname "$0")/.."
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sh mobile/build.sh
python mobile/bank.py 52
python exchange/references.py
python exchange/references.py --check
python exchange/prep.py
python exchange/gather.py --build
python exchange/train.py
python exchange/stability.py
python exchange/lock.py --record
python exchange/previous.py --build
python exchange/evaluate.py --build
python exchange/diagnose.py --build
python exchange/timing.py --build
sh exchange/check.sh
python exchange/report.py
