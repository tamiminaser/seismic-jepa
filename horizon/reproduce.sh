#!/bin/sh
# Run only in a disposable clone. Replaces the 1D models, results and viewer.
set -eu
cd "$(dirname "$0")/.."
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sh mobile/build.sh
python mobile/bank.py 52
python horizon/prepare.py
python horizon/references.py
python horizon/record_fd.py --build
python horizon/learn.py
python horizon/snapshot.py --record
python horizon/replay1c.py --build
python horizon/score_long.py --build
python horizon/stress.py --build
python horizon/diagnose_long.py --build
python horizon/timing.py --build
sh horizon/check.sh
python horizon/report.py
python horizon/viewer.py
