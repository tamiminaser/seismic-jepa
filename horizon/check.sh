#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python horizon/replay1c.py
python horizon/score_long.py
python horizon/verify_long.py --require-observations
python horizon/gradcheck.py
python horizon/stress.py
python horizon/diagnose_long.py
python horizon/timing.py
