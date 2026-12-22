#!/bin/sh
# Replay the published statistics without raw wavefields or native executables.
set -eu
cd "$(dirname "$0")/.."
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python mobile/freeze.py
python mobile/check.py
python mobile/baseline.py
python mobile/evaluate.py
python mobile/timing.py
python mobile/diagnose.py
python mobile/refine.py
python mobile/standalone.py
