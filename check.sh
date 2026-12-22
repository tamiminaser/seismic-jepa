#!/bin/sh
# Portable checks of the published benchmark. No FD simulation or GPU required.
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -m geology.audit
python -m unittest benchmark.test_model
python -m benchmark.score
python -m benchmark.contrast
python -m benchmark.anisotropy
python -m benchmark.diagnose
python -m benchmark.host
python -m benchmark.verify
python controls/test_compare.py
python controls/compare.py
python controls/shared.py
python controls/mixed/test_mixed.py
python controls/mixed/replay.py --crosscheck
python conventional/compare.py --check
python reflections/analyze.py --check
python reflections/states.py
python reflections/mute.py --weights
python reflections/repeat.py
python explorer/check.py
