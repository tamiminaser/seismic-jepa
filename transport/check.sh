#!/bin/sh
# From compact committed evidence. No reference simulations or refitting.
set -eu
cd "$(dirname "$0")/.."
export VECLIB_MAXIMUM_THREADS=1
python transport/support.py
python transport/codec.py
python transport/teachers.py
python transport/empirical.py
python transport/bank.py check
python transport/fit.py
python transport/verify.py
python transport/attribution.py
python transport/sensitivity.py
python transport/stats.py
python transport/timing.py
