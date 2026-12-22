#!/bin/sh
# Verify compact evidence without any simulation bank.
set -eu
cd "$(dirname "$0")/.."
export VECLIB_MAXIMUM_THREADS=1
python free/bank.py check
python free/replica.py check
python free/evaluate.py
python free/statistics_free.py
python free/fixed.py
python free/replicate.py
python free/audit.py
python free/timing.py
python free/probe.py
python free/span.py
python free/smoke.py
python free/isolated.py
