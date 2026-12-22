#!/bin/sh
# Replay summaries and validate deployment without any raw simulations.
set -eu
cd "$(dirname "$0")/.."
export VECLIB_MAXIMUM_THREADS=1
python recurrent/reference.py --check
python recurrent/evaluate.py
python recurrent/check.py
python recurrent/timing.py
