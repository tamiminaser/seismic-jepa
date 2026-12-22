#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export VECLIB_MAXIMUM_THREADS=1
python wave/blind.py check
python wave/fit.py --check
python wave/evaluate.py --check
python wave/interactions.py
python wave/projection.py
python wave/verify.py
python wave/report.py --check
