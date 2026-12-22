#!/bin/sh
# After the transfer bank has been built. Replaces weights and results.
set -eu
cd "$(dirname "$0")/.."
export VECLIB_MAXIMUM_THREADS=1
sh wave/build.sh
python wave/teacher.py
python wave/probe.py
python wave/fit.py --build
python wave/tokens.py --encode --train
python wave/blind.py generate
python wave/blind.py controls
python wave/evaluate.py --graph --token
python wave/refine.py --fit --run
python wave/interactions.py --run
python wave/projection.py --collect
python wave/report.py
python wave/verify.py --smoke --record
python wave/evaluate.py --bench
sh wave/check.sh
