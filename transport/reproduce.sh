#!/bin/sh
# Requires the transfer and wave simulation banks. Replaces experimental records.
set -eu
cd "$(dirname "$0")/.."
export VECLIB_MAXIMUM_THREADS=1
sh transfer/build.sh
sh wave/build.sh
sh transport/build.sh
python transport/support.py
python transport/codec.py --measure
python transport/teachers.py --train
python transport/empirical.py --train
python transport/probes.py
python transport/fit.py --build
python transport/attribution.py --build
python transport/sensitivity.py --build
python transport/bank.py generate
python transport/bank.py controls
python transport/empirical.py --evaluate
python transport/evaluate.py
python transport/stats.py --write
python transport/verify.py --write
python transport/timing.py --run
sh transport/check.sh
