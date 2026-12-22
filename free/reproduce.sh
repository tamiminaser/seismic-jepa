#!/bin/sh
# Full regeneration in a disposable clone. Overwrites measurements and weights.
set -eu
cd "$(dirname "$0")/.."
export VECLIB_MAXIMUM_THREADS=1
sh transfer/build.sh
if [ "${1:-}" != "--existing" ]; then
    PYTHONPATH=transfer/src python -c 'import simulate; [simulate.run(k,"fine") for k in simulate.ALL]'
    PYTHONPATH=transfer/src python -c 'import depth; depth.generate()'
    python transfer/src/reflector.py
    python wave/blind.py generate
    python transport/bank.py generate
fi
python free/data.py
python free/train.py
python free/evaluate.py --freeze
python free/bank.py generate
python free/bank.py controls
python free/evaluate.py --test
python free/statistics_free.py --write
python free/audit.py --build
python free/timing.py --run
python free/probe.py --build
python free/span.py --build
for seed in 17 43 83; do python free/fixed.py --seed "$seed"; done
python free/fixed.py --freeze
python free/replica.py generate
python free/replica.py controls
python free/replicate.py --build
sh free/check.sh
