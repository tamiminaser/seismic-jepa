#!/bin/sh
# Regenerate all archived data and models in a disposable checkout.
set -eu
cd "$(dirname "$0")/.."
sh transfer/build.sh
python transfer/src/cases3d.py > transfer/results/cases.json
python transfer/src/simulate.py
python transfer/src/tangents.py
python transfer/src/representation.py
python transfer/src/fit_operator.py
python transfer/src/fno.py
PYTHONPATH=transfer/src python -c 'import modal; modal.train(methods=("modal_field","modal_jepa"))'
python transfer/src/modal.py --method modal_ema
python transfer/src/modal.py --method modal_future
python transfer/src/score.py
python transfer/src/capacity.py --extra
python transfer/src/capacity.py
python transfer/src/reflector.py
python transfer/src/replicate.py
python transfer/src/bench.py
python transfer/src/depth.py
python transfer/src/confirm.py
python transfer/src/explorer.py
sh transfer/check.sh
sh transfer/paper.sh
