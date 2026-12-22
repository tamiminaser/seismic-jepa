#!/bin/sh
# Work in a new, self-contained copy. Never replace the recorded benchmark.
set -eu
cd "$(dirname "$0")/.."
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -c 'import torch, numpy, scipy'
mkdir -p .runs
work=$(mktemp -d "$PWD/.runs/refit.XXXXXX")
echo "Separate training workspace $work"
python - "$work" <<'PY'
import shutil, sys
from pathlib import Path
target=Path(sys.argv[1])
shutil.copytree("engine", target/"engine", ignore=shutil.ignore_patterns(".runs","__pycache__"))
shutil.copy2("predict.py",target)
PY
cd "$work/engine"
mkdir -p .runs/exchange .runs/horizon .runs/multiscale
sh mobile/build.sh
python mobile/bank.py 52
python mobile/pack.py
python mobile/temporal.py 28
python mobile/archive.py
python mobile/freeze.py --record
python exchange/prep.py
python exchange/gather.py --build
python exchange/train.py
python exchange/lock.py --record
python horizon/prepare.py
python horizon/learn.py
python horizon/snapshot.py --record
python multiscale/train_e.py
python multiscale/lock_e.py --record
# No historical accuracy or timing ledger is regenerated or presented as a new one.
cd ..
mkdir -p candidate
for i in 1 2 3 4 5 6 7 8; do
  for seed in 17 43 83; do
    python predict.py --case "R$i" --seed "$seed" --out "candidate/R${i}_${seed}.npz"
  done
done
echo "Score the independent forecasts at $work/candidate using benchmark/evaluate.py in the original checkout."
