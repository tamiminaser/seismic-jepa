#!/bin/sh
# Disposable checkout only. Regenerates and overwrites the study products.
set -eu
cd "$(dirname "$0")/.."
export VECLIB_MAXIMUM_THREADS=1
sh transfer/build.sh
sh recurrent/build_uniform.sh
if [ "${1:-}" != "--existing" ]; then
    python recurrent/reference.py
    python recurrent/reference.py --extend --half-dt
    PYTHONPATH=recurrent python -c "import reference as ref; ref.AUX=ref.WORK/'uniform'; ref.auxiliary('refined')"
fi
python recurrent/reference.py --archive
python recurrent/basis.py
python recurrent/fit.py --dim 24 --steps 600
python recurrent/fit.py --dim 30 --steps 1800
for seed in 43 83; do
    for arm in jepa direct; do
        python recurrent/fit.py --dim 30 --steps 1800 --arm "$arm" --seed "$seed"
    done
done
python recurrent/validate.py
if [ -e recurrent/results/frozen.json ]; then
    mv recurrent/results/frozen.json .runs/recurrent/previous-manifest.json
fi
python recurrent/evaluate.py --freeze
python recurrent/evaluate.py --build
python recurrent/diagnose.py
python recurrent/diagnose.py --sensitivity
python recurrent/check.py --build
python recurrent/timing.py --run
sh recurrent/check.sh
python recurrent/report.py
