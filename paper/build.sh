#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m benchmark.score
python -m benchmark.verify
python -m benchmark.diagnose
python -m benchmark.contrast
python -m benchmark.anisotropy
python -m benchmark.host
python conventional/compare.py --check
python controls/compare.py
python controls/shared.py
python controls/mixed/replay.py --crosscheck
python reflections/analyze.py --check
python reflections/states.py
python reflections/figure.py
python -m paper.tables
python -m paper.figures
python -m paper.atlas
dest=.runs/paper/pdf
mkdir -p "$dest"
for pass in 1 2; do
  pdflatex -interaction=nonstopmode -halt-on-error -output-directory="$dest" Seismic-JEPA.tex > "$dest/build.log" || {
    tail -35 "$dest/build.log"
    exit 1
  }
done
if grep -E '(Overfull |undefined references|Citation .* undefined|Reference .* undefined|multiply defined)' "$dest/build.log"; then
    echo "Check paper layout and cross references in $dest/build.log."
    exit 1
fi
grep -E 'Output written|Warning' "$dest/build.log" || :
cp "$dest/Seismic-JEPA.pdf" .
