#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python benchmark/score.py
python method/inventory.py --check
python paper/figures.py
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
