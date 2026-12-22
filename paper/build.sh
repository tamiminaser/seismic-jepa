#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
python paper/spectrum.py
python paper/lens.py
python paper/analysis.py
python paper/synthesis.py
python paper/continuation_figures.py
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
