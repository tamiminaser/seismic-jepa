#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
python transfer/src/sections.py
python transfer/src/paper.py
python transfer/src/depth_plot.py
mkdir -p .runs/transfer/pdf
cd transfer
dest=../.runs/transfer/pdf
for i in 1 2; do
  pdflatex -interaction=nonstopmode -halt-on-error -output-directory="$dest" Transfer-Study.tex > "$dest/build.log" || {
    tail -30 "$dest/build.log"
    exit 1
  }
done
grep -E 'Overfull|undefined|Output written|Warning' "$dest/build.log" || :
cp "$dest/Transfer-Study.pdf" .
