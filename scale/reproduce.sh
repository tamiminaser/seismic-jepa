#!/usr/bin/env bash
# Run from any directory. All raw solver files stay under .runs/.
set -euo pipefail
cd "$(dirname "$0")/.."
sh scale/build.sh
python3 scale/src/sampling.py
train=(T{1..12})
validation=(V{1..3})
evaluation=(N{1..3} R{1..9})
python3 scale/src/run.py train "${train[@]}"
python3 scale/src/basis.py
python3 scale/src/run.py gram "${train[@]}"
python3 scale/src/fit.py
python3 scale/src/consistency.py
python3 scale/src/run.py ref "${validation[@]}" "${evaluation[@]}"
for id in R1 R4 R7 N2; do
    (cd ".runs/$id" && ../check ../../scale/results/basis.bin)
done
python3 scale/src/run.py learned "${validation[@]}" "${evaluation[@]}"
python3 scale/src/run.py fixed "${evaluation[@]}"
python3 scale/src/run.py zero "${evaluation[@]}"
python3 scale/src/run.py time R1
python3 scale/src/run.py ref R1+
python3 scale/src/patch.py
python3 scale/src/summarize.py
python3 scale/src/domain.py
python3 scale/src/axis_test.py
python3 scale/src/traces.py
python3 scale/src/ablations.py
python3 scale/src/report.py
python3 scale/src/verify.py
python3 scale/src/viewer.py
python3 scale/src/figures.py
if command -v pdflatex >/dev/null; then
    for pass in 1 2; do pdflatex -halt-on-error -interaction=nonstopmode -output-directory=scale scale/Compressed-Restart.tex; done
else
    echo 'Computed tables and figures. Install TeX Live to rebuild the paper PDF.'
fi
