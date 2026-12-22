#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
mkdir -p .runs/layers/coarse
if [ "$(uname -s)" = Darwin ]; then
    clang++ -std=c++17 -O3 -ffp-contract=fast -DACCELERATE_NEW_LAPACK -Igeology conventional/solve.cpp -framework Accelerate -o .runs/layers/coarse/solve
else
    c++ -std=c++17 -O3 -fopenmp -Igeology conventional/solve.cpp -lopenblas -o .runs/layers/coarse/solve
fi
