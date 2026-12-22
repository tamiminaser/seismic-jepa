#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
mkdir -p .runs/layers
if [ "$(uname -s)" = Darwin ];then
 clang++ -std=c++17 -O3 -ffp-contract=fast -DACCELERATE_NEW_LAPACK geology/fd.cpp -framework Accelerate -o .runs/layers/fd
else
 c++ -std=c++17 -O3 -fopenmp geology/fd.cpp -lopenblas -o .runs/layers/fd
fi
