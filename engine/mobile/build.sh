#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
mkdir -p .runs/mobile
if [ "$(uname -s)" = Darwin ];then
  clang++ -std=c++17 -O3 -ffp-contract=fast -DACCELERATE_NEW_LAPACK -Iscale/src mobile/training.cpp -framework Accelerate -o .runs/mobile/bankfd
else
  c++ -std=c++17 -O3 -fopenmp -Iscale/src mobile/training.cpp -lopenblas -o .runs/mobile/bankfd
fi
