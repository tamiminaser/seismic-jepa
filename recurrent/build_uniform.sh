#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
mkdir -p .runs/recurrent
if [ "$(uname -s)" = Darwin ];then
  clang++ -std=c++17 -O3 -ffp-contract=fast -DACCELERATE_NEW_LAPACK -Iscale/src recurrent/homogeneous.cpp -framework Accelerate -o .runs/recurrent/uniform
else
  c++ -std=c++17 -O3 -fopenmp -Iscale/src recurrent/homogeneous.cpp -lopenblas -o .runs/recurrent/uniform
fi
