#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
mkdir -p .runs/wave
if [ "$(uname -s)" = Darwin ];then
  clang++ -std=c++17 -O3 -ffp-contract=fast wave/network.cpp -o .runs/wave/network
else
  c++ -std=c++17 -O3 -fopenmp wave/network.cpp -o .runs/wave/network
fi
if [ "$(uname -s)" = Darwin ];then
  clang++ -std=c++17 -O3 -DACCELERATE_NEW_LAPACK -dynamiclib wave/mix.cpp -framework Accelerate -o .runs/wave/mix.so
else
  c++ -std=c++17 -O3 -shared -fPIC wave/mix.cpp -lopenblas -o .runs/wave/mix.so
fi
