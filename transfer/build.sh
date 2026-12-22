#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
mkdir -p .runs/transfer
for file in run;do
  if [ "$(uname -s)" = Darwin ];then
    clang++ -std=c++17 -O3 -ffp-contract=fast -DACCELERATE_NEW_LAPACK -Iscale/src -Ilatent/src transfer/src/$file.cpp -framework Accelerate -o .runs/transfer/$file
  else
    c++ -std=c++17 -O3 -fopenmp -Iscale/src -Ilatent/src transfer/src/$file.cpp -lopenblas -o .runs/transfer/$file
  fi
done
