#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
mkdir -p .runs/transport
if [ "$(uname -s)" = Darwin ]; then
  clang++ -O3 -ffp-contract=fast -std=c++17 transport/circuit.cpp -o .runs/transport/circuit
else
  c++ -std=c++17 -O3 -fopenmp transport/circuit.cpp -o .runs/transport/circuit
fi
