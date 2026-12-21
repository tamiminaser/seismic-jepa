#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
mkdir -p .runs/latent
if [ $# -eq 0 ]; then set -- reference probe extra portable bench; fi
for bin do
  case "$(uname -s)" in
   Darwin) clang++ -std=c++17 -O3 -ffp-contract=fast -DACCELERATE_NEW_LAPACK -Iscale/src "latent/src/$bin.cpp" -framework Accelerate -o ".runs/latent/$bin" ;;
   *) c++ -std=c++17 -O3 -fopenmp -Iscale/src "latent/src/$bin.cpp" -lopenblas -o ".runs/latent/$bin" ;;
  esac
done
