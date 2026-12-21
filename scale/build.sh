#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p ../.runs
for name in model patch check domain; do
    target="$name"
    if [ "$name" = model ]; then target=runner; fi
    case "$(uname -s)" in
      Darwin) clang++ -std=c++17 -O3 -ffp-contract=fast -DACCELERATE_NEW_LAPACK "src/$name.cpp" -framework Accelerate -o "../.runs/$target" ;;
      *) c++ -std=c++17 -O3 -fopenmp "src/$name.cpp" -lopenblas -o "../.runs/$target" ;;
    esac
done
