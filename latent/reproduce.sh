#!/bin/bash
# Execute from a fresh checkout, one instance at a time. See latent/README.md.
set -euo pipefail
cd "$(dirname "$0")/.."
sh latent/build.sh
python3 latent/src/cases.py T1 T2 V{1..3} N{1..3} R{1..9}
python3 latent/src/probes.py
(cd .runs/latent/R1 && ../extra)
python3 latent/src/portable.py
python3 latent/src/study.py
python3 latent/src/spatial_paper.py
python3 latent/src/diagnostics.py
(cd .runs/latent/R1 && ../bench | tee bench.log && ../probe)
python3 latent/src/timing.py
python3 latent/src/verify.py
python3 latent/src/portable.py --check
python3 latent/src/diagnostics.py --check
python3 latent/src/spatial_paper.py --check
python3 latent/src/viewer.py
python3 latent/src/spatial_viewer.py
python3 latent/src/paper.py
