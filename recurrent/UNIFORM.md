# Homogeneous finite-difference comparator

The main finite-difference field comes from [the transfer driver](../transfer/src/run.cpp). The [specialized driver](homogeneous.cpp) uses the same 32 m interior mesh, 2.5 ms steps, padded domain, source injection, surface closure and outgoing layers. It rejects multiple rock indices. Constant material properties let the inner loops reuse scalar coefficients and skip multiplication by a unit damping factor. Outgoing layers overwrite the outer three active rows on each absorbing face, so the second pass skips those unused accelerations. Both interior loops vectorized at width four on the Apple silicon test build.

The benchmark includes the original material and boundary setup, 1,120 updates and sampling into memory. It excludes reading the force file, allocation of the output buffers, finite-value checks and writing the output. It measures this CPU implementation only.

Run from the repository root after generating the H1 reference.

```sh
sh recurrent/build_uniform.sh
(cd .runs/recurrent/H1 && ../uniform fine uniform)
python - <<'PY'
import numpy as np
from pathlib import Path
folder = Path(".runs/recurrent/H1")
for key in ("vol", "line"):
    ref = np.fromfile(folder / ("fine." + key), "<f4").astype(float)
    pred = np.fromfile(folder / ("uniform." + key), "<f4").astype(float)
    relative = np.linalg.norm(pred-ref) / np.linalg.norm(ref)
    print(key, relative)
    assert relative < 1e-4
PY
```

For a repeated timing use `../uniform fine -` inside that same case directory. The dash disables file output and preserves the full in-memory readout. Each invocation prints elapsed seconds. Avoid competing workloads when recording speed.

## Optional refinement

The same executable accepts `refined` on a prepared 16 m grid. This mode halves both spacing and time step, preserves the physical source Gaussian and output coordinates, and takes 2,240 steps. The absorbing region follows the same scale-dependent indices as the reference. To run the H1 check after generating the 32 m data, use

```sh
PYTHONPATH=recurrent python -c "import reference as ref; ref.AUX=ref.WORK/'uniform'; ref.auxiliary('refined')"
```

This is a joint spatial and temporal refinement check. One comparison alone does not establish an asymptotic order of convergence.
