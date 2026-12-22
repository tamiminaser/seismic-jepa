# Earth models and the elastic reference

[All 69 maps](../paper/Geology-Atlas.pdf) · [All 168 inputs](manifest.csv) · [Reflection test](../reflections/README.md)

The experiment uses synthetic 3D geological models. Nominal dimensions are 3.072 × 3.072 × 2.560 km. Coordinates start at zero, increase along the model x and y axes and down with depth. The grids have no geographic registration. The last sampled nodes are (3,040, 3,040, 2,528) m. The material array uses depth, y, x order.

## How to read a case ID

The base ID selects the original model with vertical transverse isotropy (VTI). An `i` suffix changes all three anisotropy parameters to zero and preserves the interfaces, vertical speeds, density and source. This gives layered isotropic rock. `X05-lensi`, for example, adds a buried salt lens to the isotropic X05 twin.

| Base IDs | Original generator | Purpose |
| --- | --- | --- |
| T1–12, D1–3, Z1–6 | [Basin](earth.py) with three source depth changes, [carbonate, unconformities and intrusions](blind.py) | 21 primary fit records on 18 VTI grids |
| V1–3 | [Basin](earth.py) | Set ridge strength using the VTI members |
| N1–3, B1–9 | [Basin and repeated shots on salt, faulted and folded grids](earth.py) | 12 test shots on six maps |
| X01–12 | [Rift, salt canopy and thrust wedge](cases3d.py) | 12 test shots |
| W1–6, Y1–3 | [Karst, caldera and clinoforms](karst.py), [channels](channel.py) | Nine test shots |
| F1–8 | [Folds, valleys, bedded evaporites and collapse pipes](bank.py) | Eight test shots |
| G1–8 | [Fans, boudins, slumps and tablemounts](replica.py) | Eight test shots |
| X01, X05, X09 with `-lens`, `-aux1`, `-aux2` | [Mask or two additional force directions](roster.py) | Nine targeted interventions |
| P1, P2 | [Move the top of a limestone layer](../reflections/design.py) | Isolate a PP return |

The authoritative partition is `roster.role`. The three B structures were the original basin generator's R1–R9 with three shots apiece. They retain the original spatial grids and sources. D cases reuse T grids. Force interventions reuse X grids. The atlas draws the first source through each distinct map and names additional shots. The manifest explicitly lists every shot. Isotropic counterparts of fit cases are marked `paired` and are excluded from transfer scores.

## From a rock label to material properties

`q.ids[z,y,x]` selects a row of `q.table` with columns `Vp0, Vs0, density, epsilon, delta, gamma`. Units are m/s, m/s, kg/m³ and three dimensionless numbers. Some formations vary across realizations. For the exact values and source in a particular case use the generator.

```python
from geology import roster
import numpy as np

q = roster.shot("X05")
print(q.xyz_m, q.hz, q.f, q.M)
for j in np.unique(q.ids):
    print(roster.earth.ROCK[j][0], q.table[j])
impedance = q.table[q.ids, 0] * q.table[q.ids, 2]
```

`python -m geology.audit` verifies the frozen inputs, stiffness stability, active material contrasts, angular speed bounds, sampling and split identities. Each map digest is SHA-256 over the C-order byte labels. The input digest in the manifest additionally covers the material table, source coordinates, frequency, force and tensor as little-endian float64 arrays. The reference cache uses a separate digest over the serialized solver input files.

## Discretization and scope

[The C++ benchmark](fd.cpp) uses the [staggered displacement operator](fd.hpp) with spatially varying stiffness inside the divergence, harmonic shear averaging, a traction-free surface, material extension and outgoing lateral and bottom boundaries. Reflections can occur at internal impedance changes and at the surface. Outgoing faces approximate an open medium, and may have residual reflection. The active run uses the outgoing closure, with no additional sponge or PML.

The [manifest](manifest.csv) gives the Ricker peak for each shot. Peaks span 1.36–2.13 Hz in the primary training set and 1.31–2.19 Hz in the test set. We chose low frequencies to reduce FD cost. At 2 Hz a 2,750 m/s P wave has a wavelength of 1,375 m, so returns from nearby contacts can overlap even when the grid resolves that wave. The factor 2.78 below defines a numerical design frequency. The spectrum has no sharp cutoff. A broader survey band calls for [new resolution tests](../RESEARCH.md#testing-bandwidth-and-training-scale).

The 32 m grid uses 2.5 ms steps. A scan of 9,001 directions in the symmetry quadrant gives the slowest and fastest phase velocities for every active table. Screening requires at least six samples per wavelength at 2.78 times the Ricker peak and a conservative Courant ratio below one. A sampling screen cannot replace a convergence experiment. Oblique boundaries, stair-stepped contacts and truncated sources near the surface remain approximations.

The force and tensor control the vector and first spatial moments of a 72 m Gaussian, truncated near 500 m. Source time is measured relative to the Ricker peak. The reference evolves all three displacements through heterogeneous stiffness. Compressional and shear motion, conversions and multiple scattering are permitted. Only selected PP returns have been explicitly checked here. The viewer uses displacement in shared project amplitude units. Field-scale absolute amplitudes, anelastic attenuation, tilted anisotropy, topography and site-specific calibration are outside the experiment.
