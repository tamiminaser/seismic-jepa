# Joint transfer cases

The question is whether one set of learned parameters can operate on an unfamiliar material map with a different elastic source. The input generator [cases3d.py](src/cases3d.py) has no dependency on any simulation output. From the repository root, `python3 transfer/src/cases3d.py` validates all 20 input specifications and prints a JSON manifest. All geometry, rock-table changes and source orientations are deterministic.

## Development and evaluation

The six training cases T1–T6 and two validation cases V1 and V2 reuse the synthetic basin geometry, rock constants and shot definitions from [the earlier experiment](../scale/src/earth.py). The training forces span the three coordinate axes and include an isotropic radial source. Peak frequencies are 1.6 and 1.8 Hz.

A separate formula generates the twelve evaluation structures. Each family has four variants with different strike, structural offset, geometry and material properties. They use the same nominal rock classes as the earlier basin, with different elastic properties. Every test model differs from its closest development model at 53.20–61.13% of material grid sites by lithology ID. This distance ignores within-class property changes.

| Cases | Structure | Main contrasts |
| --- | --- | --- |
| X01–X04 | Extensional rift | Two normal faults, differential subsidence, a cross fault and shallow sand |
| X05–X08 | Salt canopy | A laterally extended sheet, offset salt feeder and sediment drape |
| X09–X12 | Imbricate wedge | Inclined fault surfaces, regional dip, undulating beds and shallow sand |

Each family contains two rotated vector forces, two double couples and one shot at each held-out frequency. No source position repeats. Coordinates are meters from the low-X, low-Y corner of the physical domain with positive depth downward.

| Case | X | Y | Depth | Mechanism | Peak Hz |
| --- | ---: | ---: | ---: | --- | ---: |
| X01 | 736 | 1248 | 384 | Rotated force | 1.40 |
| X02 | 1888 | 2144 | 928 | Double couple | 1.95 |
| X03 | 1536 | 1184 | 1280 | Rotated force | 2.10 |
| X04 | 2112 | 704 | 704 | Double couple | 1.50 |
| X05 | 1920 | 800 | 576 | Rotated force | 1.95 |
| X06 | 1120 | 2240 | 1376 | Double couple | 1.40 |
| X07 | 864 | 1696 | 960 | Rotated force | 1.50 |
| X08 | 1728 | 1376 | 448 | Double couple | 2.10 |
| X09 | 1600 | 1952 | 1472 | Rotated force | 1.50 |
| X10 | 2240 | 1568 | 352 | Double couple | 1.40 |
| X11 | 960 | 832 | 480 | Rotated force | 1.95 |
| X12 | 1280 | 1664 | 1024 | Double couple | 2.10 |

All four distribution changes occur together. A difference between two cases cannot be attributed to any one change. These synthetic cases test transfer under a fixed grid, a fixed physical domain, a common VTI symmetry axis and related ranges of rock properties. They provide no field-data validation. The peak frequencies extrapolate in both directions but the wavelet spectra overlap. A rotated force lies in the span of the training axes, whereas a double couple adds a shear moment absent in training.

## Source specification

The spatial source is proportional to `(f + M r / σ) exp(−|r|²/(2σ²))` with σ = 72 m. Here r is the displacement from the source center to the staggered position of the corresponding component. The temporal signature is a Ricker pulse. The JSON manifest contains f and M. A vector force uses unit f and zero M. The radial mechanism uses zero f and identity M. For a double couple, two orthogonal unit directions u and v give `M = (u vᵀ + v uᵀ)/√2`, with zero f. The audit checks symmetry and eigenvalues −1/√2, 0, 1/√2. These define a smoothed source shape in simulation units. Equal vector and matrix norms do not imply equal radiated energies.

`prepare(key, folder)` writes a C-order uint8 lithology map of shape (80,96,96) ordered Z, Y, X. The header of `case.txt` gives refinement factor, source indices, frequency and a placeholder z for compatibility with the base solver. The following ten rows contain vertical P and S velocities, density, epsilon, delta and gamma. **The actual mechanism is stored in `force.txt`** as f followed by the nine row-major entries of M. Running the original unmodified solver from these headers would ignore the mechanism file.

## Material checks

The test generator perturbs vertical P and S speeds by up to 2.4% and 3.3%, density by 3.5%, and the nonzero Thomsen parameters by up to 24% relative to the nominal rock table. It clips vertical S speed from below at 1280 m/s and preserves isotropic salt. These perturbations are controlled stress tests, without site-specific calibration.

For every table, positive strain energy is checked along with the three Christoffel phase speeds at 9,001 directions in the VTI quadrant, following [the earlier screen](../scale/src/sampling.py). Across the test tables the sampled phase speeds span 1280–5324.66 m/s. At 32 m spacing and a 2.5 ms reference step, the smallest number of grid intervals per wavelength at 2.78 times the Ricker peak is 6.85. The largest reference interior Courant indicator, `vmax × dt / dx × √3 × 7/6`, is 0.841. These are homogeneous-interior screens. They cannot guarantee accuracy at discontinuities, numerical boundaries or on a reduced mesh.
