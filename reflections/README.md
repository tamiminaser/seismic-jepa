# Can the model reproduce a buried reflection?

Holding the source fixed, move the top of a limestone bed down 640 m. The geometry, source and material properties between the source and the receiver remain exactly the same. A reflected wave can distinguish the shots. This diagnostic asks whether a learned model can reproduce the signed change.

[Study design](design.py) · [Differential waveforms](returns.pdf) · [All measurements](metrics.csv) · [Finite aperture](aperture.csv)

This controlled test asks what the fitted model retained at a 2.15 Hz Ricker peak. The primary fit used 21 shots on 18 other grids. The experiment does not isolate the effects of bandwidth or training size on the lost return. See the [scope of the study](../README.md).

## Four three-layer simulations

The 3D grid contains 96 × 96 × 80 physical nodes with 32 m spacing. The top is traction free. Outgoing boundaries beyond the sides and base approximate an open medium. The source is a downward vertical force at (1,536, 1,536, 448) m with Gaussian spatial width 72 m and a 2.15 Hz Ricker pulse. Positive vertical displacement points downward.

| Rock | P1 depth, m | P2 depth, m | Vertical P, m/s | Vertical S, m/s | Density, kg/m³ | ε, δ, γ for VTI |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Marine shale | 0–1,456 | 0–2,096 | 2,750 | 1,410 | 2,290 | 0.18, 0.07, 0.16 |
| Limestone | 1,456–2,288 | 2,096–2,288 | 4,370 | 2,410 | 2,650 | 0.04, 0.02, 0.03 |
| Lower shale | 2,288–2,560 | 2,288–2,560 | 3,650 | 1,940 | 2,490 | 0.16, 0.06, 0.14 |

P1 and P2 use vertical transverse isotropy (VTI). P1i and P2i set all Thomsen parameters to zero without changing the rock geometry, vertical speeds, source or density. Interface depths use midpoints between adjacent material nodes. The quoted bottom is the nominal domain length. Moving the limestone top also changes its thickness, so later differential arrivals can include both contacts and multiples.

## What comparison tests internal reflections?

For each medium define $\Delta u_z(t)=u_{z,\mathrm{P1}}(t)-u_{z,\mathrm{P2}}(t)$, using the corresponding pair of synthetics. The common direct arrival and surface returns that never interact with the changed material cancel in an exact linear calculation. Reflected energy from below the sensor and changes in converted waves can remain. A single point trace need not resemble an isolated plane P wave.

For a horizontal interface at depth $h$, the expected vertical PP time relative to the force peak is

$$t_{PP}=(2h-z_s-z_r)/V_{P0}.$$

At the center probe, 832 m deep, the shallow and deep limestone tops predict 0.59345 s and 1.05891 s. The corresponding times at the center of the receiver line, 160 m deep, are 0.83782 s and 1.30327 s. The shallow events lead the deeper ones by 0.46545 s. Use a fixed gate centered on the shallower return with half width 120 ms at depth and 100 ms on the receiver line. The point comparison uses all original samples inside these gates, without gain or time adjustment.

$$E_\Delta=100\,\frac{\|\Delta u_\mathrm{model}-\Delta u_\mathrm{FD}\|_2}{\|\Delta u_\mathrm{FD}\|_2}.$$

The paired difference tests sensitivity to the buried change. Predicting the same motion for both members yields exactly 100% error. A model can do worse by responding with the wrong phase or amplitude. The upper receiver is close to the free surface, so the reflected pulse and its free-surface return can overlap. These measurements concern the response in a selected window. They do not separate every mode.

## A failed peak test and a second physical check

Our initial check took the signed largest-magnitude difference inside each point window. We expected a negative peak near the vertical PP time. **None of the eight depth samples per medium passed this test within 40 ms.** An extremum can be at the edge of a short gate. At 832 m the difference peaks positive at 0.48 s in both media and then changes sign. We retain all point-window results.

We added a separate exploratory check on the horizontal plane mean of the 48 × 48 vertical samples at each depth. A full horizontal integral selects zero horizontal wavenumber. The finite plane is an approximation. For the resulting vertical mode, the 1D displacement Green function integrates a body force in time. For a Ricker pulse with $b=\pi f_0$,

$$\int_{-\infty}^{t}(1-2b^2s^2)\exp(-b^2s^2)\,ds=t\exp(-b^2t^2).$$

This idealized displacement changes sign at the arrival center. The vertical displacement reflection coefficient at normal incidence follows from continuity of displacement and normal traction. With $Z_j=\rho_j V_{P0,j}$ it is

$$R_u=(Z_1-Z_2)/(Z_1+Z_2)=-0.295503.$$

The sign refers to a fixed downward coordinate. A positive incident crossing becomes a falling crossing in the reflected displacement. Both media have the same vertical P impedances. At oblique angles their responses can differ.

We look for a unique falling zero crossing inside ±80 ms of the kinematic time, interpolating linearly between adjacent samples. From 640 to 1,088 m at 64 m intervals, all eight FD plane means in each medium have a crossing. Maximum discrepancies are 1.59 ms in VTI and 0.99 ms in the isotropic companion. These are interpolated differences on a **40 ms sample grid**. They do not establish millisecond timing resolution. Depths along one wavefront are strongly correlated.

At 960 m the expected reflected center is 0.54691 s. The direct center is 0.18618 s. Their difference is 0.36073 s, close to nine sampled intervals. We compare four samples of the P1 direct plane mean $d$ (0.12, 0.16, 0.20, 0.24 s) with the differential plane mean $y$ at 0.48, 0.52, 0.56 and 0.60 s. The signed coefficient $d^\top y/(d^\top d)$ uses the same FD incident motion for every model. It measures amplitude projected onto that waveform. It never rescales the forecast. Report the raw differential error separately, since a coefficient alone cannot resolve a phase error.

| FD check at 960 m | VTI | Isotropic |
| --- | ---: | ---: |
| Interpolated falling crossing | 0.54730 s | 0.54678 s |
| Effective coefficient, 48 × 48 | −0.29373 | −0.30150 |
| Effective coefficient, central 36 × 36 | −0.24848 | −0.25993 |
| Full aperture discrepancy $100\lVert y-R_ud\rVert_2/\lVert y\rVert_2$ | 4.25% | 7.26% |

The measured sign, slope of arrival time with depth and amplitude support a buried PP return in the reference. The aperture sensitivity, rounded delay, finite source width, surface effects and finite-difference discretization limit the interpretation. This check does not validate every reflection, multiple, conversion or shallow receiver trace in complex geology.

## What the learned models recovered

**The recurrent JEPA model missed nearly the entire buried response.** At 832 m its differential trace had only 0.97–2.77% of the FD norm across both media and three seeds. The figure uses seed 17. The table below averages individual scores over seeds 17, 43 and 83 without averaging predictions.

| Medium and model | 832 m point error | 160 m receiver error | 960 m plane error | 960 m projected coefficient |
| --- | ---: | ---: | ---: | ---: |
| VTI, JEPA | 101.28% | 100.00% | 99.60% | −0.00099 |
| VTI, direct | 106.34% | 99.99% | 100.77% | +0.00055 |
| Isotropic, JEPA | 100.76% | 100.00% | 99.54% | −0.00131 |
| Isotropic, direct | 95.12% | 98.89% | 103.37% | −0.02334 |

[Per-seed scores](seeds.csv) pair the same trained weights across the two interface depths. The projections use the FD incident trace solely for offline assessment. These are two material settings for one experimental geometry. They cannot establish behavior on arbitrary reflectors. The [additional packet controls](metrics.csv) provide a separate seed 17 check. At 832 m their JEPA errors were 127.59% in VTI and 188.21% in isotropic rock.

## Why communication matters

The graph covers 10 depth layers of spatial blocks. Each block spans eight 32 m rock nodes per dimension. The contact shift starts at depth index 46, below every rock sample in the upper five block layers. Direct and surface-image source paths to those 720 blocks use identical rock inputs for P1 and P2. An edge contrast can change in the fifth block layer, but it multiplies a message. With every message zero, each block update depends only on the same local rock, forcing and histories for both shots.

Starting at rest, equality follows by induction for all sampled times. Decoding is block-local, including the line readout. Thus muted messages and the separately refit isolated model produce identical upper responses for both shots. Those controls must have 100% paired error on a nonzero FD signal. A nonzero paired response in the graph is evidence of spatial information transfer. Its amplitude, timing and phase still require a physical test.

## Reproduction

Python and NumPy suffice to recompute the scores from the [stored traces](traces.npz) and verify the static inputs. From the repository root run

```sh
python reflections/analyze.py --check
python reflections/mute.py --weights
python reflections/repeat.py
```

The first command checks recorded measurements. The second verifies the zero-response property with saved model weights. The third reruns all 24 recurrent JEPA and direct forecasts for both pairs and compares their measurements to the per-seed file. Last-bit differences may arise from BLAS implementations, especially in near-zero responses.

Fresh FD calculations on the four layered cases use the same executable as the broader benchmark.

```sh
sh geology/build.sh
python geology/simulate.py P1 P2 P1i P2i
python reflections/analyze.py --fd-only
```

Run the learned models and regenerate the stored evidence with the following commands. The packet command uses the broader study's raw FD bank and requires the [packet control environment](../controls/README.md). The extraction writes new results, so use a separate checkout when comparing across hosts.

```sh
python run_study.py --cases P1 P2 P1i P2i
python controls/compare.py --run
python reflections/analyze.py --extract --packets
python reflections/repeat.py --write
python reflections/figure.py
```

The figure requires ReportLab. See [extraction and scoring](analyze.py) for file formats. The original volume order is time, depth, y, x, component. The center at 832 m uses indices 12, 24, 24 and 2. Receiver index 48 is the center of the 96-station line. The stored traces use keys such as `P1_fd_832`, `P2i_jepa_mean960` and `P1_packet-direct_160`. The packet models provide two spatial probes only. Blank metrics indicate an unavailable plane, an ambiguous crossing or a zero prediction with undefined phase. The early peak ratio compares maximum absolute differential motion through $t_{PP}-0.30$ s with the peak in the FD gate. It can include a band-limited precursor.

## Does the latent basis itself erase this reflection?

[Horizon code](states.py) · [Signed local histories](histories.npz) · [All per-fit results](histories.csv)

We repeated the 832 m gate comparison at fixed leads. For each target time independently, supply the last two exact projected FD states at a prescribed lead and let the recurrence run freely for that many steps. The six output times in the gate are 0.48 through 0.68 s in increments of 40 ms. The zero-step row only decodes the true projected field. The free case starts from rest without a reference history. All finite-lead rows are diagnostics using information that would be unavailable in deployment.

| Lead | VTI JEPA error | VTI norm / FD | Isotropic JEPA error | Isotropic norm / FD |
| --- | ---: | ---: | ---: | ---: |
| Projection | 0.74% | 100.57% | 0.83% | 100.28% |
| 40 ms | 47.11% | 92.38% | 36.33% | 111.26% |
| 80 ms | 88.60% | 71.37% | 66.17% | 94.93% |
| 160 ms | 112.99% | 27.98% | 98.71% | 43.29% |
| 320 ms | 101.04% | 1.18% | 101.88% | 3.04% |
| Free | 101.28% | 1.84% | 100.76% | 1.68% |

Values average three independently measured errors or norm ratios. Projection retains this particular difference. Model updates rapidly change its phase and suppress it. An error falling back toward 100% can indicate a vanishing response when an earlier prediction was anticorrelated. Direct training also has substantial errors. A single buried contrast cannot establish a universal prediction horizon.

Run `python reflections/states.py` to replay the numbers, or `python reflections/states.py --extract` with the four full FD volumes present to regenerate the histories.
