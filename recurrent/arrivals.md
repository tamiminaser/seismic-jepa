# Compressional and shear diagnostics

In a homogeneous isotropic solid, direct compressional (P) motion changes volume, while shear (S) motion rotates material elements. We compare the divergence and the three signed components of the curl of the predicted displacement against the same quantities measured on the finite-difference (FD) output. These are local indicators of deformation. They are sensitive to spatial phase errors and to grid-scale noise. They do not measure the displacement of a separately reconstructed P or S wave.

[The evaluator](arrivals.py) runs after forecasting and does not feed the learned model. It uses the saved three-component volumes at 40 ms intervals on the 64 m output grid. The primary displacement errors still include every output sample.

## Sampling and scores

At each time sample we apply the centered derivative with weights (1, −8, 0, 8, −1) divided by 12 times the grid spacing at offsets −2 through +2. We evaluate this derivative on 2,700 interior sites. The x and y coordinates each run from 192 through 2,880 m in 192 m steps. The depths run from 192 through 2,304 m in the same steps. The derivative uses the four surrounding 64 m samples along each axis.

In the table below, the prefix is either `p_` for divergence or `s_` for vector curl. The L2 norms and inner products pool sites, times and all components of each mode. The errors are fractions. A prediction of zero gives unit relative error.

| Key after prefix | Definition |
| --- | --- |
| `error` | L2 norm of forecast minus FD divided by the FD norm across all 70 frames on the interior lattice |
| `direct_error` | Same relative error within the nominal direct-arrival windows |
| `direct_gain` | Forecast norm divided by FD norm in those windows |
| `direct_sites` | Count of eligible spatial sites |
| `cosine` | Signed cosine similarity in those windows with no time shift |
| `lag_ms` | Single shift of the forecast samples that maximizes the pooled cosine, positive for a late forecast |
| `peak_cosine` | Cosine after that common shift, used only to interpret the lag |

Each direct-arrival window is centered on source distance divided by the specified P or S speed, with a half-width of 0.4 divided by the Ricker peak frequency. We select sites 512–1,920 m from the source and at least 384 m below the surface. Windows must fit in the record with room for four extra frames at either end. We keep the FD sample set fixed and evaluate the predicted signal at integer lags from −160 to +160 ms. Equal scores favor the smallest absolute lag. A zero forecast has no identifiable lag and returns zero cosine and zero lag by convention. All error and gain metrics use unshifted samples.

A lag of zero means that the best pooled shift on this 40 ms grid is zero. The signal can still have timing errors within one sample or opposite errors at separate sites. Direct-arrival windows can include reflections and conversions from the free surface. The derivative approximation, finite source width and interpolation of staggered FD components also limit separation of the two modes. These checks compare waveforms against the sampled FD reference. They do not establish grid convergence or independent continuum accuracy.

## Verify the diagnostic

After generating training shot T1, run the following from the repository root.

```sh
python recurrent/arrivals.py
```

The self-test verifies the derivative signs and axis order on a polynomial vector field. It checks zero error against T1 itself, a polarity and amplitude change, and zero prediction. It then doubles the T1 amplitude, delays the wavefield by one sample and verifies recovery of +40 ms with unit peak cosine for both modes.
