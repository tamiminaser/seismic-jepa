# Milestone 1D · Decision record

This internal plan predates scoring the new forecasts on the Q series. FD generation and an independent replay of the old models began earlier. The old scores were withheld from model selection. This is an internal holdout, without external preregistration. The old P series is now development data. We checked memory widths, lags, regularization and training horizon on P1, P4 and P6. We adjusted the online projection update after a development fit left the teacher nearly stationary.

## Objective and test population

* Test eight new homogeneous isotropic force shots defined in [CASES.md](CASES.md). The sites are distinct under all eight horizontal symmetries. No Q data enter learning, source calibration or state initialization.
* Use the 52 B-series runs only, with 80 snapshots through canonical +2.40 s, and the fixed basis and directional encoders of 1C. Initialize all methods from the same solver-free DMDc prefix to canonical +1.60 s. Score the whole signed three-component volume and vertical receiver line without shifting, fitting amplitudes or restarting. Use the archived half-precision coefficients loaded into single precision. Use seeds 17, 43 and 83 and the last training iterate.
* Primary endpoint is 3D relative L2 over physical (2.40, 3.20] s. For accurate continuation require at most 3% volume and at most 3% receiver-line error for each shot. Retain 3%, 5%, 3% bounds for volume through +2.00 s, late volume (0.80, 2.00] s and vertical line through +2.00 s. Also report full-record error, (2.00, 3.20], (2.60, 3.20] and the worst four-frame interval in the tail. Do not substitute whole-record error for tail accuracy.
* Report median over shots after averaging within each shot across the three fits. For gains compute 1 minus candidate error divided by control error per shot, then take the median. Require at least 5% paired median improvement and seven wins out of eight on the primary endpoint against direct and fixed POD alternatives and both matched controls with the auxiliary teacher frozen or absent before claiming a JEPA-specific benefit. Compare with the previous milestone on the same Q inputs. Report bootstrap intervals by resampling shots together with all their seeds. The examples are designed and the intervals are descriptive.

## Locked models

Use the same 224-dimensional local coefficients and the same six regional transition types. Keep the existing upstream training fixed. All new models share the new ridge fit, synthetic perturbation procedure and speed modulation. The long state includes four lags with 96, 96, 80 and 64 leading components at 80, 160, 240 and 320 ms. This spans 12 sample intervals by the block convention, compared to four in 1C. Free training trajectories have 10 to 15 updates ending at +2.40 s. Use three passes through the training shots in batches of four. The auxiliary projection has 96 directions. Use 20% EMA, projected update length 0.065, loss coefficients 0.4 for future features and 0.3 for the kinetic proxy.

| Model | Messages inherited from 1C | History | Uninterrupted training | Auxiliary embedding | Regional kinetic term |
| --- | --- | --- | --- | --- | --- |
| jepa | JEPA | long | yes | moving | yes |
| frozen | JEPA | long | yes | fixed target | yes |
| state | JEPA | long | yes | none | yes |
| direct | direct | long | yes | none | yes |
| fixed | fixed POD | long | yes | none | yes |
| noenergy | JEPA | long | yes | moving | no |
| short | JEPA | short | yes | moving | yes |
| plain | JEPA | long | yes | none | no |
| onestep | JEPA | long | no | none | no |

Use plain versus onestep to isolate the effect of uninterrupted training, jepa versus short for memory, jepa versus noenergy and state versus plain for regional motion-energy matching, and jepa versus frozen for target updates. The fixed and direct branches remove JEPA from both the old messages and the new training. The projected teacher and student heads are discarded after fitting. No physics solver or true reference input is used during a prediction.

## Diagnostics and timing

Compute the displacement norm ratio, unaligned shape mismatch, relative error in the integrated squared time increments and a small-lag receiver correlation diagnostic. Kinetic proxies omit strain and flux. Damping outgoing motion is expected. Record perturbation growth without renormalizing predictions. Use three warm measurements per shot for JEPA and direct plus a separate fresh 100-frame homogeneous CPU FD timing. Include new shot conditioning, latent history construction, graph rollout, volume and line readout. Exclude file writes, model loading and training. Report a speed ratio at the achieved accuracy.
