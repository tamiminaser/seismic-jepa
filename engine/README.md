# Recurrent propagator

Run [predict.py](../predict.py) from the project root. The [method](../method/architecture.md) describes what each array represents. The [reproduction guide](../REPRODUCE.md) distinguishes forecasting, evaluation and refitting.

| Role | Implementation |
| --- | --- |
| Input validation and prediction | [Command line](multiscale/forecast.py) and [model loader](multiscale/paths_e.py) |
| Prescribed-force response | [Global time basis](mobile/temporal.py), [interpolation](mobile/kernel.py) and [spatial readout](mobile/decoder.py) |
| Latent communication | [Graph](exchange/graph.py), [local states and recurrence](horizon/dynamics.py), [receiver readout](exchange/gather.py) |
| Representation training | [Messages](exchange/train.py), [trajectory learning](horizon/trajectory.py), [future projections](multiscale/jumps.py), [final fit](multiscale/train_e.py) |
| Physical reference and test inputs | [R roster](multiscale/CASES.md), [FD driver](multiscale/references.py) and [reference verification](multiscale/record_fd.py) |
| Results | [Saved model and evidence files](multiscale/results) and [fixed analysis](../benchmark/README.md) |

The subdirectories preserve the original relative imports and checksums. Files named `PROTOCOL.md` and upstream lock records are immutable evidence of decisions made before evaluation. Their historical labels identify dependencies. Only the R comparison in the current benchmark is used in the article. [Older studies](../archive/README.md) have separate input designs and outputs.

Run `sh check.sh` at the project root to verify the saved fits. [Refitting](refit.sh) uses a private working copy, leaving the original checkpoints and observations in place. Keep new experiments separate from the frozen model.
