# Exploratory source-depth intervention

The primary test exposed large errors at several deep sources. We formulated this follow-up **after inspecting the twelve test shots**. It reuses them to diagnose a failure mode. The [primary scores](results/scores.csv) and all primary checkpoints remain unchanged.

The original six training sources span 256–480 m. We add three force simulations on training geologies, changing only source depth within each parent case.

| Added shot | Parent | Force axis | Peak (Hz) | Old depth (m) | New depth (m) |
| --- | --- | --- | ---: | ---: | ---: |
| D1 | T1 | Z | 1.6 | 320 | 768 |
| D2 | T2 | X | 1.8 | 384 | 1,184 |
| D3 | T4 | Y | 1.8 | 480 | 1,440 |

We refit the [oscillator predictor](MODAL.md) using field supervision, the EMA target or the direct-future target. All three runs use predictor seed 753, 2,400 updates and the original V1–V2 selection rule. The two teacher encoders keep their original seed-29 weights. The new shots enter only the downstream training set. The three new reference solves are offline training costs. They require no information from any test shot.

## Interpretation

The [supplemental results](results/depth/study.json) contain full and late volume and receiver errors. Individual scores are in `run.<method>.test.<shot>`. The `comparison` section groups shots into all twelve, eight deeper than the original maximum and four within the training depth range. Errors are fractions. The signed paired percentages use the median across shots of 100 × (1 − new error / original error). In the EMA comparisons, the denominator is the expanded field or direct-future control. Positive values favor the numerator model.

Extra shots increase the number of trajectories, broaden depth coverage and change how often individual force examples are sampled. Those effects cannot be separated here. The same test cases informed this intervention. The separate Y cases below provide a small additional test on fresh geology and shots. The matched EMA comparison addresses the training objective separately.

## Reproduction

From the repository root, with the original reference bank and teachers available, run the following.

```sh
python transfer/src/depth.py
python transfer/src/depth.py --check
```

The first command regenerates D1–D3 and replaces the supplemental archive. To split the computation, use `--generate-only` followed by `--fit-only`. The check reads the archived checkpoints, teacher hash and primary scores. It verifies case identities, checkpoint selection, weight fingerprints, medians, paired reductions and win counts without repeating training or simulations.

For inference on a [custom input](CUSTOM.md), choose an unused output path.

```sh
python transfer/src/depth.py --input shot.npz --method modal_ema --out forecast.npz
```

For a named case, replace `--input shot.npz` with `--case X01`. All three methods use only the supplied shot and the supplemental weights for inference.
## Additional evaluation on untouched channel structures

Before generating any supplemental reference response, fix three new meandering-channel models, unique rock tables and three source locations deeper than the original 480 m training maximum. Y1 and Y3 use oblique forces. Y2 uses a trace-free double couple near a buried salt inclusion. Peak frequencies of 1.45, 1.90 and 2.05 Hz are disjoint from all twenty primary cases. All three use a common new geological generator. They are additional checks on extrapolation and cannot establish broad statistical coverage.

Every case is predicted by the original tuned FD, fitted field and EMA spatial models, temporal FNO, and all three matched oscillator variants trained on six and nine shots. The ten forecasts are written to temporary storage before running the direct numerical reference. There is no additional optimization. Compare the EMA model trained on nine shots with its original counterpart and both nine-shot controls. Include the spatial models to show the remaining gap.

Run `python transfer/src/confirm.py` after the expanded training. `python transfer/src/confirm.py --check` verifies the archived [individual outcomes](results/depth/fresh.json) against the energy and trace arrays without running simulations.
