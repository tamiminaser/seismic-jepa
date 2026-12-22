# Prospective comparison on F1–F8

21 December 2026. This is an internal decision record. Reference generation predates fitting. The F models are reserved solely for evaluation. All earlier study data count as development. No result on F informs architecture, loss, budget or checkpoint selection.

## Hypothesis

Can a predictor of learned target embeddings improve a solver-free forward operator on unfamiliar geology, peak frequency, source position and mechanism? We test a finite-record latent spectral graph, with a single input Earth model and prescribed source. No observed prefix, simulation, source-specific fit or decoding feedback at inference. Source linearity, orientation, compact frequency modes, distance and possible surface path lengths are inductive biases. Temporal synthesis is a fixed readout of complex amplitudes. This is a whole-record operator, not a causal time marcher.

## Plan

Train on T1–6, D1–3, X01–12, Z1–6, W1, W2, W5, W6. Select by mean relative 3C volume error over fixed sampled blocks on V1, V2, W3 and W4, every 250 of 4,000 AdamW steps. Development seeds 39 and 91 explored channel count, material context and auxiliary weights. Confirmation uses seeds 17, 43 and 83 with identical initialization and block order within each seed. Each step uses 48 blocks of eight locations, with the same signed waveform loss. All arms deploy exactly the same graph. All auxiliary arms use weight 0.35 and the same online encoder, covariance regularization and trainable parameter count. Timing can differ. Compare the following.

- **wave** fits only the signed displacement.
- **direct** adds prediction of the withheld signed 70-sample waveform with a size-matched head.
- **pod** and **random** add prediction of fixed 16-dimensional features.
- **jepa** predicts withheld 16-dimensional target-encoder features. The teacher follows the online encoder by EMA and receives no gradient. The context sees only source and Earth through the forecast graph.

Freeze all weights before measuring F. Score every seed separately, with no ensemble selection. Keep actual failures. For each shot average the three paired relative reductions 100 × (1 − JEPA error / control error), then take the median over eight shots. Primary control is direct. Require at least 5% median paired improvement against direct and waveform-only, positive per-family means and per-seed medians against both, positive overall against both fixed-feature controls and no worse median late and line errors against direct and wave. Report all 256 ordered four-family bootstrap resamples via percentile summaries. Four families allow pilot evidence only. Inspect mechanism and family variation. Phase, timing, interactions, material sensitivity, early leakage and retrospective lens differences are diagnostics. A speed claim requires the same output and comparable accuracy against the reduced solver. A favorable isolated result does not substitute for the primary test.
