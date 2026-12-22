# Reproducing the main paper

[Seismic-JEPA.pdf](../Seismic-JEPA.pdf) · [LaTeX source](../Seismic-JEPA.tex) · [Transfer protocol](../transfer/PROTOCOL.md) · [Run inference](../transfer/CUSTOM.md)

The paper covers the full study through Milestone 1E. It compares the effect of spatial exchange and memory with the effect of learning a prediction target. The [original manuscript](https://github.com/tamiminaser/seismic-jepa/blob/b61e7a08956037aa0b417cd5b1d2f2668ada0689/Seismic-JEPA.pdf) concentrated on independent sitewise prediction. The [experiment archive](https://github.com/tamiminaser/seismic-jepa/tree/b61e7a08956037aa0b417cd5b1d2f2668ada0689) fixes the source measurements for the synthesis.

| Pages | Scientific question | Evidence |
| --- | --- | --- |
| 2–5 | What is JEPA, and when can we reuse a response? | [Restart](../scale/README.md) and [wavelet calibration](../latent/README.md) |
| 6–14 | Can the model forecast unfamiliar 3D VTI geology and sources? | [Transfer study](../transfer/README.md) and the diagnostics below |
| 15 | Does allowing sites to interact solve the transfer problem? | [Block dynamics](../wave/README.md), [rotations](../transport/README.md), [packet graph](../free/README.md) |
| 16–17 | Which source and speed changes affect P and S motion? | [Fixed site](../recurrent/README.md), [deformation tests](../recurrent/arrivals.md), [moving sources](../mobile/README.md) |
| 18–21 | Does a recurrent graph benefit from future embeddings? | [Exchange](../exchange/README.md), [memory](../horizon/README.md), [multiple leads](../multiscale/README.md) |
| 22–25 | How can a whole-record pass hide inaccurate late arrivals? | [Frame norms](../multiscale/results/observations.npz), [jump bounds](../multiscale/results/span.json), [error budget](results/budget.tex) |
| 26–29 | How much does inference cost, and how far can the findings transfer? | [Timing protocol](../multiscale/PROTOCOL.md), [CPU trials](../multiscale/results/timing.json), shot tables and references |

## Rebuild the paper from the saved measurements

Run these commands at the repository root with Python 3.12. The PDF build uses pdfLaTeX from TeX Live, including New TX, Source Sans, TikZ and the packages listed at the top of the [source](../Seismic-JEPA.tex).

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r transfer/requirements.txt
sh transfer/check.sh
python paper/lens.py --check
sh multiscale/check.sh
sh paper/build.sh
```

The three verification commands before the build are optional. The transfer checks replay the stored test designs and scores. The lens check verifies the archived original gathers, paired bounds and predicted differences. The multiscale checks verify model fits, the deployed forecast, the paired comparisons, true-history diagnostics and timing arithmetic. The build checks each X shot's spectrum against its independently recorded energy totals, recomputes the new tables and figures, and typesets the paper twice. It writes `Seismic-JEPA.pdf` at the repository root. The intermediate TeX log is `.runs/paper/pdf/build.log`. No reference solve, refit or site-specific calibration is needed for this replay.

To recompute the diagnostics without TeX, run `python paper/spectrum.py`, `python paper/lens.py` `python paper/analysis.py`, `python paper/synthesis.py` and `python paper/continuation_figures.py` in that order. The scripts regenerate derived files under [results](results/). Values in the JSON and CSV files are generally fractions, while the paper reports errors in percent. The timing tables report seconds and speedup factors.

## How the new analyses are computed

[The synthesis script](synthesis.py) reconstructs volume and line errors over the full and final intervals from per-frame squared norms, then checks every shot mean and model median against the archived ledgers. It covers 108 P forecasts, 216 Q forecasts and 168 R forecasts. These are 492 fits evaluated on shots, including repeated seeds and controls on the same 22 shots. They do not constitute 492 independent geological tests.

For each R forecast, the final 20 of 100 frames contribute a fraction of the total FD squared displacement and a separate fraction of the total squared residual. The script verifies the weighted error identity before aggregation and computes an optimal retrospective gain using the reference. It also summarizes the [archived 1A deformation results](../recurrent/results/modes.json) into [the P/S comparison](results/deformation.tex). The R1 and R2 identifiers in that comparison belong to 1A and refer to different inputs from the [1E R series](../multiscale/CASES.md).

[The continuation figures](continuation_figures.py) use the stored 1E section and receiver arrays, paired statistics and projection diagnostics. R1, seed 17 illustrates the most difficult R shot by mean late 3D error. No gained residual is used in scoring. The known-history jump test uses canonical time. The operational late scores use physical time.

## Heterogeneous evidence by question

| Question | Inputs and code | What to check |
| --- | --- | --- |
| Does changing the learning target help? | [Scores](../transfer/results/scores.csv), [timing trials](../transfer/results/bench.json), [repeats](../transfer/results/replicates.json) | Compare errors on each identical shot before aggregating. Only three shots were timed. |
| Is overall amplitude the main problem? | [Energy archive](../transfer/results/observations.npz), [analysis](analysis.py), [results](results/diagnostics.json) | One optimal nonnegative scalar per test volume still leaves 84.82% median error. It uses the reference and cannot serve as a forecast. |
| Could the decoder ever match the spatial control? | [Spectra](results/spectra.json), [extraction](spectrum.py), [projection curves](results/basis.pdf) | Compare the 16-pair, zero-mean floor with a 2.636% measured error. The cutoff sweep is retrospective and applies to the sampled records. |
| What is lost by cylindrical symmetry? | [Tensor protocol](../transfer/CAPACITY.md), [triplets](../transfer/results/tensor.tex) | The bound pools three orthogonal forces at each of three locations. It differs from a single-shot bound. |
| Can the model see a distant reflector? | [Receiver arrays](results/lens-lines.npz), [replay](lens.py), [metrics](results/lens-response.json), [figure](results/lens-response.pdf) | Compare the change in the two predicted gathers with the change in the references. A zero change prediction gives 100% change error. |
| Does broader training coverage help? | [Depth study](../transfer/DEPTH.md), [expanded training](../transfer/results/depth/study.json), [fresh cases](../transfer/results/depth/fresh.json) | Training set size and depth coverage change together. The fresh cases share a new structural generator. |

## Regenerate the heterogeneous transfer simulations

For a new run, use a separate checkout with at least 10 GB of working space and the [native dependencies](../transfer/README.md). This replaces model weights, timing records, figures and other generated results. Use the same Python environment as above. Preserve the simulation files under `.runs/transfer` between steps.

```sh
sh transfer/reproduce.sh
python paper/spectrum.py --collect
python paper/lens.py --collect
sh paper/build.sh
```

The first command trains the models and regenerates the reference, auxiliary and follow-up shots. The next two read the full 3D volumes and regenerate the paired predictions using frozen weights. Hardware and numerical library changes can alter timing, selected checkpoints and scores. The paper describes the archived run. The build checks its reported Fourier crossings and can stop if those conclusions change. Review narrative values before interpreting any new run.

## Regenerate the recurrent experiments

Each directory documents its own input bank, saved models and validation commands. Start with [1A](../recurrent/README.md) and [1B](../mobile/README.md), then follow [1C](../exchange/README.md), [1D](../horizon/README.md) and [1E](../multiscale/README.md) for a complete refit. The last script alone reuses earlier trained dependencies. Use a disposable checkout for regeneration since it replaces tracked outputs. A replay from saved norms cannot independently recompute the full spatial residuals. That requires the raw simulated volumes. The manuscript describes the archived runs and the added analysis of those runs.

## Companion studies

- [Joint transfer report](../transfer/Transfer-Study.pdf) details the training controls, solvers and test cases.
- [Fixed-site wavelet study](../latent/Latent-Propagation.pdf) compares recurrence with conventional convolution after calibration. Its [instructions](../latent/README.md) cover the 3D viewer and 2D sections.
- [Compressed-restart study](../scale/Compressed-Restart.pdf) tests continuation of a saved state. Its [reproduction guide](../scale/README.md) includes the mesh and domain checks.

The two earlier studies answer narrower questions. Their times and errors cannot be substituted for new-medium, new-source transfer results.
