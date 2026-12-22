# Reproducing the main paper

[Seismic-JEPA.pdf](../Seismic-JEPA.pdf) · [LaTeX source](../Seismic-JEPA.tex) · [Transfer protocol](../transfer/PROTOCOL.md) · [Run inference](../transfer/CUSTOM.md)

The central question is whether a learned prediction target improves generalization to new 3D elastic media and sources. The original held-out comparison uses six training shots, two validation shots and twelve tests across three synthetic geological families. The source-depth extension, three fresh tests, amplitude analysis and buried-lens response are additional diagnostics. Section 13 describes a proposed experiment. No result in this archive uses the proposed interacting latent model.

## Rebuild the paper from the saved measurements

Run these commands at the repository root with Python 3.12. The PDF build uses pdfLaTeX from TeX Live, including New TX, Source Sans, TikZ and the packages listed at the top of the [source](../Seismic-JEPA.tex).

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r transfer/requirements.txt
sh transfer/check.sh
python paper/lens.py --check
sh paper/build.sh
```

The transfer checks replay the stored test designs and scores. The lens check verifies the archived original gathers, paired bounds and predicted differences. The build checks each shot's spectrum against its independently recorded energy totals, recomputes the new tables and figures, and typesets the paper twice. It writes `Seismic-JEPA.pdf` at the repository root. The intermediate TeX log is `.runs/paper/pdf/build.log`. No reference solve, refit or site-specific calibration is needed for this replay.

To recompute the diagnostics without TeX, run `python paper/spectrum.py`, `python paper/lens.py` and `python paper/analysis.py` in that order. The scripts regenerate derived files under [results](results/). Values in the JSON and CSV files are generally fractions, while the paper reports errors in percent. The timing tables report seconds and speedup factors.

## Evidence by question

| Question | Inputs and code | What to check |
| --- | --- | --- |
| Does changing the learning target help? | [Scores](../transfer/results/scores.csv), [timing trials](../transfer/results/bench.json), [repeats](../transfer/results/replicates.json) | Compare errors on each identical shot before aggregating. Only three shots were timed. |
| Is overall amplitude the main problem? | [Energy archive](../transfer/results/observations.npz), [analysis](analysis.py), [results](results/diagnostics.json) | One optimal nonnegative scalar per test volume still leaves 84.82% median error. It uses the reference and cannot serve as a forecast. |
| Could the decoder ever match the spatial control? | [Spectra](results/spectra.json), [extraction](spectrum.py), [projection curves](results/basis.pdf) | Compare the 16-pair, zero-mean floor with a 2.636% measured error. The cutoff sweep is retrospective and applies to the sampled records. |
| What is lost by cylindrical symmetry? | [Tensor protocol](../transfer/CAPACITY.md), [triplets](../transfer/results/tensor.tex) | The bound pools three orthogonal forces at each of three locations. It differs from a single-shot bound. |
| Can the model see a distant reflector? | [Receiver arrays](results/lens-lines.npz), [replay](lens.py), [metrics](results/lens-response.json), [figure](results/lens-response.pdf) | Compare the change in the two predicted gathers with the change in the references. A zero change prediction gives 100% change error. |
| Does broader training coverage help? | [Depth study](../transfer/DEPTH.md), [expanded training](../transfer/results/depth/study.json), [fresh cases](../transfer/results/depth/fresh.json) | Training set size and depth coverage change together. The fresh cases share a new structural generator. |

## Regenerate the underlying simulations

For a new run, use a separate checkout with at least 10 GB of working space and the [native dependencies](../transfer/README.md). This replaces model weights, timing records, figures and other generated results. Use the same Python environment as above. Preserve the simulation files under `.runs/transfer` between steps.

```sh
sh transfer/reproduce.sh
python paper/spectrum.py --collect
python paper/lens.py --collect
sh paper/build.sh
```

The first command trains the models and regenerates the reference, auxiliary and follow-up shots. The next two read the full 3D volumes and regenerate the paired predictions using frozen weights. Hardware and numerical library changes can alter timing, selected checkpoints and scores. The paper describes the archived run. The build checks its reported Fourier crossings and can stop if those conclusions change. Review narrative values before interpreting any new run.

## Companion studies

- [Joint transfer report](../transfer/Transfer-Study.pdf) details the training controls, solvers and test cases.
- [Fixed-site wavelet study](../latent/Latent-Propagation.pdf) compares recurrence with conventional convolution after calibration. Its [instructions](../latent/README.md) cover the 3D viewer and 2D sections.
- [Compressed-restart study](../scale/Compressed-Restart.pdf) tests continuation of a saved state. Its [reproduction guide](../scale/README.md) includes the mesh and domain checks.

The two earlier studies answer narrower questions. Their times and errors cannot be substituted for new-medium, new-source transfer results.
