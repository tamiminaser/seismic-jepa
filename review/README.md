# What the JEPA literature changes for seismic modeling

[Read the 12-page review](JEPA-Seismic-Review.pdf) · [Browse the 33 source records](sources.tsv) · [Check spatial reach](reach.py) · [Earlier experiment](../wave/README.md)

**21 December 2026.** The central question is whether predicting latent wavefield features helps a model propagate a new source through an unfamiliar Earth. A credible answer requires a common forecast architecture capable of carrying the waves under study. The proposed experiments below have not been run.

## The most important correction

In the [reviewed model](../wave/tokens.py), one layer gathers the 26 immediate neighbors in parallel. The 64 m sampled field is grouped two sites per axis. Consequently a new signal in one token can affect states at most 128 m away along any axis per 40 ms update, or 3.2 km/s. Corners increase diagonal reach. The local history adds no longer edges. The compiled [mixer](../wave/mix.cpp) follows the same rule.

In the six Z media, 56.8–66.7% of material cells have vertical P speeds above that limit, and 66.8–87.2% do horizontally. This is a spatial dependency check. It cannot establish how much forecast error the restriction caused. Source tails, interfaces, mode conversion and the distribution of energy matter. The [message-passing study by Tesán et al.](https://doi.org/10.1016/j.cma.2025.118476) and [PIC²O-Sim](https://arxiv.org/abs/2406.17810) explain why to test this before choosing a representation loss.

## First decisions to make from evidence

1. **Control spatial reach.** Compare one, two and three sequential exchanges per 40 ms. Use shared weights and a matched-compute control with extra local operations. A second exchange extends axis reach to 6.4 km/s only if it consumes updated neighbors. Use compact perturbations and directional wave packets to measure when information actually arrives.
2. **Check the decoder.** The [existing bound](../wave/results/tokens/projection.json) rules out a competitive disjoint linear ten-feature readout even with ideal coefficients. Test overlapping synthesis and report the new reconstruction error before training dynamics. Include the memory and runtime of all history and skip channels.
3. **Separate architecture and supervision.** Follow the [PDE-JEPA ablations](https://arxiv.org/pdf/2609.34715#page=8). Cross the JEPA objective on/off with trajectory alignment on/off, always retaining a signed waveform loss. For fixed geology, keep the state transition, forcing and readout linear in wave amplitude. Refit a fresh predictor to each frozen encoder as a diagnostic. Give controls the same auxiliary fields and training budget.
4. **Use a sealed test.** Keep all existing cases for development and choose untouched geology families. Include distinct and joint shifts of location, mechanism, frequency and structure. No target-medium simulations, early wavefield inputs or per-shot calibration enter inference. Reference simulations are for evaluation only on the test set.

For each shot, compare relative full-volume error using the paired reduction `100 × (1 − E_JEPA / E_control)`. The [original criterion](../wave/PROTOCOL.md) starts at a 5% median reduction, consistent family gains and no worse late or receiver medians. Add a confidence interval resampling independent Earth models with their sources kept together. Separate representation, training-data and speed claims. For N shots in one medium, report `(training + N_earth × setup + N_earth × N × shot_cost) / (N_earth × N)` over the stated number of independent media, where shot cost includes source handling and output. Report inference timings separately as well.

## Reproduce the checks

Use the [existing Python environment](../wave/README.md) from the repository root. The first command needs only NumPy. The second also needs ReportLab and regenerates the reviewed PDF.

```sh
python review/reach.py
python review/build.py
```

The review covers project commit [9f77838](https://github.com/tamiminaser/seismic-jepa/tree/9f778389ae142ea52dc606e9e87650409d045703). The audit reads [input generators](../wave/blind.py), checks the graph and block grouping, and computes speeds from occupied VTI materials. It assumes the current single sequential gather and output sampling. Recheck these assumptions before applying it to a different architecture. No waveform archive is needed.

## Coverage and limitations

This was a targeted search of journal, conference, arXiv and author materials, including full-text searches and title variants. Search families included JEPA and joint embedding with seismology, seismic modeling, acoustic scattering, wave equations and physical simulators, and separate searches for neural operators and reduced-order models. The index contains selected records, not a census. It distinguishes a conference listing, studies read through their abstracts, a dataset and a withdrawn manuscript. The latter is excluded from evidence of performance. Paper-level results are the original authors’ measurements. The local audit is the only new numerical calculation.
