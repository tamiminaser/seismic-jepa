# A temporal Fourier neural operator for the reduced solution

The comparator asks whether a neural operator can remove the remaining error **after** an independently runnable reduced elastic solve. Each new shot needs its own coarse prediction. The network never sees a fine-grid observation from that shot. Its inputs are the entire coarse displacement record, the material model and source coordinates. It predicts three-component volume corrections only. The separate 96-station vertical receiver line has its own sampling and is outside this network's target.

## Operator

The [network](src/fno.py) adapts the spectral convolution of [Li et al., Fourier Neural Operator for Parametric Partial Differential Equations](https://arxiv.org/abs/2010.08895). The coarse solver provides long-range spatial propagation. The learned operator is global in **time** and local in space. This choice makes the comparator practical on a CPU and allows all 89,856 spatial samples to share weights.

For a site on the 64 m output lattice, collect the center and six axial neighbor traces. At the edges, repeat the nearest boundary trace. Each trace has 70 samples of all three components. Divide the central trace and its unscaled first and second spatial differences by the common RMS of this seven-site patch, floored at 1e−12. A bias-free linear map lifts the resulting 21 channels to width 16.

Each of two blocks applies the update

$$
h_{l+1}(t)=h_l(t)+\sigma\big[g_l(m)+b_l(t)\big]\odot
\tanh\bigg(W_lh_l(t)+\mathcal F^{-1}\big(R_l(k)\,\mathcal F h_l(k)\big)(t)\bigg).
$$

The gate uses the logistic function. Its input adds a learned temporal bias to the output of a two-layer material network with a 48-unit hidden layer and SiLU activation. The 22 conditioning values include the source direction and distance, a near-source indicator, depth and boundary distances, six local VTI properties, and six shear-speed contrasts sampled 32 m away. A source site's mechanism and wavelet arrive through the base prediction.

The real Fourier transform pads the 70-sample history with 20 zeros. We keep bins 0–17 with one learned complex 16 × 16 matrix per bin. The highest retained frequency is about 4.72 Hz. Higher frequencies still have a pointwise path. We implement the truncated transforms by real matrix multiplication and check them against PyTorch FFTs. The final bias-free readout maps back to three channels, rescales by 0.025 times the patch RMS and adds the correction to the base solution. This construction preserves polarity reversal, zero-input behavior and overall gain above the numerical floor. It does not enforce superposition of independent sources.

This model has access to the complete **predicted** coarse shot, including later times. It is a noncausal postprocessor. The comparison should include the cost of generating the coarse shot, material features and network output. Its results do not establish a ranking against all spatial FNOs, source-to-field architectures or larger training regimes. The two Fourier blocks and learned time biases target this specific output interval and cadence.

## Training and validation

Only T1–T6 supply training traces. Every update draws a uniform shot, then 128 sites with replacement. Site sampling mixes a uniform distribution and a distribution proportional to the fine trace's energy in equal parts. Weighting each squared error by the inverse sampling probability and inverse shot energy yields an unbiased estimate of the full-record squared relative error, apart from the common training multiplier 1 / 0.025². One random horizontal permutation and sign reflection per batch transforms the neighbor stencil, displacement components, material contrasts and source direction consistently.

Training uses PyTorch 2.8.0 on two CPU threads, seed 1307, 3,200 AdamW updates, weight decay 0.005, unit gradient-norm clipping and a cosine schedule from 0.0025 to 0.0001. The readout starts at zero. Selection minimizes the equal-shot validation objective over 4,096 fixed sampled traces per validation shot (V1 and V2, sampling seed 1719). We compare trained checkpoints at updates 25, 50, 100 and every 200 updates. Step 0 records the uncorrected base separately. The [validation log](results/fno-validation.json) also reports exact full-volume validation errors for the chosen weights. All held-out cases stay outside fitting and checkpoint selection.

The 24,240-parameter model reached its best sampled validation score at step 2,400. Full-record checks then used every output point on each validation shot.

| Validation shot | Base volume error | Corrected volume error |
| --- | ---: | ---: |
| V1 | 1.9810% | 1.9587% |
| V2 | 2.2878% | 2.1530% |

Both errors are relative L2 norms pooled over space, time and vector components. Since checkpoint selection used traces from these same shots, these figures measure development performance. The validation log's timings were recorded during concurrent jobs and should not be used to rank throughput.

The saved [weights](results/fno.pt) can be checked without any simulation. Run these commands from the repository root with the study environment active.

```sh
python transfer/src/fno.py --check
```

To refit, first generate the training and validation base and fine volumes through the study's simulation workflow, then run the following commands. This replaces the checkpoint and validation log.

```sh
python transfer/src/fno.py --seed 1307 --steps 3200
python transfer/src/fno.py --check
```
