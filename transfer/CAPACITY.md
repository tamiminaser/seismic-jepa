# Which signals can the modal decoder represent?

A perfect optimizer can still miss part of an elastic response if the decoder omits its temporal frequencies or tensor components. [capacity.py](src/capacity.py) measures the smallest possible error under those two restrictions, then measures how far the learned predictions lie from that optimum. The arithmetic uses the observed discrete wavefield at all 89,856 output sites. These are retrospective diagnostics. No reference tensor, projection or auxiliary observation is an input to the model.

## One shot at a time

For each of the twelve evaluation shots, compute the real Fourier transform of the 70 displacement samples at each site and component. The [oscillators](MODAL.md) span bins 1 through 16 of the 2.8 s record. Shifting the time origin rotates the sine and cosine pair at each frequency and leaves its span unchanged. Let $Q$ retain these bins and their complex conjugates. The least possible relative error for an arbitrary prediction in that temporal span is

$$
b_t = \frac{\|(I-Q)y\|_2}{\|y\|_2}.
$$

This applies to both vector forces and double couples. Combining translated forces to simulate a moment preserves the temporal span. The excluded mean and higher bins are properties of a **finite sampled record**. They can include energy caused by cutting the record while waves are still arriving.

## Why three force directions?

At a fixed source position, frequency and geology, linear wave propagation maps a force vector to a displacement vector at every site and time. One force only observes one combination of the columns of this map. For X01, X05 and X09, the original direction and two additional orthogonal unit forces span all three columns. This requires six extra reference solves in total. The model makes predictions for the same directions with frozen weights and no calibration.

Write the three force vectors as **rows** of $F$ and the three observed responses as **columns** of $Y$. The local radial, transverse and depth axes form the rows of $R$. Recover the local response tensor by

$$
G = R (Y F) R^\mathsf{T}, \qquad F F^\mathsf{T}=I .
$$

This tensor includes the spatially smoothed source, the prescribed Ricker pulse and the numerical boundary treatment. It is a discrete response to this source signature. The rotation and change of force basis preserve the summed squared energy.

Layered media with cylindrical symmetry have a classical five-component response to a single force, as described by [Heimann et al. (2019), Table 1](https://doi.org/10.5194/se-10-1921-2019). The neural model retains the same pattern while allowing amplitudes to depend on the sampled geology. In radial, transverse and depth order its tensor has the form

$$
\begin{pmatrix}
G_{RR} & 0 & G_{RZ} \\
0 & G_{TT} & 0 \\
G_{ZR} & 0 & G_{ZZ}
\end{pmatrix}.
$$

The orthogonal projection $P$ zeros the other four components. Directly above or below the source the model also sets the two cross terms to zero and equates the horizontal diagonal entries. The least-squares projection replaces those entries by their mean. Lateral heterogeneity can produce excluded components even with a vertical axis of symmetry at every material point. Numerical grid effects and boundaries may contribute as well.

## Separating the two restrictions

The angular projection acts independently of time, hence $PQ=QP$. The six energy cells in the archive separate allowed and forbidden tensor components across three bands. The jointly representable energy is the allowed row at bins 1–16. With $E=\|G\|_F^2$ summed over time, sites and tensor entries, the joint floor is

$$
b = \sqrt{1-\frac{\|PQG\|_F^2}{E}} .
$$

This expression counts energy excluded for both reasons only once. For a prediction $\widehat G$ within the joint subspace,

$$
\underbrace{\frac{\|\widehat G-G\|_F^2}{E}}_{\text{pooled error squared}}
= b^2 +
\underbrace{\frac{\|PQ(\widehat G-G)\|_F^2}{E}}_{\text{in-subspace excess squared}} .
$$

The code measures the two errors independently. It checks the identity up to floating-point error and verifies that predicted energy outside the joint subspace is negligible. The excess quantifies mismatch in channels and frequencies that the decoder permits. It also includes limitations of the inputs, finite network capacity and training data. Its size alone cannot identify the cause.

The joint bound is exact for the larger class of arbitrary band-limited tensors with the specified channel pattern. The learned network can face further constraints. The pooled error uses the sum of squared residuals divided by the sum of reference energies, then takes a square root. For a force-linear predictor this ratio of energies also equals the ratio of expected energies under a uniformly random unit force, since $\mathbb E[ff^\mathsf T]=I/3$. At least one of the three directions must have relative error at least as high as the joint floor. The floor cannot identify which direction, bound a particular individual shot, or be applied to a double couple built from different source positions.

## Reproduction and archive

From the repository root in the study environment, the first command needs only NumPy. It constructs signals at an oblique site and a site on the axis, with exact reference energies, a known phase shift, two different force bases, DC, Nyquist and bins on either side of the upper cutoff. The final command also runs this synthetic check.

```sh
python transfer/src/capacity.py --synthetic
# After generating the usual evaluation volumes, run six auxiliary solves.
python transfer/src/capacity.py --extra
# With those volumes and the two frozen modal checkpoints, compute diagnostics.
python transfer/src/capacity.py
# Check the archived diagnostics and original-shot scores without solving.
python transfer/src/capacity.py --check
```

In [capacity.json](results/capacity.json), replace `X01` below by the relevant case key. The last three rows exist only for the three triplets.

| Key | Content |
| --- | --- |
| `X01` | Original shot energy in DC, bins 1–16 and bins 17–35 |
| `X01_joint` | Two rows with the same three bands, allowed then forbidden |
| `X01_energy` | Reference energies for the original vector and two additional directions, in order |
| `X01_modal_field`, `X01_modal_ema` | Measured triplet errors and numerical checks |

The last entries store dimensionless relative norms in `pooled` and `excess`, squared residuals per direction in `error_energy`, the squared norm of the projected residual in `excess_energy`, and the fraction of prediction energy outside the joint subspace in `leakage_fraction`. Multiply the norms by 100 to report percentages. The archive check also matches the original direction against the separately recorded evaluation error.
