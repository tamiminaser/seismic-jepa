# What would count as a JEPA contribution?

A predictor can be fast because it advances fewer variables, because it uses a cheaper stencil, or because a previous solve already encoded the answer. A separate question is whether learning to predict representations improves the accuracy attainable at a fixed computational cost. These questions call for different controls.

## Closest precedents

This is a focused review through 21 December 2026. The papers below use different media, observables, hardware and training budgets. Their reported speedups cannot be compared directly.

| Precedent | What it establishes | Implication for this comparison |
| --- | --- | --- |
| [Gao et al., JCP, 2015](https://doi.org/10.1016/j.jcp.2015.03.068) and [Fichtner & Hanasoge, GJI, 2017](https://doi.org/10.1093/gji/ggx016) | Local multiscale bases reduce anisotropic elastic systems. Discrete wave upscaling derives effective low-wavenumber equations. | Test the same reduction with no learning. Account for constructing a medium-dependent operator. |
| [Peherstorfer & Willcox, CMAME, 2016](https://doi.org/10.1016/j.cma.2016.03.025) | Operator inference identifies reduced dynamics from projected trajectories. | A regression on fixed projected states has a classical interpretation. Include an operator fit in the same coordinates. |
| [Rekoske, May & Gabriel, GJI, 2025](https://doi.org/10.1093/gji/ggaf049) | A reduced model approximates three-component surface Green functions in a regional Earth model. | Changing the source inside a characterized region tests a different task from changing the subsurface. |
| [Lehmann, Gatti & Clouteau, JCP, 2025](https://doi.org/10.1016/j.jcp.2025.113813) | MIFNO conditions a Fourier neural operator on heterogeneous 3D structure and sources of varying positions and orientations. Its outputs are surface ground motions. | Source and material conditioning already have strong precedent. Score the volume and the receiver line separately. A small spectral baseline cannot establish superiority over a fully trained MIFNO. |
| [Wu, Maruyama & Leskovec, NeurIPS, 2022](https://arxiv.org/abs/2206.07681), Eq. 6 | LE-PDE evolves a latent state and matches multistep predictions to future encodings alongside reconstruction and physical losses. | Latent rollout and latent consistency predate the present application. Isolate the contribution of the learned target. |
| [Assran et al., CVPR, 2023](https://arxiv.org/abs/2301.08243) | I-JEPA predicts representations of withheld image regions from visible context. | Specify both branches, what information is withheld, how targets are updated and how collapse is detected. |

Recent preprints narrow the gap further. [Tan et al., PDE-JEPA](https://arxiv.org/abs/2609.34715) combine masked latent pretraining, trajectory alignment and a parameter-conditioned predictor for PDEs. [Liu et al., Semigroup-JEPA](https://arxiv.org/abs/2609.10464) study conditioning and autoregressive latent consistency in visual physical systems. [Zou et al., RENO](https://arxiv.org/abs/2602.11631) enforce source–receiver reciprocity in a seismic neural operator. These precedents motivate testing the interaction of the training objective with elastic propagation, under simultaneous shifts in medium, forcing geometry and bandwidth.

## An attribution check

Suppose the decoder is a fixed matrix $D$ with orthonormal columns. Let $u$ be the future field, $D^T u$ its target embedding and $z$ the predicted state. Orthogonal projection gives

$$
\|Dz-u\|_2^2 = \|z-D^Tu\|_2^2 + \|(I-DD^T)u\|_2^2.
$$

The final term is constant in the predictor parameters. Under identical sample weighting, replacing one loss by the other gives the same gradients. A fixed whitening transform can instead change the metric. A control with the induced weighting can distinguish that effect from representation learning. This identity requires a fixed matched orthogonal pair. It need not hold for a learned target branch, distinct normalization or partial observations.

## Evidence needed for a stronger claim

1. Hold out complete Earth models before extracting training windows. Report single shifts and their intersection. A new combination of basis forces tests superposition if the operator is linear in its forcing.
2. Start from rest with material properties and a specified force. Account separately for any site-specific training, assembly, propagation, readout and storage. A withheld simulation may score the prediction but must never initialize it.
3. Pair field-only and representation objectives at equal capacity, history, optimization effort and data. Compare against the same physics alone, an established reduced method and a competitive neural operator. Attribute acceleration to the operation removed. A loss absent at inference can buy speed only indirectly, for example by meeting a tolerance at smaller rank.
4. Compare each component, late arrivals and phase across independent models. Treat nearby receivers and time steps as correlated. Inspect weak-signal denominators and report absolute error too. For bandwidth shifts, [Kong et al., preprint](https://arxiv.org/abs/2503.02023) document frequency bias in a 3D frequency-domain FNO. Check numerical dispersion independently of learning.

These are criteria for interpreting evidence. They do not imply that any given implementation has already met them.
