# Predictive teachers and the frozen-encoder test

[Training and verification](teachers.py) · [Exported maps](teachers/weights.npz) · [Per-shot validation](teachers/validation.json) · [Replay data](teachers/probes.npz)

**Do the embeddings help a new predictor forecast the signed waveform?** After pretraining, we discarded the learned predictor, froze each encoder and trained a fresh, identical predictor for the same waveform task. Both learned representations improved over the fixed maps in this diagnostic. Their advantage mostly disappeared by the third packet. JEPA showed no consistent gain over direct future prediction.

| Frozen encoder | First packet | Second packet | Third packet | All three | Permuted context |
| --- | ---: | ---: | ---: | ---: | ---: |
| JEPA | 0.4858 | 0.9507 | 0.9894 | 0.8098 | 1.2223 |
| Direct future | 0.4818 | 0.9477 | 0.9923 | 0.8084 | 1.2230 |
| POD | 0.5429 | 0.9725 | 0.9876 | 0.8354 | 1.1900 |
| Random orthonormal | 0.6348 | 0.9925 | 0.9881 | 0.8726 | 1.1552 |

The metric is relative mean squared error for **individually normalized packets**. For each validation shot we divide the sum of squared prediction errors by the sum of squared target values. Zero motion scores one. The combined column pools all three packets before division. Entries are means across V1 and V2 and, for learned encoders, three pretraining seeds. Permutation pairs each target with a different context row from the same shot and start time. Each validation shot contributes 512 sampled sequences from one simulation. These correlated examples cannot establish transfer to new Earth models.

This local feature test uses an observed history. The seismic forward forecast starts at rest. It can use the frozen representation to train objectives on development wavefields, but needs no teacher, validation record or observed prefix for a new forecast. This metric differs from the three-component relative L2 score used for forward propagation.

## What the teacher sees

- Only T1–T6 and D1–D3 supply training data. V1 and V2 supply validation. There are 2,048 sampled location pairs per shot, alternating adjacent x and y sites at equal depth. Each input comes from a 70-frame reference volume sampled every 40 ms.
- A packet contains 10 consecutive frames × 2 sites × 3 components. The innermost axis is component, then site, then time. Divide each packet by `sqrt(1e-5 + mean(x²))` computed on its own 60 numbers. Selection of a training example applies a shared random sign to all five packets. Validation keeps the original sign.
- Two nonoverlapping packets provide context. The following three are withheld. A shared nonlinear map takes the two previous 16-dimensional states and generates the next. Every prediction becomes part of the subsequent context. All three losses backpropagate through the recurrence and into the context encoder. The model does not consume the future packets at any update.
- The JEPA readout predicts the exponential moving average (EMA) encoder’s future embeddings with detached targets. The direct readout predicts the 60 normalized waveform entries. The EMA uses an update fraction of 0.035 in both arms. Both export the EMA weights. A covariance penalty discourages dimensional collapse of the training context.
- The encoder is 60 → 64 → 16 with a SiLU hidden layer. The update is 32 → 64 → 16 with the same activation. Different output sizes require a choice about matching the heads. The JEPA head is 16 → 77 → 16 and the direct head is 16 → 33 → 60. The hidden layers include biases, the last layers omit them. Both heads have 2,541 parameters. The full trainable model in either arm has 10,637 parameters. Hidden widths and the cost of encoding JEPA targets differ.
- Each of seeds 27, 63 and 109 uses the same initialization for the encoder and recurrent map across objectives, identical examples and 1,400 AdamW updates with batches of 256. The three horizon weights are 1, 0.8 and 0.64, normalized by their sum. The covariance penalty is 0.45 times squared Frobenius error from the identity divided by 16. Every fresh predictor trains for 650 updates against normalized future waveform values using the same initialization and batch sequence.
- The POD control takes the leading 16 eigenvectors of an uncentered second moment of 20,480 normalized development packets. The random control uses an orthonormal projection of equal width. Neither projection learns rollout dynamics.

## What the diagnostics establish

For the three JEPA seeds on the two validation shots, native embedding prediction relative MSE was 0.672–0.761. Permuting contexts within start times increased it to 1.044–1.160. The covariance participation ratio of the withheld embeddings was 6.05–7.80 of 16, measured as squared trace divided by squared Frobenius norm. Some information was predictable, but the features occupied fewer effective dimensions than the available width. Native errors have different targets across objectives. Use the fresh predictor comparison for cross-objective comparisons.

## Reproduce

From the repository root, with the transfer Python environment installed, verify the saved measurements with

```sh
python transport/teachers.py
```

The replay includes compact normalized validation packets and both sets of predictor weights. To replace the teachers and regenerate all checks from the development and validation banks, run

```sh
python transport/teachers.py --train
```

The `weights.npz` keys begin with `jepa1` through `jepa3` and `direct1` through `direct3`. Each prefix has `_W1`, `_b1`, `_W2`, `_b2` with shapes (64,60), (64,), (16,64), (16,). Use the linear operator in PyTorch orientation, so row inputs are mapped by `SiLU(x @ W1.T + b1) @ W2.T + b2`. The `pod` and `random` keys each store a (16,60) projection.
