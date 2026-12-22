# What the recurrent model advances

A forecast starts from a prescribed force in one homogeneous isotropic solid. A source-driven linear model generates the early response. A spatial graph continues the motion from its own history. Each recurrent step consumes and returns compressed states. Finite differences (FD) supply the offline training library and the held-out reference fields for evaluation. No reference history, new calibration or numerical PDE update enters a forecast.

The counts below apply to **one moving-teacher model for one shot**. The [inventory](inventory.json) checks the three independently fitted seeds 17, 43 and 83. A forecast uses one seed. The graph has **512 nodes, 10,136 directed neighbor links and 3,763,200 dense graph coefficients**. Of those coefficients, **3,390,464** occupy structurally reachable slots. The prefix, basis functions and readouts also consume substantial storage.

## From the physical mesh to one graph node

The nominal physical domain is 3.072 km × 3.072 km × 2.560 km. The FD mesh has 96 × 96 × 80 physical nodes at 32 m spacing and a 2.5 ms step. The quoted lengths use sample count times spacing. The distance between the two extreme nodes along each axis is one spacing less. The top is traction free. Sixteen extra nodes on each lateral side and below give a 128 × 128 × 96 computational mesh with approximate outgoing conditions. Residual reflections are possible.

All shapes below use depth, y, x ordering. A displacement frame samples 39 × 48 × 48 sites at 64 m spacing, from 64 to 2,496 m depth and 0 to 3,008 m in each horizontal direction. Its 89,856 sites carry 269,568 signed values across x, y and z components. Four consecutive frames enter each local code.

* For packing only, repeat the deepest plane once to reach 40 × 48 × 48. The repeated plane contributes no new observations. The decoder removes it.
* Partition into 8 × 8 × 8 disjoint spatial blocks. One **node** represents a four-frame history on 5 × 6 × 6 sites. Blocks share no sites. The 64 deepest blocks contain four distinct depth planes and one copy of their last plane.
* Each block has 4 × 5 × 6 × 6 × 3 = 2,160 scalar samples. One shared proper orthogonal decomposition (POD) basis maps these samples to 224 coefficients. The 512 current codes contain 114,688 values.
* Consecutive states overlap by two frames in **time**. A step predicts another four-frame code. Only its two new frames are decoded for the requested outputs. These decoded displacements never feed the next graph step.

## Starting the graph from a source

The canonical clock is $\tau = ct$ with $c=V_S/1700$ for speeds in m/s. Source frequency is scaled to $f/c$, effective P speed to $V_P/c$ and amplitude by $2300/(\rho c^2)$ for density in kg/m³. A dynamic mode decomposition with control (DMDc) model starts at zero. In row-vector notation it advances $a_{n+1}=a_n A+b_n B$. The state has 30 coordinates and each increment uses four prescribed Ricker samples at 10 ms canonical intervals. Its readout depends on source position, force and speed through an interpolation bank.

At canonical +1.60 s, 60 canonical volume times have passed since the −0.80 s start. The last 12 projected codes initialize five overlapping local states. The implementation contracts the source-specific spatial map with the POD basis and global coordinates. It does not initialize from sampled FD fields. The 80 ms canonical step is $80/c$ ms in physical time. The physical clock and the training clock coincide only at $V_S=1700$ m/s.

## Which neighbors communicate?

Each node gathers from all valid offsets in a 3 × 3 × 3 stencil except its center. For an offset $d$, receiving node $i$ reads $z_{i+d} E_d$. The learned matrix $E_d$ depends on direction and is shared by all receiving nodes and all steps. Opposite offsets use different matrices. Every valid unordered pair participates in both directions.

| Contact | Directions | Directed links over the lattice | Width per message | Map entries |
| --- | ---: | ---: | ---: | ---: |
| Face | 6 | 2,688 | 112 | 150,528 |
| Edge | 12 | 4,704 | 24 | 64,512 |
| Corner | 8 | 2,744 | 24 | 43,008 |
| Total | 26 | 10,136 | 1,152 slots per interior node | 258,048 |

There are 5,068 distinct unordered pairs. The 216 interior nodes each have 26 neighbors, 216 face nodes have 17, 72 edge nodes have 11 and eight corners have seven. No link wraps around the lattice. An absent sender provides zeros. This graph padding rule differs from the physical boundary conditions in the FD simulations. The graph learns the boundary response from training data.

### One synchronous update

Define $r=(V_P/c-3050)/250$. Every node concatenates four groups of numbers, then right-multiplies the result by the transition matrix of its region. All neighbors supply their old state before any node advances.

| Input to one node | Width | Construction |
| --- | ---: | --- |
| Current local code | 224 | Four-frame POD state |
| Neighbor messages | 1,152 | Six face slots and twenty edge or corner slots |
| Local history | 336 | First 96, 96, 80 and 64 coefficients at lags 1–4, weighted by 0.15, 0.12, 0.10 and 0.06 |
| Speed dependence | 896 | Copies of self and face slots multiplied by $0.3r$ |
| Total | 2,608 | Mapped to 224 output coordinates with no bias |

The speed term uses a single material ratio across the solid. These copies have separate weights but carry no new state variables. For fixed material, the graph is linear in its history. The method does not yet condition on a spatially varying elasticity tensor.

A single update reads 172,032 delayed coordinates across the lattice in addition to 114,688 current coordinates. The implementation starts with five full states (573,440 values) and appends predicted states for later decoding. The number of delayed reads is therefore neither peak memory nor the full size of the stored history. The 2,160-to-224 compression applies to a local four-frame block.

## Counting the fitted graph

Six weight matrices are shared across receiving nodes, with separate classes for top, middle and bottom layers and for contact with a lateral boundary. Each matrix stores 2,608 × 224 entries. On the top or bottom layer one vertical face and eight adjacent diagonals are absent everywhere in the corresponding region. Counting the duplicated speed-dependent face slot gives 112 + 8 × 24 + 112 = 416 permanently unused input rows. Lateral nodes from all four sides share weights, so a horizontal direction missing at one side can still be used at another.

| Receiving layer | Nodes away from sides | Nodes touching sides | Reachable rows per matrix | Reachable entries across two matrices |
| --- | ---: | ---: | ---: | ---: |
| Middle | 216 | 168 | 2,608 | 1,168,384 |
| Top | 36 | 28 | 2,192 | 982,016 |
| Bottom | 36 | 28 | 2,192 | 982,016 |

| Matrix family | Dense entries | Structurally reachable | Role in final training |
| --- | ---: | ---: | --- |
| 26 directional encoders | 258,048 | 258,048 | Learned earlier, frozen |
| Six transition matrices | 3,505,152 | 3,132,416 | Optimized |
| **Recurrent graph** | **3,763,200** | **3,390,464** | Deployed |
| Four online projections | 2,048 | 2,048 | Optimized, training only |
| Four target projections | 2,048 | 2,048 | Moving average, training only |

The final fit optimizes 3,507,200 dense positions including the online heads. Of these, 3,134,464 have structural support. Positions are counted once per matrix, irrespective of how often a matrix is used. These slot counts can exceed the number of independent statistical degrees of freedom. Orthogonalization constrains the projections. For one material the speed-dependent columns can be folded into the self and face columns. A supported entry may also equal zero numerically. Seed 17 has 3,390,452 nonzero graph entries after storage in half precision. Computation uses single precision.

### Where JEPA enters

Directional encoders learn to predict the withheld code of a neighboring block at 160, 320 and 480 ms ahead. After these maps are frozen, final trajectory training compares the recurrent forecast and auxiliary global predictions with moving targets at 80, 160, 320 and 640 ms. Each online and target projection maps 32 motion-weighted features to 16 per node and lead. The target moves 20% toward its online counterpart after each update. Training also supervises state error directly.

The training-only regressions use 416 whole-lattice contexts (52 trajectories × eight times), each with 512 × 32 = 16,384 values. One shared 416 × 16,384 dual factor acts with four target matrices of that shape. These regressions, projection heads and reference targets are absent during inference. The deployed graph alone cannot establish that a moving target improves accuracy. That question requires the matched controls in the study.

## Storage beyond the graph

| Component | Numerical inventory | Interpretation |
| --- | --- | --- |
| DMDc prefix | 30 × 30 + 4 × 30 = 1,020 fitted entries | Shared across shots and seeds |
| Global coordinates | Fixed 30 × 36 selector, 36 × 80 projection of numerical rank 31 | The selector appends six zeros. The projection is fitted offline. |
| Local POD | 2,160 × 224 = 483,840 entries | One fitted basis, reused for encoding and reconstruction |
| Late line readout | 288 × 96 stored, 5,760 fitted | Each receiver uses a 6-depth × 10-horizontal patch of vertical displacement |
| Volume response bank | 36,099,804 complex coefficients | 72,199,608 signed 16-bit components plus 20 scales |
| Line response bank | 798,720 complex coefficients | 20 bins × 52 runs × 2 × 2 × 96 × 2 |
| Radial responses | 3 × 2 × 80 × 321 = 154,080 values | Tapered radial tables fitted offline |
| Spatial modes | 36,998 entries | Fixed separable bases for the response bank |

The prefix uses 52 simulated responses and eight horizontal symmetries to form 416 virtual source configurations. Kernel factors derived from these configurations are computed on loading. The 416 source configurations and the 416 trajectory contexts above have different meanings. The sampled arrays in the bank are compressed simulation data. Adding them to the graph count would mix stored responses with optimized coefficients.

For seed 17 the ten parameter and library files opened by the inference path occupy 104,253,356 bytes. This total includes unused arrays such as 3,053,568 earlier transition entries in the directional-encoder archive. Only the directional matrices from that file enter the recurrent update. The solver-free forecast still depends on the bank. Neither the on-disk bytes nor the graph count measures peak RAM or offline simulation cost.

The final 100 displacement frames use 40 ms physical sampling, −0.76 to +3.20 s. The line at y = 1,536 m and depth 160 m has 96 receivers sampled every 32 m and 200 times at 20 ms, −0.78 to +3.20 s. The late receiver readout uses the sampled volumes followed by time interpolation. The clock conversion and temporal interpolation use nearby samples on both sides of a requested instant. The final product is an offline record.

## Reproduce the count

From the repository root, using the forecast environment, run the following commands.

```sh
python method/inventory.py --check
python method/inventory.py
```

The first checks the saved [JSON](inventory.json). The second prints a full inventory. [The script](inventory.py) loads the real model for each seed, tests block membership, enumerates sender indices, checks unsupported rows against actual feature vectors and stored weights, and measures the arrays and files. Use `--write` only to update the snapshot after a reviewed model change. File paths in the report are relative to the model directory. The check requires neither a new training run nor raw FD volumes.
