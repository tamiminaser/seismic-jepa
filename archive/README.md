# Historical archive

The [complete pre-reorganization tree](https://github.com/tamiminaser/seismic-jepa/tree/f32f028da38dbe39fc4e532fb08348e2e1060640) preserves the historical source, fitted models, papers, figures and interactive viewers at a fixed commit. [Previous-Study.pdf](Previous-Study.pdf) is the historical synthesis. Follow links in the pinned tree for its original dependencies. Its narrative and performance figures belong to multiple experimental settings.

The [retired uniform benchmark](https://github.com/tamiminaser/seismic-jepa/tree/43e9e07bd4360cc364894d648a6bf250b9bcde50) retains its original paper, code, weights, data and UI in history. All active work uses layered 3D media. Archived metrics with different grids, observables and time windows must stay separate.

The [current project](../README.md) reuses the geological generators in the first snapshot. Original basin R1–R9 have become B1–B9 to distinguish them from retired identifiers. It also replays the earlier fixed-record model on exactly matched reference products. See [control exposure](../controls/README.md) for the reduced common test set.

| Archived topic | Original working tree |
| --- | --- |
| Exploratory examples and compressed restarts | [Legacy](https://github.com/tamiminaser/seismic-jepa/tree/f32f028da38dbe39fc4e532fb08348e2e1060640/legacy) · [Restart study](https://github.com/tamiminaser/seismic-jepa/tree/f32f028da38dbe39fc4e532fb08348e2e1060640/scale) |
| Wavelet reuse after source calibration | [Response library](https://github.com/tamiminaser/seismic-jepa/tree/f32f028da38dbe39fc4e532fb08348e2e1060640/latent) |
| Unfamiliar VTI geology, direct-ray prediction and reduced solvers | [Transfer](https://github.com/tamiminaser/seismic-jepa/tree/f32f028da38dbe39fc4e532fb08348e2e1060640/transfer) · [Earlier paper analysis](https://github.com/tamiminaser/seismic-jepa/tree/f32f028da38dbe39fc4e532fb08348e2e1060640/paper) |
| Heterogeneous block models and operators | [Blocks](https://github.com/tamiminaser/seismic-jepa/tree/f32f028da38dbe39fc4e532fb08348e2e1060640/wave) · [Transport](https://github.com/tamiminaser/seismic-jepa/tree/f32f028da38dbe39fc4e532fb08348e2e1060640/transport) · [F/G packet graph](https://github.com/tamiminaser/seismic-jepa/tree/f32f028da38dbe39fc4e532fb08348e2e1060640/free) |
| Earlier recurrent studies and viewers | [Fixed source](https://github.com/tamiminaser/seismic-jepa/tree/f32f028da38dbe39fc4e532fb08348e2e1060640/recurrent) · [Moving source](https://github.com/tamiminaser/seismic-jepa/tree/f32f028da38dbe39fc4e532fb08348e2e1060640/mobile) · [Exchange](https://github.com/tamiminaser/seismic-jepa/tree/f32f028da38dbe39fc4e532fb08348e2e1060640/exchange) · [History](https://github.com/tamiminaser/seismic-jepa/tree/f32f028da38dbe39fc4e532fb08348e2e1060640/horizon) · [Multiple leads](https://github.com/tamiminaser/seismic-jepa/tree/f32f028da38dbe39fc4e532fb08348e2e1060640/multiscale) |
| Background review | [Review and source index](https://github.com/tamiminaser/seismic-jepa/tree/f32f028da38dbe39fc4e532fb08348e2e1060640/review) |

## Restore the original directory structure

From a full clone, use an unused destination. The following command opens the original version in a separate working tree with all relative imports intact.

```sh
git worktree add --detach ../seismic-jepa-history f32f028da38dbe39fc4e532fb08348e2e1060640
```

## Clarification about the historical packet graph

The F/G fixed-record model's **36,090** counts trainable parameters. The [original locations and forward functions](https://github.com/tamiminaser/seismic-jepa/blob/f32f028da38dbe39fc4e532fb08348e2e1060640/free/graph.py) construct **11,520 disjoint groups of eight spatial query slots** per volume shot. This gives 92,160 computational slots on a 40 × 48 × 48 lattice. Repeating the deepest plane for packing leaves **89,856 unique physical sites** after unpacking. A node represents one spatial output query carrying features of its source-to-site path. Each 2 × 2 × 2 group exchanges means of hidden features and then signed Cartesian signals internally. There are no messages between groups. Repeated coordinates are confined to the deepest groups. The separate line evaluation constructs 48 groups of eight and selects 96 receiver traces. These counts were checked from the original location arrays. The current recurrent graph uses a different node definition.
