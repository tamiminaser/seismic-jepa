# Shared recurrent implementation

[State propagation](dynamics.py) assembles a node's projected neighbors and delayed local motion. [Training](learn.py) provides initial transition weights for the [final fit](../multiscale/train_e.py). [Architecture and parameter counts](../../method/architecture.md) refer to that deployed model. The [original development record](https://github.com/tamiminaser/seismic-jepa/blob/f32f028da38dbe39fc4e532fb08348e2e1060640/horizon/README.md) documents the upstream protocol.
