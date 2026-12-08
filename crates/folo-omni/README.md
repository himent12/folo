# `folo-omni`

Unified **Vision + World Model** engine crate (`FoloOmniModel` & `LatentOmniModel`) combining real-time object
detection and action-conditioned Rectified Flow world modeling inside a single pure GroupNorm + SiLU model.

## Highlights

- **Single unified entity (`FoloOmniModel`)**:
  - **Perception**: `OmniPerceptionEncoder` (GroupNorm + SiLU pyramid `s0..p5` + SPPF + 2-D RoPE global attention)
    → `OmniNeck` (PAN-FPN with lossless `SPD-P2 -> P3` injection) → `OmniDetectHead` (decoupled anchor-free head
    emitting `folo_vision::model::v2::HeadOutputV2`, with optional `iou_head` and `PeakSuppress` O2O branch).
  - **Bidirectional Vision ↔ World bridges**:
    - *Vision → World*: `ObjectPriorInjector` injects spatial `[n3, s3, delta_n3]` priors into the `H/8` dynamics
      bottleneck and global `[GAP(n4), GAP(s4), GAP(n5), GAP(s5), scene_vec]` modulation into `cond` (strictly
      zero-initialised so initial trajectories preserve `x1_hat == (1 - tau) * c_last`).
    - *World → Vision*: `FuturePyramidAdapter` projects the dynamics bottleneck `d3` into a 3-scale `FuturePyramid`
      `{ f3, f4, f5 }` consumed by both `OmniDetectHead` (anticipatory future detection) and `PredictiveFusionGate`
      (zero-init gated residual fusion for temporal occlusion/stress recovery).
  - **Dynamics**: 4-level AdaGN + 2-D RoPE Rectified Flow `OmniDynamicsCore` reusing `folo-world`'s `CondEmbed`,
    `AdaGnResBlock`, `BottleneckAttnBlock`, and optional `SpatialMemoryCell`, plus an object-grounded
    `OmniRewardDoneHead`.
- **Drop-in `folo_world::WorldModel` & `LatentOmniModel`**: works directly with `RolloutEngine`,
  `BatchedRolloutEngine`, `WorldPlanner`, `WorldEvaluator`, and `WorldVae` (`SpatialCodec`), with full GPU
  `ForwardPlans::run_many` replay and `wasm32-unknown-unknown` compatibility.
- **Unified `.folo` container (`folo.task = "omni"`)**: `wasm32`-clean byte serialization plus native atomic save,
  load, inspect, and F16 export.

## Module map

| file | responsibility |
|---|---|
| [src/lib.rs](src/lib.rs) | Crate documentation and public re-exports |
| [src/error.rs](src/error.rs) | `OmniError`, `Result<T>`, and internal error bridges |
| [src/config.rs](src/config.rs) | `OmniScale` (`TinyTest`/`Nano`/`Small`/`Medium`), `OmniScaleSpec`, `OmniModelConfig`, `to_world_model_config`, `to_api_summary` |
| [src/model/ops.rs](src/model/ops.rs) | Shared `ConvGnSilu`, `GnResBlock`, dtype alignment, AMP-safe spatial max, checkpoint helpers |
| [src/model/encoder.rs](src/model/encoder.rs) | `OmniPerceptionEncoder`, `OmniSppf`, `PerceptionPyramid` |
| [src/model/neck.rs](src/model/neck.rs) | `OmniNeck`, `OmniNeckFeatures`, `PredictiveFusionGate` |
| [src/model/detect_head.rs](src/model/detect_head.rs) | `OmniDetectHead` (`HeadOutputV2`, `iou_head`, `PeakSuppress` O2O, zero-redundant `cls_maps`) |
| [src/model/bridge.rs](src/model/bridge.rs) | `OmniPerceptionContext`, `ObjectPriorInjector`, `FuturePyramid`, `FuturePyramidAdapter` |
| [src/model/dynamics.rs](src/model/dynamics.rs) | `OmniDynamicsCore`, `OmniRewardDoneHead` |
| [src/model/mod.rs](src/model/mod.rs) | `FoloOmniModel`, `LatentOmniModel`, `OmniVelocityOutput`, `Module` & `WorldModel` impls |
| [src/io.rs](src/io.rs) | `.folo` (`folo.task = "omni"`) weights, byte IO, inspect, and F16 export |
| [tests/model.rs](tests/model.rs) | Config, scales, rectangular shapes, zero-init invariants, finite-diff `grad_check`, checkpointing, `RolloutEngine`, `LatentOmniModel`, and `.folo` IO tests |
| [tests/gpu.rs](tests/gpu.rs) | GPU vs CPU parity (vision, prior fusion, dynamics, F16) and `ForwardPlans::run_many` replay tests |
