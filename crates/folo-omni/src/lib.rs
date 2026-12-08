//! **FOLO-Omni** (`folo-omni`): FOLO's unified Vision + World Model architecture.
//!
//! Built directly on `folo-core`, `folo-nn`, `folo-gpu`, `folo-data`, `folo-vision`, `folo-world`,
//! and `folo-api` with zero service/async dependencies and 100% `wasm32-unknown-unknown` support:
//!
//! - [`FoloOmniModel`]: unified entity coupling a pure GroupNorm + SiLU perception pyramid
//!   ([`OmniPerceptionEncoder`]), lossless `SPD-P2 -> P3` PAN-FPN neck ([`OmniNeck`]), zero-init
//!   World → Vision [`PredictiveFusionGate`], decoupled anchor-free [`OmniDetectHead`] (emitting
//!   [`folo_vision::model::v2::HeadOutputV2`]), zero-init Vision → World [`ObjectPriorInjector`],
//!   World → Vision [`FuturePyramidAdapter`], and 4-level AdaGN + 2-D RoPE Rectified Flow
//!   [`OmniDynamicsCore`] with optional [`folo_world::SpatialMemoryCell`] and object-grounded
//!   [`OmniRewardDoneHead`].
//! - [`LatentOmniModel`]: latent-space wrapper pairing a latent-mode [`FoloOmniModel`] with an
//!   owned [`folo_world::WorldVae`] [`folo_world::SpatialCodec`].
//! - Both [`FoloOmniModel`] and [`LatentOmniModel`] implement [`folo_nn::Module`] and
//!   [`folo_world::WorldModel`], integrating out of the box with `folo_world::RolloutEngine`,
//!   `BatchedRolloutEngine`, `WorldPlanner`, and `WorldEvaluator`.
//! - [`io`]: unified `.folo` container persistence (`folo.task = "omni"`) with `wasm32`-clean byte
//!   loading and native atomic save/inspect/F16 export.

pub mod config;
pub mod error;
pub mod io;
pub mod model;

pub use config::{OmniModelConfig, OmniScale, OmniScaleSpec};
pub use error::{OmniError, Result};
pub use io::{
    OMNI_FAMILY, OMNI_FORMAT_SPEC, OMNI_TASK, OmniWeightsMeta, load_omni_weights_from_bytes, omni_task_kind,
    write_omni_weights_to_bytes,
};
#[cfg(not(target_arch = "wasm32"))]
pub use io::{export_omni_f16, inspect_omni_meta, load_omni_weights, save_omni_weights};
pub use model::{
    ConvGnSilu, FoloOmniModel, FuturePyramid, FuturePyramidAdapter, GnResBlock, LatentOmniModel,
    ObjectPriorInjector, OmniBoxBranch, OmniClsBranch, OmniDetectHead, OmniDynamicsCore, OmniHeadLevel,
    OmniNeck, OmniNeckFeatures, OmniO2oLevel, OmniPerceptionContext, OmniPerceptionEncoder,
    OmniRewardDoneHead, OmniSppf, OmniVelocityOutput, PerceptionPyramid, PredictiveFusionGate,
    PredictiveFusionLevel,
};
