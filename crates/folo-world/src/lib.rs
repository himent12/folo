//! Action-conditioned flow-matching world models (`folo-world`).
//!
//! `folo-world` is a sibling to `folo-vision` built directly on `folo-core`, `folo-nn`, `folo-gpu`,
//! `folo-data`, and `folo-api`. It provides:
//!
//! - [`FlowWorldModel`]: 4-level AdaGN UNet with 2-D RoPE QK-RMSNorm bottleneck attention,
//!   sinusoidal flow-time and context-noise conditioning, discrete/continuous action encoding,
//!   optional symlog reward & terminal (`done`) heads, and optional activation checkpointing.
//! - [`SpatialCodec`] & [`PixelIdentityCodec`]: pluggable pixel/latent spatial encoding boundary.
//! - [`FlowObjective`]: Linear Rectified Flow training loss with logit-normal time sampling,
//!   context noise augmentation, and CFG action dropout.
//! - [`OdeSolver`], [`SampleConfig`], [`sample_next_frame`]: device-resident Euler/Midpoint/Heun ODE
//!   integrators with zero per-step host-to-device uploads.
//! - [`RolloutEngine`] & [`RolloutState`]: interactive autoregressive rollouts with O(1) state branching
//!   and [`folo_gpu::ForwardPlans::run_many`] command-list replay.
//! - [`io`]: `.folo` (`TaskKind::World`) weights, F16 export, `wasm32`-safe byte loading, and bit-exact
//!   resumable checkpoints.
//! - [`WorldTrainer`] (native): WSD + `PC-PEMA` + AMP/`GradScaler` trainer streaming `folo_api::WorldEvent`.
//! - [`WorldEvaluator`]: horizon, counterfactual ACS, entity-tracking, and reward/done evaluation.

pub mod codec;
pub mod config;
pub mod error;
pub mod eval;
pub mod flow;
pub mod io;
pub mod model;
pub mod rollout;
pub mod sampler;
#[cfg(not(target_arch = "wasm32"))]
pub mod train;

pub use codec::{
    PIXEL_IDENTITY_CODEC, PixelIdentityCodec, SpatialCodec, image_to_neg_one_tensor,
    images_to_context_tensor, neg_one_tensor_to_image,
};
pub use config::{WorldActionConfig, WorldModelConfig, WorldScale, WorldScaleSpec};
pub use error::{Result, WorldError};
pub use eval::{WorldEvalConfig, WorldEvalResult, WorldEvaluator};
pub use flow::{FlowLoss, FlowObjective, FlowObjectiveConfig};
pub use io::{
    WORLD_FAMILY, WORLD_FORMAT_SPEC, WORLD_FORMAT_SPEC_V1, WorldWeightsMeta, load_world_weights_from_bytes,
    write_world_weights_to_bytes,
};
#[cfg(not(target_arch = "wasm32"))]
pub use io::{
    WorldCheckpointParts, WorldResumed, export_world_f16, inspect_world_meta, load_world_weights,
    new_model_from_checkpoint_meta, resume_world_checkpoint, save_world_checkpoint, save_world_weights,
};
pub use model::{
    AdaGnResBlock, BottleneckAttnBlock, CondEmbed, FlowWorldModel, RewardDoneHead, VelocityOutput,
    WorldModel, symexp, symexp_f32, symlog, symlog_f32,
};
pub use rollout::{RolloutEngine, RolloutState, RolloutStep};
pub use sampler::{OdeSolver, SampleConfig, SampleOutput, sample_next_frame, sample_next_frame_from_noise};
#[cfg(not(target_arch = "wasm32"))]
pub use train::{WorldOptimizerChoice, WorldTrainConfig, WorldTrainSummary, WorldTrainer};
