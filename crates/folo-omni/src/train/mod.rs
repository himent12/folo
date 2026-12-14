//! Unified Vision-World training loop, configuration, checkpointing, and transfer utilities
//! ([`OmniTrainConfig`], [`OmniTrainer`], [`transfer_from_world_or_vision`]).
//!
//! Native-only (`#[cfg(not(target_arch = "wasm32"))]`) because training uses multi-threaded data
//! loaders, filesystem checkpointing, and wall-clock timing.

pub mod batch;
pub mod checkpoint;
pub mod co_train;
pub mod config;
pub mod latent;
pub mod trainer;
mod vision_transfer;

pub use checkpoint::{
    OmniCheckpointParts, OmniResumed, TransferReport, inspect_omni_checkpoint, resume_omni_checkpoint,
    save_omni_checkpoint, transfer_from_world_or_vision,
};
pub use config::{OmniBestMetric, OmniEpochReport, OmniTrainConfig, OmniTrainSummary};
pub use latent::vae_fingerprint;
pub use trainer::{
    OcclusionHorizonScore, OcclusionPersistenceConfig, OcclusionPersistenceReport, OmniStepBudgetOutcome,
    OmniTrainer, evaluate_occlusion_persistence,
};
