//! Unified Vision-World training loop, configuration, checkpointing, and transfer utilities
//! ([`OmniTrainConfig`], [`OmniTrainer`], [`transfer_from_world_or_vision`]).
//!
//! Native-only (`#[cfg(not(target_arch = "wasm32"))]`) because training uses multi-threaded data
//! loaders, filesystem checkpointing, and wall-clock timing.

pub mod batch;
pub mod checkpoint;
pub mod co_train;
pub mod config;
pub mod diagnose;
pub mod latent;
pub mod pseudo_label;
pub mod teacher;
pub mod trainer;
mod vision_transfer;
pub(crate) mod window;

pub use checkpoint::{
    OmniCheckpointParts, OmniResumed, TransferReport, inspect_omni_checkpoint, resume_omni_checkpoint,
    save_omni_checkpoint, transfer_from_world_or_vision,
};
pub use config::{OmniAdaptScope, OmniBestMetric, OmniEpochReport, OmniTrainConfig, OmniTrainSummary};
pub use diagnose::{
    OmniDiagnoseConfig, OmniDiagnoseReport, diagnose_omni_vision_dataset, diagnose_omni_world_split,
};
pub use latent::vae_fingerprint;
pub use pseudo_label::{
    PseudoLabelConfig, PseudoLabelReport, PseudoLabelTeacher, filter_temporal_boxes, frame_box_iou,
    pseudo_label_world_dataset,
};
pub use teacher::{FrozenVisionTeacher, VisionTeacherConfig};
pub use trainer::{
    OcclusionHorizonScore, OcclusionPersistenceConfig, OcclusionPersistenceReport, OmniStepBudgetOutcome,
    OmniTrainer, evaluate_occlusion_persistence,
};
