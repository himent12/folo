//! **FOLO-Omni** (`folo-omni`): FOLO's unified Vision + World Model architecture, inference
//! runtimes, and Object-Aware GPU MPC planner.
//!
//! Built directly on `folo-core`, `folo-nn`, `folo-gpu`, `folo-data`, `folo-vision`, `folo-world`,
//! and `folo-api` with zero service/async dependencies and 100% `wasm32-unknown-unknown` support:
//!
//! - [`FoloOmniModel`] & [`LatentOmniModel`]: unified Vision + World model coupling perception,
//!   bidirectional Vision ↔ World bridges, and 4-level AdaGN + 2-D RoPE Rectified Flow dynamics.
//! - [`engine`]: unified [`OmniModel`] trait, [`OmniRolloutEngine`] (once-per-step perception
//!   context + `ForwardPlans::run_many` replay), [`TemporalDetectEngine`] (streaming predictive
//!   detection + multi-step box anticipation), and [`BatchedOmniRolloutEngine`] (parallel `B`-branch
//!   counterfactual rollouts + single-pass batched [`FuturePyramid`] detection decoding).
//! - [`planner`]: [`ObjectAwareBranchScorer`] and [`OmniPlanner`] (`Exhaustive`, `BeamSearch`,
//!   `Cem`, `Mppi`) with zero-shot [`folo_api::OmniPlanObjective`] goal switching and optional
//!   [`folo_world::WorldValueHead`] terminal bootstrapping.
//! - [`io`]: unified `.folo` container persistence (`folo.task = "omni"`) with `wasm32`-clean byte
//!   loading and native atomic save/inspect/F16 export.

pub mod config;
pub mod engine;
pub mod error;
pub mod io;
pub mod model;
pub mod objective;
pub mod planner;
#[cfg(not(target_arch = "wasm32"))]
pub mod train;

pub use config::{OmniModelConfig, OmniScale, OmniScaleSpec};
pub use engine::{
    AnticipatedStep, BatchedOmniRolloutEngine, BatchedOmniState, BatchedOmniStep, OmniModel,
    OmniRolloutEngine, OmniRolloutState, OmniRolloutStep, OmniSampleOutput, TemporalDetectEngine,
    TemporalDetectOutput, sample_next_frame_omni,
};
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
pub use objective::{
    OmniLoss, OmniLossValues, OmniObjective, OmniObjectiveConfig, build_object_weight_map,
    build_pseudo_saliency_weight_map, combine_frame_boxes, corrupt_target_frames,
    corrupt_target_frames_with_boxes, corrupt_target_frames_with_boxes_in_space,
};
pub use planner::{ObjectAwareBranchScorer, OmniPlanner, OmniPlannerConfig};
#[cfg(not(target_arch = "wasm32"))]
pub use train::{
    OmniCheckpointParts, OmniEpochReport, OmniResumed, OmniStepBudgetOutcome, OmniTrainConfig,
    OmniTrainSummary, OmniTrainer, TransferReport, inspect_omni_checkpoint, resume_omni_checkpoint,
    save_omni_checkpoint, transfer_from_world_or_vision,
};
