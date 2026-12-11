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
pub mod rl;
#[cfg(not(target_arch = "wasm32"))]
pub mod train;

pub use config::{OmniModelConfig, OmniScale, OmniScaleSpec};
pub use engine::{
    AnticipatedStep, BatchedOmniRolloutEngine, BatchedOmniState, BatchedOmniStep, BatchedPriorMode,
    OmniModel, OmniReflexRunner, OmniRolloutEngine, OmniRolloutState, OmniRolloutStep, OmniSampleOutput,
    ReflexOutput, TemporalDetectEngine, TemporalDetectOutput, sample_next_frame_omni,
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
    OmniLoss, OmniLossValues, OmniObjective, OmniObjectiveConfig, build_motion_salience_map,
    build_object_weight_map, build_pseudo_saliency_weight_map, combine_frame_boxes,
    combine_object_and_motion_weight_map, corrupt_target_frames, corrupt_target_frames_with_boxes,
    corrupt_target_frames_with_boxes_in_space, jepa_future_feat_loss,
};
pub use planner::{ObjectAwareBranchScorer, OmniPlanner, OmniPlannerConfig};
pub use rl::{
    OMNI_RL_FAMILY, OMNI_RL_FORMAT_SPEC, OMNI_RL_TASK, OmniActorCritic, OmniActorCriticConfig,
    OmniActorCriticMeta, OmniCriticAgg, OmniCriticEnsemble, OmniCriticNet, OmniPolicyDist, OmniPolicyHead,
    OmniQCriticEnsemble, OmniQCriticNet, OmniRlFeatureMode, OmniRlFeatures, ReturnNormalizer,
    compute_imagination_lambda_returns, compute_survival_weights, expected_q_actor_loss,
    extract_rl_features_from_batched_state, extract_rl_features_from_batched_state_mode,
    extract_rl_features_from_ctx, extract_rl_features_from_ctx_mode, extract_rl_features_from_future,
    extract_rl_features_from_future_mode, extract_rl_features_from_state,
    extract_rl_features_from_state_mode, load_omni_actor_critic_from_bytes, omni_rl_task_kind, simnorm,
    write_omni_actor_critic_to_bytes,
};
#[cfg(not(target_arch = "wasm32"))]
pub use rl::{
    OmniCollectReport, OmniRlEpisode, OmniRlTrainConfig, OmniRlTrainReport, OmniRlTrainer,
    inspect_omni_actor_critic_meta, load_omni_actor_critic, save_omni_actor_critic,
};
#[cfg(not(target_arch = "wasm32"))]
pub use train::{
    OmniBestMetric, OmniCheckpointParts, OmniEpochReport, OmniResumed, OmniStepBudgetOutcome,
    OmniTrainConfig, OmniTrainSummary, OmniTrainer, TransferReport, inspect_omni_checkpoint,
    resume_omni_checkpoint, save_omni_checkpoint, transfer_from_world_or_vision, vae_fingerprint,
};
