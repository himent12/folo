//! Native DreamerV3 / TD-MPC2 / PPO / Expected-Q Object- & Memory-Aware Imagination Actor-Critic
//! RL (`folo_omni::rl`).
//!
//! - [`OmniRlFeatureMode`], [`OmniActorCriticConfig`], [`OmniCriticAgg`], [`OmniActorCritic`],
//!   [`OmniPolicyHead`], [`OmniPolicyDist`], [`OmniCriticNet`], [`OmniCriticEnsemble`],
//!   [`OmniQCriticNet`], [`OmniQCriticEnsemble`], [`simnorm`], [`expected_q_actor_loss`]:
//!   compact Actor-Critic operating directly on [`crate::FoloOmniModel`]'s shared perception
//!   pyramid with global pooling ([`OmniRlFeatureMode::LegacyPool`]), geometry and motion
//!   ([`OmniRlFeatureMode::GeoSpatial`]), or a compact class map representation
//!   ([`OmniRlFeatureMode::ObjectRelations`]).
//! - [`compute_imagination_lambda_returns`], [`compute_survival_weights`], [`ReturnNormalizer`]:
//!   DreamerV3 survival-weighted TD(λ) returns and 5th/95th percentile return normalizer.
//! - [`write_omni_actor_critic_to_bytes`] / [`load_omni_actor_critic_from_bytes`] (and native
//!   `save_omni_actor_critic` / `load_omni_actor_critic` / `inspect_omni_actor_critic_meta`):
//!   unified `.folo` persistence (`folo.task = "omni-rl"`) with full v1 backward compatibility.
//! - [`OmniRlTrainer`] *(native)*: Imagination Actor-Critic trainer with PPO clipped multi-epoch
//!   trust-region updates, discrete action-value `Q(s, a)` critics with zero-variance Expected-Q
//!   soft policy gradients, optional same-state action ranking, critic-ensemble epistemic curiosity, TD-error prioritized start-state
//!   sampling, zero-duplicate-perception `FuturePyramid` imagination, offline TD(λ) critic
//!   grounding, behavior-cloning anchor, MPC expert distillation, and Dyna-style
//!   [`OmniRlTrainer::collect_env_episodes`].
//!
//! All inference, feature extraction, return math, and byte-level `.folo` IO compile cleanly to
//! `wasm32-unknown-unknown`.

pub mod config;
pub mod dist;
#[cfg(not(target_arch = "wasm32"))]
pub mod episodes;
pub mod features;
pub mod io;
pub mod model;
pub mod returns;
#[cfg(not(target_arch = "wasm32"))]
pub mod steering;
#[cfg(not(target_arch = "wasm32"))]
pub mod trainer;

pub use config::{
    DEFAULT_RL_HIDDEN_DIM, DEFAULT_RL_LOG_STD_MAX, DEFAULT_RL_LOG_STD_MIN, DEFAULT_RL_NUM_CRITICS,
    DEFAULT_RL_NUM_LAYERS, DEFAULT_RL_SIMNORM_GROUPS, DEFAULT_RL_SOTA_TWOHOT_BINS, DEFAULT_RL_UNIMIX,
    MAX_GEOSPATIAL_PAIRWISE_CLASSES, MAX_RL_CRITICS, MAX_RL_LAYERS, OmniActorCriticConfig, OmniCriticAgg,
    OmniRlFeatureMode,
};
#[cfg(not(target_arch = "wasm32"))]
pub use config::{OmniCollectReport, OmniRlTrainConfig, OmniRlTrainReport};
#[cfg(not(target_arch = "wasm32"))]
pub use episodes::OmniRlEpisode;
pub use features::{
    OmniRlFeatures, extract_rl_features_from_batched_state, extract_rl_features_from_batched_state_mode,
    extract_rl_features_from_ctx, extract_rl_features_from_ctx_mode, extract_rl_features_from_future,
    extract_rl_features_from_future_mode, extract_rl_features_from_state,
    extract_rl_features_from_state_mode,
};
pub use io::{
    OMNI_RL_FAMILY, OMNI_RL_FORMAT_SPEC, OMNI_RL_TASK, OmniActorCriticMeta,
    load_omni_actor_critic_from_bytes, omni_rl_task_kind, write_omni_actor_critic_to_bytes,
};
#[cfg(not(target_arch = "wasm32"))]
pub use io::{inspect_omni_actor_critic_meta, load_omni_actor_critic, save_omni_actor_critic};
#[cfg(not(target_arch = "wasm32"))]
pub use model::DetectorMotionPolicy;
pub use model::{
    OmniActorCritic, OmniCriticEnsemble, OmniCriticNet, OmniPolicyDist, OmniPolicyHead, OmniQCriticEnsemble,
    OmniQCriticNet, expected_q_actor_loss, simnorm,
};
pub use returns::{ReturnNormalizer, compute_imagination_lambda_returns, compute_survival_weights};
#[cfg(not(target_arch = "wasm32"))]
pub use steering::{OmniSteeringPolicy, OmniSteeringState};
#[cfg(not(target_arch = "wasm32"))]
pub use trainer::OmniRlTrainer;
