//! Native DreamerV3 / TD-MPC2 Object- & Memory-Aware Imagination Actor-Critic RL (`folo_omni::rl`).
//!
//! - [`OmniActorCriticConfig`], [`OmniCriticAgg`], [`OmniActorCritic`], [`OmniPolicyHead`],
//!   [`OmniPolicyDist`], [`OmniCriticNet`], [`OmniCriticEnsemble`]: compact Actor-Critic operating
//!   directly on [`crate::FoloOmniModel`]'s shared perception pyramid (`[GAP(n3), GMP(n3), GAP(s3),
//!   GMP(s3), GAP(|delta_n3|), GAP(n5), GMP(n5)]` + optional `[GAP(memory), GMP(memory)]`).
//! - [`compute_imagination_lambda_returns`], [`compute_survival_weights`], [`ReturnNormalizer`]:
//!   DreamerV3 survival-weighted TD(λ) returns and 5th/95th percentile return normalizer.
//! - [`write_omni_actor_critic_to_bytes`] / [`load_omni_actor_critic_from_bytes`] (and native
//!   `save_omni_actor_critic` / `load_omni_actor_critic` / `inspect_omni_actor_critic_meta`):
//!   unified `.folo` persistence (`folo.task = "omni-rl"`).
//! - [`OmniRlTrainer`] *(native)*: DreamerV3 / TD-MPC2 imagination Actor-Critic trainer with
//!   neural and/or zero-shot [`folo_api::OmniPlanObjective`] reward shaping, slow-EMA target critic
//!   regularization, offline TD(λ) critic grounding, optional behavior-cloning anchor, and
//!   Dyna-style [`OmniRlTrainer::collect_env_episodes`].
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
pub mod trainer;

pub use config::{
    DEFAULT_RL_HIDDEN_DIM, DEFAULT_RL_LOG_STD_MAX, DEFAULT_RL_LOG_STD_MIN, DEFAULT_RL_NUM_CRITICS,
    DEFAULT_RL_NUM_LAYERS, DEFAULT_RL_UNIMIX, MAX_RL_CRITICS, MAX_RL_LAYERS, OmniActorCriticConfig,
    OmniCriticAgg,
};
#[cfg(not(target_arch = "wasm32"))]
pub use config::{OmniCollectReport, OmniRlTrainConfig, OmniRlTrainReport};
#[cfg(not(target_arch = "wasm32"))]
pub use episodes::OmniRlEpisode;
pub use features::{
    OmniRlFeatures, extract_rl_features_from_batched_state, extract_rl_features_from_ctx,
    extract_rl_features_from_future, extract_rl_features_from_state,
};
pub use io::{
    OMNI_RL_FAMILY, OMNI_RL_FORMAT_SPEC, OMNI_RL_TASK, OmniActorCriticMeta,
    load_omni_actor_critic_from_bytes, omni_rl_task_kind, write_omni_actor_critic_to_bytes,
};
#[cfg(not(target_arch = "wasm32"))]
pub use io::{inspect_omni_actor_critic_meta, load_omni_actor_critic, save_omni_actor_critic};
pub use model::{OmniActorCritic, OmniCriticEnsemble, OmniCriticNet, OmniPolicyDist, OmniPolicyHead};
pub use returns::{ReturnNormalizer, compute_imagination_lambda_returns, compute_survival_weights};
#[cfg(not(target_arch = "wasm32"))]
pub use trainer::OmniRlTrainer;
