//! Integration test suite for `folo-omni` engines (`OmniRolloutEngine`, `TemporalDetectEngine`,
//! `BatchedOmniRolloutEngine`, `OmniReflexRunner`), `OmniNeck` algebraic optimizations, ODE
//! hoisting, and Object-Aware GPU MPC planner (`ObjectAwareBranchScorer`, `OmniPlanner`).

#[path = "../common/mod.rs"]
pub mod common;

mod batched;
mod eager_rgb_reuse;
mod fast_inference_mpc;
mod fused_and_frontier;
mod mpc_reference;
mod neck_algebra_parity;
mod p2_head;
#[allow(hidden_glob_reexports)]
mod planner;
mod rollout_and_temporal;
mod sampler_and_hoist;
mod speed_and_temporal_plans;
mod twolane_looped_kalman;

#[allow(hidden_glob_reexports)]
pub use common::prelude::*;
pub use common::*;
