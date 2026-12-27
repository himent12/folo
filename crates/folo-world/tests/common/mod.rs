//! Shared fixtures, NaN-safe assertions, model/dataset builders, GPU parity harnesses, and
//! trainer/resume helpers reused across `crates/folo-world/tests/*`.
#![allow(dead_code)]

/// NaN-safe `#[track_caller]` assertion and comparison helpers.
pub mod asserts;
/// Compact tensor, config, model, action, and mock-world builders.
pub mod builders;
/// Synthetic image and `InMemoryWorldDataset` builders.
pub mod datasets;
/// GPU adapter discovery, parity, and `ForwardPlans` helpers.
pub mod gpu;
/// Delayed-cue recall and 2-step BPTT memory fixtures.
pub mod memory;
/// Trainer configs, bit-exact resume, legacy checkpoint rewrite, and AMP smoke helpers.
pub mod train;

pub use asserts::*;
pub use builders::*;
pub use datasets::*;
pub use gpu::*;
pub use memory::*;
pub use train::*;

use folo_core::Tensor;
use folo_nn::Module;
use folo_world::{Result, VelocityOutput, WorldModel, WorldModelConfig};

/// Closure-backed mock `WorldModel` for deterministic unit and integration tests.
pub struct FnWorldModel<F> {
    /// Model configuration returned by `WorldModel::config`.
    pub cfg: WorldModelConfig,
    /// Whether `WorldModel::supports_action_history` returns `true`.
    pub action_history: bool,
    /// Closure implementing `WorldModel::predict_velocity`.
    pub f: F,
}

impl<F> FnWorldModel<F>
where
    F: Fn(&Tensor, &Tensor, &Tensor, &Tensor, &Tensor) -> Result<VelocityOutput> + Send + Sync + 'static,
{
    /// Constructs a stateless `FnWorldModel` with `action_history = false`.
    pub fn new(cfg: WorldModelConfig, f: F) -> Self {
        Self { cfg, action_history: false, f }
    }
}

impl<F: Send + Sync + 'static> Module for FnWorldModel<F> {}

impl<F> WorldModel for FnWorldModel<F>
where
    F: Fn(&Tensor, &Tensor, &Tensor, &Tensor, &Tensor) -> Result<VelocityOutput> + Send + Sync + 'static,
{
    fn config(&self) -> &WorldModelConfig {
        &self.cfg
    }
    fn supports_action_history(&self) -> bool {
        self.action_history
    }
    fn predict_velocity(
        &self,
        x: &Tensor,
        ctx: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        a: &Tensor,
    ) -> Result<VelocityOutput> {
        (self.f)(x, ctx, t, tau, a)
    }
}

/// Wraps a velocity tensor in a `VelocityOutput` with no auxiliary heads or recurrent state.
pub fn vel_only(velocity: Tensor) -> VelocityOutput {
    VelocityOutput { velocity, reward: None, done_logits: None, memory_out: None }
}
