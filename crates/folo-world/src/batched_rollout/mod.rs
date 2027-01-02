//! Batched autoregressive rollout engine ([`BatchedRolloutEngine`]) for real-time Model Predictive
//! Control (MPC), tree search, and parallel counterfactual imagination across `B` trajectories in a
//! single batched GPU forward/ODE pass.
//!
//! Mirrors [`crate::RolloutEngine`]'s exact semantics (context ring, action-history ring, optional
//! recurrent [`crate::SpatialMemoryCell`], Philox RNG stream, and [`folo_gpu::ForwardPlans::run_many`]
//! command-list replay) while scaling to arbitrary batch size `B >= 1` and optionally skipping
//! [`crate::SpatialCodec::decode`] during latent-space planning lookahead
//! ([`BatchedRolloutEngine::step_batch_latents`]).
//!
//! Compiles cleanly to `wasm32-unknown-unknown`.

mod core;
pub(crate) mod helpers;
mod state;

use folo_core::Tensor;
use folo_data::Image;
use folo_data::world::Action;

use crate::error::Result;
use crate::model::WorldModel;
use crate::rollout::RolloutState;
use crate::sampler::SampleConfig;

pub(crate) use self::core::BatchedRolloutCore;
#[doc(hidden)]
pub use self::helpers::{
    build_discrete_action_cache, build_single_action_history, checked_shape_bytes,
    empty_batched_action_history, encode_single_action_tensor, ensure_tight_dense, init_memory_with_dtype,
    null_action_batch_tensor, null_action_step_tensor, prepare_action_batch_tensor_for, sample_step_z0,
    tile_batch, validate_action_history, validate_action_slice, validate_memory_with_dtype,
};
pub use self::state::{BatchedRolloutState, BatchedRolloutStep};

/// How per-step Gaussian noise `z0` is sampled across the `B` parallel branches of a
/// [`BatchedRolloutEngine`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum BatchedNoiseMode {
    /// Common Random Numbers (CRN): sample one `[1, C_z, H_z, W_z]` Philox Gaussian tensor from
    /// `(seed, rng_counter)` and broadcast it across all `B` branches on device.
    ///
    /// Guarantees exact parity against `B` independent [`crate::RolloutEngine`] streams seeded
    /// identically and removes inter-branch Monte Carlo noise variance during counterfactual MPC
    /// action comparison.
    #[default]
    Shared,
    /// Independent draws: sample `[B, C_z, H_z, W_z]` in one on-device Philox dispatch so each
    /// branch receives its own stochastic realization (useful for ensemble uncertainty estimation).
    Independent,
}

/// Parallel batched autoregressive rollout engine over any [`WorldModel`].
///
/// Evaluates `B` counterfactual action trajectories simultaneously in one batched ODE/UNet forward
/// pass, keeping the context ring, action-history ring, and optional recurrent memory on device and
/// compiling each `(SampleConfig, decode_frames, noise_mode)` mode into a cached
/// [`folo_gpu::ForwardPlans::run_many`] GPU command list.
pub struct BatchedRolloutEngine<W: WorldModel> {
    model: W,
    core: BatchedRolloutCore,
}

impl<W: WorldModel> BatchedRolloutEngine<W> {
    /// Create a [`BatchedRolloutEngine`] in eval mode with a zero-initialised `[batch_size, ...]`
    /// context buffer and [`BatchedNoiseMode::Shared`] (Common Random Numbers).
    ///
    /// Call [`Self::reset_broadcast`], [`Self::reset_from_rollout_state`], or [`Self::reset_tensor`]
    /// before stepping.
    pub fn new(model: W, sample_cfg: SampleConfig, batch_size: usize, seed: u64) -> Result<Self> {
        let core = BatchedRolloutCore::new(&model, sample_cfg, batch_size, seed)?;
        Ok(Self { model, core })
    }

    /// Borrow the underlying world model.
    pub fn model(&self) -> &W {
        &self.model
    }

    /// Number of parallel trajectories `B` managed by this engine.
    pub fn batch_size(&self) -> usize {
        self.core.batch_size()
    }

    /// Active sampling configuration.
    pub fn sample_config(&self) -> &SampleConfig {
        self.core.sample_config()
    }

    /// Update the active sampling configuration.
    pub fn set_sample_config(&mut self, cfg: SampleConfig) -> Result<()> {
        self.core.set_sample_config(cfg, self.model.codec())
    }

    /// Active noise sampling strategy across parallel branches.
    pub fn noise_mode(&self) -> BatchedNoiseMode {
        self.core.noise_mode()
    }

    /// Switch between [`BatchedNoiseMode::Shared`] (Common Random Numbers) and
    /// [`BatchedNoiseMode::Independent`] (per-branch independent Gaussian draws).
    pub fn set_noise_mode(&mut self, mode: BatchedNoiseMode) {
        self.core.set_noise_mode(mode);
    }

    /// Current batched rollout state.
    pub fn state(&self) -> &BatchedRolloutState {
        self.core.state()
    }

    /// Enable or disable [`folo_gpu::ForwardPlans::run_many`] command-list caching (enabled by default).
    pub fn set_plans_enabled(&self, on: bool) {
        self.core.set_plans_enabled(on);
    }

    /// Number of GPU batched rollout steps answered from a cached [`folo_gpu::ForwardPlans`] command list.
    pub fn plan_replays(&self) -> u64 {
        self.core.plan_replays()
    }

    /// Reason the last GPU plan recording was declined, if any.
    pub fn plan_refusal(&self) -> Option<String> {
        self.core.plan_refusal()
    }

    /// Encode the shared visual context (`frames`, oldest to newest) and chronological
    /// `context_actions` **once** through [`WorldModel::codec`] and tile them across all `B`
    /// branches on device.
    ///
    /// Rejects `context_actions.len() > frames.len().saturating_sub(1)` so left-padded static frame
    /// slots never receive real action tokens.
    pub fn reset_broadcast(
        &mut self,
        frames: &[Image],
        context_actions: &[Action],
        seed: Option<u64>,
    ) -> Result<()> {
        self.core.reset_broadcast(&self.model, frames, context_actions, seed)
    }

    /// Broadcast an existing single-stream [`RolloutState`] across all `B` parallel branches on
    /// device with zero pixel re-encoding, inheriting its `context`, `action_history`, optional
    /// `memory`, `step`, `seed`, and `rng_counter`.
    pub fn reset_from_rollout_state(&mut self, state: &RolloutState) -> Result<()> {
        self.core.reset_from_rollout_state(&self.model, state)
    }

    /// Reset directly from a pre-batched `[B, C_z * L, H_z, W_z]` latent tensor, clearing action
    /// history to null tokens and zeroing optional recurrent memory.
    pub fn reset_tensor(&mut self, context: Tensor, seed: Option<u64>) -> Result<()> {
        self.core.reset_tensor(&self.model, context, seed)
    }

    /// Reset from a single `[1, C_z * L, H_z, W_z]` latent tensor by broadcasting it across all `B`
    /// branches on device, clearing action history to null tokens and zeroing recurrent memory.
    pub fn reset_tensor_broadcast(&mut self, context: Tensor, seed: Option<u64>) -> Result<()> {
        self.core.reset_tensor_broadcast(&self.model, context, seed)
    }

    /// Snapshot the current batched state for O(1) counterfactual tree branching.
    pub fn fork_state(&self) -> BatchedRolloutState {
        self.core.fork_state()
    }

    /// Restore a previously snapshotted [`BatchedRolloutState`].
    pub fn restore_state(&mut self, state: BatchedRolloutState) -> Result<()> {
        self.core.restore_state(&self.model, state)
    }

    /// Resample / prune active branches on device by gathering `branch_indices[i]` into slot `i`
    /// (`branch_indices.len() == self.batch_size()`, every index in `0..self.batch_size()`).
    ///
    /// Useful for beam search, Sequential Monte Carlo, or multi-stage MPC where top-performing
    /// trajectories are duplicated across the batch before continuing imagination lookahead.
    /// Updates are committed atomically so a failed allocation never leaves torn state.
    pub fn select_branches(&mut self, branch_indices: &[usize]) -> Result<()> {
        self.core.select_branches(branch_indices)
    }

    /// See [`BatchedRolloutCore::gather_lanes`].
    pub(crate) fn gather_lanes(&mut self, lanes: &[usize]) -> Result<()> {
        self.core.gather_lanes(lanes)
    }

    /// See [`BatchedRolloutCore::restore_lanes`].
    pub(crate) fn restore_lanes(&mut self, state: BatchedRolloutState) -> Result<()> {
        self.core.restore_lanes(&self.model, state)
    }

    /// See [`BatchedRolloutCore::roll_back`].
    pub(crate) fn roll_back(&mut self, state: BatchedRolloutState) {
        self.core.roll_back(state);
    }

    /// Decode a latent tensor `[N, C_z, H_z, W_z]` (e.g. `step.raw_latents` or a single winning
    /// branch slice `step.raw_latents.narrow(0, best, 1)?`) into RGB frames `[N, 3, H, W]` in
    /// `[-1.0, 1.0]` using [`WorldModel::codec`] and the engine's active [`Self::sample_config`]
    /// (`clamp_output` setting for pixel-identity codecs).
    ///
    /// To decode using an explicit per-step [`SampleConfig`], call [`Self::decode_latents_with_config`].
    /// This operation has no frame history. Decoding raw endpoints applies clamping only
    /// for RGB codecs. Use the sampled frames or the newest context slice for corrected RGB.
    pub fn decode_latents(&self, latents: &Tensor) -> Result<Tensor> {
        let cfg = *self.core.sample_config();
        self.core.decode_latents_with_config(&self.model, latents, &cfg)
    }

    /// Decode a latent tensor `[N, C_z, H_z, W_z]` into RGB frames `[N, 3, H, W]` in `[-1.0, 1.0]`
    /// using [`WorldModel::codec`] and `cfg.clamp_output` (for pixel-identity codecs).
    /// This operation has no frame history. Decoding raw endpoints applies clamping only
    /// for RGB codecs. Use the sampled frames or the newest context slice for corrected RGB.
    pub fn decode_latents_with_config(&self, latents: &Tensor, cfg: &SampleConfig) -> Result<Tensor> {
        self.core.decode_latents_with_config(&self.model, latents, cfg)
    }

    /// Advance all `B` parallel trajectories by one step using `actions` (`actions.len() == B`)
    /// and the engine's active [`SampleConfig`], decoding RGB frames (`frames: Some(...)`).
    pub fn step_batch(&mut self, actions: &[Action]) -> Result<BatchedRolloutStep> {
        let cfg = *self.core.sample_config();
        self.step_batch_with_config(actions, &cfg)
    }

    /// Advance all `B` parallel trajectories by one step using `actions` and an explicit per-step
    /// [`SampleConfig`], decoding RGB frames (`frames: Some(...)`).
    pub fn step_batch_with_config(
        &mut self,
        actions: &[Action],
        cfg: &SampleConfig,
    ) -> Result<BatchedRolloutStep> {
        self.core.step_batch_inner(&self.model, actions, None, cfg, true)
    }

    /// Advance all `B` parallel trajectories by one step in latent space **without** calling
    /// [`crate::SpatialCodec::decode`], returning `frames: None` alongside device-resident
    /// `raw_latents`, `reward_tensor`, and `done_logits`.
    ///
    /// State evolution (`context`, `action_history`, `memory`, `raw_latents`, `reward_tensor`,
    /// `done_logits`) is identical to [`Self::step_batch`], making this ideal for high-throughput
    /// 256×256+ latent MPC lookahead where pixel decoding is only needed (if at all) on the winning
    /// trajectory via [`Self::decode_latents`].
    pub fn step_batch_latents(&mut self, actions: &[Action]) -> Result<BatchedRolloutStep> {
        let cfg = *self.core.sample_config();
        self.step_batch_latents_with_config(actions, &cfg)
    }

    /// Advance all `B` parallel trajectories by one step in latent space using an explicit
    /// [`SampleConfig`], skipping [`crate::SpatialCodec::decode`].
    pub fn step_batch_latents_with_config(
        &mut self,
        actions: &[Action],
        cfg: &SampleConfig,
    ) -> Result<BatchedRolloutStep> {
        self.core.step_batch_inner(&self.model, actions, None, cfg, false)
    }

    /// Roll out a horizon of batched action slices (`actions_per_step[t].as_ref().len() == B`),
    /// decoding RGB frames at every step.
    pub fn rollout_batch(
        &mut self,
        actions_per_step: &[impl AsRef<[Action]>],
    ) -> Result<Vec<BatchedRolloutStep>> {
        self.rollout_batch_impl(actions_per_step, true)
    }

    /// Roll out a horizon of batched action slices in latent space without pixel decoding
    /// (`frames: None` on every returned step).
    pub fn rollout_batch_latents(
        &mut self,
        actions_per_step: &[impl AsRef<[Action]>],
    ) -> Result<Vec<BatchedRolloutStep>> {
        self.rollout_batch_impl(actions_per_step, false)
    }

    fn rollout_batch_impl(
        &mut self,
        actions_per_step: &[impl AsRef<[Action]>],
        decode_frames: bool,
    ) -> Result<Vec<BatchedRolloutStep>> {
        let cfg = *self.core.sample_config();
        actions_per_step
            .iter()
            .map(|a| self.core.step_batch_inner(&self.model, a.as_ref(), None, &cfg, decode_frames))
            .collect()
    }
}
