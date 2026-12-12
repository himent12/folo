//! Unified pixel-space and latent-space rollout, batched-rollout, and planner engine enums behind
//! [`super::WorldRuntime`].

use folo_core::Device;
use folo_data::Image;
use folo_data::world::{Action, ActionSpace};
use folo_world::{
    BatchedNoiseMode, BatchedRolloutEngine, BatchedRolloutState, BatchedRolloutStep, FlowWorldModel,
    LatentFlowWorldModel, PlanResult, PlannerConfig, Result as WorldResult, RolloutEngine, RolloutState,
    RolloutStep, SampleConfig, WorldModel, WorldModelConfig, WorldPlanner,
};

use crate::runtime::{SharedModel, dispatch_pl};

/// Dispatches [`super::WorldRuntime`] operations transparently across pixel-space and VAE latent-space models.
pub(crate) enum WorldEngine {
    Pixel(Box<RolloutEngine<SharedModel<FlowWorldModel>>>),
    Latent(Box<RolloutEngine<SharedModel<LatentFlowWorldModel>>>),
}

impl WorldEngine {
    pub(crate) fn pixel(e: RolloutEngine<SharedModel<FlowWorldModel>>) -> Self {
        Self::Pixel(Box::new(e))
    }
    pub(crate) fn latent(e: RolloutEngine<SharedModel<LatentFlowWorldModel>>) -> Self {
        Self::Latent(Box::new(e))
    }
    pub(crate) fn config(&self) -> &WorldModelConfig {
        dispatch_pl!(self, e => e.model().config())
    }
    pub(crate) fn device(&self) -> Device {
        dispatch_pl!(self, e => e.model().device())
    }
    pub(crate) fn sample_config(&self) -> &SampleConfig {
        dispatch_pl!(self, e => e.sample_config())
    }
    pub(crate) fn set_sample_config(&mut self, cfg: SampleConfig) -> WorldResult<()> {
        dispatch_pl!(self, e => e.set_sample_config(cfg))
    }
    pub(crate) fn reset_frames(&mut self, frames: &[Image], seed: Option<u64>) -> WorldResult<()> {
        dispatch_pl!(self, e => e.reset_frames(frames, seed))
    }
    pub(crate) fn fork_state(&self) -> RolloutState {
        dispatch_pl!(self, e => e.fork_state())
    }
    pub(crate) fn restore_state(&mut self, state: RolloutState) -> WorldResult<()> {
        dispatch_pl!(self, e => e.restore_state(state))
    }
    pub(crate) fn step_with_config(
        &mut self,
        action: &Action,
        cfg: &SampleConfig,
    ) -> WorldResult<RolloutStep> {
        dispatch_pl!(self, e => e.step_with_config(action, cfg))
    }

    /// Build a [`CpuWorldPlanner`] sharing the exact same underlying model weights (`Arc` clone).
    pub(crate) fn new_cpu_planner(
        &self,
        sample_cfg: SampleConfig,
        action_space: ActionSpace,
        config: PlannerConfig,
    ) -> WorldResult<CpuWorldPlanner> {
        match self {
            Self::Pixel(e) => Ok(CpuWorldPlanner::Pixel(Box::new(WorldPlanner::new(
                e.model().clone(),
                sample_cfg,
                action_space,
                config,
            )?))),
            Self::Latent(e) => Ok(CpuWorldPlanner::Latent(Box::new(WorldPlanner::new(
                e.model().clone(),
                sample_cfg,
                action_space,
                config,
            )?))),
        }
    }

    /// Build a [`BatchedWorldEngine`] sharing the exact same underlying model weights (`Arc` clone).
    pub(crate) fn new_batched(
        &self,
        sample_cfg: SampleConfig,
        batch_size: usize,
        seed: u64,
    ) -> WorldResult<BatchedWorldEngine> {
        match self {
            Self::Pixel(e) => Ok(BatchedWorldEngine::Pixel(Box::new(BatchedRolloutEngine::new(
                e.model().clone(),
                sample_cfg,
                batch_size,
                seed,
            )?))),
            Self::Latent(e) => Ok(BatchedWorldEngine::Latent(Box::new(BatchedRolloutEngine::new(
                e.model().clone(),
                sample_cfg,
                batch_size,
                seed,
            )?))),
        }
    }

    #[cfg(test)]
    pub(crate) fn state(&self) -> &RolloutState {
        dispatch_pl!(self, e => e.state())
    }
}

/// Synchronous [`WorldPlanner`] wrapper used on the CPU backend (native and `wasm32` CPU).
pub(crate) enum CpuWorldPlanner {
    Pixel(Box<WorldPlanner<SharedModel<FlowWorldModel>>>),
    Latent(Box<WorldPlanner<SharedModel<LatentFlowWorldModel>>>),
}

impl CpuWorldPlanner {
    pub(crate) fn batch_size(&self) -> usize {
        dispatch_pl!(self, p => p.engine().batch_size())
    }
    pub(crate) fn seed(&self) -> u64 {
        dispatch_pl!(self, p => p.config().seed)
    }
    pub(crate) fn set_sample_config(&mut self, cfg: SampleConfig) -> WorldResult<()> {
        dispatch_pl!(self, p => p.engine_mut().set_sample_config(cfg))
    }
    pub(crate) fn set_config(&mut self, cfg: PlannerConfig) -> WorldResult<()> {
        dispatch_pl!(self, p => p.set_config(cfg))
    }
    pub(crate) fn reset_warm_start(&mut self) {
        dispatch_pl!(self, p => p.reset_warm_start())
    }
    pub(crate) fn plan_from_state(&mut self, state: &RolloutState) -> WorldResult<PlanResult> {
        dispatch_pl!(self, p => p.plan_from_state(state))
    }
}

/// Batched rollout engine wrapper driven asynchronously on WebGPU via `folo_gpu::download_many_async`.
pub(crate) enum BatchedWorldEngine {
    Pixel(Box<BatchedRolloutEngine<SharedModel<FlowWorldModel>>>),
    Latent(Box<BatchedRolloutEngine<SharedModel<LatentFlowWorldModel>>>),
}

impl BatchedWorldEngine {
    pub(crate) fn batch_size(&self) -> usize {
        dispatch_pl!(self, e => e.batch_size())
    }
    pub(crate) fn noise_mode(&self) -> BatchedNoiseMode {
        dispatch_pl!(self, e => e.noise_mode())
    }
    pub(crate) fn set_noise_mode(&mut self, mode: BatchedNoiseMode) {
        dispatch_pl!(self, e => e.set_noise_mode(mode))
    }
    pub(crate) fn set_sample_config(&mut self, cfg: SampleConfig) -> WorldResult<()> {
        dispatch_pl!(self, e => e.set_sample_config(cfg))
    }
    pub(crate) fn state(&self) -> &BatchedRolloutState {
        dispatch_pl!(self, e => e.state())
    }
    pub(crate) fn reset_from_rollout_state(&mut self, state: &RolloutState) -> WorldResult<()> {
        dispatch_pl!(self, e => e.reset_from_rollout_state(state))
    }
    pub(crate) fn fork_state(&self) -> BatchedRolloutState {
        dispatch_pl!(self, e => e.fork_state())
    }
    pub(crate) fn restore_state(&mut self, state: BatchedRolloutState) -> WorldResult<()> {
        dispatch_pl!(self, e => e.restore_state(state))
    }
    pub(crate) fn select_branches(&mut self, branch_indices: &[usize]) -> WorldResult<()> {
        dispatch_pl!(self, e => e.select_branches(branch_indices))
    }
    pub(crate) fn step_batch_latents(&mut self, actions: &[Action]) -> WorldResult<BatchedRolloutStep> {
        dispatch_pl!(self, e => e.step_batch_latents(actions))
    }
}
