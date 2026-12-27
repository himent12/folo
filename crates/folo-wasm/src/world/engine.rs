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

use crate::runtime::{SharedModel, delegate_pl, map_pl};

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

    delegate_pl! {
        pub(crate) fn config(&self) -> &WorldModelConfig => |e| e.model().config();
        pub(crate) fn device(&self) -> Device => |e| e.model().device();
        pub(crate) fn sample_config(&self) -> &SampleConfig => |e| e.sample_config();
        pub(crate) fn set_sample_config(&mut self, cfg: SampleConfig) -> WorldResult<()> => |e| e.set_sample_config(cfg);
        pub(crate) fn reset_frames(&mut self, frames: &[Image], seed: Option<u64>) -> WorldResult<()> => |e| e.reset_frames(frames, seed);
        pub(crate) fn fork_state(&self) -> RolloutState => |e| e.fork_state();
        pub(crate) fn restore_state(&mut self, state: RolloutState) -> WorldResult<()> => |e| e.restore_state(state);
        pub(crate) fn step_with_config(&mut self, action: &Action, cfg: &SampleConfig) -> WorldResult<RolloutStep> => |e| e.step_with_config(action, cfg);
        #[cfg(test)]
        pub(crate) fn state(&self) -> &RolloutState => |e| e.state();
    }

    /// Build a [`CpuWorldPlanner`] sharing the exact same underlying model weights (`Arc` clone).
    pub(crate) fn new_cpu_planner(
        &self,
        sample_cfg: SampleConfig,
        action_space: ActionSpace,
        config: PlannerConfig,
    ) -> WorldResult<CpuWorldPlanner> {
        map_pl!(self, CpuWorldPlanner, e => Box::new(WorldPlanner::new(e.model().clone(), sample_cfg, action_space, config)?))
    }

    /// Build a [`BatchedWorldEngine`] sharing the exact same underlying model weights (`Arc` clone).
    pub(crate) fn new_batched(
        &self,
        sample_cfg: SampleConfig,
        batch_size: usize,
        seed: u64,
    ) -> WorldResult<BatchedWorldEngine> {
        map_pl!(self, BatchedWorldEngine, e => Box::new(BatchedRolloutEngine::new(e.model().clone(), sample_cfg, batch_size, seed)?))
    }
}

/// Synchronous [`WorldPlanner`] wrapper used on the CPU backend (native and `wasm32` CPU).
pub(crate) enum CpuWorldPlanner {
    Pixel(Box<WorldPlanner<SharedModel<FlowWorldModel>>>),
    Latent(Box<WorldPlanner<SharedModel<LatentFlowWorldModel>>>),
}

impl CpuWorldPlanner {
    delegate_pl! {
        pub(crate) fn batch_size(&self) -> usize => |p| p.engine().batch_size();
        pub(crate) fn seed(&self) -> u64 => |p| p.config().seed;
        pub(crate) fn set_sample_config(&mut self, cfg: SampleConfig) -> WorldResult<()> => |p| p.engine_mut().set_sample_config(cfg);
        pub(crate) fn set_config(&mut self, cfg: PlannerConfig) -> WorldResult<()> => |p| p.set_config(cfg);
        pub(crate) fn reset_warm_start(&mut self) => |p| p.reset_warm_start();
        pub(crate) fn plan_from_state(&mut self, state: &RolloutState) -> WorldResult<PlanResult> => |p| p.plan_from_state(state);
    }
}

/// Batched rollout engine wrapper driven asynchronously on WebGPU via `folo_gpu::download_many_async`.
pub(crate) enum BatchedWorldEngine {
    Pixel(Box<BatchedRolloutEngine<SharedModel<FlowWorldModel>>>),
    Latent(Box<BatchedRolloutEngine<SharedModel<LatentFlowWorldModel>>>),
}

impl BatchedWorldEngine {
    delegate_pl! {
        pub(crate) fn batch_size(&self) -> usize => |e| e.batch_size();
        pub(crate) fn noise_mode(&self) -> BatchedNoiseMode => |e| e.noise_mode();
        pub(crate) fn set_noise_mode(&mut self, mode: BatchedNoiseMode) => |e| e.set_noise_mode(mode);
        pub(crate) fn set_sample_config(&mut self, cfg: SampleConfig) -> WorldResult<()> => |e| e.set_sample_config(cfg);
        pub(crate) fn state(&self) -> &BatchedRolloutState => |e| e.state();
        pub(crate) fn reset_from_rollout_state(&mut self, state: &RolloutState) -> WorldResult<()> => |e| e.reset_from_rollout_state(state);
        pub(crate) fn fork_state(&self) -> BatchedRolloutState => |e| e.fork_state();
        pub(crate) fn restore_state(&mut self, state: BatchedRolloutState) -> WorldResult<()> => |e| e.restore_state(state);
        pub(crate) fn select_branches(&mut self, branch_indices: &[usize]) -> WorldResult<()> => |e| e.select_branches(branch_indices);
        pub(crate) fn step_batch_latents(&mut self, actions: &[Action]) -> WorldResult<BatchedRolloutStep> => |e| e.step_batch_latents(actions);
    }
}
