//! Unified pixel-space and latent-space rollout, batched-rollout, and planner engine enums behind
//! [`super::WorldRuntime`].

use std::sync::Arc;

use folo_core::{DType, Device, Tensor};
use folo_data::Image;
use folo_data::world::{Action, ActionSpace};
use folo_nn::Module;
use folo_world::{
    BatchedNoiseMode, BatchedRolloutEngine, BatchedRolloutState, BatchedRolloutStep, FlowWorldModel,
    LatentFlowWorldModel, PlanResult, PlannerConfig, Result as WorldResult, RolloutEngine, RolloutState,
    RolloutStep, SampleConfig, SpatialCodec, VelocityOutput, WorldModel, WorldModelConfig, WorldPlanner,
};

/// Reference-counted [`WorldModel`] wrapper so [`RolloutEngine`] and [`BatchedRolloutEngine`] /
/// [`WorldPlanner`] share the exact same CPU/WebGPU weights with zero buffer duplication.
pub(crate) struct SharedWorldModel<W>(Arc<W>);

impl<W> SharedWorldModel<W> {
    pub(crate) fn new(model: W) -> Self {
        Self(Arc::new(model))
    }
}

impl<W> Clone for SharedWorldModel<W> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl<W: WorldModel + 'static> Module for SharedWorldModel<W> {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("", self.0.as_ref());
    }
}

impl<W: WorldModel + 'static> WorldModel for SharedWorldModel<W> {
    fn config(&self) -> &WorldModelConfig {
        self.0.config()
    }

    fn predict_velocity(
        &self,
        x_t: &Tensor,
        context: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        action: &Tensor,
    ) -> WorldResult<VelocityOutput> {
        self.0.predict_velocity(x_t, context, t, tau, action)
    }

    fn memory_shape(&self, batch: usize, latent_hw: [usize; 2]) -> Option<[usize; 4]> {
        self.0.memory_shape(batch, latent_hw)
    }

    fn predict_velocity_with_memory(
        &self,
        x_t: &Tensor,
        context: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        action: &Tensor,
        memory: Option<&Tensor>,
    ) -> WorldResult<VelocityOutput> {
        self.0.predict_velocity_with_memory(x_t, context, t, tau, action, memory)
    }

    fn supports_action_history(&self) -> bool {
        self.0.supports_action_history()
    }

    fn codec(&self) -> &dyn SpatialCodec {
        self.0.codec()
    }

    fn device(&self) -> Device {
        self.0.device()
    }

    fn weight_dtype(&self) -> DType {
        self.0.weight_dtype()
    }
}

/// Dispatches [`super::WorldRuntime`] operations transparently across pixel-space
/// (`RolloutEngine<SharedWorldModel<FlowWorldModel>>`) and VAE latent-space
/// (`RolloutEngine<SharedWorldModel<LatentFlowWorldModel>>`) models.
pub(crate) enum WorldEngine {
    Pixel(Box<RolloutEngine<SharedWorldModel<FlowWorldModel>>>),
    Latent(Box<RolloutEngine<SharedWorldModel<LatentFlowWorldModel>>>),
}

impl WorldEngine {
    pub(crate) fn pixel(engine: RolloutEngine<SharedWorldModel<FlowWorldModel>>) -> Self {
        Self::Pixel(Box::new(engine))
    }

    pub(crate) fn latent(engine: RolloutEngine<SharedWorldModel<LatentFlowWorldModel>>) -> Self {
        Self::Latent(Box::new(engine))
    }

    pub(crate) fn config(&self) -> &WorldModelConfig {
        match self {
            Self::Pixel(e) => e.model().config(),
            Self::Latent(e) => e.model().config(),
        }
    }

    pub(crate) fn device(&self) -> Device {
        match self {
            Self::Pixel(e) => e.model().device(),
            Self::Latent(e) => e.model().device(),
        }
    }

    pub(crate) fn sample_config(&self) -> &SampleConfig {
        match self {
            Self::Pixel(e) => e.sample_config(),
            Self::Latent(e) => e.sample_config(),
        }
    }

    pub(crate) fn set_sample_config(&mut self, cfg: SampleConfig) -> WorldResult<()> {
        match self {
            Self::Pixel(e) => e.set_sample_config(cfg),
            Self::Latent(e) => e.set_sample_config(cfg),
        }
    }

    pub(crate) fn reset_frames(&mut self, frames: &[Image], seed: Option<u64>) -> WorldResult<()> {
        match self {
            Self::Pixel(e) => e.reset_frames(frames, seed),
            Self::Latent(e) => e.reset_frames(frames, seed),
        }
    }

    pub(crate) fn fork_state(&self) -> RolloutState {
        match self {
            Self::Pixel(e) => e.fork_state(),
            Self::Latent(e) => e.fork_state(),
        }
    }

    pub(crate) fn restore_state(&mut self, state: RolloutState) -> WorldResult<()> {
        match self {
            Self::Pixel(e) => e.restore_state(state),
            Self::Latent(e) => e.restore_state(state),
        }
    }

    pub(crate) fn step_with_config(
        &mut self,
        action: &Action,
        cfg: &SampleConfig,
    ) -> WorldResult<RolloutStep> {
        match self {
            Self::Pixel(e) => e.step_with_config(action, cfg),
            Self::Latent(e) => e.step_with_config(action, cfg),
        }
    }

    /// Build a [`CpuWorldPlanner`] sharing the exact same underlying model weights (`Arc` clone).
    pub(crate) fn new_cpu_planner(
        &self,
        sample_cfg: SampleConfig,
        action_space: ActionSpace,
        config: PlannerConfig,
    ) -> WorldResult<CpuWorldPlanner> {
        match self {
            Self::Pixel(e) => {
                let p = WorldPlanner::new(e.model().clone(), sample_cfg, action_space, config)?;
                Ok(CpuWorldPlanner::Pixel(Box::new(p)))
            }
            Self::Latent(e) => {
                let p = WorldPlanner::new(e.model().clone(), sample_cfg, action_space, config)?;
                Ok(CpuWorldPlanner::Latent(Box::new(p)))
            }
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
            Self::Pixel(e) => {
                let b = BatchedRolloutEngine::new(e.model().clone(), sample_cfg, batch_size, seed)?;
                Ok(BatchedWorldEngine::Pixel(Box::new(b)))
            }
            Self::Latent(e) => {
                let b = BatchedRolloutEngine::new(e.model().clone(), sample_cfg, batch_size, seed)?;
                Ok(BatchedWorldEngine::Latent(Box::new(b)))
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn state(&self) -> &RolloutState {
        match self {
            Self::Pixel(e) => e.state(),
            Self::Latent(e) => e.state(),
        }
    }
}

/// Synchronous [`WorldPlanner`] wrapper used on the CPU backend (native and `wasm32` CPU).
pub(crate) enum CpuWorldPlanner {
    Pixel(Box<WorldPlanner<SharedWorldModel<FlowWorldModel>>>),
    Latent(Box<WorldPlanner<SharedWorldModel<LatentFlowWorldModel>>>),
}

impl CpuWorldPlanner {
    pub(crate) fn batch_size(&self) -> usize {
        match self {
            Self::Pixel(p) => p.engine().batch_size(),
            Self::Latent(p) => p.engine().batch_size(),
        }
    }

    pub(crate) fn seed(&self) -> u64 {
        match self {
            Self::Pixel(p) => p.config().seed,
            Self::Latent(p) => p.config().seed,
        }
    }

    pub(crate) fn set_sample_config(&mut self, cfg: SampleConfig) -> WorldResult<()> {
        match self {
            Self::Pixel(p) => p.engine_mut().set_sample_config(cfg),
            Self::Latent(p) => p.engine_mut().set_sample_config(cfg),
        }
    }

    pub(crate) fn set_config(&mut self, cfg: PlannerConfig) -> WorldResult<()> {
        match self {
            Self::Pixel(p) => p.set_config(cfg),
            Self::Latent(p) => p.set_config(cfg),
        }
    }

    pub(crate) fn reset_warm_start(&mut self) {
        match self {
            Self::Pixel(p) => p.reset_warm_start(),
            Self::Latent(p) => p.reset_warm_start(),
        }
    }

    pub(crate) fn plan_from_state(&mut self, state: &RolloutState) -> WorldResult<PlanResult> {
        match self {
            Self::Pixel(p) => p.plan_from_state(state),
            Self::Latent(p) => p.plan_from_state(state),
        }
    }
}

/// Batched rollout engine wrapper driven asynchronously on WebGPU via `folo_gpu::download_many_async`.
pub(crate) enum BatchedWorldEngine {
    Pixel(Box<BatchedRolloutEngine<SharedWorldModel<FlowWorldModel>>>),
    Latent(Box<BatchedRolloutEngine<SharedWorldModel<LatentFlowWorldModel>>>),
}

impl BatchedWorldEngine {
    pub(crate) fn batch_size(&self) -> usize {
        match self {
            Self::Pixel(e) => e.batch_size(),
            Self::Latent(e) => e.batch_size(),
        }
    }

    pub(crate) fn noise_mode(&self) -> BatchedNoiseMode {
        match self {
            Self::Pixel(e) => e.noise_mode(),
            Self::Latent(e) => e.noise_mode(),
        }
    }

    pub(crate) fn set_noise_mode(&mut self, mode: BatchedNoiseMode) {
        match self {
            Self::Pixel(e) => e.set_noise_mode(mode),
            Self::Latent(e) => e.set_noise_mode(mode),
        }
    }

    pub(crate) fn set_sample_config(&mut self, cfg: SampleConfig) -> WorldResult<()> {
        match self {
            Self::Pixel(e) => e.set_sample_config(cfg),
            Self::Latent(e) => e.set_sample_config(cfg),
        }
    }

    pub(crate) fn state(&self) -> &BatchedRolloutState {
        match self {
            Self::Pixel(e) => e.state(),
            Self::Latent(e) => e.state(),
        }
    }

    pub(crate) fn reset_from_rollout_state(&mut self, state: &RolloutState) -> WorldResult<()> {
        match self {
            Self::Pixel(e) => e.reset_from_rollout_state(state),
            Self::Latent(e) => e.reset_from_rollout_state(state),
        }
    }

    pub(crate) fn fork_state(&self) -> BatchedRolloutState {
        match self {
            Self::Pixel(e) => e.fork_state(),
            Self::Latent(e) => e.fork_state(),
        }
    }

    pub(crate) fn restore_state(&mut self, state: BatchedRolloutState) -> WorldResult<()> {
        match self {
            Self::Pixel(e) => e.restore_state(state),
            Self::Latent(e) => e.restore_state(state),
        }
    }

    pub(crate) fn select_branches(&mut self, branch_indices: &[usize]) -> WorldResult<()> {
        match self {
            Self::Pixel(e) => e.select_branches(branch_indices),
            Self::Latent(e) => e.select_branches(branch_indices),
        }
    }

    pub(crate) fn step_batch_latents(&mut self, actions: &[Action]) -> WorldResult<BatchedRolloutStep> {
        match self {
            Self::Pixel(e) => e.step_batch_latents(actions),
            Self::Latent(e) => e.step_batch_latents(actions),
        }
    }
}
