//! Unified pixel-space and latent-space rollout engine enum behind [`super::WorldRuntime`].

use folo_core::Device;
use folo_data::Image;
use folo_data::world::Action;
use folo_world::{
    FlowWorldModel, LatentFlowWorldModel, Result as WorldResult, RolloutEngine, RolloutState, RolloutStep,
    SampleConfig, WorldModel, WorldModelConfig,
};

/// Dispatches [`super::WorldRuntime`] operations transparently across pixel-space
/// (`RolloutEngine<FlowWorldModel>`) and VAE latent-space (`RolloutEngine<LatentFlowWorldModel>`) models.
pub(crate) enum WorldEngine {
    Pixel(Box<RolloutEngine<FlowWorldModel>>),
    Latent(Box<RolloutEngine<LatentFlowWorldModel>>),
}

impl WorldEngine {
    pub(crate) fn pixel(engine: RolloutEngine<FlowWorldModel>) -> Self {
        Self::Pixel(Box::new(engine))
    }

    pub(crate) fn latent(engine: RolloutEngine<LatentFlowWorldModel>) -> Self {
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

    #[cfg(test)]
    pub(crate) fn state(&self) -> &RolloutState {
        match self {
            Self::Pixel(e) => e.state(),
            Self::Latent(e) => e.state(),
        }
    }
}
