//! Unified pixel-space and latent-space rollout, temporal-detection, and planner engine enums behind
//! [`super::OmniRuntime`].

use std::sync::Arc;

use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::Image;
use folo_data::world::{Action, ActionSpace};
use folo_nn::Module;
use folo_omni::{
    FoloOmniModel, LatentOmniModel, OmniActorCritic, OmniModel, OmniModelConfig, OmniPerceptionContext,
    OmniPlanner, OmniPlannerConfig, OmniRolloutEngine, OmniRolloutState, OmniRolloutStep, OmniSampleOutput,
    Result as OmniResult, TemporalDetectEngine, TemporalDetectOutput, sample_next_frame_omni,
};
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::NmsConfig;
use folo_world::{
    PlanResult, SampleConfig, SpatialCodec, VelocityOutput, WorldModel, WorldModelConfig,
    image_to_neg_one_tensor,
};

use crate::detector::err;

/// Reference-counted [`OmniModel`] wrapper so [`OmniRolloutEngine`], [`TemporalDetectEngine`], and
/// [`OmniPlanner`] share the exact same CPU/WebGPU weights with zero buffer duplication.
pub(crate) struct SharedOmniModel<M>(Arc<M>);

impl<M> SharedOmniModel<M> {
    pub(crate) fn new(model: M) -> Self {
        Self(Arc::new(model))
    }
}

impl<M> Clone for SharedOmniModel<M> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl<M: OmniModel + 'static> Module for SharedOmniModel<M> {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("", self.0.as_ref());
    }
}

impl<M: OmniModel + 'static> WorldModel for SharedOmniModel<M> {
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
    ) -> folo_world::Result<VelocityOutput> {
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
    ) -> folo_world::Result<VelocityOutput> {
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

impl<M: OmniModel + 'static> OmniModel for SharedOmniModel<M> {
    #[inline]
    fn omni_model(&self) -> &FoloOmniModel {
        self.0.omni_model()
    }
}

pub(crate) struct OmniEngineParts<M: OmniModel + 'static> {
    pub(crate) rollout: OmniRolloutEngine<SharedOmniModel<M>>,
    pub(crate) temporal: TemporalDetectEngine<SharedOmniModel<M>>,
}

/// Dispatches [`super::OmniRuntime`] operations transparently across pixel-space (`FoloOmniModel`)
/// and VAE latent-space (`LatentOmniModel`) models.
pub(crate) enum OmniEngine {
    Pixel(Box<OmniEngineParts<FoloOmniModel>>),
    Latent(Box<OmniEngineParts<LatentOmniModel>>),
}

impl OmniEngine {
    pub(crate) fn pixel(
        model: SharedOmniModel<FoloOmniModel>,
        sample_cfg: SampleConfig,
        seed: u64,
    ) -> OmniResult<Self> {
        let rollout = OmniRolloutEngine::new(model.clone(), sample_cfg, seed)?;
        let temporal = TemporalDetectEngine::new(model, NmsConfig::default(), DEFAULT_IOU_FUSION_ALPHA)?;
        Ok(Self::Pixel(Box::new(OmniEngineParts { rollout, temporal })))
    }

    pub(crate) fn latent(
        model: SharedOmniModel<LatentOmniModel>,
        sample_cfg: SampleConfig,
        seed: u64,
    ) -> OmniResult<Self> {
        let rollout = OmniRolloutEngine::new(model.clone(), sample_cfg, seed)?;
        let temporal = TemporalDetectEngine::new(model, NmsConfig::default(), DEFAULT_IOU_FUSION_ALPHA)?;
        Ok(Self::Latent(Box::new(OmniEngineParts { rollout, temporal })))
    }

    pub(crate) fn omni_model(&self) -> &FoloOmniModel {
        match self {
            Self::Pixel(p) => p.rollout.omni_model(),
            Self::Latent(p) => p.rollout.omni_model(),
        }
    }

    pub(crate) fn omni_config(&self) -> &OmniModelConfig {
        self.omni_model().config()
    }

    pub(crate) fn world_config(&self) -> &WorldModelConfig {
        match self {
            Self::Pixel(p) => p.rollout.model().config(),
            Self::Latent(p) => p.rollout.model().config(),
        }
    }

    pub(crate) fn device(&self) -> Device {
        match self {
            Self::Pixel(p) => p.rollout.device(),
            Self::Latent(p) => p.rollout.device(),
        }
    }

    pub(crate) fn dtype(&self) -> DType {
        match self {
            Self::Pixel(p) => p.rollout.dtype(),
            Self::Latent(p) => p.rollout.dtype(),
        }
    }

    pub(crate) fn codec(&self) -> &dyn SpatialCodec {
        match self {
            Self::Pixel(p) => p.rollout.model().codec(),
            Self::Latent(p) => p.rollout.model().codec(),
        }
    }

    pub(crate) fn supports_action_history(&self) -> bool {
        match self {
            Self::Pixel(p) => p.rollout.model().supports_action_history(),
            Self::Latent(p) => p.rollout.model().supports_action_history(),
        }
    }

    pub(crate) fn memory_shape(&self, batch: usize, latent_hw: [usize; 2]) -> Option<[usize; 4]> {
        match self {
            Self::Pixel(p) => p.rollout.model().memory_shape(batch, latent_hw),
            Self::Latent(p) => p.rollout.model().memory_shape(batch, latent_hw),
        }
    }

    pub(crate) fn sample_config(&self) -> &SampleConfig {
        match self {
            Self::Pixel(p) => p.rollout.sample_config(),
            Self::Latent(p) => p.rollout.sample_config(),
        }
    }

    pub(crate) fn set_sample_config(&mut self, cfg: SampleConfig) -> OmniResult<()> {
        match self {
            Self::Pixel(p) => p.rollout.set_sample_config(cfg),
            Self::Latent(p) => p.rollout.set_sample_config(cfg),
        }
    }

    pub(crate) fn reset_rollout_frames(&mut self, frames: &[Image], seed: Option<u64>) -> OmniResult<()> {
        match self {
            Self::Pixel(p) => p.rollout.reset_frames(frames, seed),
            Self::Latent(p) => p.rollout.reset_frames(frames, seed),
        }
    }

    pub(crate) fn fork_rollout_state(&self) -> OmniRolloutState {
        match self {
            Self::Pixel(p) => p.rollout.fork_state(),
            Self::Latent(p) => p.rollout.fork_state(),
        }
    }

    pub(crate) fn rollout_state(&self) -> &OmniRolloutState {
        match self {
            Self::Pixel(p) => p.rollout.state(),
            Self::Latent(p) => p.rollout.state(),
        }
    }

    pub(crate) fn restore_rollout_state(&mut self, state: &OmniRolloutState) -> OmniResult<()> {
        match self {
            Self::Pixel(p) => p.rollout.restore_state(state),
            Self::Latent(p) => p.rollout.restore_state(state),
        }
    }

    pub(crate) fn step_rollout_with_config(
        &mut self,
        action: &Action,
        cfg: &SampleConfig,
    ) -> OmniResult<OmniRolloutStep> {
        match self {
            Self::Pixel(p) => p.rollout.step_with_config(action, cfg),
            Self::Latent(p) => p.rollout.step_with_config(action, cfg),
        }
    }

    pub(crate) fn reset_temporal_cpu(
        &mut self,
        frame: &Image,
        seed: u64,
    ) -> OmniResult<TemporalDetectOutput> {
        match self {
            Self::Pixel(p) => {
                p.temporal.set_nms_config(NmsConfig::default());
                p.temporal.reset(frame, seed)
            }
            Self::Latent(p) => {
                p.temporal.set_nms_config(NmsConfig::default());
                p.temporal.reset(frame, seed)
            }
        }
    }

    pub(crate) fn detect_next_temporal_cpu(
        &mut self,
        frame: &Image,
        prev_action: Option<&Action>,
        nms: NmsConfig,
        use_predictive_fusion: bool,
        sample_cfg: SampleConfig,
    ) -> OmniResult<TemporalDetectOutput> {
        fn run<M: OmniModel + 'static>(
            p: &mut OmniEngineParts<M>,
            frame: &Image,
            prev_action: Option<&Action>,
            nms: NmsConfig,
            use_predictive_fusion: bool,
            sample_cfg: SampleConfig,
        ) -> OmniResult<TemporalDetectOutput> {
            p.temporal.set_nms_config(nms);
            p.temporal.set_use_predictive_fusion(use_predictive_fusion);
            let prev_sc = *p.temporal.sample_config();
            p.temporal.set_sample_config(sample_cfg)?;
            let res = p.temporal.detect_next(frame, prev_action);
            let _ = p.temporal.set_sample_config(prev_sc);
            res
        }
        match self {
            Self::Pixel(p) => run(p, frame, prev_action, nms, use_predictive_fusion, sample_cfg),
            Self::Latent(p) => run(p, frame, prev_action, nms, use_predictive_fusion, sample_cfg),
        }
    }

    pub(crate) fn temporal_sample_config(&self) -> SampleConfig {
        match self {
            Self::Pixel(p) => *p.temporal.sample_config(),
            Self::Latent(p) => *p.temporal.sample_config(),
        }
    }

    /// Encode a single RGB [`Image`] (matching `model.config().image_size`) into `[1, C_z, H_op, W_op]`
    /// on the model's `(device, dtype)`.
    pub(crate) fn encode_single_frame(&self, frame: &Image) -> Result<Tensor, String> {
        let device = self.device();
        let dtype = self.dtype();
        let neg1 = image_to_neg_one_tensor(frame, device, dtype).map_err(err)?;
        let codec = self.codec();
        if codec.is_pixel_identity() {
            return Ok(neg1);
        }
        let _ng = no_grad();
        with_autocast(false, || -> Result<Tensor, String> {
            let pixels_01 = neg1.add_scalar(1.0).and_then(|t| t.mul_scalar(0.5)).map_err(err)?;
            let mut lat = codec.encode(&pixels_01).map_err(err)?;
            if lat.dtype() != dtype {
                lat = lat.to_dtype(dtype).map_err(err)?;
            }
            if lat.device() != device {
                lat = lat.to_device(device).map_err(err)?;
            }
            Ok(lat)
        })
    }

    /// Run `sample_next_frame_omni` on the underlying pixel or latent model (used by the non-blocking
    /// WebGPU async temporal prior step).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sample_next_frame(
        &self,
        context: &Tensor,
        action: &Tensor,
        z0: &Tensor,
        memory: Option<&Tensor>,
        cached_ctx: Option<&OmniPerceptionContext>,
        cfg: &SampleConfig,
        emit_future: bool,
    ) -> OmniResult<OmniSampleOutput> {
        match self {
            Self::Pixel(p) => sample_next_frame_omni(
                p.rollout.model(),
                context,
                action,
                z0,
                memory,
                cached_ctx,
                cfg,
                emit_future,
            ),
            Self::Latent(p) => sample_next_frame_omni(
                p.rollout.model(),
                context,
                action,
                z0,
                memory,
                cached_ctx,
                cfg,
                emit_future,
            ),
        }
    }

    /// Build a cached [`CachedOmniPlanner`] sharing the exact same underlying model weights (`Arc` clone).
    pub(crate) fn new_planner(
        &self,
        sample_cfg: SampleConfig,
        action_space: ActionSpace,
        config: OmniPlannerConfig,
        actor_critic: Option<OmniActorCritic>,
    ) -> OmniResult<CachedOmniPlanner> {
        match self {
            Self::Pixel(p) => {
                let mut pl = OmniPlanner::new(p.rollout.model().clone(), sample_cfg, action_space, config)?;
                if let Some(ac) = actor_critic {
                    pl.set_actor_critic(Some(ac))?;
                }
                Ok(CachedOmniPlanner::Pixel(Box::new(pl)))
            }
            Self::Latent(p) => {
                let mut pl = OmniPlanner::new(p.rollout.model().clone(), sample_cfg, action_space, config)?;
                if let Some(ac) = actor_critic {
                    pl.set_actor_critic(Some(ac))?;
                }
                Ok(CachedOmniPlanner::Latent(Box::new(pl)))
            }
        }
    }
}

/// Cached [`OmniPlanner`] wrapper sharing weights with [`OmniEngine`] via `Arc`.
pub(crate) enum CachedOmniPlanner {
    Pixel(Box<OmniPlanner<SharedOmniModel<FoloOmniModel>>>),
    Latent(Box<OmniPlanner<SharedOmniModel<LatentOmniModel>>>),
}

impl CachedOmniPlanner {
    pub(crate) fn set_actor_critic(&mut self, ac: Option<OmniActorCritic>) -> OmniResult<()> {
        match self {
            Self::Pixel(p) => p.set_actor_critic(ac),
            Self::Latent(p) => p.set_actor_critic(ac),
        }
    }
    pub(crate) fn batch_size(&self) -> usize {
        match self {
            Self::Pixel(p) => p.engine().batch_size(),
            Self::Latent(p) => p.engine().batch_size(),
        }
    }

    pub(crate) fn seed(&self) -> u64 {
        match self {
            Self::Pixel(p) => p.config().planner.seed,
            Self::Latent(p) => p.config().planner.seed,
        }
    }

    pub(crate) fn set_sample_config(&mut self, cfg: SampleConfig) -> OmniResult<()> {
        match self {
            Self::Pixel(p) => p.engine_mut().set_sample_config(cfg),
            Self::Latent(p) => p.engine_mut().set_sample_config(cfg),
        }
    }

    pub(crate) fn set_config(&mut self, cfg: OmniPlannerConfig) -> OmniResult<()> {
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

    pub(crate) fn plan_from_state(&mut self, state: &OmniRolloutState) -> OmniResult<PlanResult> {
        match self {
            Self::Pixel(p) => p.plan_from_state(state),
            Self::Latent(p) => p.plan_from_state(state),
        }
    }
}
