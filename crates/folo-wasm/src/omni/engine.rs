//! Unified pixel-space and latent-space rollout, temporal-detection, and planner engine enums behind
//! [`super::OmniRuntime`].

use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::Image;
use folo_data::world::{Action, ActionSpace};
use folo_omni::{
    FoloOmniModel, LatentOmniModel, OmniActorCritic, OmniModel, OmniModelConfig, OmniPerceptionContext,
    OmniPlanner, OmniPlannerConfig, OmniRolloutEngine, OmniRolloutState, OmniRolloutStep, OmniSampleOutput,
    Result as OmniResult, TemporalDetectEngine, TemporalDetectOutput, sample_next_frame_omni,
};
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::NmsConfig;
use folo_world::{
    PlanResult, SampleConfig, SpatialCodec, WorldModel, WorldModelConfig, image_to_neg_one_tensor,
};

use crate::detector::err;
use crate::runtime::{SharedModel, dispatch_pl};

pub(crate) struct OmniEngineParts<M: OmniModel + 'static> {
    pub(crate) rollout: OmniRolloutEngine<SharedModel<M>>,
    pub(crate) temporal: TemporalDetectEngine<SharedModel<M>>,
}

impl<M: OmniModel + 'static> OmniEngineParts<M> {
    fn new(model: SharedModel<M>, sample_cfg: SampleConfig, seed: u64) -> OmniResult<Box<Self>> {
        let rollout = OmniRolloutEngine::new(model.clone(), sample_cfg, seed)?;
        let temporal = TemporalDetectEngine::new(model, NmsConfig::default(), DEFAULT_IOU_FUSION_ALPHA)?;
        Ok(Box::new(Self { rollout, temporal }))
    }

    fn detect_next_temporal_cpu(
        &mut self,
        frame: &Image,
        prev_action: Option<&Action>,
        nms: NmsConfig,
        use_predictive_fusion: bool,
        sample_cfg: SampleConfig,
    ) -> OmniResult<TemporalDetectOutput> {
        self.temporal.set_nms_config(nms);
        self.temporal.set_use_predictive_fusion(use_predictive_fusion);
        let prev_sc = *self.temporal.sample_config();
        self.temporal.set_sample_config(sample_cfg)?;
        let res = self.temporal.detect_next(frame, prev_action);
        let _ = self.temporal.set_sample_config(prev_sc);
        res
    }
}

/// Dispatches [`super::OmniRuntime`] operations transparently across pixel-space and VAE latent-space models.
pub(crate) enum OmniEngine {
    Pixel(Box<OmniEngineParts<FoloOmniModel>>),
    Latent(Box<OmniEngineParts<LatentOmniModel>>),
}

impl OmniEngine {
    pub(crate) fn pixel(
        model: SharedModel<FoloOmniModel>,
        sample_cfg: SampleConfig,
        seed: u64,
    ) -> OmniResult<Self> {
        Ok(Self::Pixel(OmniEngineParts::new(model, sample_cfg, seed)?))
    }

    pub(crate) fn latent(
        model: SharedModel<LatentOmniModel>,
        sample_cfg: SampleConfig,
        seed: u64,
    ) -> OmniResult<Self> {
        Ok(Self::Latent(OmniEngineParts::new(model, sample_cfg, seed)?))
    }

    pub(crate) fn omni_model(&self) -> &FoloOmniModel {
        dispatch_pl!(self, p => p.rollout.omni_model())
    }
    pub(crate) fn omni_config(&self) -> &OmniModelConfig {
        self.omni_model().config()
    }
    pub(crate) fn world_config(&self) -> &WorldModelConfig {
        dispatch_pl!(self, p => p.rollout.model().config())
    }
    pub(crate) fn device(&self) -> Device {
        dispatch_pl!(self, p => p.rollout.device())
    }
    pub(crate) fn dtype(&self) -> DType {
        dispatch_pl!(self, p => p.rollout.dtype())
    }
    pub(crate) fn codec(&self) -> &dyn SpatialCodec {
        dispatch_pl!(self, p => p.rollout.model().codec())
    }
    pub(crate) fn supports_action_history(&self) -> bool {
        dispatch_pl!(self, p => p.rollout.model().supports_action_history())
    }
    pub(crate) fn memory_shape(&self, batch: usize, latent_hw: [usize; 2]) -> Option<[usize; 4]> {
        dispatch_pl!(self, p => p.rollout.model().memory_shape(batch, latent_hw))
    }
    pub(crate) fn sample_config(&self) -> &SampleConfig {
        dispatch_pl!(self, p => p.rollout.sample_config())
    }
    pub(crate) fn set_sample_config(&mut self, cfg: SampleConfig) -> OmniResult<()> {
        dispatch_pl!(self, p => p.rollout.set_sample_config(cfg))
    }
    pub(crate) fn reset_rollout_frames(&mut self, frames: &[Image], seed: Option<u64>) -> OmniResult<()> {
        dispatch_pl!(self, p => p.rollout.reset_frames(frames, seed))
    }
    pub(crate) fn fork_rollout_state(&self) -> OmniRolloutState {
        dispatch_pl!(self, p => p.rollout.fork_state())
    }
    pub(crate) fn rollout_state(&self) -> &OmniRolloutState {
        dispatch_pl!(self, p => p.rollout.state())
    }
    pub(crate) fn restore_rollout_state(&mut self, state: &OmniRolloutState) -> OmniResult<()> {
        dispatch_pl!(self, p => p.rollout.restore_state(state))
    }
    pub(crate) fn step_rollout_with_config(
        &mut self,
        action: &Action,
        cfg: &SampleConfig,
    ) -> OmniResult<OmniRolloutStep> {
        dispatch_pl!(self, p => p.rollout.step_with_config(action, cfg))
    }
    pub(crate) fn reset_temporal_cpu(
        &mut self,
        frame: &Image,
        seed: u64,
    ) -> OmniResult<TemporalDetectOutput> {
        dispatch_pl!(self, p => {
            p.temporal.set_nms_config(NmsConfig::default());
            p.temporal.reset(frame, seed)
        })
    }
    pub(crate) fn detect_next_temporal_cpu(
        &mut self,
        frame: &Image,
        prev_action: Option<&Action>,
        nms: NmsConfig,
        use_predictive_fusion: bool,
        sample_cfg: SampleConfig,
    ) -> OmniResult<TemporalDetectOutput> {
        dispatch_pl!(self, p => p.detect_next_temporal_cpu(frame, prev_action, nms, use_predictive_fusion, sample_cfg))
    }
    pub(crate) fn temporal_sample_config(&self) -> SampleConfig {
        dispatch_pl!(self, p => *p.temporal.sample_config())
    }
    pub(crate) fn temporal_rollout_state(&self) -> &OmniRolloutState {
        dispatch_pl!(self, p => p.temporal.rollout_state())
    }

    /// Encode a single RGB [`Image`] into the perception encoder's input space:
    /// full-resolution `[-1, 1]` RGB when `pixel_perception == true`, otherwise dynamics latent space.
    pub(crate) fn encode_perception_frame(&self, frame: &Image) -> Result<Tensor, String> {
        if self.omni_config().pixel_perception {
            image_to_neg_one_tensor(frame, self.device(), self.dtype()).map_err(err)
        } else {
            self.encode_single_frame(frame)
        }
    }

    /// Encode a single RGB [`Image`] into `(dynamics_latent, perception_input)` without duplicating
    /// host-to-device RGB upload when `pixel_perception == true`.
    pub(crate) fn encode_frame_pair(&self, frame: &Image) -> Result<(Tensor, Tensor), String> {
        let (device, dtype) = (self.device(), self.dtype());
        let neg1 = image_to_neg_one_tensor(frame, device, dtype).map_err(err)?;
        let codec = self.codec();
        if codec.is_pixel_identity() {
            return Ok((neg1.clone(), neg1));
        }
        let _ng = no_grad();
        let lat = with_autocast(false, || -> Result<Tensor, String> {
            let pixels_01 = neg1.add_scalar(1.0).and_then(|t| t.mul_scalar(0.5)).map_err(err)?;
            let mut lat = codec.encode(&pixels_01).map_err(err)?;
            if lat.dtype() != dtype {
                lat = lat.to_dtype(dtype).map_err(err)?;
            }
            if lat.device() != device {
                lat = lat.to_device(device).map_err(err)?;
            }
            Ok(lat)
        })?;
        if self.omni_config().pixel_perception { Ok((lat, neg1)) } else { Ok((lat.clone(), lat)) }
    }

    /// Encode a single RGB [`Image`] (matching `model.config().image_size`) into `[1, C_z, H_op, W_op]`
    /// on the model's `(device, dtype)`.
    pub(crate) fn encode_single_frame(&self, frame: &Image) -> Result<Tensor, String> {
        Ok(self.encode_frame_pair(frame)?.0)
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
        dispatch_pl!(self, p => sample_next_frame_omni(p.rollout.model(), context, action, z0, memory, cached_ctx, cfg, emit_future))
    }

    /// Build a cached [`CachedOmniPlanner`] sharing the exact same underlying model weights (`Arc` clone).
    pub(crate) fn new_planner(
        &self,
        sample_cfg: SampleConfig,
        action_space: ActionSpace,
        config: OmniPlannerConfig,
        actor_critic: Option<OmniActorCritic>,
    ) -> OmniResult<CachedOmniPlanner> {
        fn build<M: OmniModel + 'static>(
            model: SharedModel<M>,
            sample_cfg: SampleConfig,
            action_space: ActionSpace,
            config: OmniPlannerConfig,
            actor_critic: Option<OmniActorCritic>,
        ) -> OmniResult<Box<OmniPlanner<SharedModel<M>>>> {
            let mut pl = OmniPlanner::new(model, sample_cfg, action_space, config)?;
            if let Some(ac) = actor_critic {
                pl.set_actor_critic(Some(ac))?;
            }
            Ok(Box::new(pl))
        }
        match self {
            Self::Pixel(p) => Ok(CachedOmniPlanner::Pixel(build(
                p.rollout.model().clone(),
                sample_cfg,
                action_space,
                config,
                actor_critic,
            )?)),
            Self::Latent(p) => Ok(CachedOmniPlanner::Latent(build(
                p.rollout.model().clone(),
                sample_cfg,
                action_space,
                config,
                actor_critic,
            )?)),
        }
    }
}

/// Cached [`OmniPlanner`] wrapper sharing weights with [`OmniEngine`] via `Arc`.
pub(crate) enum CachedOmniPlanner {
    Pixel(Box<OmniPlanner<SharedModel<FoloOmniModel>>>),
    Latent(Box<OmniPlanner<SharedModel<LatentOmniModel>>>),
}

impl CachedOmniPlanner {
    pub(crate) fn set_actor_critic(&mut self, ac: Option<OmniActorCritic>) -> OmniResult<()> {
        dispatch_pl!(self, p => p.set_actor_critic(ac))
    }
    pub(crate) fn batch_size(&self) -> usize {
        dispatch_pl!(self, p => p.engine().batch_size())
    }
    pub(crate) fn seed(&self) -> u64 {
        dispatch_pl!(self, p => p.config().planner.seed)
    }
    pub(crate) fn set_sample_config(&mut self, cfg: SampleConfig) -> OmniResult<()> {
        dispatch_pl!(self, p => p.engine_mut().set_sample_config(cfg))
    }
    pub(crate) fn set_config(&mut self, cfg: OmniPlannerConfig) -> OmniResult<()> {
        dispatch_pl!(self, p => p.set_config(cfg))
    }
    pub(crate) fn reset_warm_start(&mut self) {
        dispatch_pl!(self, p => p.reset_warm_start())
    }
    pub(crate) fn plan_from_state(&mut self, state: &OmniRolloutState) -> OmniResult<PlanResult> {
        dispatch_pl!(self, p => p.plan_from_state(state))
    }
}
