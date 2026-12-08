//! `FoloOmniBenchEntry`: clean adapter implementing [`folo_bench::omni::OmniEntry`] for any loaded
//! [`folo_omni::FoloOmniModel`] across all 6 evaluation axes (clean detection, temporal stress
//! recovery, anticipatory forecast, world fidelity + pixel/object ACS + reward/done, speed, and
//! optional closed-loop MPC planning).

use std::time::Instant;

use folo_api::OmniPlanObjective;
use folo_bench::omni::{OmniBenchError, OmniEntry, OmniStepOut, Result as BenchResult};
use folo_bench::world::WorldRolloutContext;
use folo_data::Image;
use folo_data::world::{Action, ActionSpace};
use folo_omni::{
    FoloOmniModel, OmniModel, OmniPlanner, OmniPlannerConfig, OmniRolloutEngine, TemporalDetectEngine,
};
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::{Detection, NmsConfig};
use folo_world::{PlannerConfig, PlannerKind, SampleConfig};

use crate::world::rollout::fit_frame;

use super::SharedOmniModel;

/// Adapter bridging a loaded [`FoloOmniModel`] (shared via [`SharedOmniModel`]) to
/// [`folo_bench::omni::OmniEntry`].
pub(super) struct FoloOmniBenchEntry {
    name: String,
    model: SharedOmniModel,
    rollout: OmniRolloutEngine<SharedOmniModel>,
    temporal: TemporalDetectEngine<SharedOmniModel>,
    temporal_primed: bool,
    last_ctx: Option<WorldRolloutContext>,
    planner: Option<OmniPlanner<SharedOmniModel>>,
    sample_cfg: SampleConfig,
    nms: NmsConfig,
    iou_alpha: f32,
    target_size: [u32; 2],
    seed: u64,
}

impl FoloOmniBenchEntry {
    /// Construct a benchmark entry sharing `model` across stateless detection, autoregressive
    /// rollouts, streaming temporal detection, and optional closed-loop MPC planning.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        name: String,
        model: FoloOmniModel,
        sample_cfg: SampleConfig,
        nms: NmsConfig,
        action_space: &ActionSpace,
        enable_mpc: bool,
        seed: u64,
    ) -> folo_omni::Result<Self> {
        let [w, h] = model.config().image_size;
        let target_size = [w as u32, h as u32];
        let shared = SharedOmniModel::new(model);
        let rollout = OmniRolloutEngine::new(shared.clone(), sample_cfg, seed)?;
        let temporal = TemporalDetectEngine::new(shared.clone(), nms.clone(), DEFAULT_IOU_FUSION_ALPHA)?;
        let planner = if enable_mpc {
            let kind = match action_space {
                ActionSpace::Discrete { .. } => PlannerKind::BeamSearch,
                ActionSpace::Continuous { .. } => PlannerKind::Cem,
            };
            let pcfg = PlannerConfig {
                kind,
                horizon: 3,
                beam_width: 3,
                num_samples: 8,
                num_elites: 2,
                iterations: 2,
                seed,
                ..PlannerConfig::default()
            };
            let ocfg = OmniPlannerConfig::new(pcfg, vec![OmniPlanObjective::NeuralReward { weight: 1.0 }])
                .with_nms(nms.clone())
                .with_iou_alpha(DEFAULT_IOU_FUSION_ALPHA);
            Some(OmniPlanner::new(shared.clone(), sample_cfg, action_space.clone(), ocfg)?)
        } else {
            None
        };
        Ok(Self {
            name,
            model: shared,
            rollout,
            temporal,
            temporal_primed: false,
            last_ctx: None,
            planner,
            sample_cfg,
            nms,
            iou_alpha: DEFAULT_IOU_FUSION_ALPHA,
            target_size,
            seed,
        })
    }

    fn prime_temporal_if_needed(&mut self) -> BenchResult<()> {
        if self.temporal_primed {
            return Ok(());
        }
        let ctx = self.last_ctx.as_ref().ok_or_else(|| {
            OmniBenchError::Entry("FoloOmniBenchEntry::step_observe called before reset()".into())
        })?;
        if ctx.context_frames.is_empty() {
            return Err(OmniBenchError::Entry("WorldRolloutContext has no context frames".into()));
        }
        let first = fit_frame(ctx.context_frames[0].clone(), self.target_size);
        let _ = self
            .temporal
            .reset(&first, self.seed ^ ctx.episode_seed)
            .map_err(|e| OmniBenchError::Entry(e.to_string()))?;
        for i in 1..ctx.context_frames.len() {
            let f = fit_frame(ctx.context_frames[i].clone(), self.target_size);
            let act = ctx.context_actions.get(i - 1);
            let _ = self.temporal.detect_next(&f, act).map_err(|e| OmniBenchError::Entry(e.to_string()))?;
        }
        self.temporal_primed = true;
        Ok(())
    }
}

impl OmniEntry for FoloOmniBenchEntry {
    fn name(&self) -> &str {
        &self.name
    }

    fn detect_static(&mut self, frame: &Image) -> BenchResult<(Vec<Detection>, f64)> {
        let fitted = fit_frame(frame.clone(), self.target_size);
        let t0 = Instant::now();
        let dets = self
            .model
            .omni_model()
            .detect_image(&fitted, &self.nms, self.iou_alpha)
            .map_err(|e| OmniBenchError::Entry(e.to_string()))?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok((dets, ms))
    }

    fn reset(&mut self, ctx: &WorldRolloutContext) -> BenchResult<()> {
        let frames: Vec<Image> =
            ctx.context_frames.iter().map(|f| fit_frame(f.clone(), self.target_size)).collect();
        self.rollout
            .reset_frames_with_actions(&frames, &ctx.context_actions, Some(self.seed ^ ctx.episode_seed))
            .map_err(|e| OmniBenchError::Entry(e.to_string()))?;
        self.last_ctx = Some(ctx.clone());
        self.temporal_primed = false;
        Ok(())
    }

    fn step_observe(
        &mut self,
        observed_frame: &Image,
        prev_action: Option<&Action>,
    ) -> BenchResult<Vec<Detection>> {
        self.prime_temporal_if_needed()?;
        let fitted = fit_frame(observed_frame.clone(), self.target_size);
        let out = self
            .temporal
            .detect_next(&fitted, prev_action)
            .map_err(|e| OmniBenchError::Entry(e.to_string()))?;
        Ok(out.detections)
    }

    fn step_rollout(&mut self, action: &Action) -> BenchResult<OmniStepOut> {
        let t0 = Instant::now();
        let step = self.rollout.step(action).map_err(|e| OmniBenchError::Entry(e.to_string()))?;
        let frame = step.frame_image().map_err(|e| OmniBenchError::Entry(e.to_string()))?;
        let anticipated_detections = step
            .anticipated_detections(self.model.omni_model(), &self.nms, self.iou_alpha)
            .map_err(|e| OmniBenchError::Entry(e.to_string()))?;
        let reward = step.reward().map_err(|e| OmniBenchError::Entry(e.to_string()))?;
        let done = step.done().map_err(|e| OmniBenchError::Entry(e.to_string()))?;
        let step_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(OmniStepOut {
            frame: Some(frame),
            detections: Vec::new(),
            anticipated_detections,
            reward,
            done,
            step_ms,
        })
    }

    fn fork(&self) -> Option<Box<dyn OmniEntry>> {
        let mut rollout = OmniRolloutEngine::new(self.model.clone(), self.sample_cfg, self.seed).ok()?;
        rollout.restore_state(&self.rollout.fork_state()).ok()?;
        let temporal =
            TemporalDetectEngine::new(self.model.clone(), self.nms.clone(), self.iou_alpha).ok()?;
        Some(Box::new(Self {
            name: self.name.clone(),
            model: self.model.clone(),
            rollout,
            temporal,
            temporal_primed: false,
            last_ctx: self.last_ctx.clone(),
            planner: None,
            sample_cfg: self.sample_cfg,
            nms: self.nms.clone(),
            iou_alpha: self.iou_alpha,
            target_size: self.target_size,
            seed: self.seed,
        }))
    }

    fn plan_action(
        &mut self,
        ctx: &WorldRolloutContext,
        _env_name: &str,
    ) -> BenchResult<Option<(Action, f64)>> {
        let Some(ref mut planner) = self.planner else {
            return Ok(None);
        };
        let frames: Vec<Image> =
            ctx.context_frames.iter().map(|f| fit_frame(f.clone(), self.target_size)).collect();
        let t0 = Instant::now();
        let res = planner
            .plan_from_context_frames_with_actions(&frames, &ctx.context_actions)
            .map_err(|e| OmniBenchError::Entry(e.to_string()))?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(Some((res.best_action, ms)))
    }
}
