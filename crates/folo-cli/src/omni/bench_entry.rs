//! `FoloOmniBenchEntry`: clean adapter implementing [`folo_bench::omni::OmniEntry`] for any loaded
//! [`folo_omni::OmniModel`] (pixel-space [`folo_omni::FoloOmniModel`] or VAE latent-space
//! [`folo_omni::LatentOmniModel`]) across all 6 evaluation axes (clean detection, temporal stress
//! recovery, anticipatory forecast, world fidelity + pixel/object ACS + reward/done, speed, and
//! optional closed-loop MPC planning).

use std::time::Instant;

use folo_api::OmniPlanObjective;
use folo_bench::omni::{ClosureFrameDetector, OmniBenchError, OmniEntry, OmniStepOut, Result as BenchResult};
use folo_bench::world::WorldRolloutContext;
use folo_data::Image;
use folo_data::world::{Action, ActionSpace};
use folo_omni::{
    OmniModel, OmniPlanner, OmniPlannerConfig, OmniRolloutEngine, OmniRolloutStep, OmniTrackConfig,
    TemporalDetectEngine,
};
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::{Detection, NmsConfig};
use folo_vision::track::TrackedDetection;
use folo_world::{PlannerConfig, PlannerKind, SampleConfig};

use crate::world::plan::SharedWorldModel;
use crate::world::rollout::fit_frame;

/// Adapter bridging any loaded [`OmniModel`] (shared via [`SharedWorldModel`]) to
/// [`folo_bench::omni::OmniEntry`].
pub(super) struct FoloOmniBenchEntry<M: OmniModel + 'static> {
    name: String,
    model: SharedWorldModel<M>,
    rollout: OmniRolloutEngine<SharedWorldModel<M>>,
    temporal: TemporalDetectEngine<SharedWorldModel<M>>,
    temporal_primed: bool,
    last_ctx: Option<WorldRolloutContext>,
    planner: Option<OmniPlanner<SharedWorldModel<M>>>,
    last_mpc_ep: Option<(u64, usize)>,
    class_remap: Option<Vec<u32>>,
    track_cfg: Option<OmniTrackConfig>,
    sample_cfg: SampleConfig,
    nms: NmsConfig,
    iou_alpha: f32,
    target_size: [u32; 2],
    seed: u64,
}

fn entry_err(e: impl std::fmt::Display) -> OmniBenchError {
    OmniBenchError::Entry(e.to_string())
}

impl<M: OmniModel + 'static> FoloOmniBenchEntry<M> {
    /// Construct a benchmark entry sharing `model` across stateless detection, autoregressive
    /// rollouts, streaming temporal detection, and optional closed-loop MPC planning.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        name: String,
        model: M,
        sample_cfg: SampleConfig,
        nms: NmsConfig,
        action_space: &ActionSpace,
        class_remap: Option<Vec<u32>>,
        enable_mpc: bool,
        seed: u64,
    ) -> folo_omni::Result<Self> {
        let [w, h] = model.omni_model().config().image_size;
        let target_size = [w as u32, h as u32];
        let shared = SharedWorldModel::new(model);
        let rollout = OmniRolloutEngine::new(shared.clone(), sample_cfg, seed)?;
        let temporal = TemporalDetectEngine::new(shared.clone(), nms.clone(), DEFAULT_IOU_FUSION_ALPHA)?;
        let planner = enable_mpc
            .then(|| {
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
                let ocfg =
                    OmniPlannerConfig::new(pcfg, vec![OmniPlanObjective::NeuralReward { weight: 1.0 }])
                        .with_nms(nms.clone())
                        .with_iou_alpha(DEFAULT_IOU_FUSION_ALPHA);
                OmniPlanner::new(shared.clone(), sample_cfg, action_space.clone(), ocfg)
            })
            .transpose()?;
        Ok(Self {
            name,
            model: shared,
            rollout,
            temporal,
            temporal_primed: false,
            last_ctx: None,
            planner,
            last_mpc_ep: None,
            class_remap,
            track_cfg: None,
            sample_cfg,
            nms,
            iou_alpha: DEFAULT_IOU_FUSION_ALPHA,
            target_size,
            seed,
        })
    }

    fn fit(&self, frame: &Image) -> Image {
        fit_frame(frame.clone(), self.target_size)
    }

    fn fit_all(&self, frames: &[Image]) -> Vec<Image> {
        frames.iter().map(|f| self.fit(f)).collect()
    }

    fn remap_detections(&self, dets: &mut [Detection]) {
        if let Some(ref map) = self.class_remap {
            for d in dets {
                if let Some(&canonical) = map.get(d.class as usize) {
                    d.class = canonical;
                }
            }
        }
    }

    fn scale_detections_to(&self, dets: &mut [Detection], to_size: [u32; 2]) {
        if to_size == self.target_size {
            return;
        }
        let sx = to_size[0] as f32 / self.target_size[0].max(1) as f32;
        let sy = to_size[1] as f32 / self.target_size[1].max(1) as f32;
        for d in dets {
            d.bbox = d.bbox.scale(sx, sy).clip(to_size[0] as f32, to_size[1] as f32);
        }
    }

    fn remap_tracks(&self, tracks: &mut [TrackedDetection]) {
        if let Some(ref map) = self.class_remap {
            for t in tracks {
                if let Some(&canonical) = map.get(t.class_id as usize) {
                    t.class_id = canonical;
                }
            }
        }
    }

    /// Attach world-prior-guided [`folo_omni::OmniTracker`] so head-to-head comparisons score
    /// Omni's native tracking identity instead of omitting identity metrics.
    pub(super) fn enable_tracker(&mut self, cfg: OmniTrackConfig) -> folo_omni::Result<()> {
        self.temporal.set_tracker(Some(cfg.clone()))?;
        self.track_cfg = Some(cfg);
        Ok(())
    }

    /// Share this entry's static single-frame detector for head-to-head `Detector + ByteTracker`
    /// comparison without duplicating model weights.
    pub(super) fn static_frame_detector(
        &self,
    ) -> ClosureFrameDetector<impl Fn(&Image) -> BenchResult<(Vec<Detection>, f64)> + 'static> {
        let model = self.model.clone();
        let nms = self.nms.clone();
        let iou_alpha = self.iou_alpha;
        let class_remap = self.class_remap.clone();
        let target_size = self.target_size;
        ClosureFrameDetector::new(move |frame: &Image| {
            let fitted = fit_frame(frame.clone(), target_size);
            let t0 = Instant::now();
            let mut dets = model.omni_model().detect_image(&fitted, &nms, iou_alpha).map_err(entry_err)?;
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            if let Some(ref map) = class_remap {
                for d in &mut dets {
                    if let Some(&canonical) = map.get(d.class as usize) {
                        d.class = canonical;
                    }
                }
            }
            Ok((dets, ms))
        })
    }

    fn prime_temporal_if_needed(&mut self) -> BenchResult<()> {
        if self.temporal_primed {
            return Ok(());
        }
        let ctx = self
            .last_ctx
            .as_ref()
            .ok_or_else(|| entry_err("FoloOmniBenchEntry::step_observe called before reset()"))?;
        let Some(first) = ctx.context_frames.first() else {
            return Err(entry_err("WorldRolloutContext has no context frames"));
        };
        let _ = self.temporal.reset(&self.fit(first), self.seed ^ ctx.episode_seed).map_err(entry_err)?;
        for (i, frame) in ctx.context_frames.iter().enumerate().skip(1) {
            let _ = self
                .temporal
                .detect_next(&self.fit(frame), ctx.context_actions.get(i - 1))
                .map_err(entry_err)?;
        }
        self.temporal_primed = true;
        Ok(())
    }
    fn finish_rollout_step(&self, step: OmniRolloutStep, t0: Instant) -> BenchResult<OmniStepOut> {
        let frame = step.frame_image().map_err(entry_err)?;
        let mut anticipated_detections = step
            .anticipated_detections(self.model.omni_model(), &self.nms, self.iou_alpha)
            .map_err(entry_err)?;
        self.remap_detections(&mut anticipated_detections);
        if let Some(ref ctx) = self.last_ctx {
            self.scale_detections_to(&mut anticipated_detections, ctx.env_config.resolution);
        }
        let (reward, done) = (step.reward().map_err(entry_err)?, step.done().map_err(entry_err)?);
        let step_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(OmniStepOut {
            frame: Some(frame),
            detections: Vec::new(),
            anticipated_detections,
            reward,
            done,
            predicted_action: None,
            step_ms,
        })
    }
}

impl<M: OmniModel + 'static> OmniEntry for FoloOmniBenchEntry<M> {
    fn name(&self) -> &str {
        &self.name
    }

    fn detect_static(&mut self, frame: &Image) -> BenchResult<(Vec<Detection>, f64)> {
        let fitted = self.fit(frame);
        let t0 = Instant::now();
        let mut dets = self.model.detect_image(&fitted, &self.nms, self.iou_alpha).map_err(entry_err)?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.remap_detections(&mut dets);
        self.scale_detections_to(&mut dets, [frame.width, frame.height]);
        Ok((dets, ms))
    }

    fn reset(&mut self, ctx: &WorldRolloutContext) -> BenchResult<()> {
        let frames = self.fit_all(&ctx.context_frames);
        self.rollout
            .reset_frames_with_actions(&frames, &ctx.context_actions, Some(self.seed ^ ctx.episode_seed))
            .map_err(entry_err)?;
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
        let fitted = self.fit(observed_frame);
        let mut out = self.temporal.detect_next(&fitted, prev_action).map_err(entry_err)?;
        self.remap_detections(&mut out.detections);
        self.scale_detections_to(&mut out.detections, [observed_frame.width, observed_frame.height]);
        Ok(out.detections)
    }

    fn step_observe_tracked(
        &mut self,
        observed_frame: &Image,
        prev_action: Option<&Action>,
    ) -> BenchResult<Option<Vec<TrackedDetection>>> {
        if self.temporal.tracker().is_none() {
            return Ok(None);
        }
        self.prime_temporal_if_needed()?;
        let fitted = self.fit(observed_frame);
        let mut out = self.temporal.detect_next(&fitted, prev_action).map_err(entry_err)?;
        self.remap_tracks(&mut out.tracks);
        Ok(Some(out.tracks))
    }

    fn step_rollout(&mut self, action: &Action) -> BenchResult<OmniStepOut> {
        let t0 = Instant::now();
        let step = self.rollout.step(action).map_err(entry_err)?;
        self.finish_rollout_step(step, t0)
    }

    fn step_rollout_autonomous(&mut self) -> BenchResult<Option<OmniStepOut>> {
        let t0 = Instant::now();
        let step = self.rollout.step_unconditioned().map_err(entry_err)?;
        Ok(Some(self.finish_rollout_step(step, t0)?))
    }

    fn fork(&self) -> Option<Box<dyn OmniEntry>> {
        let mut rollout = OmniRolloutEngine::new(self.model.clone(), self.sample_cfg, self.seed).ok()?;
        rollout.restore_state(&self.rollout.fork_state()).ok()?;
        let mut temporal =
            TemporalDetectEngine::new(self.model.clone(), self.nms.clone(), self.iou_alpha).ok()?;
        if let Some(ref tcfg) = self.track_cfg {
            temporal.set_tracker(Some(tcfg.clone())).ok()?;
        }
        Some(Box::new(Self {
            name: self.name.clone(),
            model: self.model.clone(),
            rollout,
            temporal,
            temporal_primed: false,
            last_ctx: self.last_ctx.clone(),
            planner: None,
            last_mpc_ep: None,
            class_remap: self.class_remap.clone(),
            track_cfg: self.track_cfg.clone(),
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
        let Some(ref mut planner) = self.planner else { return Ok(None) };
        let cur_prefix_len = ctx.prefix_actions.len();
        if let Some((prev_seed, prev_prefix_len)) = self.last_mpc_ep
            && (ctx.episode_seed != prev_seed || cur_prefix_len <= prev_prefix_len)
        {
            planner.reset_warm_start();
        }
        self.last_mpc_ep = Some((ctx.episode_seed, cur_prefix_len));
        let frames =
            ctx.context_frames.iter().map(|f| fit_frame(f.clone(), self.target_size)).collect::<Vec<_>>();
        let t0 = Instant::now();
        let res = planner
            .plan_from_context_frames_with_actions(&frames, &ctx.context_actions)
            .map_err(entry_err)?;
        Ok(Some((res.best_action, t0.elapsed().as_secs_f64() * 1000.0)))
    }
}

#[cfg(test)]
mod tests {
    use folo_core::rng::Rng;
    use folo_data::world::{EnvConfig, create_env, env_entity_classes};
    use folo_omni::{FoloOmniModel, OmniModelConfig, OmniScale};
    use folo_world::{OdeSolver, WorldActionConfig};

    use super::*;

    fn arena_cfg(continuous: bool) -> EnvConfig {
        EnvConfig {
            resolution: [32, 32],
            max_steps: 16,
            continuous: Some(continuous),
            ..EnvConfig::default()
        }
    }

    fn make_entry(
        continuous: bool,
        class_remap: Option<Vec<u32>>,
        enable_mpc: bool,
    ) -> (FoloOmniBenchEntry<FoloOmniModel>, ActionSpace) {
        let space = create_env("arena", arena_cfg(continuous)).unwrap().action_space();
        let act_cfg = WorldActionConfig::from_action_space(&space).unwrap();
        let classes: Vec<String> =
            env_entity_classes("arena").unwrap().iter().map(|s| (*s).to_string()).collect();
        let cfg = OmniModelConfig::new(OmniScale::TinyTest, [32, 32], classes.len(), 2, act_cfg)
            .with_class_names(classes)
            .with_reward_done(true);
        let model = FoloOmniModel::new(cfg, &mut Rng::seed(7)).unwrap();
        let nms = NmsConfig { conf: 0.001, iou: 0.7, ..NmsConfig::default() };
        let entry = FoloOmniBenchEntry::new(
            "test-omni".into(),
            model,
            SampleConfig::new(OdeSolver::Euler, 1),
            nms,
            &space,
            class_remap,
            enable_mpc,
            11,
        )
        .unwrap();
        (entry, space)
    }

    fn make_ctx(
        space: &ActionSpace,
        episode_seed: u64,
        prefix_actions: Vec<Action>,
        color: [u8; 3],
    ) -> WorldRolloutContext {
        let frame = Image::new(32, 32, color);
        WorldRolloutContext {
            env_name: "arena".into(),
            env_config: arena_cfg(space.is_continuous()),
            action_space: space.clone(),
            episode_seed,
            context_actions: prefix_actions.iter().take(1).cloned().collect(),
            prefix_actions,
            context_frames: vec![frame.clone(), frame],
        }
    }

    #[test]
    fn mpc_plan_action_resets_warm_start_across_independent_episodes() {
        let (mut clean, space) = make_entry(true, None, true);
        let (mut dirty, _) = make_entry(true, None, true);
        let act = |v: [f32; 2]| Action::Continuous(v.into());
        let ep_a0 = make_ctx(&space, 101, vec![act([0.8, -0.4])], [20, 40, 60]);
        let ep_a1 = make_ctx(&space, 101, vec![act([0.8, -0.4]), act([-0.3, 0.9])], [30, 50, 70]);
        let ep_b0 = make_ctx(&space, 202, vec![act([0.1, 0.2])], [90, 110, 130]);

        for ctx in [&ep_a0, &ep_a1] {
            dirty.plan_action(ctx, "arena").unwrap().expect("action");
        }
        let (clean_act, _) = clean.plan_action(&ep_b0, "arena").unwrap().expect("action");
        let (dirty_act, _) = dirty.plan_action(&ep_b0, "arena").unwrap().expect("action");
        assert_eq!(
            clean_act, dirty_act,
            "prior episode warm-start must not leak into an independent episode"
        );
        assert_eq!(clean_act, dirty.plan_action(&ep_b0, "arena").unwrap().expect("action").0);
    }

    #[test]
    fn class_remap_translates_detected_class_ids() {
        let (mut id_entry, _) = make_entry(false, None, false);
        let (mut remap_entry, _) = make_entry(false, Some(vec![3, 2, 1, 0]), false);
        let frame = Image::new(32, 32, [120, 80, 40]);
        let (id_dets, _) = id_entry.detect_static(&frame).unwrap();
        let (remapped, _) = remap_entry.detect_static(&frame).unwrap();
        assert!(!id_dets.is_empty() && id_dets.len() == remapped.len());
        assert!(id_dets.iter().zip(&remapped).all(|(a, b)| b.class == 3 - a.class));
    }

    #[test]
    fn autonomous_rollout_steps_discrete_and_continuous_models_passively() {
        for continuous in [false, true] {
            let (mut entry, space) = make_entry(continuous, None, false);
            let ctx = make_ctx(&space, 42, vec![space.default_action()], [40, 80, 120]);
            entry.reset_passive(&ctx).unwrap();
            let out = entry.step_rollout_autonomous().unwrap().expect("autonomous step");
            let frame = out.frame.expect("imagined frame");
            assert_eq!((frame.width, frame.height), (32, 32));
            assert!(out.step_ms.is_finite() && out.step_ms >= 0.0);
            assert!(out.predicted_action.is_none());
        }
    }
}
