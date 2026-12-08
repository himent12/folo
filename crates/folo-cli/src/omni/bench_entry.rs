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
    last_mpc_ep: Option<(u64, usize)>,
    class_remap: Option<Vec<u32>>,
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
        class_remap: Option<Vec<u32>>,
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
            last_mpc_ep: None,
            class_remap,
            sample_cfg,
            nms,
            iou_alpha: DEFAULT_IOU_FUSION_ALPHA,
            target_size,
            seed,
        })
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
        let mut dets = self
            .model
            .omni_model()
            .detect_image(&fitted, &self.nms, self.iou_alpha)
            .map_err(|e| OmniBenchError::Entry(e.to_string()))?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.remap_detections(&mut dets);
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
        let mut out = self
            .temporal
            .detect_next(&fitted, prev_action)
            .map_err(|e| OmniBenchError::Entry(e.to_string()))?;
        self.remap_detections(&mut out.detections);
        Ok(out.detections)
    }

    fn step_rollout(&mut self, action: &Action) -> BenchResult<OmniStepOut> {
        let t0 = Instant::now();
        let step = self.rollout.step(action).map_err(|e| OmniBenchError::Entry(e.to_string()))?;
        let frame = step.frame_image().map_err(|e| OmniBenchError::Entry(e.to_string()))?;
        let mut anticipated_detections = step
            .anticipated_detections(self.model.omni_model(), &self.nms, self.iou_alpha)
            .map_err(|e| OmniBenchError::Entry(e.to_string()))?;
        self.remap_detections(&mut anticipated_detections);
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
            last_mpc_ep: None,
            class_remap: self.class_remap.clone(),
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
        let cur_prefix_len = ctx.prefix_actions.len();
        if let Some((prev_seed, prev_prefix_len)) = self.last_mpc_ep
            && (ctx.episode_seed != prev_seed || cur_prefix_len <= prev_prefix_len)
        {
            planner.reset_warm_start();
        }
        self.last_mpc_ep = Some((ctx.episode_seed, cur_prefix_len));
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

#[cfg(test)]
mod tests {
    use folo_core::rng::Rng;
    use folo_data::world::{EnvConfig, create_env, env_entity_classes};
    use folo_omni::{OmniModelConfig, OmniScale};
    use folo_world::{OdeSolver, WorldActionConfig};

    use super::*;

    fn make_entry(
        continuous: bool,
        class_remap: Option<Vec<u32>>,
        enable_mpc: bool,
    ) -> (FoloOmniBenchEntry, ActionSpace) {
        let env_cfg = EnvConfig {
            resolution: [32, 32],
            max_steps: 16,
            continuous: Some(continuous),
            ..EnvConfig::default()
        };
        let env = create_env("arena", env_cfg).expect("arena env");
        let space = env.action_space();
        let act_cfg = WorldActionConfig::from_action_space(&space).expect("action cfg");
        let classes: Vec<String> =
            env_entity_classes("arena").expect("arena classes").iter().map(|s| (*s).to_string()).collect();
        let cfg = OmniModelConfig::new(OmniScale::TinyTest, [32, 32], classes.len(), 2, act_cfg)
            .with_class_names(classes)
            .with_reward_done(true);
        let model = FoloOmniModel::new(cfg, &mut Rng::seed(7)).expect("model");
        let entry = FoloOmniBenchEntry::new(
            "test-omni".into(),
            model,
            SampleConfig::new(OdeSolver::Euler, 1),
            NmsConfig { conf: 0.001, iou: 0.7, ..NmsConfig::default() },
            &space,
            class_remap,
            enable_mpc,
            11,
        )
        .expect("entry");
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
            env_config: EnvConfig {
                resolution: [32, 32],
                max_steps: 16,
                continuous: Some(space.is_continuous()),
                ..EnvConfig::default()
            },
            action_space: space.clone(),
            episode_seed,
            prefix_actions: prefix_actions.clone(),
            context_frames: vec![frame.clone(), frame],
            context_actions: prefix_actions.into_iter().take(1).collect(),
        }
    }

    #[test]
    fn mpc_plan_action_resets_warm_start_across_independent_episodes() {
        // Continuous CEM maintains a warm-start Gaussian distribution across calls.
        let (mut clean_entry, space) = make_entry(true, None, true);
        let (mut dirty_entry, _) = make_entry(true, None, true);

        let ep_a_step0 = make_ctx(&space, 101, vec![Action::Continuous(vec![0.8, -0.4])], [20, 40, 60]);
        let ep_a_step1 = make_ctx(
            &space,
            101,
            vec![Action::Continuous(vec![0.8, -0.4]), Action::Continuous(vec![-0.3, 0.9])],
            [30, 50, 70],
        );
        let ep_b_step0 = make_ctx(&space, 202, vec![Action::Continuous(vec![0.1, 0.2])], [90, 110, 130]);

        // Warm up dirty_entry on an unrelated episode A before planning episode B.
        let _ = dirty_entry.plan_action(&ep_a_step0, "arena").unwrap().expect("action");
        let _ = dirty_entry.plan_action(&ep_a_step1, "arena").unwrap().expect("action");

        let (clean_act, _) = clean_entry.plan_action(&ep_b_step0, "arena").unwrap().expect("action");
        let (dirty_act, _) = dirty_entry.plan_action(&ep_b_step0, "arena").unwrap().expect("action");
        assert_eq!(
            clean_act, dirty_act,
            "prior episode warm-start must not leak into an independent episode"
        );

        // Re-running an earlier prefix of the same episode seed also resets warm-start cleanly.
        let (dirty_retry, _) = dirty_entry.plan_action(&ep_b_step0, "arena").unwrap().expect("action");
        assert_eq!(clean_act, dirty_retry);
    }

    #[test]
    fn class_remap_translates_detected_class_ids() {
        let (mut id_entry, _) = make_entry(false, None, false);
        let (mut remap_entry, _) = make_entry(false, Some(vec![3, 2, 1, 0]), false);
        let frame = Image::new(32, 32, [120, 80, 40]);

        let (id_dets, _) = id_entry.detect_static(&frame).unwrap();
        let (remapped_dets, _) = remap_entry.detect_static(&frame).unwrap();
        assert!(!id_dets.is_empty(), "low conf threshold should emit detections on tiny random weights");
        assert_eq!(id_dets.len(), remapped_dets.len());
        for (orig, mapped) in id_dets.iter().zip(&remapped_dets) {
            assert_eq!(mapped.class, 3 - orig.class);
        }
    }
}
