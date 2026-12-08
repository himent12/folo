//! Apples-to-apples [`OmniEntry`] adapters for `folo_bench::omni::evaluate_omni_entry`:
//! - [`FoloOmniEntry`]: trained `FoloOmniModel` (with configurable `use_predictive_fusion` ON/OFF)
//! - [`StandaloneWorldEntry`]: trained standalone `FlowWorldModel` (`folo-world`)
//! - [`StandaloneVisionEntry`]: trained standalone `FoloV2Model` (`folo-vision`)

use std::time::Instant;

use folo_api::{OmniAxis, OmniPlanObjective};
use folo_bench::omni::{OmniBenchError, OmniEntry, OmniStepOut, Result};
use folo_bench::world::WorldRolloutContext;
use folo_core::rng::Rng;
use folo_core::{DType, Device, no_grad};
use folo_data::Image;
use folo_data::world::{Action, ActionSpace};
use folo_nn::Module;
use folo_omni::{FoloOmniModel, OmniPlanner, OmniPlannerConfig, OmniRolloutEngine, TemporalDetectEngine};
use folo_vision::Predictor;
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::{Detection, NmsConfig};
use folo_world::{FlowWorldModel, PlannerConfig, RolloutEngine, SampleConfig, WorldModel, WorldPlanner};

fn sync_dev(dev: Device) {
    if let Some(ctx) = folo_gpu::context_for(dev) {
        let _ = ctx.sync();
    }
}

/// Clone a [`FlowWorldModel`] with identical config, device, dtype, and copied weights in eval mode.
pub fn clone_world_model(src: &FlowWorldModel) -> Result<FlowWorldModel> {
    let mut dst = FlowWorldModel::new(src.config().clone(), &mut Rng::seed(0))
        .map_err(|e| OmniBenchError::Entry(e.to_string()))?;
    let dt = src.dtype();
    let dev = src.named_tensors().first().map_or(Device::Cpu, |nt| nt.tensor.device());
    if dt != DType::F32 {
        dst.to_dtype(dt).map_err(|e| OmniBenchError::Entry(e.to_string()))?;
    }
    if !dev.is_cpu() {
        dst.to_device(dev).map_err(|e| OmniBenchError::Entry(e.to_string()))?;
    }
    {
        let _ng = no_grad();
        for (d, s) in dst.named_tensors().iter().zip(src.named_tensors()) {
            d.tensor.copy_from(&s.tensor).map_err(|e| OmniBenchError::Entry(e.to_string()))?;
        }
    }
    dst.eval();
    Ok(dst)
}

/// Default object-aware + neural-reward MPC objectives tailored to `env_name`.
pub fn omni_objectives_for_env(env_name: &str) -> Vec<OmniPlanObjective> {
    match env_name {
        "arena" => vec![
            OmniPlanObjective::NeuralReward { weight: 1.0 },
            OmniPlanObjective::Approach {
                actor_class: "player".into(),
                target_class: "star".into(),
                weight: 0.55,
            },
            OmniPlanObjective::Avoid {
                actor_class: "player".into(),
                hazard_class: "obstacle".into(),
                min_dist_norm: 0.16,
                penalty: 0.25,
            },
        ],
        "breakout" => vec![
            OmniPlanObjective::NeuralReward { weight: 1.0 },
            OmniPlanObjective::AlignAxis {
                actor_class: "paddle".into(),
                target_class: "ball".into(),
                axis: OmniAxis::X,
                weight: 0.65,
            },
            OmniPlanObjective::KeepVisible { class_name: "ball".into(), bonus: 0.10 },
        ],
        _ => vec![OmniPlanObjective::NeuralReward { weight: 1.0 }],
    }
}

/// Unified `FoloOmniModel` contestant implementing all 6 axes of [`OmniEntry`].
pub struct FoloOmniEntry {
    name: String,
    rollout: OmniRolloutEngine<FoloOmniModel>,
    temporal: TemporalDetectEngine<FoloOmniModel>,
    planner: Option<OmniPlanner<FoloOmniModel>>,
    nms: NmsConfig,
    iou_alpha: f32,
    use_predictive_fusion: bool,
    seed: u64,
}

impl FoloOmniEntry {
    /// Build a [`FoloOmniEntry`] from a trained eval-mode [`FoloOmniModel`].
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        name: impl Into<String>,
        model: &FoloOmniModel,
        sample_cfg: SampleConfig,
        nms: NmsConfig,
        use_predictive_fusion: bool,
        planner_cfg: Option<(ActionSpace, PlannerConfig, Vec<OmniPlanObjective>)>,
        seed: u64,
    ) -> Result<Self> {
        let m_rollout = model.clone_weights().map_err(|e| OmniBenchError::Entry(e.to_string()))?;
        let m_temporal = model.clone_weights().map_err(|e| OmniBenchError::Entry(e.to_string()))?;
        let rollout = OmniRolloutEngine::new(m_rollout, sample_cfg, seed)
            .map_err(|e| OmniBenchError::Entry(e.to_string()))?;
        let temporal = TemporalDetectEngine::with_sample_config(
            m_temporal,
            sample_cfg.with_deterministic_init(true),
            nms.clone(),
            DEFAULT_IOU_FUSION_ALPHA,
        )
        .map_err(|e| OmniBenchError::Entry(e.to_string()))?
        .with_predictive_fusion(use_predictive_fusion);

        let planner = match planner_cfg {
            Some((action_space, pcfg, objectives)) => {
                let m_plan = model.clone_weights().map_err(|e| OmniBenchError::Entry(e.to_string()))?;
                let ocfg = OmniPlannerConfig::new(pcfg, objectives)
                    .with_nms(nms.clone())
                    .with_iou_alpha(DEFAULT_IOU_FUSION_ALPHA);
                Some(
                    OmniPlanner::new(m_plan, sample_cfg.with_deterministic_init(true), action_space, ocfg)
                        .map_err(|e| OmniBenchError::Entry(e.to_string()))?,
                )
            }
            None => None,
        };

        Ok(Self {
            name: name.into(),
            rollout,
            temporal,
            planner,
            nms,
            iou_alpha: DEFAULT_IOU_FUSION_ALPHA,
            use_predictive_fusion,
            seed,
        })
    }
}

impl OmniEntry for FoloOmniEntry {
    fn name(&self) -> &str {
        &self.name
    }

    fn detect_static(&mut self, frame: &Image) -> Result<(Vec<Detection>, f64)> {
        let dev = self.rollout.device();
        sync_dev(dev);
        let t0 = Instant::now();
        let dets = self
            .rollout
            .omni_model()
            .detect_image(frame, &self.nms, self.iou_alpha)
            .map_err(|e| OmniBenchError::Entry(e.to_string()))?;
        sync_dev(dev);
        Ok((dets, t0.elapsed().as_secs_f64() * 1000.0))
    }

    fn reset(&mut self, ctx: &WorldRolloutContext) -> Result<()> {
        let ep_seed = self.seed ^ ctx.episode_seed;
        self.rollout
            .reset_frames_with_actions(&ctx.context_frames, &ctx.context_actions, Some(ep_seed))
            .map_err(|e| OmniBenchError::Entry(e.to_string()))?;

        // Replay the clean context prefix into TemporalDetectEngine so context_frames and
        // action history match `ctx` cleanly before live stressed frames begin.
        if let Some((first, rest)) = ctx.context_frames.split_first() {
            let _ = self.temporal.reset(first, ep_seed).map_err(|e| OmniBenchError::Entry(e.to_string()))?;
            for (idx, frame) in rest.iter().enumerate() {
                let act = ctx.context_actions.get(idx);
                let _ = self
                    .temporal
                    .detect_next(frame, act)
                    .map_err(|e| OmniBenchError::Entry(e.to_string()))?;
            }
        }
        Ok(())
    }

    fn step_observe(
        &mut self,
        observed_frame: &Image,
        prev_action: Option<&Action>,
    ) -> Result<Vec<Detection>> {
        let out = self
            .temporal
            .detect_next(observed_frame, prev_action)
            .map_err(|e| OmniBenchError::Entry(e.to_string()))?;
        Ok(out.detections)
    }

    fn step_rollout(&mut self, action: &Action) -> Result<OmniStepOut> {
        let dev = self.rollout.device();
        sync_dev(dev);
        let t0 = Instant::now();
        let step = self.rollout.step(action).map_err(|e| OmniBenchError::Entry(e.to_string()))?;
        sync_dev(dev);
        let step_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let frame = step.frame_image().map_err(|e| OmniBenchError::Entry(e.to_string()))?;
        let anticipated = step
            .anticipated_detections(self.rollout.omni_model(), &self.nms, self.iou_alpha)
            .map_err(|e| OmniBenchError::Entry(e.to_string()))?;
        let reward = step.reward().map_err(|e| OmniBenchError::Entry(e.to_string()))?;
        let done = step.done().map_err(|e| OmniBenchError::Entry(e.to_string()))?;

        Ok(OmniStepOut {
            frame: Some(frame),
            detections: Vec::new(),
            anticipated_detections: anticipated,
            reward,
            done,
            step_ms,
        })
    }

    fn fork(&self) -> Option<Box<dyn OmniEntry>> {
        let m_rollout = self.rollout.omni_model().clone_weights().ok()?;
        let m_temporal = self.rollout.omni_model().clone_weights().ok()?;
        let mut rollout = OmniRolloutEngine::new(m_rollout, *self.rollout.sample_config(), self.seed).ok()?;
        rollout.restore_state(self.rollout.state()).ok()?;
        let temporal = TemporalDetectEngine::with_sample_config(
            m_temporal,
            self.rollout.sample_config().with_deterministic_init(true),
            self.nms.clone(),
            self.iou_alpha,
        )
        .ok()?
        .with_predictive_fusion(self.use_predictive_fusion);
        Some(Box::new(Self {
            name: self.name.clone(),
            rollout,
            temporal,
            planner: None,
            nms: self.nms.clone(),
            iou_alpha: self.iou_alpha,
            use_predictive_fusion: self.use_predictive_fusion,
            seed: self.seed,
        }))
    }

    fn plan_action(&mut self, ctx: &WorldRolloutContext, _env_name: &str) -> Result<Option<(Action, f64)>> {
        let Some(ref mut planner) = self.planner else {
            return Ok(None);
        };
        let dev = self.rollout.device();
        sync_dev(dev);
        let t0 = Instant::now();
        let res = planner
            .plan_from_context_frames_with_actions(&ctx.context_frames, &ctx.context_actions)
            .map_err(|e| OmniBenchError::Entry(e.to_string()))?;
        sync_dev(dev);
        Ok(Some((res.best_action, t0.elapsed().as_secs_f64() * 1000.0)))
    }
}

/// Standalone `FlowWorldModel` (`folo-world`) contestant: world rollout + reward-only MPC, zero detection.
pub struct StandaloneWorldEntry {
    name: String,
    engine: RolloutEngine<FlowWorldModel>,
    planner: Option<WorldPlanner<FlowWorldModel>>,
    device: Device,
    seed: u64,
}

impl StandaloneWorldEntry {
    /// Build a [`StandaloneWorldEntry`] from a trained eval-mode [`FlowWorldModel`].
    pub fn new(
        name: impl Into<String>,
        model: &FlowWorldModel,
        sample_cfg: SampleConfig,
        planner_cfg: Option<(ActionSpace, PlannerConfig)>,
        seed: u64,
    ) -> Result<Self> {
        let device = model.named_tensors().first().map_or(Device::Cpu, |nt| nt.tensor.device());
        let m_rollout = clone_world_model(model)?;
        let engine = RolloutEngine::new(m_rollout, sample_cfg, seed)
            .map_err(|e| OmniBenchError::Entry(e.to_string()))?;
        let planner = match planner_cfg {
            Some((action_space, pcfg)) => {
                let m_plan = clone_world_model(model)?;
                Some(
                    WorldPlanner::new(m_plan, sample_cfg.with_deterministic_init(true), action_space, pcfg)
                        .map_err(|e| OmniBenchError::Entry(e.to_string()))?,
                )
            }
            None => None,
        };
        Ok(Self { name: name.into(), engine, planner, device, seed })
    }
}

impl OmniEntry for StandaloneWorldEntry {
    fn name(&self) -> &str {
        &self.name
    }

    fn detect_static(&mut self, _frame: &Image) -> Result<(Vec<Detection>, f64)> {
        Ok((Vec::new(), 0.0))
    }

    fn reset(&mut self, ctx: &WorldRolloutContext) -> Result<()> {
        self.engine
            .reset_frames_with_actions(
                &ctx.context_frames,
                &ctx.context_actions,
                Some(self.seed ^ ctx.episode_seed),
            )
            .map_err(|e| OmniBenchError::Entry(e.to_string()))
    }

    fn step_observe(
        &mut self,
        _observed_frame: &Image,
        _prev_action: Option<&Action>,
    ) -> Result<Vec<Detection>> {
        Ok(Vec::new())
    }

    fn step_rollout(&mut self, action: &Action) -> Result<OmniStepOut> {
        let dev = self.device;
        sync_dev(dev);
        let t0 = Instant::now();
        let step = self.engine.step(action).map_err(|e| OmniBenchError::Entry(e.to_string()))?;
        sync_dev(dev);
        let step_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let frame = step.frame_image().map_err(|e| OmniBenchError::Entry(e.to_string()))?;
        let reward = step.reward().map_err(|e| OmniBenchError::Entry(e.to_string()))?;
        let done = step.done().map_err(|e| OmniBenchError::Entry(e.to_string()))?;
        Ok(OmniStepOut {
            frame: Some(frame),
            detections: Vec::new(),
            anticipated_detections: Vec::new(),
            reward,
            done,
            step_ms,
        })
    }

    fn plan_action(&mut self, ctx: &WorldRolloutContext, _env_name: &str) -> Result<Option<(Action, f64)>> {
        let Some(ref mut planner) = self.planner else {
            return Ok(None);
        };
        let dev = self.device;
        sync_dev(dev);
        let t0 = Instant::now();
        let res = planner
            .plan_from_context_frames_with_actions(&ctx.context_frames, &ctx.context_actions)
            .map_err(|e| OmniBenchError::Entry(e.to_string()))?;
        sync_dev(dev);
        Ok(Some((res.best_action, t0.elapsed().as_secs_f64() * 1000.0)))
    }
}

/// Standalone `FoloV2Model` (`folo-vision`) stateless detector contestant: clean detection only, zero world rollout.
pub struct StandaloneVisionEntry {
    name: String,
    predictor: Predictor,
}

impl StandaloneVisionEntry {
    /// Wrap a fused eval-mode [`Predictor`] around a trained `FoloV2Model`.
    pub fn new(name: impl Into<String>, predictor: Predictor) -> Self {
        Self { name: name.into(), predictor }
    }
}

impl OmniEntry for StandaloneVisionEntry {
    fn name(&self) -> &str {
        &self.name
    }

    fn detect_static(&mut self, frame: &Image) -> Result<(Vec<Detection>, f64)> {
        let dev = self.predictor.device();
        sync_dev(dev);
        let t0 = Instant::now();
        let pred = self.predictor.predict(frame).map_err(|e| OmniBenchError::Entry(e.to_string()))?;
        sync_dev(dev);
        Ok((pred.detections, t0.elapsed().as_secs_f64() * 1000.0))
    }

    fn reset(&mut self, _ctx: &WorldRolloutContext) -> Result<()> {
        Ok(())
    }

    fn step_observe(
        &mut self,
        observed_frame: &Image,
        _prev_action: Option<&Action>,
    ) -> Result<Vec<Detection>> {
        let pred =
            self.predictor.predict(observed_frame).map_err(|e| OmniBenchError::Entry(e.to_string()))?;
        Ok(pred.detections)
    }

    fn step_rollout(&mut self, _action: &Action) -> Result<OmniStepOut> {
        Ok(OmniStepOut {
            frame: None,
            detections: Vec::new(),
            anticipated_detections: Vec::new(),
            reward: None,
            done: None,
            step_ms: 0.0,
        })
    }
}
