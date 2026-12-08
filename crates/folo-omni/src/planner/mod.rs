//! Object-Aware GPU Model Predictive Control (MPC) Planner ([`OmniPlanner`]) and
//! [`ObjectAwareBranchScorer`] over [`BatchedOmniRolloutEngine`].
//!
//! Combines all four MPC search strategies (`Exhaustive`, `BeamSearch` with on-device
//! `select_branches`, `Cem`, and `Mppi`), discounted survival-weighted [`OmniPlanObjective`]
//! scoring over imagined [`crate::FuturePyramid`] detections (with zero pixel decoding and zero
//! backbone re-encoding), smart fast-path skipping of `decode_future_head` when only
//! [`OmniPlanObjective::NeuralReward`] is active, optional terminal [`WorldValueHead`]
//! bootstrapping (`gamma^H * S_H * value_weight * V(s_H)`), and receding-horizon warm-start
//! shifting.
//!
//! Compiles cleanly to `wasm32-unknown-unknown`.

pub mod objectives;
mod sampling;
mod scoring;
mod tree;

use folo_api::OmniPlanObjective;
use folo_core::rng::Rng;
use folo_data::world::{Action, ActionSpace};
use folo_data::{Image, mix_seed};
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::NmsConfig;
use folo_world::{PlanResult, PlannerConfig, PlannerKind, SampleConfig, WorldActionConfig, WorldValueHead};
use serde::{Deserialize, Serialize};

use crate::engine::helpers::check_wasm_gpu_readback;
use crate::engine::{BatchedOmniRolloutEngine, BatchedOmniState, OmniModel, OmniRolloutState};
use crate::error::{OmniError, Result};

use self::sampling::{OmniWarmStart, plan_cem, plan_mppi};
use self::scoring::validate_value_head;
use self::tree::{branch_factor, checked_pow_usize, plan_beam, plan_exhaustive};

pub use self::objectives::ObjectAwareBranchScorer;

fn default_objectives() -> Vec<OmniPlanObjective> {
    vec![OmniPlanObjective::NeuralReward { weight: 1.0 }]
}

fn default_iou_alpha() -> f32 {
    DEFAULT_IOU_FUSION_ALPHA
}

fn default_value_weight() -> f32 {
    1.0
}

/// Configuration for [`OmniPlanner`]: wraps [`folo_world::PlannerConfig`] with object-aware
/// [`OmniPlanObjective`]s, detection decoding [`NmsConfig`] + `iou_alpha`, and optional terminal
/// [`WorldValueHead`] weight.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OmniPlannerConfig {
    /// Underlying MPC search & trajectory accumulation settings (`Exhaustive`, `BeamSearch`,
    /// `Cem`, `Mppi`, horizon, discount `gamma`, terminal_penalty, survival_weighting,
    /// action_repeat, warm_start, noise_mode, etc.).
    pub planner: PlannerConfig,
    /// Object-aware and neural-reward objectives summed at every imagined transition.
    #[serde(default = "default_objectives")]
    pub objectives: Vec<OmniPlanObjective>,
    /// Post-processing / NMS settings used when decoding imagined [`crate::FuturePyramid`] boxes.
    pub nms: NmsConfig,
    /// IoU score fusion exponent in `[0.0, 1.0]` used when decoding imagined detections.
    #[serde(default = "default_iou_alpha")]
    pub iou_alpha: f32,
    /// Multiplier applied to optional terminal [`WorldValueHead`] bootstrapping
    /// (`gamma^H * S_H * value_weight * V(s_H)`). Must be finite and `>= 0.0` (`0.0` disables).
    #[serde(default = "default_value_weight")]
    pub value_weight: f32,
}

impl Default for OmniPlannerConfig {
    fn default() -> Self {
        Self {
            planner: PlannerConfig::default(),
            objectives: default_objectives(),
            nms: NmsConfig::default(),
            iou_alpha: default_iou_alpha(),
            value_weight: default_value_weight(),
        }
    }
}

impl OmniPlannerConfig {
    /// Construct an [`OmniPlannerConfig`] from an underlying [`PlannerConfig`] and `objectives`.
    pub fn new(planner: PlannerConfig, objectives: Vec<OmniPlanObjective>) -> Self {
        Self { planner, objectives, ..Self::default() }
    }

    /// Replace the [`NmsConfig`] used for imagined detection decoding.
    pub fn with_nms(mut self, nms: NmsConfig) -> Self {
        self.nms = nms;
        self
    }

    /// Set the IoU score fusion exponent in `[0.0, 1.0]`.
    pub fn with_iou_alpha(mut self, iou_alpha: f32) -> Self {
        self.iou_alpha = iou_alpha;
        self
    }

    /// Set the terminal [`WorldValueHead`] bootstrap weight (`>= 0.0`).
    pub fn with_value_weight(mut self, value_weight: f32) -> Self {
        self.value_weight = value_weight;
        self
    }

    /// Validate planner, NMS/IoU, value weight, and objectives against `(action_space, class_names, num_classes)`.
    pub fn validate(
        &self,
        action_space: &ActionSpace,
        class_names: &[String],
        num_classes: usize,
    ) -> Result<ObjectAwareBranchScorer> {
        self.planner.validate(action_space)?;
        if !self.iou_alpha.is_finite() || !(0.0..=1.0).contains(&self.iou_alpha) {
            return Err(OmniError::Invalid(format!(
                "OmniPlannerConfig: iou_alpha must be finite and in [0.0, 1.0], got {}",
                self.iou_alpha
            )));
        }
        if !self.value_weight.is_finite() || self.value_weight < 0.0 {
            return Err(OmniError::Invalid(format!(
                "OmniPlannerConfig: value_weight must be finite and >= 0.0, got {}",
                self.value_weight
            )));
        }
        ObjectAwareBranchScorer::new(self.objectives.clone(), class_names, num_classes)
    }
}

/// Object-Aware GPU Model Predictive Control planner over any [`OmniModel`] via
/// [`BatchedOmniRolloutEngine`].
///
/// Supports zero-shot goal switching via [`Self::set_objectives`] (changing e.g. `Approach` to
/// `Avoid` without touching model weights), automatic fast-path skipping of `decode_future_head`
/// for pure `NeuralReward` objectives, and optional terminal [`WorldValueHead`] bootstrapping.
pub struct OmniPlanner<M: OmniModel> {
    engine: BatchedOmniRolloutEngine<M>,
    action_space: ActionSpace,
    config: OmniPlannerConfig,
    scorer: ObjectAwareBranchScorer,
    value_head: Option<WorldValueHead>,
    warm_start: Option<OmniWarmStart>,
    warm_start_pending_shift: bool,
    plan_step: u64,
}

impl<M: OmniModel> OmniPlanner<M> {
    /// Compute the recommended [`BatchedOmniRolloutEngine`] batch size for `(config, action_space)`.
    pub fn recommended_batch_size(config: &PlannerConfig, action_space: &ActionSpace) -> Result<usize> {
        config.validate(action_space)?;
        let batch = match config.kind {
            PlannerKind::Exhaustive => {
                let a = action_space.size();
                let total = checked_pow_usize(a, config.horizon).unwrap_or(config.max_branches);
                total.clamp(1, 64)
            }
            PlannerKind::BeamSearch => {
                let k = branch_factor(action_space, config);
                config.beam_width.saturating_mul(k).clamp(1, 256)
            }
            PlannerKind::Cem | PlannerKind::Mppi => config.num_samples.max(1),
        };
        Ok(batch)
    }

    /// Construct an [`OmniPlanner`] owning a freshly sized [`BatchedOmniRolloutEngine`].
    pub fn new(
        model: M,
        sample_cfg: SampleConfig,
        action_space: ActionSpace,
        config: OmniPlannerConfig,
    ) -> Result<Self> {
        validate_action_space_matches_model(&action_space, &model.config().action)?;
        let mcfg = model.omni_model().config();
        let scorer = config.validate(&action_space, &mcfg.class_names, mcfg.num_classes)?;
        let batch_size = Self::recommended_batch_size(&config.planner, &action_space)?;
        let mut engine = BatchedOmniRolloutEngine::new(model, sample_cfg, batch_size, config.planner.seed)?;
        engine.set_noise_mode(config.planner.noise_mode);
        Ok(Self {
            engine,
            action_space,
            config,
            scorer,
            value_head: None,
            warm_start: None,
            warm_start_pending_shift: false,
            plan_step: 0,
        })
    }

    /// Wrap an existing [`BatchedOmniRolloutEngine`] (any `batch_size >= 1`).
    pub fn from_engine(
        mut engine: BatchedOmniRolloutEngine<M>,
        action_space: ActionSpace,
        config: OmniPlannerConfig,
    ) -> Result<Self> {
        validate_action_space_matches_model(&action_space, &engine.model().config().action)?;
        let mcfg = engine.omni_model().config();
        let scorer = config.validate(&action_space, &mcfg.class_names, mcfg.num_classes)?;
        engine.set_noise_mode(config.planner.noise_mode);
        Ok(Self {
            engine,
            action_space,
            config,
            scorer,
            value_head: None,
            warm_start: None,
            warm_start_pending_shift: false,
            plan_step: 0,
        })
    }

    /// Attach an owned [`WorldValueHead`] for automatic terminal horizon bootstrapping.
    pub fn with_value_head(mut self, head: WorldValueHead) -> Result<Self> {
        self.set_value_head(Some(head))?;
        Ok(self)
    }

    /// Attach or detach an owned [`WorldValueHead`].
    pub fn set_value_head(&mut self, head: Option<WorldValueHead>) -> Result<()> {
        if let Some(ref vh) = head {
            validate_value_head(&self.engine, vh, &self.config)?;
        }
        self.value_head = head;
        Ok(())
    }

    /// Borrow the attached [`WorldValueHead`], if any.
    pub fn value_head(&self) -> Option<&WorldValueHead> {
        self.value_head.as_ref()
    }

    /// Borrow the underlying [`BatchedOmniRolloutEngine`].
    pub fn engine(&self) -> &BatchedOmniRolloutEngine<M> {
        &self.engine
    }

    /// Mutably borrow the underlying [`BatchedOmniRolloutEngine`].
    pub fn engine_mut(&mut self) -> &mut BatchedOmniRolloutEngine<M> {
        &mut self.engine
    }

    /// Consume this planner and return the underlying [`BatchedOmniRolloutEngine`].
    pub fn into_engine(self) -> BatchedOmniRolloutEngine<M> {
        self.engine
    }

    /// Active [`OmniPlannerConfig`].
    pub fn config(&self) -> &OmniPlannerConfig {
        &self.config
    }

    /// Active [`ObjectAwareBranchScorer`].
    pub fn scorer(&self) -> &ObjectAwareBranchScorer {
        &self.scorer
    }

    /// Active list of [`OmniPlanObjective`]s.
    pub fn objectives(&self) -> &[OmniPlanObjective] {
        &self.config.objectives
    }

    /// Switch planning objectives zero-shot without recreating the model or rollout engine,
    /// resetting any cached warm-start distribution so prior goals never bias the new goal.
    pub fn set_objectives(&mut self, objectives: Vec<OmniPlanObjective>) -> Result<()> {
        let mcfg = self.engine.omni_model().config();
        let scorer = ObjectAwareBranchScorer::new(objectives.clone(), &mcfg.class_names, mcfg.num_classes)?;
        self.config.objectives = objectives;
        self.scorer = scorer;
        self.reset_warm_start();
        Ok(())
    }

    /// Replace the full [`OmniPlannerConfig`], updating the compiled scorer and clearing any
    /// incompatible warm-start state.
    pub fn set_config(&mut self, config: OmniPlannerConfig) -> Result<()> {
        let mcfg = self.engine.omni_model().config();
        let scorer = config.validate(&self.action_space, &mcfg.class_names, mcfg.num_classes)?;
        if let Some(ref vh) = self.value_head {
            validate_value_head(&self.engine, vh, &config)?;
        }
        let reset_ws = config.planner.kind != self.config.planner.kind
            || config.planner.horizon != self.config.planner.horizon
            || config.planner.action_repeat != self.config.planner.action_repeat
            || config.objectives != self.config.objectives
            || !config.planner.warm_start;
        self.engine.set_noise_mode(config.planner.noise_mode);
        self.config = config;
        self.scorer = scorer;
        if reset_ws {
            self.reset_warm_start();
        }
        Ok(())
    }

    /// Action space planned over.
    pub fn action_space(&self) -> &ActionSpace {
        &self.action_space
    }

    /// Clear cached receding-horizon warm-start state and reset the internal step counter.
    pub fn reset_warm_start(&mut self) {
        self.warm_start = None;
        self.warm_start_pending_shift = false;
        self.plan_step = 0;
    }

    /// Explicitly shift the cached warm-start plan forward by one macro-step (`step t <- step t+1`).
    pub fn advance_warm_start(&mut self) {
        if let Some(ref mut ws) = self.warm_start {
            ws.shift(&self.action_space);
        }
        self.warm_start_pending_shift = false;
        self.plan_step = self.plan_step.wrapping_add(1);
    }

    /// Inspect the current warm-start nominal action sequence, if any.
    pub fn warm_start_sequence(&self) -> Option<Vec<Action>> {
        self.warm_start.as_ref().map(OmniWarmStart::nominal_sequence)
    }

    /// Plan from a single-stream [`OmniRolloutState`] (using the attached [`WorldValueHead`] if set).
    /// Transactional on error.
    pub fn plan_from_state(&mut self, state: &OmniRolloutState) -> Result<PlanResult> {
        self.plan_from_state_inner(state, None)
    }

    /// Plan from a single-stream [`OmniRolloutState`] using an explicit borrowed [`WorldValueHead`]
    /// for terminal bootstrapping (`gamma^H * S_H * value_weight * V(s_H)`). Transactional on error.
    pub fn plan_from_state_with_value_head(
        &mut self,
        state: &OmniRolloutState,
        value_head: &WorldValueHead,
    ) -> Result<PlanResult> {
        self.plan_from_state_inner(state, Some(value_head))
    }

    /// Plan directly from recent RGB context [`Image`]s (oldest to newest, no prior action history).
    pub fn plan_from_context_frames(&mut self, frames: &[Image]) -> Result<PlanResult> {
        self.plan_from_context_frames_with_actions(frames, &[])
    }

    /// Plan directly from recent RGB context [`Image`]s and chronological `context_actions`.
    pub fn plan_from_context_frames_with_actions(
        &mut self,
        frames: &[Image],
        context_actions: &[Action],
    ) -> Result<PlanResult> {
        self.plan_from_frames_inner(frames, context_actions, None)
    }

    /// Plan directly from recent RGB context [`Image`]s and `context_actions` with an explicit
    /// borrowed [`WorldValueHead`] for terminal bootstrapping.
    pub fn plan_from_context_frames_with_value_head(
        &mut self,
        frames: &[Image],
        context_actions: &[Action],
        value_head: &WorldValueHead,
    ) -> Result<PlanResult> {
        self.plan_from_frames_inner(frames, context_actions, Some(value_head))
    }

    fn effective_plan_step(&self) -> u64 {
        if self.config.planner.warm_start && self.warm_start_pending_shift {
            self.plan_step.wrapping_add(1)
        } else {
            self.plan_step
        }
    }

    fn plan_from_state_inner(
        &mut self,
        state: &OmniRolloutState,
        override_vh: Option<&WorldValueHead>,
    ) -> Result<PlanResult> {
        check_wasm_gpu_readback(self.engine.device(), "OmniPlanner::plan_from_state")?;
        let prev_engine = self.engine.fork_state();
        let res = (|| -> Result<PlanResult> {
            self.engine.reset_from_rollout_state(state)?;
            let root_state = self.engine.fork_state();
            self.plan_from_batched_root(&root_state, override_vh)
        })();
        if res.is_err() {
            let _ = self.engine.restore_state(&prev_engine);
        }
        res
    }

    fn plan_from_frames_inner(
        &mut self,
        frames: &[Image],
        context_actions: &[Action],
        override_vh: Option<&WorldValueHead>,
    ) -> Result<PlanResult> {
        check_wasm_gpu_readback(self.engine.device(), "OmniPlanner::plan_from_context_frames")?;
        let prev_engine = self.engine.fork_state();
        let res = (|| -> Result<PlanResult> {
            let step_idx = self.effective_plan_step();
            let rollout_seed = mix_seed(&[self.config.planner.seed, step_idx, 0x504C_414E]);
            self.engine.reset_broadcast(frames, context_actions, Some(rollout_seed))?;
            let root_state = self.engine.fork_state();
            self.plan_from_batched_root(&root_state, override_vh)
        })();
        if res.is_err() {
            let _ = self.engine.restore_state(&prev_engine);
        }
        res
    }

    fn plan_from_batched_root(
        &mut self,
        root_state: &BatchedOmniState,
        override_vh: Option<&WorldValueHead>,
    ) -> Result<PlanResult> {
        let active_vh = override_vh.or(self.value_head.as_ref());
        if let Some(vh) = active_vh {
            validate_value_head(&self.engine, vh, &self.config)?;
        }

        let will_shift = self.config.planner.warm_start && self.warm_start_pending_shift;
        let effective_step = self.effective_plan_step();
        let shifted_ws = if self.config.planner.warm_start {
            self.warm_start.clone().map(|mut ws| {
                if will_shift {
                    ws.shift(&self.action_space);
                }
                ws
            })
        } else {
            None
        };
        let mut rng = Rng::seed(mix_seed(&[self.config.planner.seed, effective_step, 0x4D50_4352]));

        let (result, next_ws) = match self.config.planner.kind {
            PlannerKind::Exhaustive => {
                let res = plan_exhaustive(
                    &mut self.engine,
                    root_state,
                    &self.action_space,
                    &self.config,
                    &self.scorer,
                    active_vh,
                )?;
                (res, None)
            }
            PlannerKind::BeamSearch => {
                let ws_slice = match &shifted_ws {
                    Some(OmniWarmStart::Beam { nominal }) => Some(nominal.as_slice()),
                    _ => None,
                };
                let (res, new_ws) = plan_beam(
                    &mut self.engine,
                    root_state,
                    &self.action_space,
                    &self.config,
                    &self.scorer,
                    active_vh,
                    &mut rng,
                    ws_slice,
                )?;
                (res, Some(new_ws))
            }
            PlannerKind::Cem => {
                let (res, new_ws) = plan_cem(
                    &mut self.engine,
                    root_state,
                    &self.action_space,
                    &self.config,
                    &self.scorer,
                    active_vh,
                    &mut rng,
                    shifted_ws.as_ref(),
                )?;
                (res, Some(new_ws))
            }
            PlannerKind::Mppi => {
                let (res, new_ws) = plan_mppi(
                    &mut self.engine,
                    root_state,
                    &self.action_space,
                    &self.config,
                    &self.scorer,
                    active_vh,
                    &mut rng,
                    shifted_ws.as_ref(),
                )?;
                (res, Some(new_ws))
            }
        };

        self.plan_step = effective_step;
        if self.config.planner.warm_start {
            self.warm_start = next_ws;
            self.warm_start_pending_shift = self.warm_start.is_some();
        } else {
            self.warm_start = None;
            self.warm_start_pending_shift = false;
        }
        Ok(result)
    }
}

fn validate_action_space_matches_model(space: &ActionSpace, model_action: &WorldActionConfig) -> Result<()> {
    match (space, model_action) {
        (ActionSpace::Discrete { names }, WorldActionConfig::Discrete { num_actions })
            if names.len() == *num_actions =>
        {
            Ok(())
        }
        (ActionSpace::Continuous { dim, .. }, WorldActionConfig::Continuous { dim: model_dim })
            if *dim == *model_dim =>
        {
            Ok(())
        }
        _ => Err(OmniError::Invalid(format!(
            "OmniPlanner: ActionSpace {space:?} does not match model WorldActionConfig {model_action:?}"
        ))),
    }
}
