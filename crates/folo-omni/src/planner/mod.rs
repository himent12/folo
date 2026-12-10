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

mod mixed;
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
use crate::engine::{
    BatchedOmniRolloutEngine, BatchedOmniState, BatchedPriorMode, OmniModel, OmniRolloutState,
};
use crate::error::{OmniError, Result};
use crate::rl::OmniActorCritic;

use self::sampling::{OmniWarmStart, plan_cem, plan_mppi};
use self::scoring::{validate_actor_critic, validate_value_head};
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

fn default_policy_prior_fraction() -> f32 {
    0.25
}

fn prior_mode_for_config(config: &OmniPlannerConfig) -> BatchedPriorMode {
    if config.fast_future_prior { BatchedPriorMode::FuturePyramidReuse } else { BatchedPriorMode::FullEncode }
}

fn default_policy_prior_weight() -> f32 {
    0.15
}

/// Configuration for [`OmniPlanner`]: wraps [`folo_world::PlannerConfig`] with object-aware
/// [`OmniPlanObjective`]s, detection decoding [`NmsConfig`] + `iou_alpha`, optional terminal
/// value bootstrapping weight, and TD-MPC2 policy-guided search weights.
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
    /// Multiplier applied to optional terminal [`WorldValueHead`] or [`OmniActorCritic`] critic
    /// bootstrapping (`gamma^H * S_H * value_weight * V(s_H)`). Must be finite and `>= 0.0` (`0.0` disables).
    #[serde(default = "default_value_weight")]
    pub value_weight: f32,
    /// Fraction of `Cem` / `Mppi` candidate trajectories seeded by [`OmniActorCritic`]'s Actor
    /// policy when attached (in `[0.0, 1.0]`, default `0.25`). Ignored when no actor-critic is attached.
    #[serde(default = "default_policy_prior_fraction")]
    pub policy_prior_fraction: f32,
    /// Prior log-probability bonus weight (`policy_prior_weight * log_pi(a | s)`) used for
    /// policy-guided [`PlannerKind::BeamSearch`] ranking when an [`OmniActorCritic`] is attached
    /// (`>= 0.0`, default `0.15`).
    #[serde(default = "default_policy_prior_weight")]
    pub policy_prior_weight: f32,
    /// Opt-in fast multi-step imagination prior mode: switches [`BatchedOmniRolloutEngine`] to
    /// [`BatchedPriorMode::FuturePyramidReuse`] on steps `h >= 1`, building Vision → World priors
    /// directly from the preceding step's V-JEPA-aligned [`crate::FuturePyramid`] without re-running
    /// `OmniPerceptionEncoder + OmniNeck` (default `false` for exact backward compatibility).
    #[serde(default)]
    pub fast_future_prior: bool,
    /// Opt-in fast RL state feature extraction: when an [`OmniActorCritic`] is attached, extracts
    /// Actor features at rollout steps `h >= 1` (Policy-Guided `Cem`/`Mppi`/`BeamSearch`) and
    /// terminal critic features `V(s_H)` directly from [`crate::FuturePyramid`] via
    /// [`crate::extract_rl_features_from_future_mode`] (honoring `actor_critic.config().feature_mode`)
    /// instead of re-encoding imagined frames through `OmniPerceptionEncoder + OmniNeck`
    /// (default `false` for exact backward compatibility).
    #[serde(default)]
    pub fast_future_rl_features: bool,
}

impl Default for OmniPlannerConfig {
    fn default() -> Self {
        Self {
            planner: PlannerConfig::default(),
            objectives: default_objectives(),
            nms: NmsConfig::default(),
            iou_alpha: default_iou_alpha(),
            value_weight: default_value_weight(),
            policy_prior_fraction: default_policy_prior_fraction(),
            policy_prior_weight: default_policy_prior_weight(),
            fast_future_prior: false,
            fast_future_rl_features: false,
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

    /// Set the terminal [`WorldValueHead`] / [`OmniActorCritic`] critic bootstrap weight (`>= 0.0`).
    pub fn with_value_weight(mut self, value_weight: f32) -> Self {
        self.value_weight = value_weight;
        self
    }

    /// Set the fraction of `Cem` / `Mppi` trajectories proposed by [`OmniActorCritic`] in `[0.0, 1.0]`.
    pub fn with_policy_prior_fraction(mut self, fraction: f32) -> Self {
        self.policy_prior_fraction = fraction;
        self
    }

    /// Set the `BeamSearch` policy prior bonus weight (`>= 0.0`).
    pub fn with_policy_prior_weight(mut self, weight: f32) -> Self {
        self.policy_prior_weight = weight;
        self
    }

    /// Enable or disable [`BatchedPriorMode::FuturePyramidReuse`] during multi-step MPC imagination.
    pub fn with_fast_future_prior(mut self, on: bool) -> Self {
        self.fast_future_prior = on;
        self
    }

    /// Enable or disable direct [`crate::FuturePyramid`] RL feature extraction for Policy-Guided
    /// MPC rollouts (`h >= 1`) and terminal critic bootstrapping.
    pub fn with_fast_future_rl_features(mut self, on: bool) -> Self {
        self.fast_future_rl_features = on;
        self
    }

    /// Validate planner, NMS/IoU, value/policy weights, and objectives against `(action_space, class_names, num_classes)`.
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
        if !self.policy_prior_fraction.is_finite() || !(0.0..=1.0).contains(&self.policy_prior_fraction) {
            return Err(OmniError::Invalid(format!(
                "OmniPlannerConfig: policy_prior_fraction must be finite and in [0.0, 1.0], got {}",
                self.policy_prior_fraction
            )));
        }
        if !self.policy_prior_weight.is_finite() || self.policy_prior_weight < 0.0 {
            return Err(OmniError::Invalid(format!(
                "OmniPlannerConfig: policy_prior_weight must be finite and >= 0.0, got {}",
                self.policy_prior_weight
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
    actor_critic: Option<OmniActorCritic>,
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
        engine.set_prior_mode(prior_mode_for_config(&config));
        Ok(Self {
            engine,
            action_space,
            config,
            scorer,
            value_head: None,
            actor_critic: None,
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
        engine.set_prior_mode(prior_mode_for_config(&config));
        Ok(Self {
            engine,
            action_space,
            config,
            scorer,
            value_head: None,
            actor_critic: None,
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

    /// Attach an owned [`OmniActorCritic`] for TD-MPC2 Policy-Guided MPC proposals, BeamSearch
    /// prior guidance, and ensemble critic terminal bootstrapping.
    pub fn with_actor_critic(mut self, actor_critic: OmniActorCritic) -> Result<Self> {
        self.set_actor_critic(Some(actor_critic))?;
        Ok(self)
    }

    /// Attach or detach an owned [`OmniActorCritic`].
    pub fn set_actor_critic(&mut self, actor_critic: Option<OmniActorCritic>) -> Result<()> {
        if let Some(ref ac) = actor_critic {
            validate_actor_critic(&self.engine, ac, &self.config)?;
        }
        self.actor_critic = actor_critic;
        Ok(())
    }

    /// Borrow the attached [`OmniActorCritic`], if any.
    pub fn actor_critic(&self) -> Option<&OmniActorCritic> {
        self.actor_critic.as_ref()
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
        if let Some(ref ac) = self.actor_critic {
            validate_actor_critic(&self.engine, ac, &config)?;
        }
        let reset_ws = config.planner.kind != self.config.planner.kind
            || config.planner.horizon != self.config.planner.horizon
            || config.planner.action_repeat != self.config.planner.action_repeat
            || config.objectives != self.config.objectives
            || !config.planner.warm_start;
        self.engine.set_noise_mode(config.planner.noise_mode);
        self.engine.set_prior_mode(prior_mode_for_config(&config));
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

    /// Plan from a single-stream [`OmniRolloutState`] (using the attached [`WorldValueHead`] and/or
    /// [`OmniActorCritic`] if set). Transactional on error.
    pub fn plan_from_state(&mut self, state: &OmniRolloutState) -> Result<PlanResult> {
        self.plan_from_state_inner(state, None, None)
    }

    /// Plan from a single-stream [`OmniRolloutState`] using an explicit borrowed [`WorldValueHead`]
    /// for terminal bootstrapping (`gamma^H * S_H * value_weight * V(s_H)`). Transactional on error.
    pub fn plan_from_state_with_value_head(
        &mut self,
        state: &OmniRolloutState,
        value_head: &WorldValueHead,
    ) -> Result<PlanResult> {
        self.plan_from_state_inner(state, Some(value_head), None)
    }

    /// Plan from a single-stream [`OmniRolloutState`] using an explicit borrowed [`OmniActorCritic`]
    /// for TD-MPC2 policy proposals, BeamSearch prior guidance, and ensemble critic terminal
    /// bootstrapping (taking terminal-value precedence over any attached [`WorldValueHead`]).
    /// Transactional on error.
    pub fn plan_from_state_with_actor_critic(
        &mut self,
        state: &OmniRolloutState,
        actor_critic: &OmniActorCritic,
    ) -> Result<PlanResult> {
        self.plan_from_state_inner(state, None, Some(actor_critic))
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
        self.plan_from_frames_inner(frames, context_actions, None, None)
    }

    /// Plan directly from recent RGB context [`Image`]s and `context_actions` with an explicit
    /// borrowed [`WorldValueHead`] for terminal bootstrapping.
    pub fn plan_from_context_frames_with_value_head(
        &mut self,
        frames: &[Image],
        context_actions: &[Action],
        value_head: &WorldValueHead,
    ) -> Result<PlanResult> {
        self.plan_from_frames_inner(frames, context_actions, Some(value_head), None)
    }

    /// Plan directly from recent RGB context [`Image`]s and `context_actions` with an explicit
    /// borrowed [`OmniActorCritic`] for Policy-Guided GPU MPC (taking terminal-value precedence
    /// over any attached [`WorldValueHead`]).
    pub fn plan_from_context_frames_with_actor_critic(
        &mut self,
        frames: &[Image],
        context_actions: &[Action],
        actor_critic: &OmniActorCritic,
    ) -> Result<PlanResult> {
        self.plan_from_frames_inner(frames, context_actions, None, Some(actor_critic))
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
        override_ac: Option<&OmniActorCritic>,
    ) -> Result<PlanResult> {
        check_wasm_gpu_readback(self.engine.device(), "OmniPlanner::plan_from_state")?;
        let prev_engine = self.engine.fork_state();
        let res = (|| -> Result<PlanResult> {
            self.engine.reset_from_rollout_state(state)?;
            let root_state = self.engine.fork_state();
            self.plan_from_batched_root(&root_state, override_vh, override_ac)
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
        override_ac: Option<&OmniActorCritic>,
    ) -> Result<PlanResult> {
        check_wasm_gpu_readback(self.engine.device(), "OmniPlanner::plan_from_context_frames")?;
        let prev_engine = self.engine.fork_state();
        let res = (|| -> Result<PlanResult> {
            let step_idx = self.effective_plan_step();
            let rollout_seed = mix_seed(&[self.config.planner.seed, step_idx, 0x504C_414E]);
            self.engine.reset_broadcast(frames, context_actions, Some(rollout_seed))?;
            let root_state = self.engine.fork_state();
            self.plan_from_batched_root(&root_state, override_vh, override_ac)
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
        override_ac: Option<&OmniActorCritic>,
    ) -> Result<PlanResult> {
        // Explicit `*_with_actor_critic` gives the supplied Actor-Critic terminal-value precedence
        // over an attached `self.value_head`, while explicit `*_with_value_head` takes precedence
        // over an attached `self.actor_critic`.
        let active_vh =
            override_vh.or_else(|| if override_ac.is_some() { None } else { self.value_head.as_ref() });
        if let Some(vh) = active_vh {
            validate_value_head(&self.engine, vh, &self.config)?;
        }
        let active_ac = override_ac.or(self.actor_critic.as_ref());
        if let Some(ac) = active_ac {
            validate_actor_critic(&self.engine, ac, &self.config)?;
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

        let (result, next_ws) = dispatch_plan(
            &mut self.engine,
            root_state,
            &self.action_space,
            &self.config,
            &self.scorer,
            active_vh,
            active_ac,
            &mut rng,
            shifted_ws.as_ref(),
        )?;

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

#[allow(clippy::too_many_arguments)]
fn dispatch_plan<M: OmniModel>(
    engine: &mut BatchedOmniRolloutEngine<M>,
    root_state: &BatchedOmniState,
    action_space: &ActionSpace,
    config: &OmniPlannerConfig,
    scorer: &ObjectAwareBranchScorer,
    active_vh: Option<&WorldValueHead>,
    active_ac: Option<&OmniActorCritic>,
    rng: &mut Rng,
    shifted_ws: Option<&OmniWarmStart>,
) -> Result<(PlanResult, Option<OmniWarmStart>)> {
    match config.planner.kind {
        PlannerKind::Exhaustive => {
            let res =
                plan_exhaustive(engine, root_state, action_space, config, scorer, active_vh, active_ac)?;
            Ok((res, None))
        }
        PlannerKind::BeamSearch => {
            let ws_slice = match shifted_ws {
                Some(OmniWarmStart::Beam { nominal }) => Some(nominal.as_slice()),
                _ => None,
            };
            let (res, new_ws) = plan_beam(
                engine,
                root_state,
                action_space,
                config,
                scorer,
                active_vh,
                active_ac,
                rng,
                ws_slice,
            )?;
            Ok((res, Some(new_ws)))
        }
        PlannerKind::Cem => {
            let (res, new_ws) = plan_cem(
                engine,
                root_state,
                action_space,
                config,
                scorer,
                active_vh,
                active_ac,
                rng,
                shifted_ws,
            )?;
            Ok((res, Some(new_ws)))
        }
        PlannerKind::Mppi => {
            let (res, new_ws) = plan_mppi(
                engine,
                root_state,
                action_space,
                config,
                scorer,
                active_vh,
                active_ac,
                rng,
                shifted_ws,
            )?;
            Ok((res, Some(new_ws)))
        }
    }
}

/// Stateless Policy-Guided MPC helper operating over a borrowed [`BatchedOmniRolloutEngine`]
/// (used by [`crate::rl::OmniRlTrainer::collect_env_episodes`] without cloning the world model).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn plan_with_borrowed_engine<M: OmniModel>(
    engine: &mut BatchedOmniRolloutEngine<M>,
    frames: &[Image],
    context_actions: &[Action],
    action_space: &ActionSpace,
    config: &OmniPlannerConfig,
    actor_critic: Option<&OmniActorCritic>,
    seed: u64,
) -> Result<PlanResult> {
    validate_action_space_matches_model(action_space, &engine.model().config().action)?;
    let mcfg = engine.omni_model().config();
    let scorer = config.validate(action_space, &mcfg.class_names, mcfg.num_classes)?;
    if let Some(ac) = actor_critic {
        validate_actor_critic(engine, ac, config)?;
    }
    let prev_noise = engine.noise_mode();
    let prev_prior_mode = engine.prior_mode();
    let prev_state = engine.fork_state();
    engine.set_noise_mode(config.planner.noise_mode);
    engine.set_prior_mode(prior_mode_for_config(config));
    let res = (|| -> Result<PlanResult> {
        let rollout_seed = mix_seed(&[config.planner.seed, seed, 0x504C_414E]);
        engine.reset_broadcast(frames, context_actions, Some(rollout_seed))?;
        let root_state = engine.fork_state();
        let mut rng = Rng::seed(mix_seed(&[config.planner.seed, seed, 0x4D50_4352]));
        let (plan, _) = dispatch_plan(
            engine,
            &root_state,
            action_space,
            config,
            &scorer,
            None,
            actor_critic,
            &mut rng,
            None,
        )?;
        Ok(plan)
    })();
    engine.set_noise_mode(prev_noise);
    engine.set_prior_mode(prev_prior_mode);
    let _ = engine.restore_state(&prev_state);
    res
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

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use folo_api::OmniPlanObjective;
    use folo_core::rng::Rng;
    use folo_core::{Tensor, no_grad};
    use folo_data::Image;
    use folo_data::world::ActionSpace;
    use folo_nn::Module;
    use folo_world::{OdeSolver, PlannerConfig, SampleConfig, WorldActionConfig};

    use super::{OmniPlannerConfig, plan_with_borrowed_engine};
    use crate::config::{OmniModelConfig, OmniScale};
    use crate::engine::{BatchedOmniRolloutEngine, BatchedPriorMode};
    use crate::model::FoloOmniModel;

    fn make_img(phase: u8) -> Image {
        let mut data = Vec::with_capacity(32 * 32 * 3);
        for y in 0..32u32 {
            for x in 0..32u32 {
                data.push(((x * 7 + phase as u32 * 19) & 0xFF) as u8);
                data.push(((y * 11 + phase as u32 * 31) & 0xFF) as u8);
                data.push((((x + y) * 5 + phase as u32 * 13) & 0xFF) as u8);
            }
        }
        Image { width: 32, height: 32, data }
    }

    #[test]
    fn plan_with_borrowed_engine_forces_full_encode_when_fast_future_prior_is_false() {
        let mut rng = Rng::seed(9021);
        let cfg = OmniModelConfig::new(
            OmniScale::TinyTest,
            [32, 32],
            3,
            2,
            WorldActionConfig::Discrete { num_actions: 4 },
        )
        .with_memory_channels(8)
        .with_reward_done(true)
        .with_object_prior(true);
        let model = FoloOmniModel::new(cfg, &mut rng).unwrap();
        {
            let _ng = no_grad();
            for (name, p) in model.named_parameters() {
                if name.contains("spatial_proj.")
                    || name.contains("cond_fc2.")
                    || name.contains("out_conv.")
                    || name.contains("film.proj.")
                    || name.contains("fuse_out.")
                    || name.ends_with(".gamma")
                {
                    p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.2, &mut rng)).unwrap();
                }
            }
        }
        model.eval();

        let sample_cfg = SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true);
        let frames = [make_img(2), make_img(11)];
        let space = ActionSpace::Discrete { names: vec!["a".into(), "b".into(), "c".into(), "d".into()] };
        let objectives = vec![OmniPlanObjective::NeuralReward { weight: 1.0 }];
        let cfg_full =
            OmniPlannerConfig::new(PlannerConfig::cem(3, 4, 2, 1).with_seed(19), objectives.clone())
                .with_fast_future_prior(false);
        let cfg_fast = OmniPlannerConfig::new(PlannerConfig::cem(3, 4, 2, 1).with_seed(19), objectives)
            .with_fast_future_prior(true);

        let mut eng_borrowed_fp =
            BatchedOmniRolloutEngine::new(model.clone_weights().unwrap(), sample_cfg, 4, 19)
                .unwrap()
                .with_prior_mode(BatchedPriorMode::FuturePyramidReuse);
        let mut eng_clean_full =
            BatchedOmniRolloutEngine::new(model.clone_weights().unwrap(), sample_cfg, 4, 19).unwrap();
        let mut eng_ref_fast = BatchedOmniRolloutEngine::new(model, sample_cfg, 4, 19)
            .unwrap()
            .with_prior_mode(BatchedPriorMode::FuturePyramidReuse);

        let res_borrowed =
            plan_with_borrowed_engine(&mut eng_borrowed_fp, &frames, &[], &space, &cfg_full, None, 5)
                .unwrap();
        let res_clean_full =
            plan_with_borrowed_engine(&mut eng_clean_full, &frames, &[], &space, &cfg_full, None, 5).unwrap();
        let res_ref_fast =
            plan_with_borrowed_engine(&mut eng_ref_fast, &frames, &[], &space, &cfg_fast, None, 5).unwrap();

        assert_eq!(
            eng_borrowed_fp.prior_mode(),
            BatchedPriorMode::FuturePyramidReuse,
            "plan_with_borrowed_engine must restore caller's prior_mode on exit"
        );
        assert_eq!(res_borrowed.action_sequence, res_clean_full.action_sequence);
        assert!(
            (res_borrowed.expected_return - res_clean_full.expected_return).abs() < 1e-6,
            "borrowed FuturePyramidReuse engine with fast_future_prior=false ({}) must match FullEncode ({})",
            res_borrowed.expected_return,
            res_clean_full.expected_return
        );
        assert!(
            (res_ref_fast.expected_return - res_clean_full.expected_return).abs() > 1e-6,
            "non-vacuity: fast_future_prior=true ({}) and false ({}) should differ on perturbed weights",
            res_ref_fast.expected_return,
            res_clean_full.expected_return
        );
    }
}
