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
pub(crate) mod scoring;
mod tree;
mod uncertainty;

use folo_api::OmniPlanObjective;
use folo_core::rng::Rng;
use folo_data::world::{Action, ActionSpace};
use folo_data::{Image, mix_seed};
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::NmsConfig;
use folo_world::{
    BatchedNoiseMode, PlanResult, PlannerConfig, PlannerKind, SampleConfig, WorldActionConfig, WorldValueHead,
};
use serde::{Deserialize, Serialize};

use crate::engine::helpers::check_wasm_gpu_readback;
use crate::engine::{
    BatchedOmniRolloutEngine, BatchedOmniState, BatchedPriorMode, OmniModel, OmniRolloutState,
};
use crate::error::{
    OmniError, Result, builder_setters, check_ge1, check_nonneg_f32, check_prob_f32, ensure_omni,
};
use crate::rl::OmniActorCritic;

use self::sampling::{OmniWarmStart, plan_cem, plan_mppi};
use self::scoring::{validate_actor_critic, validate_value_head};
use self::tree::{branch_factor, checked_pow_usize, plan_beam, plan_exhaustive};

pub use self::objectives::ObjectAwareBranchScorer;

fn prior_mode_for_config(config: &OmniPlannerConfig) -> BatchedPriorMode {
    if config.fast_future_prior { BatchedPriorMode::FuturePyramidReuse } else { BatchedPriorMode::FullEncode }
}

fn is_false(v: &bool) -> bool {
    !*v
}

/// Extended output of one risk-averse [`OmniPlanner`] call, pairing [`PlanResult`] with epistemic
/// uncertainty diagnostics and reliability gating.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OmniPlanReport {
    /// Underlying MPC plan (`best_action`, `action_sequence`, `expected_return`, `survival_prob`,
    /// `branches_evaluated`, `imagined_steps`).
    pub plan: PlanResult,
    /// Epistemic terminal critic ensemble standard deviation `std_k(V_k(s_H))` of the chosen
    /// trajectory when an [`OmniActorCritic`] ensemble is evaluated (`None` otherwise).
    pub critic_std: Option<f32>,
    /// Standard deviation of trajectory returns across `uncertainty_replicas > 1` independent flow
    /// noise replicas for the chosen trajectory (`None` when `uncertainty_replicas == 1`).
    pub flow_return_std: Option<f32>,
    /// Mean per-step horizon reliability `mean_{h=1..=H*R} exp(-horizon_reliability_decay * h)`
    /// in `(0.0, 1.0]` (`1.0` when `horizon_reliability_decay == 0.0`).
    pub mean_horizon_reliability: f32,
    /// `true` unless `max_plan_uncertainty` is `Some(limit)` and either `critic_std` or
    /// `flow_return_std` exceeds `limit`.
    pub reliable: bool,
}

/// Configuration for [`OmniPlanner`]: wraps [`folo_world::PlannerConfig`] with object-aware
/// [`OmniPlanObjective`]s, detection decoding [`NmsConfig`] + `iou_alpha`, optional terminal
/// value bootstrapping weight, TD-MPC2 policy-guided search weights, and risk-averse uncertainty
/// controls.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OmniPlannerConfig {
    /// Underlying MPC search & trajectory accumulation settings (`Exhaustive`, `BeamSearch`,
    /// `Cem`, `Mppi`, horizon, discount `gamma`, terminal_penalty, survival_weighting,
    /// action_repeat, warm_start, noise_mode, etc.).
    pub planner: PlannerConfig,
    /// Object-aware and neural-reward objectives summed at every imagined transition.
    pub objectives: Vec<OmniPlanObjective>,
    /// Post-processing / NMS settings used when decoding imagined [`crate::FuturePyramid`] boxes.
    pub nms: NmsConfig,
    /// IoU score fusion exponent in `[0.0, 1.0]` used when decoding imagined detections.
    pub iou_alpha: f32,
    /// Multiplier applied to optional terminal [`WorldValueHead`] or [`OmniActorCritic`] critic
    /// bootstrapping (`gamma^H * S_H * value_weight * V(s_H)`). Must be finite and `>= 0.0` (`0.0` disables).
    pub value_weight: f32,
    /// Fraction of `Cem` / `Mppi` candidate trajectories seeded by [`OmniActorCritic`]'s Actor
    /// policy when attached (in `[0.0, 1.0]`, default `0.25`). Ignored when no actor-critic is attached.
    pub policy_prior_fraction: f32,
    /// Prior log-probability bonus weight (`policy_prior_weight * log_pi(a | s)`) used for
    /// policy-guided [`PlannerKind::BeamSearch`] ranking when an [`OmniActorCritic`] is attached
    /// (`>= 0.0`, default `0.15`).
    pub policy_prior_weight: f32,
    /// Opt-in fast multi-step imagination prior mode: switches [`BatchedOmniRolloutEngine`] to
    /// [`BatchedPriorMode::FuturePyramidReuse`] on steps `h >= 1`, building Vision → World priors
    /// directly from the preceding step's V-JEPA-aligned [`crate::FuturePyramid`] without re-running
    /// `OmniPerceptionEncoder + OmniNeck` (default `false` for exact backward compatibility).
    pub fast_future_prior: bool,
    /// Opt-in fast RL state feature extraction: when an [`OmniActorCritic`] is attached, extracts
    /// Actor features at rollout steps `h >= 1` (Policy-Guided `Cem`/`Mppi`/`BeamSearch`) and
    /// terminal critic features `V(s_H)` directly from [`crate::FuturePyramid`] via
    /// [`crate::extract_rl_features_from_future_mode`] (honoring `actor_critic.config().feature_mode`)
    /// instead of re-encoding imagined frames through `OmniPerceptionEncoder + OmniNeck`
    /// (default `false` for exact backward compatibility).
    pub fast_future_rl_features: bool,
    /// Terminal LCB epistemic uncertainty penalty weight (`-critic_uncertainty_beta * std_k(V_k(s_H))`)
    /// applied to attached [`OmniActorCritic`] ensemble disagreement (`>= 0.0`, default `0.0`).
    pub critic_uncertainty_beta: f32,
    /// Multi-replica flow rollout LCB penalty weight (`mu_R - flow_uncertainty_beta * sigma_R`)
    /// when `uncertainty_replicas > 1` (`>= 0.0`, default `0.0`).
    pub flow_uncertainty_beta: f32,
    /// Number of independent flow-noise replicas (`>= 1`, default `1`) evaluated per candidate
    /// action sequence (Common Random Numbers within each replica, independent across replicas).
    pub uncertainty_replicas: usize,
    /// Exponential horizon reliability decay rate (`>= 0.0`, default `0.0`) discounting optimistic
    /// object rewards (`Approach`, `AlignAxis`, `KeepVisible`) by `exp(-lambda * h)` while keeping
    /// `Avoid` hazard penalties at full conservative strength.
    pub horizon_reliability_decay: f32,
    /// When `true`, weights optimistic object rewards (`Approach`, `AlignAxis`, `KeepVisible`) by
    /// detection confidence (`det.score`) while keeping `Avoid` un-attenuated (default `false`).
    pub confidence_weighted_objectives: bool,
    /// Optional uncertainty threshold flagging [`OmniPlanReport::reliable`] as `false` whenever
    /// `critic_std` or `flow_return_std` exceeds this bound (`>= 0.0`, default `None`).
    pub max_plan_uncertainty: Option<f32>,
    /// Opt-in Quasi-Monte-Carlo (Cranley-Patterson randomized prime-base Halton sequence with
    /// Acklam inverse-normal mapping) for continuous `Cem` and `Mppi` action sampling
    /// (default `false` for bit-exact backward compatibility).
    #[serde(default, skip_serializing_if = "is_false")]
    pub qmc_sampling: bool,
}

impl Default for OmniPlannerConfig {
    fn default() -> Self {
        Self {
            planner: PlannerConfig::default(),
            objectives: vec![OmniPlanObjective::NeuralReward { weight: 1.0 }],
            nms: NmsConfig::default(),
            iou_alpha: DEFAULT_IOU_FUSION_ALPHA,
            value_weight: 1.0,
            policy_prior_fraction: 0.25,
            policy_prior_weight: 0.15,
            fast_future_prior: false,
            fast_future_rl_features: false,
            critic_uncertainty_beta: 0.0,
            flow_uncertainty_beta: 0.0,
            uncertainty_replicas: 1,
            horizon_reliability_decay: 0.0,
            confidence_weighted_objectives: false,
            max_plan_uncertainty: None,
            qmc_sampling: false,
        }
    }
}

impl OmniPlannerConfig {
    /// Construct an [`OmniPlannerConfig`] from an underlying [`PlannerConfig`] and `objectives`.
    pub fn new(planner: PlannerConfig, objectives: Vec<OmniPlanObjective>) -> Self {
        Self { planner, objectives, ..Self::default() }
    }

    builder_setters! {
        /// Replace the [`NmsConfig`] used for imagined detection decoding.
        with_nms(nms: NmsConfig);
        /// Set the IoU score fusion exponent in `[0.0, 1.0]`.
        with_iou_alpha(iou_alpha: f32);
        /// Set the terminal [`WorldValueHead`] / [`OmniActorCritic`] critic bootstrap weight (`>= 0.0`).
        with_value_weight(value_weight: f32);
        /// Set the fraction of `Cem` / `Mppi` trajectories proposed by [`OmniActorCritic`] in `[0.0, 1.0]`.
        with_policy_prior_fraction(policy_prior_fraction: f32);
        /// Set the `BeamSearch` policy prior bonus weight (`>= 0.0`).
        with_policy_prior_weight(policy_prior_weight: f32);
        /// Enable or disable [`BatchedPriorMode::FuturePyramidReuse`] during multi-step MPC imagination.
        with_fast_future_prior(fast_future_prior: bool);
        /// Enable or disable direct [`crate::FuturePyramid`] RL feature extraction for Policy-Guided
        /// MPC rollouts (`h >= 1`) and terminal critic bootstrapping.
        with_fast_future_rl_features(fast_future_rl_features: bool);
        /// Set the terminal critic-ensemble LCB penalty weight (`>= 0.0`).
        with_critic_uncertainty_beta(critic_uncertainty_beta: f32);
        /// Set the multi-replica flow rollout LCB penalty weight (`>= 0.0`).
        with_flow_uncertainty_beta(flow_uncertainty_beta: f32);
        /// Set the number of independent flow-noise replicas (`>= 1`).
        with_uncertainty_replicas(uncertainty_replicas: usize);
        /// Set the exponential horizon reliability decay rate (`>= 0.0`) for optimistic object rewards.
        with_horizon_reliability_decay(horizon_reliability_decay: f32);
        /// Enable or disable detection-confidence weighting on optimistic object rewards (`Avoid` stays full strength).
        with_confidence_weighted_objectives(confidence_weighted_objectives: bool);
        /// Set the optional uncertainty ceiling above which [`OmniPlanReport::reliable`] becomes `false`.
        with_max_plan_uncertainty(max_plan_uncertainty: Option<f32>);
        /// Enable or disable Quasi-Monte-Carlo (randomized Halton) continuous action sampling in CEM/MPPI.
        with_qmc_sampling(qmc_sampling: bool);
    }

    /// Validate planner, NMS/IoU, value/policy/uncertainty weights, and objectives against `(action_space, class_names, num_classes)`.
    pub fn validate(
        &self,
        action_space: &ActionSpace,
        class_names: &[String],
        num_classes: usize,
    ) -> Result<ObjectAwareBranchScorer> {
        const C: &str = "OmniPlannerConfig";
        self.planner.validate(action_space)?;
        check_prob_f32(C, "iou_alpha", self.iou_alpha)?;
        check_nonneg_f32(C, "value_weight", self.value_weight)?;
        check_prob_f32(C, "policy_prior_fraction", self.policy_prior_fraction)?;
        check_nonneg_f32(C, "policy_prior_weight", self.policy_prior_weight)?;
        check_nonneg_f32(C, "critic_uncertainty_beta", self.critic_uncertainty_beta)?;
        check_nonneg_f32(C, "flow_uncertainty_beta", self.flow_uncertainty_beta)?;
        check_ge1(C, "uncertainty_replicas", self.uncertainty_replicas)?;
        check_nonneg_f32(C, "horizon_reliability_decay", self.horizon_reliability_decay)?;
        if let Some(max_u) = self.max_plan_uncertainty {
            check_nonneg_f32(C, "max_plan_uncertainty", max_u)?;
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
        let _ = config.validate(&action_space, &mcfg.class_names, mcfg.num_classes)?;
        let batch_size = Self::recommended_batch_size(&config.planner, &action_space)?;
        let engine = BatchedOmniRolloutEngine::new(model, sample_cfg, batch_size, config.planner.seed)?;
        Self::from_engine(engine, action_space, config)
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
        self.plan_from_state_report(state).map(|r| r.plan)
    }

    /// Plan from a single-stream [`OmniRolloutState`], returning [`OmniPlanReport`] with epistemic
    /// uncertainty diagnostics (`critic_std`, `flow_return_std`, `mean_horizon_reliability`,
    /// `reliable`). Transactional on error.
    pub fn plan_from_state_report(&mut self, state: &OmniRolloutState) -> Result<OmniPlanReport> {
        self.plan_from_state_inner(state, None, None)
    }

    /// Plan from a single-stream [`OmniRolloutState`] using an explicit borrowed [`WorldValueHead`]
    /// for terminal bootstrapping (`gamma^H * S_H * value_weight * V(s_H)`). Transactional on error.
    pub fn plan_from_state_with_value_head(
        &mut self,
        state: &OmniRolloutState,
        value_head: &WorldValueHead,
    ) -> Result<PlanResult> {
        self.plan_from_state_with_value_head_report(state, value_head).map(|r| r.plan)
    }

    /// Plan from a single-stream [`OmniRolloutState`] using an explicit borrowed [`WorldValueHead`],
    /// returning [`OmniPlanReport`] with uncertainty diagnostics. Transactional on error.
    pub fn plan_from_state_with_value_head_report(
        &mut self,
        state: &OmniRolloutState,
        value_head: &WorldValueHead,
    ) -> Result<OmniPlanReport> {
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
        self.plan_from_state_with_actor_critic_report(state, actor_critic).map(|r| r.plan)
    }

    /// Plan from a single-stream [`OmniRolloutState`] using an explicit borrowed [`OmniActorCritic`],
    /// returning [`OmniPlanReport`] with uncertainty diagnostics. Transactional on error.
    pub fn plan_from_state_with_actor_critic_report(
        &mut self,
        state: &OmniRolloutState,
        actor_critic: &OmniActorCritic,
    ) -> Result<OmniPlanReport> {
        self.plan_from_state_inner(state, None, Some(actor_critic))
    }

    /// Plan directly from recent RGB context [`Image`]s (oldest to newest, no prior action history).
    pub fn plan_from_context_frames(&mut self, frames: &[Image]) -> Result<PlanResult> {
        self.plan_from_context_frames_report(frames).map(|r| r.plan)
    }

    /// Plan directly from recent RGB context [`Image`]s (oldest to newest, no prior action history),
    /// returning [`OmniPlanReport`] with uncertainty diagnostics.
    pub fn plan_from_context_frames_report(&mut self, frames: &[Image]) -> Result<OmniPlanReport> {
        self.plan_from_context_frames_with_actions_report(frames, &[])
    }

    /// Plan directly from recent RGB context [`Image`]s and chronological `context_actions`.
    pub fn plan_from_context_frames_with_actions(
        &mut self,
        frames: &[Image],
        context_actions: &[Action],
    ) -> Result<PlanResult> {
        self.plan_from_context_frames_with_actions_report(frames, context_actions).map(|r| r.plan)
    }

    /// Plan directly from recent RGB context [`Image`]s and chronological `context_actions`,
    /// returning [`OmniPlanReport`] with uncertainty diagnostics.
    pub fn plan_from_context_frames_with_actions_report(
        &mut self,
        frames: &[Image],
        context_actions: &[Action],
    ) -> Result<OmniPlanReport> {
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
        self.plan_from_context_frames_with_value_head_report(frames, context_actions, value_head)
            .map(|r| r.plan)
    }

    /// Plan directly from recent RGB context [`Image`]s and `context_actions` with an explicit
    /// borrowed [`WorldValueHead`], returning [`OmniPlanReport`] with uncertainty diagnostics.
    pub fn plan_from_context_frames_with_value_head_report(
        &mut self,
        frames: &[Image],
        context_actions: &[Action],
        value_head: &WorldValueHead,
    ) -> Result<OmniPlanReport> {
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
        self.plan_from_context_frames_with_actor_critic_report(frames, context_actions, actor_critic)
            .map(|r| r.plan)
    }

    /// Plan directly from recent RGB context [`Image`]s and `context_actions` with an explicit
    /// borrowed [`OmniActorCritic`], returning [`OmniPlanReport`] with uncertainty diagnostics.
    pub fn plan_from_context_frames_with_actor_critic_report(
        &mut self,
        frames: &[Image],
        context_actions: &[Action],
        actor_critic: &OmniActorCritic,
    ) -> Result<OmniPlanReport> {
        self.plan_from_frames_inner(frames, context_actions, None, Some(actor_critic))
    }

    fn effective_plan_step(&self) -> u64 {
        if self.config.planner.warm_start && self.warm_start_pending_shift {
            self.plan_step.wrapping_add(1)
        } else {
            self.plan_step
        }
    }

    fn plan_transactional<F>(
        &mut self,
        op_name: &'static str,
        override_vh: Option<&WorldValueHead>,
        override_ac: Option<&OmniActorCritic>,
        reset: F,
    ) -> Result<OmniPlanReport>
    where
        F: FnOnce(&mut BatchedOmniRolloutEngine<M>, u64) -> Result<()>,
    {
        check_wasm_gpu_readback(self.engine.device(), op_name)?;
        let prev_engine = self.engine.fork_state();
        let step_idx = self.effective_plan_step();
        let res = (|| -> Result<OmniPlanReport> {
            reset(&mut self.engine, step_idx)?;
            let root_state = self.engine.fork_state();
            self.plan_from_batched_root(&root_state, override_vh, override_ac)
        })();
        if res.is_err() {
            let _ = self.engine.restore_state(&prev_engine);
        }
        res
    }

    fn plan_from_state_inner(
        &mut self,
        state: &OmniRolloutState,
        override_vh: Option<&WorldValueHead>,
        override_ac: Option<&OmniActorCritic>,
    ) -> Result<OmniPlanReport> {
        self.plan_transactional("OmniPlanner::plan_from_state", override_vh, override_ac, |eng, _| {
            eng.reset_from_rollout_state(state)
        })
    }

    fn plan_from_frames_inner(
        &mut self,
        frames: &[Image],
        context_actions: &[Action],
        override_vh: Option<&WorldValueHead>,
        override_ac: Option<&OmniActorCritic>,
    ) -> Result<OmniPlanReport> {
        let seed = self.config.planner.seed;
        self.plan_transactional(
            "OmniPlanner::plan_from_context_frames",
            override_vh,
            override_ac,
            |eng, step_idx| {
                let rollout_seed = mix_seed(&[seed, step_idx, 0x504C_414E]);
                eng.reset_broadcast(frames, context_actions, Some(rollout_seed))
            },
        )
    }

    fn plan_from_batched_root(
        &mut self,
        root_state: &BatchedOmniState,
        override_vh: Option<&WorldValueHead>,
        override_ac: Option<&OmniActorCritic>,
    ) -> Result<OmniPlanReport> {
        if self.config.uncertainty_replicas > 1 {
            ensure_omni!(
                matches!(self.engine.noise_mode(), BatchedNoiseMode::Shared),
                "OmniPlanner: uncertainty_replicas ({}) > 1 requires BatchedNoiseMode::Shared for Common Random Numbers within each replica",
                self.config.uncertainty_replicas
            );
        }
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
) -> Result<(OmniPlanReport, Option<OmniWarmStart>)> {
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
        let (report, _) = dispatch_plan(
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
        Ok(report.plan)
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
                data.extend_from_slice(&[
                    ((x * 7 + phase as u32 * 19) & 0xFF) as u8,
                    ((y * 11 + phase as u32 * 31) & 0xFF) as u8,
                    (((x + y) * 5 + phase as u32 * 13) & 0xFF) as u8,
                ]);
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
                if ["spatial_proj.", "cond_fc2.", "out_conv.", "film.proj.", "fuse_out."]
                    .iter()
                    .any(|k| name.contains(k))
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
        let obj = vec![OmniPlanObjective::NeuralReward { weight: 1.0 }];
        let cfg_full = OmniPlannerConfig::new(PlannerConfig::cem(3, 4, 2, 1).with_seed(19), obj.clone())
            .with_fast_future_prior(false);
        let cfg_fast = OmniPlannerConfig::new(PlannerConfig::cem(3, 4, 2, 1).with_seed(19), obj)
            .with_fast_future_prior(true);

        let mut eng_borrowed =
            BatchedOmniRolloutEngine::new(model.clone_weights().unwrap(), sample_cfg, 4, 19)
                .unwrap()
                .with_prior_mode(BatchedPriorMode::FuturePyramidReuse);
        let mut eng_full =
            BatchedOmniRolloutEngine::new(model.clone_weights().unwrap(), sample_cfg, 4, 19).unwrap();
        let mut eng_fast = BatchedOmniRolloutEngine::new(model, sample_cfg, 4, 19)
            .unwrap()
            .with_prior_mode(BatchedPriorMode::FuturePyramidReuse);

        let r_b =
            plan_with_borrowed_engine(&mut eng_borrowed, &frames, &[], &space, &cfg_full, None, 5).unwrap();
        let r_f = plan_with_borrowed_engine(&mut eng_full, &frames, &[], &space, &cfg_full, None, 5).unwrap();
        let r_fast =
            plan_with_borrowed_engine(&mut eng_fast, &frames, &[], &space, &cfg_fast, None, 5).unwrap();

        assert_eq!(eng_borrowed.prior_mode(), BatchedPriorMode::FuturePyramidReuse);
        assert_eq!(r_b.action_sequence, r_f.action_sequence);
        assert!((r_b.expected_return - r_f.expected_return).abs() < 1e-6);
        assert!((r_fast.expected_return - r_f.expected_return).abs() > 1e-6);
    }
}
