//! Native training configuration and report types ([`OmniRlTrainConfig`], [`OmniRlTrainReport`],
//! [`OmniCollectReport`]) for [`crate::rl::OmniRlTrainer`].

use folo_api::OmniPlanObjective;
use folo_core::Device;
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::NmsConfig;
use folo_world::SampleConfig;
use serde::{Deserialize, Serialize};

use crate::error::{
    Result, builder_setters, check_ge1, check_nonneg_f32, check_nonneg_f64, check_pos_f32, check_pos_f64,
    check_prob_f32, check_unit_open_hi_f32, check_unit_open_lo_f32, ensure_omni,
};
use crate::planner::OmniPlannerConfig;

/// Native configuration for [`crate::rl::OmniRlTrainer`] (DreamerV3 / TD-MPC2 / PPO / Expected-Q
/// imagination Actor-Critic with optional epistemic curiosity, TD-error prioritized replay,
/// offline critic grounding, behavior-cloning anchor, MPC expert distillation, and zero-duplicate-
/// perception `FuturePyramid` imagination).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OmniRlTrainConfig {
    /// Total imagination Actor-Critic update iterations (`>= 1`).
    pub iterations: usize,
    /// Number of parallel imagination trajectories `B` rolled out per iteration (`>= 1`).
    pub batch_size: usize,
    /// Compare actions at each replay root. Use three branches for discrete policies
    /// with at least three actions, or a pair for binary and continuous policies.
    pub rank_actions: bool,
    /// Weight of replay-derived action preferences for ObjectRelations policies.
    /// Zero disables the extra actor loss. Requires scored replay with action and reward variation.
    pub relation_weight: f32,
    /// Imagination rollout horizon `H >= 1` (default `8`).
    pub imagination_horizon: usize,
    /// Discount factor `gamma` in `[0.0, 1.0]` (default `0.99`).
    pub gamma: f32,
    /// TD(λ) trace parameter `lambda` in `[0.0, 1.0]` (default `0.95`).
    pub lambda: f32,
    /// AdamW learning rate for the Actor (`> 0.0`, default `3e-4`).
    pub actor_lr: f64,
    /// AdamW learning rate for the Critic ensemble (`> 0.0`, default `3e-4`).
    pub critic_lr: f64,
    /// AdamW decoupled weight decay (`>= 0.0`, default `1e-4`).
    pub weight_decay: f64,
    /// Global gradient-norm clip threshold (`> 0.0`, default `10.0`).
    pub grad_clip: f32,
    /// Policy entropy bonus coefficient (`>= 0.0`, default `3e-4`).
    pub entropy_coef: f32,
    /// Slow EMA update rate `tau` for target critics (`target <- (1 - tau) * target + tau * live`,
    /// in `(0.0, 1.0]`, default `0.02`).
    pub critic_ema_tau: f32,
    /// DreamerV3 slow-EMA target critic regularization weight (`>= 0.0`, default `1.0`).
    pub critic_slow_reg: f32,
    /// DreamerV3 percentile return normalizer EMA decay in `[0.0, 1.0)` (default `0.99`).
    pub return_ema_decay: f32,
    /// Minimum scale floor for [`crate::rl::ReturnNormalizer`] (`> 0.0`, default `1.0`).
    pub return_scale_floor: f32,
    /// Weight on offline real-dataset TD(λ) critic grounding loss (`>= 0.0`, default `0.25`;
    /// automatically skipped when episodes carry no rewards).
    pub offline_critic_weight: f32,
    /// Optional behavior-cloning NLL anchor weight on offline dataset actions (`>= 0.0`, default `0.0`).
    pub bc_weight: f32,
    /// Number of gradient reuse epochs over each imagined rollout batch (`>= 1`, default `1`, SOTA `3`).
    pub ppo_epochs: usize,
    /// PPO clipped trust-region epsilon in `[0.0, 1.0)` (`0.0` = unclipped PG [default], SOTA `0.2`).
    pub ppo_clip_eps: f32,
    /// When `true`, whiten advantages by batch standard deviation after percentile scaling
    /// (default `false` for legacy parity, SOTA `true`).
    pub normalize_advantage_std: bool,
    /// Epistemic curiosity weight `beta >= 0.0` adding clamped critic-ensemble disagreement
    /// `beta * std_k(V_k(s_{h+1}))` to imagined rewards (default `0.0`, SOTA `0.05`).
    pub curiosity_beta: f32,
    /// TD-error prioritized replay exponent `alpha >= 0.0` controlling start-state sampling focus
    /// (`0.0` = uniform [default], SOTA `0.6`).
    pub prioritized_replay_alpha: f32,
    /// Optional MPC-to-policy expert distillation NLL loss weight (`>= 0.0`, default `0.0`).
    pub mpc_distill_weight: f32,
    /// Run MPC expert distillation every `mpc_distill_every` iterations (`>= 1`, default `4`).
    pub mpc_distill_every: usize,
    /// Number of sampled root states distilled via MPC per distillation step (`>= 1`, default `2`,
    /// capped at `batch_size`).
    pub mpc_distill_batch_size: usize,
    /// Optional [`OmniPlannerConfig`] used when `mpc_distill_weight > 0.0` to query an Object-Aware
    /// MPC expert on sampled root states and distill its action into the sub-ms Actor.
    pub mpc_distill_planner: Option<OmniPlannerConfig>,
    /// When `true`, extract imagination step `h >= 1` RL features directly from
    /// `step_out.future_pyramid` (`extract_rl_features_from_future_mode`) instead of re-running
    /// `encoder + neck` (default `false` for legacy parity, SOTA `true`).
    pub use_future_pyramid_features: bool,
    /// Imagination reward objectives evaluated at every imagined step (default `[NeuralReward { weight: 1.0 }]`;
    /// supports zero-shot object-aware objectives like `Approach`, `Avoid`, `AlignAxis`, `KeepVisible`).
    pub objectives: Vec<OmniPlanObjective>,
    /// ODE sampling config for imagination rollouts inside [`crate::BatchedOmniRolloutEngine`].
    pub sample: SampleConfig,
    /// NMS configuration used when `objectives` require decoding imagined [`crate::FuturePyramid`] boxes.
    pub nms: NmsConfig,
    /// IoU score fusion exponent in `[0.0, 1.0]` for imagined detections.
    pub iou_alpha: f32,
    /// Enable `F16` AMP + [`folo_nn::amp::GradScaler`] for Critic ensemble trunk updates
    /// (Actor sampling, Actor policy-gradient updates, and two-hot / policy distribution math
    /// always run in strict `F32`).
    pub amp: bool,
    /// Deterministic master seed.
    pub seed: u64,
    /// Execution device (`Device::Cpu` or GPU).
    #[serde(skip)]
    pub device: Device,
}

impl Default for OmniRlTrainConfig {
    fn default() -> Self {
        Self {
            iterations: 100,
            batch_size: 16,
            rank_actions: false,
            relation_weight: 0.0,
            imagination_horizon: 8,
            gamma: 0.99,
            lambda: 0.95,
            actor_lr: 3e-4,
            critic_lr: 3e-4,
            weight_decay: 1e-4,
            grad_clip: 10.0,
            entropy_coef: 3e-4,
            critic_ema_tau: 0.02,
            critic_slow_reg: 1.0,
            return_ema_decay: 0.99,
            return_scale_floor: 1.0,
            offline_critic_weight: 0.25,
            bc_weight: 0.0,
            ppo_epochs: 1,
            ppo_clip_eps: 0.0,
            normalize_advantage_std: false,
            curiosity_beta: 0.0,
            prioritized_replay_alpha: 0.0,
            mpc_distill_weight: 0.0,
            mpc_distill_every: 4,
            mpc_distill_batch_size: 2,
            mpc_distill_planner: None,
            use_future_pyramid_features: false,
            objectives: vec![OmniPlanObjective::NeuralReward { weight: 1.0 }],
            sample: SampleConfig::default(),
            nms: NmsConfig::default(),
            iou_alpha: DEFAULT_IOU_FUSION_ALPHA,
            amp: false,
            seed: 0,
            device: Device::Cpu,
        }
    }
}

impl OmniRlTrainConfig {
    /// SOTA imagination RL preset enabling PPO clipped multi-epoch reuse (`epochs=3, clip=0.2`),
    /// faster short-run critic/actor learning rates (`actor_lr=5e-4, critic_lr=2e-3, critic_ema_tau=0.05`)
    /// paired with 65-bin [`OmniActorCriticConfig::sota_for_model`], advantage whitening,
    /// critic-ensemble epistemic curiosity (`0.05`), TD-error prioritized start-state sampling
    /// (`alpha=0.6`), and zero-duplicate-perception `FuturePyramid` features.
    pub fn sota() -> Self {
        Self {
            actor_lr: 5e-4,
            critic_lr: 2e-3,
            critic_ema_tau: 0.05,
            ppo_epochs: 3,
            ppo_clip_eps: 0.2,
            normalize_advantage_std: true,
            curiosity_beta: 0.05,
            prioritized_replay_alpha: 0.6,
            use_future_pyramid_features: true,
            entropy_coef: 3e-2,
            ..Self::default()
        }
    }

    /// Short, matched rollouts with an imitation anchor for discrete policies. Pair with
    /// [`super::OmniActorCriticConfig::ranked_for_model`] and a trained world model.
    pub fn ranked() -> Self {
        Self {
            rank_actions: true,
            batch_size: 48,
            imagination_horizon: 2,
            gamma: 0.95,
            bc_weight: 0.1,
            sample: SampleConfig::new(folo_world::OdeSolver::Euler, 1).with_deterministic_init(true),
            ..Self::sota()
        }
    }

    /// Match the ranked preset to the model. Use pairs and no imitation by default
    /// for continuous controls, where logged actions can be exactly at the bounds.
    pub fn ranked_for_model(model: &crate::OmniModelConfig) -> Self {
        let mut cfg = Self::ranked();
        if matches!(model.action, folo_world::WorldActionConfig::Continuous { .. }) {
            cfg.bc_weight = 0.0;
        }
        cfg
    }

    pub(crate) fn action_group_size(&self, space: &folo_data::world::ActionSpace) -> usize {
        use folo_data::world::ActionSpace;
        match space {
            _ if !self.rank_actions => 1,
            ActionSpace::Continuous { .. } => 2,
            ActionSpace::Discrete { names } => names.len().min(3),
        }
    }

    builder_setters! {
        /// Set total imagination update iterations (`>= 1`).
        with_iterations(iterations: usize);
        /// Set parallel imagination batch size `B >= 1`.
        with_batch_size(batch_size: usize);
        /// Set imagination horizon `H >= 1`.
        with_imagination_horizon(imagination_horizon: usize);
        /// Set entropy bonus coefficient.
        with_entropy_coef(entropy_coef: f32);
        /// Set offline critic grounding weight (`>= 0.0`).
        with_offline_critic_weight(offline_critic_weight: f32);
        /// Set offline behavior-cloning NLL weight (`>= 0.0`).
        with_bc_weight(bc_weight: f32);
        /// Guide discrete or continuous actions using motion and returns observed in replay.
        with_relation_weight(relation_weight: f32);
        /// Enable or disable batch standard-deviation advantage whitening.
        with_normalize_advantage_std(normalize_advantage_std: bool);
        /// Set critic-ensemble epistemic curiosity bonus weight (`>= 0.0`).
        with_curiosity_beta(curiosity_beta: f32);
        /// Set TD-error prioritized start-state sampling exponent `alpha >= 0.0`.
        with_prioritized_replay_alpha(prioritized_replay_alpha: f32);
        /// Set how many sampled root states are queried by MPC on each distillation step (`>= 1`).
        with_mpc_distill_batch_size(mpc_distill_batch_size: usize);
        /// Enable or disable zero-re-encode `FuturePyramid` RL features on imagination steps `h >= 1`.
        with_use_future_pyramid_features(use_future_pyramid_features: bool);
        /// Set imagination reward objectives (`NeuralReward`, `Approach`, `Avoid`, `AlignAxis`, `KeepVisible`).
        with_objectives(objectives: Vec<OmniPlanObjective>);
        /// Set imagination rollout ODE sampling configuration.
        with_sample(sample: SampleConfig);
        /// Set NMS config for object-aware imagination scoring.
        with_nms(nms: NmsConfig);
        /// Enable or disable `F16` AMP + `GradScaler`.
        with_amp(amp: bool);
        /// Set deterministic seed.
        with_seed(seed: u64);
        /// Set execution device (`Device::Cpu` or GPU).
        with_device(device: Device);
    }

    /// Set `(gamma, lambda)` for survival-weighted TD(λ) returns.
    pub fn with_td_lambda(mut self, gamma: f32, lambda: f32) -> Self {
        (self.gamma, self.lambda) = (gamma, lambda);
        self
    }

    /// Set Actor and Critic AdamW learning rates.
    pub fn with_lrs(mut self, actor_lr: f64, critic_lr: f64) -> Self {
        (self.actor_lr, self.critic_lr) = (actor_lr, critic_lr);
        self
    }

    /// Configure PPO multi-epoch reuse (`epochs >= 1`) and clip range (`clip_eps in [0.0, 1.0)`).
    pub fn with_ppo(mut self, epochs: usize, clip_eps: f32) -> Self {
        (self.ppo_epochs, self.ppo_clip_eps) = (epochs, clip_eps);
        self
    }

    /// Enable periodic MPC-to-policy expert distillation with loss `weight`, cadence `every`, and
    /// planner configuration `planner`.
    pub fn with_mpc_distill(mut self, weight: f32, every: usize, planner: OmniPlannerConfig) -> Self {
        self.mpc_distill_weight = weight;
        self.mpc_distill_every = every;
        self.mpc_distill_planner = Some(planner);
        self
    }

    /// Validate all training hyperparameters.
    pub fn validate(&self) -> Result<()> {
        const C: &str = "OmniRlTrainConfig";
        for (name, v) in [
            ("iterations", self.iterations),
            ("batch_size", self.batch_size),
            ("imagination_horizon", self.imagination_horizon),
            ("ppo_epochs", self.ppo_epochs),
            ("mpc_distill_every", self.mpc_distill_every),
            ("mpc_distill_batch_size", self.mpc_distill_batch_size),
        ] {
            check_ge1(C, name, v)?;
        }
        for (name, v) in [("gamma", self.gamma), ("lambda", self.lambda), ("iou_alpha", self.iou_alpha)] {
            check_prob_f32(C, name, v)?;
        }
        check_pos_f64(C, "actor_lr", self.actor_lr)?;
        check_pos_f64(C, "critic_lr", self.critic_lr)?;
        check_nonneg_f64(C, "weight_decay", self.weight_decay)?;
        check_pos_f32(C, "grad_clip", self.grad_clip)?;
        check_pos_f32(C, "return_scale_floor", self.return_scale_floor)?;
        check_unit_open_lo_f32(C, "critic_ema_tau", self.critic_ema_tau)?;
        check_unit_open_hi_f32(C, "return_ema_decay", self.return_ema_decay)?;
        check_unit_open_hi_f32(C, "ppo_clip_eps", self.ppo_clip_eps)?;
        for (name, v) in [
            ("entropy_coef", self.entropy_coef),
            ("critic_slow_reg", self.critic_slow_reg),
            ("offline_critic_weight", self.offline_critic_weight),
            ("bc_weight", self.bc_weight),
            ("relation_weight", self.relation_weight),
            ("curiosity_beta", self.curiosity_beta),
            ("prioritized_replay_alpha", self.prioritized_replay_alpha),
            ("mpc_distill_weight", self.mpc_distill_weight),
        ] {
            check_nonneg_f32(C, name, v)?;
        }
        ensure_omni!(
            self.ppo_epochs == 1 || self.ppo_clip_eps > 0.0,
            "{C}: ppo_epochs ({}) > 1 requires ppo_clip_eps > 0.0 to guard multi-epoch policy reuse",
            self.ppo_epochs
        );
        ensure_omni!(
            self.mpc_distill_weight == 0.0 || self.mpc_distill_planner.is_some(),
            "{C}: mpc_distill_weight > 0.0 requires mpc_distill_planner = Some(...)"
        );
        ensure_omni!(
            !self.objectives.is_empty(),
            "{C}: objectives must contain at least one OmniPlanObjective"
        );
        self.sample.validate()?;
        Ok(())
    }
}

/// Metrics summary returned by [`crate::rl::OmniRlTrainer::train`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OmniRlTrainReport {
    /// Whether replay provided a usable motion and reward signal for the relation loss.
    #[serde(default)]
    pub relation_prior_active: bool,
    /// Total imagination iterations executed.
    pub iterations_completed: usize,
    /// Total finite Actor optimizer steps applied.
    pub actor_steps: u64,
    /// Total finite Critic optimizer steps applied.
    pub critic_steps: u64,
    /// Per-iteration total Critic loss (imagination two-hot CE + slow reg + optional offline grounding).
    pub critic_losses: Vec<f32>,
    /// Per-iteration total Actor loss (advantage/expected-Q PG - entropy bonus + optional BC/MPC distill).
    pub actor_losses: Vec<f32>,
    /// Per-iteration mean policy entropy across imagined steps.
    pub entropies: Vec<f32>,
    /// Per-iteration mean imagined TD(λ) return `mean(R_0^lambda)` at the root step `h = 0`.
    pub mean_imagined_returns: Vec<f32>,
    /// Per-iteration mean predicted live critic value `mean(V(s_h))`.
    pub mean_critic_values: Vec<f32>,
    /// Final [`crate::rl::ReturnNormalizer::scale`] after training.
    pub return_scale: f32,
    /// Final 5th-percentile EMA bound of [`crate::rl::ReturnNormalizer`].
    pub return_ema_lo: f32,
    /// Final 95th-percentile EMA bound of [`crate::rl::ReturnNormalizer`].
    pub return_ema_hi: f32,
    /// Last recorded Critic loss (`NaN` if zero iterations).
    pub final_critic_loss: f32,
    /// Last recorded Actor loss (`NaN` if zero iterations).
    pub final_actor_loss: f32,
    /// Last recorded mean imagined return (`NaN` if zero iterations).
    pub final_imagined_return: f32,
}

/// Summary returned by [`crate::rl::OmniRlTrainer::collect_env_episodes`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OmniCollectReport {
    /// Number of newly collected episodes appended to the trainer's episode pool.
    pub episodes_collected: usize,
    /// Total transitions collected across all new episodes.
    pub transitions_collected: usize,
    /// Mean undiscounted environment episode return across collected episodes.
    pub mean_episode_return: f32,
    /// Mean episode length in steps across collected episodes.
    pub mean_episode_steps: f32,
    /// Total episodes currently in the trainer's replay pool after collection.
    pub total_pool_episodes: usize,
}
