//! Native training configuration and report types ([`OmniRlTrainConfig`], [`OmniRlTrainReport`],
//! [`OmniCollectReport`]) for [`crate::rl::OmniRlTrainer`].

use folo_api::OmniPlanObjective;
use folo_core::Device;
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::NmsConfig;
use folo_world::SampleConfig;
use serde::{Deserialize, Serialize};

use crate::error::{OmniError, Result};
use crate::planner::OmniPlannerConfig;

fn default_rl_objectives() -> Vec<OmniPlanObjective> {
    vec![OmniPlanObjective::NeuralReward { weight: 1.0 }]
}

const fn default_iou_alpha() -> f32 {
    DEFAULT_IOU_FUSION_ALPHA
}

const fn default_ppo_epochs() -> usize {
    1
}

const fn default_mpc_distill_every() -> usize {
    4
}

const fn default_mpc_distill_batch_size() -> usize {
    2
}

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
    #[serde(default = "default_ppo_epochs")]
    pub ppo_epochs: usize,
    /// PPO clipped trust-region epsilon in `[0.0, 1.0)` (`0.0` = unclipped PG [default], SOTA `0.2`).
    #[serde(default)]
    pub ppo_clip_eps: f32,
    /// When `true`, whiten advantages by batch standard deviation after percentile scaling
    /// (default `false` for legacy parity, SOTA `true`).
    #[serde(default)]
    pub normalize_advantage_std: bool,
    /// Epistemic curiosity weight `beta >= 0.0` adding clamped critic-ensemble disagreement
    /// `beta * std_k(V_k(s_{h+1}))` to imagined rewards (default `0.0`, SOTA `0.05`).
    #[serde(default)]
    pub curiosity_beta: f32,
    /// TD-error prioritized replay exponent `alpha >= 0.0` controlling start-state sampling focus
    /// (`0.0` = uniform [default], SOTA `0.6`).
    #[serde(default)]
    pub prioritized_replay_alpha: f32,
    /// Optional MPC-to-policy expert distillation NLL loss weight (`>= 0.0`, default `0.0`).
    #[serde(default)]
    pub mpc_distill_weight: f32,
    /// Run MPC expert distillation every `mpc_distill_every` iterations (`>= 1`, default `4`).
    #[serde(default = "default_mpc_distill_every")]
    pub mpc_distill_every: usize,
    /// Number of sampled root states distilled via MPC per distillation step (`>= 1`, default `2`,
    /// capped at `batch_size`).
    #[serde(default = "default_mpc_distill_batch_size")]
    pub mpc_distill_batch_size: usize,
    /// Optional [`OmniPlannerConfig`] used when `mpc_distill_weight > 0.0` to query an Object-Aware
    /// MPC expert on sampled root states and distill its action into the sub-ms Actor.
    #[serde(default)]
    pub mpc_distill_planner: Option<OmniPlannerConfig>,
    /// When `true`, extract imagination step `h >= 1` RL features directly from
    /// `step_out.future_pyramid` (`extract_rl_features_from_future_mode`) instead of re-running
    /// `encoder + neck` (default `false` for legacy parity, SOTA `true`).
    #[serde(default)]
    pub use_future_pyramid_features: bool,
    /// Imagination reward objectives evaluated at every imagined step (default `[NeuralReward { weight: 1.0 }]`;
    /// supports zero-shot object-aware objectives like `Approach`, `Avoid`, `AlignAxis`, `KeepVisible`).
    #[serde(default = "default_rl_objectives")]
    pub objectives: Vec<OmniPlanObjective>,
    /// ODE sampling config for imagination rollouts inside [`crate::BatchedOmniRolloutEngine`].
    pub sample: SampleConfig,
    /// NMS configuration used when `objectives` require decoding imagined [`crate::FuturePyramid`] boxes.
    pub nms: NmsConfig,
    /// IoU score fusion exponent in `[0.0, 1.0]` for imagined detections.
    #[serde(default = "default_iou_alpha")]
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
            mpc_distill_every: default_mpc_distill_every(),
            mpc_distill_batch_size: default_mpc_distill_batch_size(),
            mpc_distill_planner: None,
            use_future_pyramid_features: false,
            objectives: default_rl_objectives(),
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

    /// Set total imagination update iterations (`>= 1`).
    pub fn with_iterations(mut self, iterations: usize) -> Self {
        self.iterations = iterations;
        self
    }

    /// Set parallel imagination batch size `B >= 1`.
    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size;
        self
    }

    /// Set imagination horizon `H >= 1`.
    pub fn with_imagination_horizon(mut self, horizon: usize) -> Self {
        self.imagination_horizon = horizon;
        self
    }

    /// Set `(gamma, lambda)` for survival-weighted TD(λ) returns.
    pub fn with_td_lambda(mut self, gamma: f32, lambda: f32) -> Self {
        self.gamma = gamma;
        self.lambda = lambda;
        self
    }

    /// Set Actor and Critic AdamW learning rates.
    pub fn with_lrs(mut self, actor_lr: f64, critic_lr: f64) -> Self {
        self.actor_lr = actor_lr;
        self.critic_lr = critic_lr;
        self
    }

    /// Set entropy bonus coefficient.
    pub fn with_entropy_coef(mut self, entropy_coef: f32) -> Self {
        self.entropy_coef = entropy_coef;
        self
    }

    /// Set offline critic grounding weight (`>= 0.0`).
    pub fn with_offline_critic_weight(mut self, weight: f32) -> Self {
        self.offline_critic_weight = weight;
        self
    }

    /// Set offline behavior-cloning NLL weight (`>= 0.0`).
    pub fn with_bc_weight(mut self, weight: f32) -> Self {
        self.bc_weight = weight;
        self
    }

    /// Configure PPO multi-epoch reuse (`epochs >= 1`) and clip range (`clip_eps in [0.0, 1.0)`).
    pub fn with_ppo(mut self, epochs: usize, clip_eps: f32) -> Self {
        self.ppo_epochs = epochs;
        self.ppo_clip_eps = clip_eps;
        self
    }

    /// Enable or disable batch standard-deviation advantage whitening.
    pub fn with_normalize_advantage_std(mut self, normalize: bool) -> Self {
        self.normalize_advantage_std = normalize;
        self
    }

    /// Set critic-ensemble epistemic curiosity bonus weight (`>= 0.0`).
    pub fn with_curiosity_beta(mut self, beta: f32) -> Self {
        self.curiosity_beta = beta;
        self
    }

    /// Set TD-error prioritized start-state sampling exponent `alpha >= 0.0`.
    pub fn with_prioritized_replay_alpha(mut self, alpha: f32) -> Self {
        self.prioritized_replay_alpha = alpha;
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

    /// Set how many sampled root states are queried by MPC on each distillation step (`>= 1`).
    pub fn with_mpc_distill_batch_size(mut self, count: usize) -> Self {
        self.mpc_distill_batch_size = count;
        self
    }

    /// Enable or disable zero-re-encode `FuturePyramid` RL features on imagination steps `h >= 1`.
    pub fn with_use_future_pyramid_features(mut self, enabled: bool) -> Self {
        self.use_future_pyramid_features = enabled;
        self
    }

    /// Set imagination reward objectives (`NeuralReward`, `Approach`, `Avoid`, `AlignAxis`, `KeepVisible`).
    pub fn with_objectives(mut self, objectives: Vec<OmniPlanObjective>) -> Self {
        self.objectives = objectives;
        self
    }

    /// Set imagination rollout ODE sampling configuration.
    pub fn with_sample(mut self, sample: SampleConfig) -> Self {
        self.sample = sample;
        self
    }

    /// Set NMS config for object-aware imagination scoring.
    pub fn with_nms(mut self, nms: NmsConfig) -> Self {
        self.nms = nms;
        self
    }

    /// Enable or disable `F16` AMP + `GradScaler`.
    pub fn with_amp(mut self, amp: bool) -> Self {
        self.amp = amp;
        self
    }

    /// Set deterministic seed.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Set execution device (`Device::Cpu` or GPU).
    pub fn with_device(mut self, device: Device) -> Self {
        self.device = device;
        self
    }

    /// Validate all training hyperparameters.
    pub fn validate(&self) -> Result<()> {
        if self.iterations == 0 {
            return Err(OmniError::Invalid("OmniRlTrainConfig: iterations must be >= 1".into()));
        }
        if self.batch_size == 0 {
            return Err(OmniError::Invalid("OmniRlTrainConfig: batch_size must be >= 1".into()));
        }
        if self.imagination_horizon == 0 {
            return Err(OmniError::Invalid("OmniRlTrainConfig: imagination_horizon must be >= 1".into()));
        }
        if !self.gamma.is_finite() || !(0.0..=1.0).contains(&self.gamma) {
            return Err(OmniError::Invalid(format!(
                "OmniRlTrainConfig: gamma must be finite and in [0.0, 1.0], got {}",
                self.gamma
            )));
        }
        if !self.lambda.is_finite() || !(0.0..=1.0).contains(&self.lambda) {
            return Err(OmniError::Invalid(format!(
                "OmniRlTrainConfig: lambda must be finite and in [0.0, 1.0], got {}",
                self.lambda
            )));
        }
        if !self.actor_lr.is_finite() || self.actor_lr <= 0.0 {
            return Err(OmniError::Invalid(format!(
                "OmniRlTrainConfig: actor_lr must be finite and > 0.0, got {}",
                self.actor_lr
            )));
        }
        if !self.critic_lr.is_finite() || self.critic_lr <= 0.0 {
            return Err(OmniError::Invalid(format!(
                "OmniRlTrainConfig: critic_lr must be finite and > 0.0, got {}",
                self.critic_lr
            )));
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(OmniError::Invalid(format!(
                "OmniRlTrainConfig: weight_decay must be finite and >= 0.0, got {}",
                self.weight_decay
            )));
        }
        if !self.grad_clip.is_finite() || self.grad_clip <= 0.0 {
            return Err(OmniError::Invalid(format!(
                "OmniRlTrainConfig: grad_clip must be finite and > 0.0, got {}",
                self.grad_clip
            )));
        }
        if !self.entropy_coef.is_finite() || self.entropy_coef < 0.0 {
            return Err(OmniError::Invalid(format!(
                "OmniRlTrainConfig: entropy_coef must be finite and >= 0.0, got {}",
                self.entropy_coef
            )));
        }
        if !self.critic_ema_tau.is_finite() || self.critic_ema_tau <= 0.0 || self.critic_ema_tau > 1.0 {
            return Err(OmniError::Invalid(format!(
                "OmniRlTrainConfig: critic_ema_tau must be finite and in (0.0, 1.0], got {}",
                self.critic_ema_tau
            )));
        }
        if !self.critic_slow_reg.is_finite() || self.critic_slow_reg < 0.0 {
            return Err(OmniError::Invalid(format!(
                "OmniRlTrainConfig: critic_slow_reg must be finite and >= 0.0, got {}",
                self.critic_slow_reg
            )));
        }
        if !self.return_ema_decay.is_finite() || !(0.0..1.0).contains(&self.return_ema_decay) {
            return Err(OmniError::Invalid(format!(
                "OmniRlTrainConfig: return_ema_decay must be finite and in [0.0, 1.0), got {}",
                self.return_ema_decay
            )));
        }
        if !self.return_scale_floor.is_finite() || self.return_scale_floor <= 0.0 {
            return Err(OmniError::Invalid(format!(
                "OmniRlTrainConfig: return_scale_floor must be finite and > 0.0, got {}",
                self.return_scale_floor
            )));
        }
        if !self.offline_critic_weight.is_finite() || self.offline_critic_weight < 0.0 {
            return Err(OmniError::Invalid(format!(
                "OmniRlTrainConfig: offline_critic_weight must be finite and >= 0.0, got {}",
                self.offline_critic_weight
            )));
        }
        if !self.bc_weight.is_finite() || self.bc_weight < 0.0 {
            return Err(OmniError::Invalid(format!(
                "OmniRlTrainConfig: bc_weight must be finite and >= 0.0, got {}",
                self.bc_weight
            )));
        }
        if self.ppo_epochs == 0 {
            return Err(OmniError::Invalid("OmniRlTrainConfig: ppo_epochs must be >= 1".into()));
        }
        if !self.ppo_clip_eps.is_finite() || !(0.0..1.0).contains(&self.ppo_clip_eps) {
            return Err(OmniError::Invalid(format!(
                "OmniRlTrainConfig: ppo_clip_eps must be finite and in [0.0, 1.0), got {}",
                self.ppo_clip_eps
            )));
        }
        if self.ppo_epochs > 1 && self.ppo_clip_eps == 0.0 {
            return Err(OmniError::Invalid(format!(
                "OmniRlTrainConfig: ppo_epochs ({}) > 1 requires ppo_clip_eps > 0.0 to guard multi-epoch policy reuse",
                self.ppo_epochs
            )));
        }
        if !self.curiosity_beta.is_finite() || self.curiosity_beta < 0.0 {
            return Err(OmniError::Invalid(format!(
                "OmniRlTrainConfig: curiosity_beta must be finite and >= 0.0, got {}",
                self.curiosity_beta
            )));
        }
        if !self.prioritized_replay_alpha.is_finite() || self.prioritized_replay_alpha < 0.0 {
            return Err(OmniError::Invalid(format!(
                "OmniRlTrainConfig: prioritized_replay_alpha must be finite and >= 0.0, got {}",
                self.prioritized_replay_alpha
            )));
        }
        if !self.mpc_distill_weight.is_finite() || self.mpc_distill_weight < 0.0 {
            return Err(OmniError::Invalid(format!(
                "OmniRlTrainConfig: mpc_distill_weight must be finite and >= 0.0, got {}",
                self.mpc_distill_weight
            )));
        }
        if self.mpc_distill_every == 0 {
            return Err(OmniError::Invalid("OmniRlTrainConfig: mpc_distill_every must be >= 1".into()));
        }
        if self.mpc_distill_batch_size == 0 {
            return Err(OmniError::Invalid("OmniRlTrainConfig: mpc_distill_batch_size must be >= 1".into()));
        }
        if self.mpc_distill_weight > 0.0 && self.mpc_distill_planner.is_none() {
            return Err(OmniError::Invalid(
                "OmniRlTrainConfig: mpc_distill_weight > 0.0 requires mpc_distill_planner = Some(...)".into(),
            ));
        }
        if self.objectives.is_empty() {
            return Err(OmniError::Invalid(
                "OmniRlTrainConfig: objectives must contain at least one OmniPlanObjective".into(),
            ));
        }
        if !self.iou_alpha.is_finite() || !(0.0..=1.0).contains(&self.iou_alpha) {
            return Err(OmniError::Invalid(format!(
                "OmniRlTrainConfig: iou_alpha must be finite and in [0.0, 1.0], got {}",
                self.iou_alpha
            )));
        }
        self.sample.validate()?;
        Ok(())
    }
}

/// Metrics summary returned by [`crate::rl::OmniRlTrainer::train`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OmniRlTrainReport {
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
