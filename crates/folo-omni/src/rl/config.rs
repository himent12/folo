//! Configuration and reporting types for native DreamerV3 / TD-MPC2 imagination Actor-Critic RL
//! ([`OmniActorCriticConfig`], [`OmniCriticAgg`], and native [`OmniRlTrainConfig`],
//! [`OmniRlTrainReport`], [`OmniCollectReport`]).

#[cfg(not(target_arch = "wasm32"))]
use folo_api::OmniPlanObjective;
#[cfg(not(target_arch = "wasm32"))]
use folo_core::Device;
#[cfg(not(target_arch = "wasm32"))]
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
#[cfg(not(target_arch = "wasm32"))]
use folo_vision::nms::NmsConfig;
#[cfg(not(target_arch = "wasm32"))]
use folo_world::SampleConfig;
use folo_world::{SymlogTwoHot, WorldActionConfig};
use serde::{Deserialize, Serialize};

use crate::config::{MAX_ACTION_SIZE, OmniModelConfig};
use crate::error::{OmniError, Result};

/// Maximum hidden MLP depth allowed in [`OmniActorCriticConfig`].
pub const MAX_RL_LAYERS: usize = 8;

/// Maximum critic ensemble size allowed in [`OmniActorCriticConfig`].
pub const MAX_RL_CRITICS: usize = 16;

/// Default MLP hidden width for [`OmniActorCriticConfig`].
pub const DEFAULT_RL_HIDDEN_DIM: usize = 256;

/// Default MLP hidden layer count for [`OmniActorCriticConfig`].
pub const DEFAULT_RL_NUM_LAYERS: usize = 2;

/// Default critic ensemble size (`2` — Twin distributional critics).
pub const DEFAULT_RL_NUM_CRITICS: usize = 2;

/// Default DreamerV3 uniform exploration mixture for discrete policies (`1%`).
pub const DEFAULT_RL_UNIMIX: f32 = 0.01;

/// Default minimum clamped log-standard-deviation for continuous tanh-Gaussian policies.
pub const DEFAULT_RL_LOG_STD_MIN: f32 = -5.0;

/// Default maximum clamped log-standard-deviation for continuous tanh-Gaussian policies.
pub const DEFAULT_RL_LOG_STD_MAX: f32 = 2.0;

/// Ensemble aggregation rule across distributional critic value estimates `V_k(s)`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OmniCriticAgg {
    /// Conservative elementwise minimum across critics (TD3 / TD-MPC2 lower bound).
    #[default]
    Min,
    /// Arithmetic mean across critics.
    Mean,
}

const fn default_hidden_dim() -> usize {
    DEFAULT_RL_HIDDEN_DIM
}

const fn default_num_layers() -> usize {
    DEFAULT_RL_NUM_LAYERS
}

const fn default_num_critics() -> usize {
    DEFAULT_RL_NUM_CRITICS
}

const fn default_unimix() -> f32 {
    DEFAULT_RL_UNIMIX
}

const fn default_log_std_min() -> f32 {
    DEFAULT_RL_LOG_STD_MIN
}

const fn default_log_std_max() -> f32 {
    DEFAULT_RL_LOG_STD_MAX
}

/// Architecture and distribution configuration for [`super::OmniActorCritic`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OmniActorCriticConfig {
    /// Compact object- and memory-aware state feature dimension (`>= 1`).
    ///
    /// Use [`Self::for_model`] or [`Self::feature_dim_for_model`] to derive the exact dimension
    /// matching a [`crate::FoloOmniModel`].
    pub feature_dim: usize,
    /// Action conditioning interface (`Discrete { num_actions }` or `Continuous { dim }`).
    pub action: WorldActionConfig,
    /// Hidden width of the LayerNorm + SiLU Actor and Critic MLPs (default `256`).
    #[serde(default = "default_hidden_dim")]
    pub hidden_dim: usize,
    /// Number of LayerNorm + SiLU hidden MLP layers per network (`1..=8`, default `2`).
    #[serde(default = "default_num_layers")]
    pub num_layers: usize,
    /// Number of independent distributional critics in the ensemble (`1..=16`, default `2`).
    #[serde(default = "default_num_critics")]
    pub num_critics: usize,
    /// Ensemble value aggregation strategy (`Min` [default] or `Mean`).
    #[serde(default)]
    pub critic_agg: OmniCriticAgg,
    /// DreamerV3 symlog two-hot distributional codec for every critic (default 255 bins, `±20.0`).
    #[serde(default)]
    pub twohot: SymlogTwoHot,
    /// DreamerV3 uniform exploration floor in `[0.0, 1.0)` mixed into discrete softmax probabilities
    /// (`(1 - unimix) * softmax(logits) + unimix / A`, default `0.01`).
    #[serde(default = "default_unimix")]
    pub unimix: f32,
    /// Lower clamp on continuous policy `log_std` (default `-5.0`).
    #[serde(default = "default_log_std_min")]
    pub log_std_min: f32,
    /// Upper clamp on continuous policy `log_std` (default `2.0`).
    #[serde(default = "default_log_std_max")]
    pub log_std_max: f32,
}

impl Default for OmniActorCriticConfig {
    fn default() -> Self {
        Self {
            feature_dim: 128,
            action: WorldActionConfig::Discrete { num_actions: 9 },
            hidden_dim: DEFAULT_RL_HIDDEN_DIM,
            num_layers: DEFAULT_RL_NUM_LAYERS,
            num_critics: DEFAULT_RL_NUM_CRITICS,
            critic_agg: OmniCriticAgg::Min,
            twohot: SymlogTwoHot::default(),
            unimix: DEFAULT_RL_UNIMIX,
            log_std_min: DEFAULT_RL_LOG_STD_MIN,
            log_std_max: DEFAULT_RL_LOG_STD_MAX,
        }
    }
}

impl OmniActorCriticConfig {
    /// Compute the exact compact RL state feature dimension extracted from a [`crate::FoloOmniModel`]
    /// configured with `model_cfg`:
    ///
    /// `[GAP(n3), GMP(n3), GAP(s3), GMP(s3), GAP(|delta_n3|), GAP(n5), GMP(n5)]`
    /// (`= 3 * neck_c3 + 2 * num_classes + 2 * neck_c5`)
    /// plus `[GAP(memory), GMP(memory)]` (`+ 2 * memory_channels`) when `memory_channels > 0`.
    pub const fn feature_dim_for_model(model_cfg: &OmniModelConfig) -> usize {
        let spec = model_cfg.scale.spec();
        3 * spec.neck[0] + 2 * model_cfg.num_classes + 2 * spec.neck[2] + 2 * model_cfg.memory_channels
    }

    /// Construct a default [`OmniActorCriticConfig`] whose `feature_dim` and `action` match
    /// `model_cfg` exactly.
    pub fn for_model(model_cfg: &OmniModelConfig) -> Self {
        Self {
            feature_dim: Self::feature_dim_for_model(model_cfg),
            action: model_cfg.action.clone(),
            ..Self::default()
        }
    }

    /// Override the MLP hidden dimension.
    pub fn with_hidden_dim(mut self, hidden_dim: usize) -> Self {
        self.hidden_dim = hidden_dim;
        self
    }

    /// Override the number of hidden LayerNorm + SiLU MLP layers (`1..=8`).
    pub fn with_num_layers(mut self, num_layers: usize) -> Self {
        self.num_layers = num_layers;
        self
    }

    /// Override the distributional critic ensemble size (`1..=16`).
    pub fn with_num_critics(mut self, num_critics: usize) -> Self {
        self.num_critics = num_critics;
        self
    }

    /// Override the ensemble critic aggregation rule (`Min` or `Mean`).
    pub fn with_critic_agg(mut self, critic_agg: OmniCriticAgg) -> Self {
        self.critic_agg = critic_agg;
        self
    }

    /// Override the [`SymlogTwoHot`] distributional codec.
    pub fn with_twohot(mut self, twohot: SymlogTwoHot) -> Self {
        self.twohot = twohot;
        self
    }

    /// Override the discrete DreamerV3 uniform exploration floor in `[0.0, 1.0)`.
    pub fn with_unimix(mut self, unimix: f32) -> Self {
        self.unimix = unimix;
        self
    }

    /// Override the continuous policy `[log_std_min, log_std_max]` clamp bounds.
    pub fn with_log_std_bounds(mut self, min: f32, max: f32) -> Self {
        self.log_std_min = min;
        self.log_std_max = max;
        self
    }

    /// Short canonical architecture identifier written to `folo.arch` in `.folo` files.
    pub fn arch_name(&self) -> String {
        let act = match self.action {
            WorldActionConfig::Discrete { num_actions } => format!("d{num_actions}"),
            WorldActionConfig::Continuous { dim } => format!("c{dim}"),
        };
        format!(
            "folo-omni-rl-f{}h{}l{}k{}-{}",
            self.feature_dim, self.hidden_dim, self.num_layers, self.num_critics, act
        )
    }

    /// Validate all architecture, action, and distributional hyperparameters.
    pub fn validate(&self) -> Result<()> {
        if self.feature_dim == 0 {
            return Err(OmniError::Invalid("OmniActorCriticConfig: feature_dim must be >= 1".into()));
        }
        if self.hidden_dim == 0 {
            return Err(OmniError::Invalid("OmniActorCriticConfig: hidden_dim must be >= 1".into()));
        }
        if self.num_layers == 0 || self.num_layers > MAX_RL_LAYERS {
            return Err(OmniError::Invalid(format!(
                "OmniActorCriticConfig: num_layers must be in 1..={MAX_RL_LAYERS}, got {}",
                self.num_layers
            )));
        }
        if self.num_critics == 0 || self.num_critics > MAX_RL_CRITICS {
            return Err(OmniError::Invalid(format!(
                "OmniActorCriticConfig: num_critics must be in 1..={MAX_RL_CRITICS}, got {}",
                self.num_critics
            )));
        }
        self.action.validate()?;
        if self.action.size() > MAX_ACTION_SIZE {
            return Err(OmniError::Invalid(format!(
                "OmniActorCriticConfig: action size ({}) exceeds MAX_ACTION_SIZE ({MAX_ACTION_SIZE})",
                self.action.size()
            )));
        }
        self.twohot.validate()?;
        if !self.unimix.is_finite() || !(0.0..1.0).contains(&self.unimix) {
            return Err(OmniError::Invalid(format!(
                "OmniActorCriticConfig: unimix must be finite and in [0.0, 1.0), got {}",
                self.unimix
            )));
        }
        if !self.log_std_min.is_finite()
            || !self.log_std_max.is_finite()
            || self.log_std_min < -20.0
            || self.log_std_max > 10.0
            || self.log_std_min >= self.log_std_max
        {
            return Err(OmniError::Invalid(format!(
                "OmniActorCriticConfig: log_std bounds [{}, {}] must be finite, within [-20, 10], with min < max",
                self.log_std_min, self.log_std_max
            )));
        }

        // Checked dimension products so corrupt headers cannot overflow allocation sizes.
        let check_mul = |a: usize, b: usize, label: &str| -> Result<()> {
            if a.checked_mul(b).is_none() {
                return Err(OmniError::Invalid(format!(
                    "OmniActorCriticConfig: {label} [{a}, {b}] overflows usize"
                )));
            }
            Ok(())
        };
        check_mul(self.hidden_dim, self.feature_dim, "input linear weight")?;
        check_mul(self.hidden_dim, self.hidden_dim, "hidden linear weight")?;
        check_mul(self.action.size(), self.hidden_dim, "actor output weight")?;
        check_mul(self.twohot.num_bins, self.hidden_dim, "critic output weight")?;
        Ok(())
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn default_rl_objectives() -> Vec<OmniPlanObjective> {
    vec![OmniPlanObjective::NeuralReward { weight: 1.0 }]
}

#[cfg(not(target_arch = "wasm32"))]
const fn default_iou_alpha() -> f32 {
    DEFAULT_IOU_FUSION_ALPHA
}

/// Native configuration for [`super::OmniRlTrainer`] (DreamerV3 / TD-MPC2 imagination Actor-Critic
/// with optional offline critic grounding and behavior-cloning anchor).
#[cfg(not(target_arch = "wasm32"))]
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
    /// Minimum scale floor for [`super::ReturnNormalizer`] (`> 0.0`, default `1.0`).
    pub return_scale_floor: f32,
    /// Weight on offline real-dataset TD(λ) critic grounding loss (`>= 0.0`, default `0.25`;
    /// automatically skipped when episodes carry no rewards).
    pub offline_critic_weight: f32,
    /// Optional behavior-cloning NLL anchor weight on offline dataset actions (`>= 0.0`, default `0.0`).
    pub bc_weight: f32,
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

#[cfg(not(target_arch = "wasm32"))]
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

#[cfg(not(target_arch = "wasm32"))]
impl OmniRlTrainConfig {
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

/// Metrics summary returned by [`super::OmniRlTrainer::train`].
#[cfg(not(target_arch = "wasm32"))]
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
    /// Per-iteration total Actor loss (advantage PG - entropy bonus + optional BC anchor).
    pub actor_losses: Vec<f32>,
    /// Per-iteration mean policy entropy across imagined steps.
    pub entropies: Vec<f32>,
    /// Per-iteration mean imagined TD(λ) return `mean(R_0^lambda)` at the root step `h = 0`.
    pub mean_imagined_returns: Vec<f32>,
    /// Per-iteration mean predicted live critic value `mean(V(s_h))`.
    pub mean_critic_values: Vec<f32>,
    /// Final [`super::ReturnNormalizer::scale`] after training.
    pub return_scale: f32,
    /// Final 5th-percentile EMA bound of [`super::ReturnNormalizer`].
    pub return_ema_lo: f32,
    /// Final 95th-percentile EMA bound of [`super::ReturnNormalizer`].
    pub return_ema_hi: f32,
    /// Last recorded Critic loss (`NaN` if zero iterations).
    pub final_critic_loss: f32,
    /// Last recorded Actor loss (`NaN` if zero iterations).
    pub final_actor_loss: f32,
    /// Last recorded mean imagined return (`NaN` if zero iterations).
    pub final_imagined_return: f32,
}

/// Summary returned by [`super::OmniRlTrainer::collect_env_episodes`].
#[cfg(not(target_arch = "wasm32"))]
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
