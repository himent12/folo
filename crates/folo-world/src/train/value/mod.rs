//! DreamerV3 TD(λ) target computation ([`compute_lambda_returns`]), training configuration
//! ([`ValueHeadTrainConfig`], [`ValueHeadLrSchedule`], [`ValueEpisode`], [`ValueHeadTrainReport`]),
//! and native trainer ([`ValueHeadTrainer`]) for [`WorldValueHead`].
//!
//! Native-only (`#[cfg(not(target_arch = "wasm32"))]`).

mod encode;
mod trainer;

use folo_core::Device;
use folo_data::world::DoneFlag;
use serde::{Deserialize, Serialize};

use crate::error::{Result, WorldError};
use crate::model::WorldValueHeadConfig;

pub use trainer::ValueHeadTrainer;

/// Default EMA target network decay for [`ValueHeadTrainConfig`] (DreamerV3 slow critic EMA `0.98`).
pub const DEFAULT_VALUE_TARGET_EMA_DECAY: f32 = 0.98;

/// Compute exact DreamerV3 TD(λ) target returns backward across an episode (or contiguous slice of
/// transitions) while properly distinguishing natural terminations from time-limit truncations.
///
/// # Arguments
/// - `rewards`: per-transition scalar rewards `[r_0, ..., r_{T-1}]` (length `T`).
/// - `done_flags`: per-transition [`DoneFlag`] values `[d_0, ..., d_{T-1}]` (length `T`).
/// - `bootstrap_values`: target critic state-value estimates `[V(s_0), ..., V(s_T)]` (length `T + 1`
///   when `T > 0`, or length `0..=1` when `T == 0`).
/// - `gamma`: discount factor in `[0.0, 1.0]`.
/// - `lambda`: TD(λ) trace parameter in `[0.0, 1.0]` (`0.0` = 1-step TD, `1.0` = Monte Carlo with
///   truncation bootstrapping, `0.95` = DreamerV3 default).
///
/// # Semantics (backward from `t = T - 1` down to `0`)
/// - [`DoneFlag::Terminated`]: true terminal state (`cont = 0.0`, zero future value):
///   `G_t = r_t`.
/// - [`DoneFlag::Truncated`]: artificial time-limit boundary — breaks the episode chain (never
///   leaking values from any following transition) and bootstraps directly from
///   `bootstrap_values[t + 1]`:
///   `G_t = r_t + gamma * V(s_{t + 1})`.
/// - [`DoneFlag::Running`]: episode continues:
///   `G_t = r_t + gamma * ((1 - lambda) * V(s_{t + 1}) + lambda * G_{t + 1})`,
///   with `G_T = V(s_T) = bootstrap_values[T]` at the open right boundary `t = T - 1`.
pub fn compute_lambda_returns(
    rewards: &[f32],
    done_flags: &[DoneFlag],
    bootstrap_values: &[f32],
    gamma: f32,
    lambda: f32,
) -> Result<Vec<f32>> {
    if rewards.len() != done_flags.len() {
        return Err(WorldError::Invalid(format!(
            "compute_lambda_returns: rewards len ({}) != done_flags len ({})",
            rewards.len(),
            done_flags.len()
        )));
    }
    if !gamma.is_finite() || !(0.0..=1.0).contains(&gamma) {
        return Err(WorldError::Invalid(format!(
            "compute_lambda_returns: gamma must be finite and in [0.0, 1.0], got {gamma}"
        )));
    }
    if !lambda.is_finite() || !(0.0..=1.0).contains(&lambda) {
        return Err(WorldError::Invalid(format!(
            "compute_lambda_returns: lambda must be finite and in [0.0, 1.0], got {lambda}"
        )));
    }

    let t_len = rewards.len();
    if t_len == 0 {
        if bootstrap_values.len() > 1 {
            return Err(WorldError::Invalid(format!(
                "compute_lambda_returns: empty rewards requires 0 or 1 bootstrap_values, got {}",
                bootstrap_values.len()
            )));
        }
        for (i, &v) in bootstrap_values.iter().enumerate() {
            if !v.is_finite() {
                return Err(WorldError::Invalid(format!(
                    "compute_lambda_returns: bootstrap_values[{i}] is non-finite ({v})"
                )));
            }
        }
        return Ok(Vec::new());
    }
    if bootstrap_values.len() != t_len + 1 {
        return Err(WorldError::Invalid(format!(
            "compute_lambda_returns: expected bootstrap_values len {} (rewards.len() + 1), got {}",
            t_len + 1,
            bootstrap_values.len()
        )));
    }
    for (i, &r) in rewards.iter().enumerate() {
        if !r.is_finite() {
            return Err(WorldError::Invalid(format!(
                "compute_lambda_returns: rewards[{i}] is non-finite ({r})"
            )));
        }
    }
    for (i, &v) in bootstrap_values.iter().enumerate() {
        if !v.is_finite() {
            return Err(WorldError::Invalid(format!(
                "compute_lambda_returns: bootstrap_values[{i}] is non-finite ({v})"
            )));
        }
    }

    let g = f64::from(gamma);
    let l = f64::from(lambda);
    let one_minus_l = 1.0 - l;
    let mut returns = vec![0.0f32; t_len];
    let mut next_ret = f64::from(bootstrap_values[t_len]);

    for t in (0..t_len).rev() {
        let r_t = f64::from(rewards[t]);
        let v_next = f64::from(bootstrap_values[t + 1]);
        let ret_t = match done_flags[t] {
            DoneFlag::Terminated => r_t,
            DoneFlag::Truncated => r_t + g * v_next,
            DoneFlag::Running => {
                if t + 1 == t_len {
                    r_t + g * v_next
                } else {
                    r_t + g * (one_minus_l * v_next + l * next_ret)
                }
            }
        };
        let ret_f32 = ret_t as f32;
        if !ret_f32.is_finite() {
            return Err(WorldError::Invalid(format!(
                "compute_lambda_returns: return at step {t} ({ret_t}) overflowed f32"
            )));
        }
        returns[t] = ret_f32;
        next_ret = ret_t;
    }

    Ok(returns)
}

/// Learning-rate schedule for [`ValueHeadTrainer`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ValueHeadLrSchedule {
    /// Cosine annealing from `lr` down to `lr * lrf`.
    #[default]
    Cosine,
    /// Constant learning rate `lr` across every optimizer step.
    Constant,
}

/// Configuration for [`ValueHeadTrainer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ValueHeadTrainConfig {
    /// Architecture and [`crate::SymlogTwoHot`] configuration for [`crate::WorldValueHead`].
    pub model: WorldValueHeadConfig,
    /// Target RGB `[width, height]` when decoding episodes from a [`folo_data::world::WorldDataset`].
    pub image_size: [u32; 2],
    /// Number of training epochs (`>= 1`).
    pub epochs: usize,
    /// Transition minibatch size (`>= 1`).
    pub batch_size: usize,
    /// Discount factor `gamma` in `[0.0, 1.0]` (default `0.99`).
    pub gamma: f32,
    /// TD(λ) trace parameter `lambda` in `[0.0, 1.0]` (default `0.95`).
    pub lambda: f32,
    /// Slow EMA target network decay updated every optimizer step (`in [0.0, 1.0]`, default `0.98`).
    pub target_ema_decay: f32,
    /// AdamW learning rate (`> 0.0`, default `3e-4`).
    pub lr: f32,
    /// Final LR multiplier for [`ValueHeadLrSchedule::Cosine`] in `(0.0, 1.0]` (default `0.1`).
    pub lrf: f32,
    /// Learning-rate schedule (`Cosine` or `Constant`).
    pub lr_schedule: ValueHeadLrSchedule,
    /// AdamW decoupled weight decay (`>= 0.0`, default `1e-4`).
    pub weight_decay: f32,
    /// Global gradient-norm clip threshold (`> 0.0`, default `10.0`).
    pub grad_clip: f32,
    /// Enable `F16` automatic mixed precision with [`folo_nn::amp::GradScaler`] (two-hot loss &
    /// decode always stay in `F32`).
    pub amp: bool,
    /// Deterministic RNG seed for initialisation and epoch transition shuffling.
    pub seed: u64,
    /// Execution device (`Device::Cpu` or GPU).
    #[serde(skip)]
    pub device: Device,
    /// Chunk size used when pre-encoding episodes through an optional [`crate::SpatialCodec`].
    pub encode_batch_size: usize,
    /// Number of stacked frames `L >= 1` per state (`model.in_channels == C_z * context_len`,
    /// default `1`).
    ///
    /// When planning with [`crate::ValueBootstrappedScorer`], `context_len` must be `<=` the world
    /// model's `context_len` (trailing `context_len` post-step context frames are sliced directly on
    /// device; direct `BranchScorer::score_step` calls without post-step context require
    /// `context_len == 1`).
    pub context_len: usize,
}

impl Default for ValueHeadTrainConfig {
    fn default() -> Self {
        Self {
            model: WorldValueHeadConfig::default(),
            image_size: [64, 64],
            epochs: 20,
            batch_size: 64,
            gamma: 0.99,
            lambda: 0.95,
            target_ema_decay: DEFAULT_VALUE_TARGET_EMA_DECAY,
            lr: 3e-4,
            lrf: 0.1,
            lr_schedule: ValueHeadLrSchedule::Cosine,
            weight_decay: 1e-4,
            grad_clip: 10.0,
            amp: false,
            seed: 0,
            device: Device::Cpu,
            encode_batch_size: 32,
            context_len: 1,
        }
    }
}

impl ValueHeadTrainConfig {
    /// Construct a [`ValueHeadTrainConfig`] for `model` and `image_size`.
    pub fn new(model: WorldValueHeadConfig, image_size: [u32; 2]) -> Self {
        Self { model, image_size, ..Self::default() }
    }

    /// Set the training device.
    pub fn with_device(mut self, device: Device) -> Self {
        self.device = device;
        self
    }

    /// Set the number of epochs.
    pub fn with_epochs(mut self, epochs: usize) -> Self {
        self.epochs = epochs;
        self
    }

    /// Set the minibatch size.
    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size;
        self
    }

    /// Set `(gamma, lambda)` for TD(λ) return computation.
    pub fn with_td_lambda(mut self, gamma: f32, lambda: f32) -> Self {
        self.gamma = gamma;
        self.lambda = lambda;
        self
    }

    /// Set the slow target EMA decay (`0.98` by default).
    pub fn with_target_ema_decay(mut self, decay: f32) -> Self {
        self.target_ema_decay = decay;
        self
    }

    /// Set the peak learning rate and schedule kind.
    pub fn with_lr(mut self, lr: f32, schedule: ValueHeadLrSchedule) -> Self {
        self.lr = lr;
        self.lr_schedule = schedule;
        self
    }

    /// Enable or disable `F16` AMP + `GradScaler`.
    pub fn with_amp(mut self, amp: bool) -> Self {
        self.amp = amp;
        self
    }

    /// Set the deterministic seed.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Set the number of stacked frames `L >= 1` per input state.
    pub fn with_context_len(mut self, context_len: usize) -> Self {
        self.context_len = context_len;
        self
    }

    /// Validate all training hyperparameters.
    pub fn validate(&self) -> Result<()> {
        self.model.validate()?;
        if self.image_size[0] == 0 || self.image_size[1] == 0 {
            return Err(WorldError::Invalid(format!(
                "ValueHeadTrainConfig: image_size {:?} must be non-zero",
                self.image_size
            )));
        }
        if self.epochs == 0 {
            return Err(WorldError::Invalid("ValueHeadTrainConfig: epochs must be >= 1".into()));
        }
        if self.batch_size == 0 {
            return Err(WorldError::Invalid("ValueHeadTrainConfig: batch_size must be >= 1".into()));
        }
        if self.encode_batch_size == 0 {
            return Err(WorldError::Invalid("ValueHeadTrainConfig: encode_batch_size must be >= 1".into()));
        }
        if self.context_len == 0 {
            return Err(WorldError::Invalid("ValueHeadTrainConfig: context_len must be >= 1".into()));
        }
        if !self.gamma.is_finite() || !(0.0..=1.0).contains(&self.gamma) {
            return Err(WorldError::Invalid(format!(
                "ValueHeadTrainConfig: gamma must be finite and in [0.0, 1.0], got {}",
                self.gamma
            )));
        }
        if !self.lambda.is_finite() || !(0.0..=1.0).contains(&self.lambda) {
            return Err(WorldError::Invalid(format!(
                "ValueHeadTrainConfig: lambda must be finite and in [0.0, 1.0], got {}",
                self.lambda
            )));
        }
        if !self.target_ema_decay.is_finite() || !(0.0..=1.0).contains(&self.target_ema_decay) {
            return Err(WorldError::Invalid(format!(
                "ValueHeadTrainConfig: target_ema_decay must be finite and in [0.0, 1.0], got {}",
                self.target_ema_decay
            )));
        }
        if !self.lr.is_finite() || self.lr <= 0.0 {
            return Err(WorldError::Invalid(format!(
                "ValueHeadTrainConfig: lr must be finite and > 0.0, got {}",
                self.lr
            )));
        }
        if !self.lrf.is_finite() || self.lrf <= 0.0 || self.lrf > 1.0 {
            return Err(WorldError::Invalid(format!(
                "ValueHeadTrainConfig: lrf must be finite and in (0.0, 1.0], got {}",
                self.lrf
            )));
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(WorldError::Invalid(format!(
                "ValueHeadTrainConfig: weight_decay must be finite and >= 0.0, got {}",
                self.weight_decay
            )));
        }
        if !self.grad_clip.is_finite() || self.grad_clip <= 0.0 {
            return Err(WorldError::Invalid(format!(
                "ValueHeadTrainConfig: grad_clip must be finite and > 0.0, got {}",
                self.grad_clip
            )));
        }
        Ok(())
    }
}

/// One pre-encoded episode of latent (or pixel) frames plus transitions for [`ValueHeadTrainer`].
#[derive(Debug, Clone)]
pub struct ValueEpisode {
    /// Number of frames `N >= 2` in this episode.
    pub num_frames: usize,
    /// Per-frame shape `[C_z, H_z, W_z]`.
    pub frame_shape: [usize; 3],
    /// Contiguous `[N, C_z, H_z, W_z]` `f32` frames.
    pub frames: Vec<f32>,
    /// Per-transition scalar rewards (length `N - 1`).
    pub rewards: Vec<f32>,
    /// Per-transition termination flags (length `N - 1`).
    pub dones: Vec<DoneFlag>,
}

impl ValueEpisode {
    /// Validate internal shapes, transition counts, and finiteness.
    pub fn validate(&self) -> Result<()> {
        if self.num_frames < 2 {
            return Err(WorldError::Invalid(format!(
                "ValueEpisode: num_frames must be >= 2, got {}",
                self.num_frames
            )));
        }
        let [c, h, w] = self.frame_shape;
        if c == 0 || h == 0 || w == 0 {
            return Err(WorldError::Invalid(format!(
                "ValueEpisode: frame_shape {:?} must be non-zero",
                self.frame_shape
            )));
        }
        let expected_elems = self
            .num_frames
            .checked_mul(c)
            .and_then(|v| v.checked_mul(h))
            .and_then(|v| v.checked_mul(w))
            .ok_or_else(|| WorldError::Invalid("ValueEpisode: frame buffer size overflow".into()))?;
        if self.frames.len() != expected_elems {
            return Err(WorldError::Invalid(format!(
                "ValueEpisode: frames len {} != expected {expected_elems} for {}x{:?}",
                self.frames.len(),
                self.num_frames,
                self.frame_shape
            )));
        }
        let t_len = self.num_frames - 1;
        if self.rewards.len() != t_len || self.dones.len() != t_len {
            return Err(WorldError::Invalid(format!(
                "ValueEpisode: rewards len ({}) and dones len ({}) must equal num_frames - 1 ({t_len})",
                self.rewards.len(),
                self.dones.len()
            )));
        }
        for (i, &r) in self.rewards.iter().enumerate() {
            if !r.is_finite() {
                return Err(WorldError::Invalid(format!("ValueEpisode: rewards[{i}] is non-finite ({r})")));
            }
        }
        Ok(())
    }

    #[inline]
    pub(super) fn frame_elems(&self) -> usize {
        self.frame_shape[0] * self.frame_shape[1] * self.frame_shape[2]
    }

    #[inline]
    pub(super) fn frame_slice(&self, frame_idx: usize) -> &[f32] {
        let elems = self.frame_elems();
        let off = frame_idx * elems;
        &self.frames[off..off + elems]
    }
}

/// Metrics summary returned by [`ValueHeadTrainer::train`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ValueHeadTrainReport {
    /// Per-epoch mean two-hot cross-entropy loss across finite training minibatches (`NaN` if all
    /// minibatches in an epoch were non-finite and skipped).
    pub epoch_losses: Vec<f32>,
    /// Total completed optimizer steps.
    pub steps_completed: u64,
    /// Final dataset-wide two-hot cross-entropy against the final TD(λ) targets.
    pub final_twohot_ce: f32,
    /// Final value-space MSE `mean((V(s) - G^lambda)^2)` against the final TD(λ) targets.
    pub final_mse: f32,
    /// Final value-space MAE `mean(|V(s) - G^lambda|)` against the final TD(λ) targets.
    pub final_mae: f32,
    /// Mean predicted scalar value `mean(V(s))` across dataset states.
    pub mean_predicted_value: f32,
    /// Mean final TD(λ) target return `mean(G^lambda)` across dataset states.
    pub mean_target_value: f32,
}
