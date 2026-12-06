//! DreamerV3 TD(λ) target computation ([`compute_lambda_returns`]) and native trainer
//! ([`ValueHeadTrainConfig`], [`ValueHeadTrainer`], [`ValueHeadTrainReport`]) for
//! [`WorldValueHead`].
//!
//! Native-only (`#[cfg(not(target_arch = "wasm32"))]`).

use folo_core::rng::Rng;
use folo_core::{DType, Device, Error as CoreError, Tensor, no_grad, with_autocast};
use folo_data::world::{DoneFlag, ResizeMode, WorldDataset, resize_frame};
use folo_nn::amp::GradScaler;
use folo_nn::optim::{AdamW, GradAccumulator, Optimizer, StandardGroups};
use folo_nn::{DecayKind, LrSchedule, Module};
use serde::{Deserialize, Serialize};

use super::latent::LatentEpisodeCache;
use crate::codec::{PIXEL_IDENTITY_CODEC, SpatialCodec};
use crate::error::{Result, WorldError};
use crate::model::{WorldValueHead, WorldValueHeadConfig};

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
    /// Architecture and [`crate::SymlogTwoHot`] configuration for [`WorldValueHead`].
    pub model: WorldValueHeadConfig,
    /// Target RGB `[width, height]` when decoding episodes from a [`WorldDataset`].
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
    /// Enable `F16` automatic mixed precision with [`GradScaler`] (two-hot loss & decode stay in `F32`).
    pub amp: bool,
    /// Deterministic RNG seed for initialisation and epoch transition shuffling.
    pub seed: u64,
    /// Execution device (`Device::Cpu` or GPU).
    #[serde(skip)]
    pub device: Device,
    /// Chunk size used when pre-encoding episodes through an optional [`SpatialCodec`].
    pub encode_batch_size: usize,
    /// Number of stacked frames `L >= 1` per state (`model.in_channels == C_z * context_len`, default `1`).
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
    fn frame_elems(&self) -> usize {
        self.frame_shape[0] * self.frame_shape[1] * self.frame_shape[2]
    }

    #[inline]
    fn frame_slice(&self, frame_idx: usize) -> &[f32] {
        let elems = self.frame_elems();
        let off = frame_idx * elems;
        &self.frames[off..off + elems]
    }
}

/// Metrics summary returned by [`ValueHeadTrainer::train`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ValueHeadTrainReport {
    /// Per-epoch mean two-hot cross-entropy loss across training minibatches.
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

/// Native TD(λ) + EMA target network trainer for [`WorldValueHead`].
pub struct ValueHeadTrainer {
    cfg: ValueHeadTrainConfig,
    model: WorldValueHead,
    target_model: WorldValueHead,
    optimizer: AdamW,
    schedule: LrSchedule,
    acc: GradAccumulator,
    scaler: Option<GradScaler>,
    episodes: Vec<ValueEpisode>,
    frame_shape: [usize; 3],
    rng: Rng,
}

impl ValueHeadTrainer {
    /// Construct a [`ValueHeadTrainer`] directly over a [`WorldDataset`] and optional
    /// [`SpatialCodec`] (defaulting to [`PIXEL_IDENTITY_CODEC`] when `codec` is `None`).
    ///
    /// Pre-encodes every episode once in `no_grad` chunks so each epoch executes TD(λ) target
    /// rollups and minibatch SGD without re-decoding images or re-running the encoder.
    pub fn new(
        cfg: ValueHeadTrainConfig,
        ds: &dyn WorldDataset,
        codec: Option<&dyn SpatialCodec>,
    ) -> Result<Self> {
        cfg.validate()?;
        if ds.is_empty() {
            return Err(WorldError::Invalid("ValueHeadTrainer: dataset has zero episodes".into()));
        }
        let codec_ref: &dyn SpatialCodec = codec.unwrap_or(&PIXEL_IDENTITY_CODEC);
        let c_z = codec_ref.latent_channels();
        let down = codec_ref.spatial_downsample();
        let expected_in_ch = c_z.checked_mul(cfg.context_len).ok_or_else(|| {
            WorldError::Invalid("ValueHeadTrainer: latent_channels * context_len overflow".into())
        })?;
        if cfg.model.in_channels != expected_in_ch {
            return Err(WorldError::Invalid(format!(
                "ValueHeadTrainer: model.in_channels ({}) != codec.latent_channels ({c_z}) * context_len ({})",
                cfg.model.in_channels, cfg.context_len
            )));
        }
        let [w, h] = cfg.image_size;
        if (w as usize) < down
            || (h as usize) < down
            || !(w as usize).is_multiple_of(down)
            || !(h as usize).is_multiple_of(down)
        {
            return Err(WorldError::Invalid(format!(
                "ValueHeadTrainer: image_size [{w}, {h}] must be >= {down} and divisible by codec spatial_downsample {down}"
            )));
        }

        let episodes = encode_dataset_episodes(ds, codec_ref, &cfg)?;
        Self::from_episodes(cfg, episodes)
    }

    /// Construct a [`ValueHeadTrainer`] reusing an existing [`LatentEpisodeCache`] with zero
    /// re-encoding.
    pub fn from_latent_cache(cfg: ValueHeadTrainConfig, cache: &LatentEpisodeCache) -> Result<Self> {
        cfg.validate()?;
        if cache.is_empty() {
            return Err(WorldError::Invalid("ValueHeadTrainer: latent cache has zero episodes".into()));
        }
        let c_z = cache.latent_channels();
        let [hz, wz] = cache.latent_hw();
        let expected_in_ch = c_z.checked_mul(cfg.context_len).ok_or_else(|| {
            WorldError::Invalid("ValueHeadTrainer: latent_channels * context_len overflow".into())
        })?;
        if cfg.model.in_channels != expected_in_ch {
            return Err(WorldError::Invalid(format!(
                "ValueHeadTrainer: model.in_channels ({}) != cache.latent_channels ({c_z}) * context_len ({})",
                cfg.model.in_channels, cfg.context_len
            )));
        }

        let mut episodes = Vec::with_capacity(cache.len());
        for i in 0..cache.len() {
            let Some(ep) = cache.episode(i) else {
                continue;
            };
            let t_len = ep.num_frames.saturating_sub(1);
            let rewards = ep.transitions.rewards.clone().ok_or_else(|| {
                WorldError::Invalid(format!(
                    "ValueHeadTrainer: cached episode `{}` is missing rewards",
                    ep.id
                ))
            })?;
            let dones = ep.transitions.dones.clone().unwrap_or_else(|| vec![DoneFlag::Running; t_len]);
            episodes.push(ValueEpisode {
                num_frames: ep.num_frames,
                frame_shape: [c_z, hz, wz],
                frames: ep.latents.clone(),
                rewards,
                dones,
            });
        }
        Self::from_episodes(cfg, episodes)
    }

    /// Construct a [`ValueHeadTrainer`] from pre-encoded [`ValueEpisode`]s.
    pub fn from_episodes(cfg: ValueHeadTrainConfig, episodes: Vec<ValueEpisode>) -> Result<Self> {
        cfg.validate()?;
        if episodes.is_empty() {
            return Err(WorldError::Invalid("ValueHeadTrainer: episodes cannot be empty".into()));
        }
        let frame_shape = episodes[0].frame_shape;
        let expected_in_ch = frame_shape[0].checked_mul(cfg.context_len).ok_or_else(|| {
            WorldError::Invalid("ValueHeadTrainer: frame channels * context_len overflow".into())
        })?;
        if cfg.model.in_channels != expected_in_ch {
            return Err(WorldError::Invalid(format!(
                "ValueHeadTrainer: model.in_channels ({}) != frame channels ({}) * context_len ({})",
                cfg.model.in_channels, frame_shape[0], cfg.context_len
            )));
        }
        let mut total_transitions = 0usize;
        for (i, ep) in episodes.iter().enumerate() {
            ep.validate()?;
            if ep.frame_shape != frame_shape {
                return Err(WorldError::Invalid(format!(
                    "ValueHeadTrainer: episode {i} frame_shape {:?} != {:?}",
                    ep.frame_shape, frame_shape
                )));
            }
            total_transitions = total_transitions
                .checked_add(ep.num_frames - 1)
                .ok_or_else(|| WorldError::Invalid("ValueHeadTrainer: transition count overflow".into()))?;
        }
        if total_transitions == 0 {
            return Err(WorldError::Invalid("ValueHeadTrainer: dataset has zero transitions".into()));
        }

        let mut init_rng = Rng::seed(folo_data::mix_seed(&[cfg.seed, 0x5641_4C01]));
        let mut model = WorldValueHead::new(cfg.model.clone(), &mut init_rng)?;
        if !cfg.device.is_cpu() {
            model.to_device(cfg.device)?;
        }
        model.train();

        let target_model = model.clone_weights()?;
        target_model.eval();
        for nt in target_model.named_tensors() {
            nt.tensor.set_requires_grad(false);
        }

        let steps_per_epoch = total_transitions.div_ceil(cfg.batch_size).max(1) as u64;
        let groups = StandardGroups::from_module(&model).into_groups(
            f64::from(cfg.lr),
            0.9,
            f64::from(cfg.weight_decay),
        );
        let optimizer = AdamW::new(groups)?;
        let (decay_kind, lrf) = match cfg.lr_schedule {
            ValueHeadLrSchedule::Cosine => (DecayKind::Cosine, f64::from(cfg.lrf)),
            ValueHeadLrSchedule::Constant => (DecayKind::Linear, 1.0),
        };
        let schedule =
            LrSchedule::with_warmup_iters(decay_kind, cfg.epochs as u64, steps_per_epoch, lrf, 0, 0.0, 0.9)?;
        let acc = GradAccumulator::new(&model.parameters());
        let scaler = cfg.amp.then(GradScaler::new);
        let rng = Rng::seed(folo_data::mix_seed(&[cfg.seed, 0x5641_4C02]));

        Ok(Self { cfg, model, target_model, optimizer, schedule, acc, scaler, episodes, frame_shape, rng })
    }

    /// Borrow the live [`WorldValueHead`].
    pub fn model(&self) -> &WorldValueHead {
        &self.model
    }

    /// Borrow the slow EMA target [`WorldValueHead`].
    pub fn target_model(&self) -> &WorldValueHead {
        &self.target_model
    }

    /// Consume the trainer and return the trained live [`WorldValueHead`] in eval mode.
    pub fn into_model(self) -> WorldValueHead {
        self.model.eval();
        self.model
    }

    /// Consume the trainer and return the slow EMA target [`WorldValueHead`] in eval mode.
    pub fn into_target_model(self) -> WorldValueHead {
        self.target_model.eval();
        self.target_model
    }

    /// Run `cfg.epochs` epochs of episode-aware TD(λ) distributional value training and return
    /// [`ValueHeadTrainReport`].
    pub fn train(&mut self) -> Result<ValueHeadTrainReport> {
        let total_transitions: usize = self.episodes.iter().map(|e| e.num_frames - 1).sum();
        let mut epoch_losses = Vec::with_capacity(self.cfg.epochs);

        let mut coords: Vec<(usize, usize)> = Vec::with_capacity(total_transitions);
        for (ep_idx, ep) in self.episodes.iter().enumerate() {
            for t in 0..(ep.num_frames - 1) {
                coords.push((ep_idx, t));
            }
        }

        for _epoch in 0..self.cfg.epochs {
            // Recompute exact episode-aware TD(λ) targets using the slow EMA target network.
            let ep_targets = self.compute_all_episode_targets()?;

            // Shuffle transition coordinates deterministically across all episodes.
            shuffle_slice(&mut coords, &mut self.rng);

            self.model.train();
            let mut sum_loss = 0.0f64;
            let mut count = 0usize;

            for chunk in coords.chunks(self.cfg.batch_size) {
                let batch_x = self.pack_state_batch(chunk)?;
                let target_vals: Vec<f32> = chunk.iter().map(|&(ep_idx, t)| ep_targets[ep_idx][t]).collect();
                let mut batch_y = Tensor::from_vec(target_vals, [chunk.len()])?;
                if !self.cfg.device.is_cpu() {
                    batch_y = batch_y.to_device(self.cfg.device)?;
                }

                let loss_val = self.step_batch(&batch_x, &batch_y)?;
                sum_loss += f64::from(loss_val) * (chunk.len() as f64);
                count += chunk.len();
            }

            let mean_loss = (sum_loss / count.max(1) as f64) as f32;
            epoch_losses.push(mean_loss);
        }

        self.model.eval();
        let final_targets = self.compute_all_episode_targets()?;
        let (final_twohot_ce, final_mse, final_mae, mean_predicted_value, mean_target_value) =
            self.evaluate_against_targets(&final_targets)?;

        Ok(ValueHeadTrainReport {
            epoch_losses,
            steps_completed: self.optimizer.step_count(),
            final_twohot_ce,
            final_mse,
            final_mae,
            mean_predicted_value,
            mean_target_value,
        })
    }

    fn compute_all_episode_targets(&self) -> Result<Vec<Vec<f32>>> {
        let _ng = no_grad();
        self.target_model.eval();
        let eval_bs = self.cfg.batch_size.max(self.cfg.encode_batch_size);
        let mut all_targets = Vec::with_capacity(self.episodes.len());

        with_autocast(false, || -> Result<()> {
            for (ep_idx, ep) in self.episodes.iter().enumerate() {
                let mut boot_vals = Vec::with_capacity(ep.num_frames);
                let frame_coords: Vec<(usize, usize)> = (0..ep.num_frames).map(|t| (ep_idx, t)).collect();
                for chunk in frame_coords.chunks(eval_bs) {
                    let x = self.pack_state_batch(chunk)?;
                    let v = self.target_model.predict_value(&x)?;
                    let v_cpu = if v.device().is_cpu() { v } else { v.to_device(Device::Cpu)? };
                    boot_vals.extend(v_cpu.to_vec::<f32>()?);
                }
                let returns = compute_lambda_returns(
                    &ep.rewards,
                    &ep.dones,
                    &boot_vals,
                    self.cfg.gamma,
                    self.cfg.lambda,
                )?;
                all_targets.push(returns);
            }
            Ok(())
        })?;
        Ok(all_targets)
    }

    fn evaluate_against_targets(&self, ep_targets: &[Vec<f32>]) -> Result<(f32, f32, f32, f32, f32)> {
        let _ng = no_grad();
        self.model.eval();
        let eval_bs = self.cfg.batch_size.max(self.cfg.encode_batch_size);
        let mut coords = Vec::new();
        for (ep_idx, ep) in self.episodes.iter().enumerate() {
            for t in 0..(ep.num_frames - 1) {
                coords.push((ep_idx, t));
            }
        }

        let mut sum_ce = 0.0f64;
        let mut sum_mse = 0.0f64;
        let mut sum_mae = 0.0f64;
        let mut sum_pred = 0.0f64;
        let mut sum_tgt = 0.0f64;
        let mut count = 0usize;

        with_autocast(false, || -> Result<()> {
            let dist = self.model.dist();
            for chunk in coords.chunks(eval_bs) {
                let x = self.pack_state_batch(chunk)?;
                let tgt_vec: Vec<f32> = chunk.iter().map(|&(ep_idx, t)| ep_targets[ep_idx][t]).collect();
                let mut y = Tensor::from_vec(tgt_vec.clone(), [chunk.len()])?;
                if !self.cfg.device.is_cpu() {
                    y = y.to_device(self.cfg.device)?;
                }
                let logits = self.model.forward_logits(&x)?;
                let ce = dist.loss(&logits, &y)?;
                let ce_cpu = if ce.device().is_cpu() { ce } else { ce.to_device(Device::Cpu)? };
                let ce_val = ce_cpu.item::<f32>()?;

                let pred = self.model.predict_value(&x)?;
                let pred_cpu = if pred.device().is_cpu() { pred } else { pred.to_device(Device::Cpu)? };
                let pred_vec = pred_cpu.to_vec::<f32>()?;

                let n = chunk.len();
                sum_ce += f64::from(ce_val) * (n as f64);
                for (&p, &t) in pred_vec.iter().zip(&tgt_vec) {
                    let diff = f64::from(p) - f64::from(t);
                    sum_mse += diff * diff;
                    sum_mae += diff.abs();
                    sum_pred += f64::from(p);
                    sum_tgt += f64::from(t);
                }
                count += n;
            }
            Ok(())
        })?;

        let denom = count.max(1) as f64;
        Ok((
            (sum_ce / denom) as f32,
            (sum_mse / denom) as f32,
            (sum_mae / denom) as f32,
            (sum_pred / denom) as f32,
            (sum_tgt / denom) as f32,
        ))
    }

    fn pack_state_batch(&self, coords: &[(usize, usize)]) -> Result<Tensor> {
        let b = coords.len();
        let [c_z, hz, wz] = self.frame_shape;
        let l = self.cfg.context_len;
        let frame_elems = c_z * hz * wz;
        let state_elems = l * frame_elems;
        let mut buf = Vec::with_capacity(b * state_elems);

        for &(ep_idx, t) in coords {
            let ep = &self.episodes[ep_idx];
            if l == 1 {
                buf.extend_from_slice(ep.frame_slice(t));
            } else {
                for slot in 0..l {
                    let back = (l - 1) - slot;
                    let fi = t.saturating_sub(back);
                    buf.extend_from_slice(ep.frame_slice(fi));
                }
            }
        }
        let mut x = Tensor::from_vec(buf, [b, c_z * l, hz, wz])?;
        if !self.cfg.device.is_cpu() {
            x = x.to_device(self.cfg.device)?;
        }
        Ok(x)
    }

    fn step_batch(&mut self, batch_x: &Tensor, batch_y: &Tensor) -> Result<f32> {
        let loss_tensor = with_autocast(self.cfg.amp, || -> Result<Tensor> {
            let logits = self.model.forward_logits(batch_x)?;
            self.model.dist().loss(&logits, batch_y)
        })?;
        let loss_cpu = if loss_tensor.device().is_cpu() {
            loss_tensor.clone()
        } else {
            loss_tensor.to_device(Device::Cpu)?
        };
        let loss_val = loss_cpu.item::<f32>()?;
        let finite_loss = loss_val.is_finite();

        let step_res = (|| -> Result<()> {
            if finite_loss {
                let scaled = match self.scaler.as_ref() {
                    Some(sc) => loss_tensor.mul_scalar(sc.scale() as f32)?,
                    None => loss_tensor.clone(),
                };
                let grads = scaled.backward()?;
                self.acc.add(&grads)?;
            }

            let clip = f64::from(self.cfg.grad_clip);
            let finite = if let Some(ref mut sc) = self.scaler {
                let ok = finite_loss && self.acc.unscale_clip(sc.inv_scale(), clip)?;
                sc.update(!ok);
                ok
            } else {
                finite_loss && self.acc.unscale_clip(1.0, clip)?
            };

            if finite {
                self.schedule.apply(&mut self.optimizer);
                self.optimizer.step(&self.acc)?;
                ema_update_target(&self.target_model, &self.model, self.cfg.target_ema_decay)?;
                self.schedule.advance();
            }
            Ok(())
        })();
        self.acc.zero();
        step_res?;
        Ok(loss_val)
    }
}

/// Update `target` parameters in place: `theta_target <- decay * theta_target + (1 - decay) * theta_live`.
fn ema_update_target(target: &WorldValueHead, live: &WorldValueHead, decay: f32) -> Result<()> {
    let _ng = no_grad();
    with_autocast(false, || -> Result<()> {
        let one_minus_decay = 1.0 - decay;
        for (dst, src) in target.named_tensors().iter().zip(live.named_tensors()) {
            let blended = if decay == 0.0 {
                src.tensor.clone()
            } else if decay == 1.0 {
                continue;
            } else {
                dst.tensor.mul_scalar(decay)?.add(&src.tensor.mul_scalar(one_minus_decay)?)?
            };
            dst.tensor.copy_from(&blended)?;
        }
        Ok(())
    })
}

fn encode_dataset_episodes(
    ds: &dyn WorldDataset,
    codec: &dyn SpatialCodec,
    cfg: &ValueHeadTrainConfig,
) -> Result<Vec<ValueEpisode>> {
    let [w, h] = cfg.image_size;
    let down = codec.spatial_downsample();
    let c_z = codec.latent_channels();
    let hz = (h as usize) / down;
    let wz = (w as usize) / down;
    let frame_elems = c_z
        .checked_mul(hz)
        .and_then(|v| v.checked_mul(wz))
        .ok_or_else(|| WorldError::Invalid("ValueHeadTrainer: latent frame size overflow".into()))?;
    let rgb_hw = (w as usize)
        .checked_mul(h as usize)
        .ok_or_else(|| WorldError::Invalid("ValueHeadTrainer: image_size overflow".into()))?;
    let rgb_frame_bytes = rgb_hw
        .checked_mul(3)
        .ok_or_else(|| WorldError::Invalid("ValueHeadTrainer: RGB frame size overflow".into()))?;

    let _ng = no_grad();
    let mut encode_device = if codec.is_pixel_identity() { Device::Cpu } else { cfg.device };
    let mut episodes = Vec::with_capacity(ds.len());

    for ep in 0..ds.len() {
        let n = ds.episode_len(ep);
        if n < 2 {
            return Err(WorldError::Invalid(format!(
                "ValueHeadTrainer: episode `{}` has length {n} (< 2)",
                ds.episode_id(ep)
            )));
        }
        let orig_size = ds.episode_resolution(ep);
        let transitions = ds.get_transitions(ep)?;
        let rewards = transitions.rewards.ok_or_else(|| {
            WorldError::Invalid(format!(
                "ValueHeadTrainer: episode `{}` is missing rewards",
                ds.episode_id(ep)
            ))
        })?;
        let dones = transitions.dones.unwrap_or_else(|| vec![DoneFlag::Running; n - 1]);

        let mut encoded_frames = Vec::with_capacity(n * frame_elems);
        let mut start = 0usize;
        while start < n {
            let end = (start + cfg.encode_batch_size).min(n);
            let chunk_len = end - start;
            let mut rgb_buf = vec![0.0f32; chunk_len * rgb_frame_bytes];

            for (bi, fi) in (start..end).enumerate() {
                let owned_resized;
                let rgb: &[u8] = if orig_size == cfg.image_size
                    && let Some(raw) = ds.get_raw_rgb24(ep, fi)
                    && raw.len() == rgb_frame_bytes
                {
                    raw
                } else {
                    let img = ds.get_frame(ep, fi)?;
                    owned_resized = resize_frame(&img, cfg.image_size, ResizeMode::default());
                    if owned_resized.data.len() != rgb_frame_bytes {
                        return Err(WorldError::Invalid(format!(
                            "ValueHeadTrainer: frame ({ep}, {fi}) RGB length {} != expected {rgb_frame_bytes}",
                            owned_resized.data.len()
                        )));
                    }
                    &owned_resized.data
                };
                let dst = &mut rgb_buf[bi * rgb_frame_bytes..(bi + 1) * rgb_frame_bytes];
                pack_rgb_01(rgb, w as usize, h as usize, dst);
            }

            let z_vals = encode_chunk_with_codec(
                codec,
                rgb_buf,
                chunk_len,
                h as usize,
                w as usize,
                &mut encode_device,
                chunk_len * frame_elems,
            )?;
            encoded_frames.extend_from_slice(&z_vals);
            start = end;
        }

        episodes.push(ValueEpisode {
            num_frames: n,
            frame_shape: [c_z, hz, wz],
            frames: encoded_frames,
            rewards,
            dones,
        });
    }

    Ok(episodes)
}

fn encode_chunk_with_codec(
    codec: &dyn SpatialCodec,
    rgb_buf: Vec<f32>,
    chunk_len: usize,
    h: usize,
    w: usize,
    encode_device: &mut Device,
    expected_elems: usize,
) -> Result<Vec<f32>> {
    let cpu_rgb = Tensor::from_vec(rgb_buf, [chunk_len, 3, h, w])?;
    let run_on = |dev: Device| -> Result<Tensor> {
        let inp = if dev.is_cpu() { cpu_rgb.clone() } else { cpu_rgb.to_device(dev)? };
        with_autocast(false, || codec.encode(&inp))
    };
    let z = match run_on(*encode_device) {
        Ok(z) => z,
        Err(WorldError::Core(CoreError::DeviceMismatch { lhs, rhs, .. })) => {
            let alt = if lhs == *encode_device { rhs } else { lhs };
            *encode_device = alt;
            run_on(alt)?
        }
        Err(e) => return Err(e),
    };
    let z_f32 = if z.dtype() == DType::F32 { z } else { z.to_dtype(DType::F32)? };
    let z_cpu = if z_f32.device().is_cpu() { z_f32 } else { z_f32.to_device(Device::Cpu)? };
    let vals = z_cpu.to_vec::<f32>()?;
    if vals.len() != expected_elems {
        return Err(WorldError::Invalid(format!(
            "ValueHeadTrainer: codec produced {} elements, expected {expected_elems}",
            vals.len()
        )));
    }
    Ok(vals)
}

#[inline]
fn pack_rgb_01(rgb: &[u8], w: usize, h: usize, dst: &mut [f32]) {
    let plane = w * h;
    let (r, rest) = dst.split_at_mut(plane);
    let (g, b) = rest.split_at_mut(plane);
    let inv = 1.0f32 / 255.0;
    for (idx, px) in rgb.as_chunks::<3>().0.iter().enumerate() {
        r[idx] = f32::from(px[0]) * inv;
        g[idx] = f32::from(px[1]) * inv;
        b[idx] = f32::from(px[2]) * inv;
    }
}

fn shuffle_slice<T>(slice: &mut [T], rng: &mut Rng) {
    for i in (1..slice.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        slice.swap(i, j);
    }
}
