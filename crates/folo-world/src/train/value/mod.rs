//! DreamerV3 TD(λ) target computation ([`compute_lambda_returns`]), training configuration
//! ([`ValueHeadTrainConfig`], [`ValueHeadLrSchedule`], [`ValueEpisode`], [`ValueHeadTrainReport`]),
//! and native trainer ([`ValueHeadTrainer`]) for [`WorldValueHead`].
//!
//! Native-only (`#[cfg(not(target_arch = "wasm32"))]`).

mod encode;
mod trainer;

use folo_core::Device;
use folo_data::world::DoneFlag;

use crate::error::{
    Result, WorldError, check_all_finite_f32, check_finite_nonneg_f32, check_finite_pos_f32,
    check_half_open_f32, check_pos_usize, check_unit_f32,
};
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
    invalid_if!(
        rewards.len() != done_flags.len(),
        "compute_lambda_returns: rewards len ({}) != done_flags len ({})",
        rewards.len(),
        done_flags.len()
    );
    check_unit_f32(gamma, "compute_lambda_returns: gamma")?;
    check_unit_f32(lambda, "compute_lambda_returns: lambda")?;

    let t_len = rewards.len();
    if t_len == 0 {
        invalid_if!(
            bootstrap_values.len() > 1,
            "compute_lambda_returns: empty rewards requires 0 or 1 bootstrap_values, got {}",
            bootstrap_values.len()
        );
        check_all_finite_f32(bootstrap_values, "compute_lambda_returns", "bootstrap_values")?;
        return Ok(Vec::new());
    }
    invalid_if!(
        bootstrap_values.len() != t_len + 1,
        "compute_lambda_returns: expected bootstrap_values len {} (rewards.len() + 1), got {}",
        t_len + 1,
        bootstrap_values.len()
    );
    check_all_finite_f32(rewards, "compute_lambda_returns", "rewards")?;
    check_all_finite_f32(bootstrap_values, "compute_lambda_returns", "bootstrap_values")?;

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
        invalid_if!(
            !ret_f32.is_finite(),
            "compute_lambda_returns: return at step {t} ({ret_t}) overflowed f32"
        );
        returns[t] = ret_f32;
        next_ret = ret_t;
    }

    Ok(returns)
}

folo_data::data_enums! {
    /// Learning-rate schedule for [`ValueHeadTrainer`].
    #[serde(rename_all = "snake_case")]
    [Default] ValueHeadLrSchedule {
        #[default] Cosine => "Cosine annealing from `lr` down to `lr * lrf`.",
        Constant => "Constant learning rate `lr` across every optimizer step.",
    }
}

folo_data::data_structs! {
    /// Configuration for [`ValueHeadTrainer`].
    #[serde(default)]
    @default ValueHeadTrainConfig {
        pub model: WorldValueHeadConfig = WorldValueHeadConfig::default() => "Architecture and [`crate::SymlogTwoHot`] configuration for [`crate::WorldValueHead`].",
        pub image_size: [u32; 2] = [64, 64] => "Target RGB `[width, height]` when decoding episodes from a [`folo_data::world::WorldDataset`].",
        pub epochs: usize = 20 => "Number of training epochs (`>= 1`).",
        pub batch_size: usize = 64 => "Transition minibatch size (`>= 1`).",
        pub gamma: f32 = 0.99 => "Discount factor `gamma` in `[0.0, 1.0]` (default `0.99`).",
        pub lambda: f32 = 0.95 => "TD(λ) trace parameter `lambda` in `[0.0, 1.0]` (default `0.95`).",
        pub target_ema_decay: f32 = DEFAULT_VALUE_TARGET_EMA_DECAY => "Slow EMA target network decay updated every optimizer step (`in [0.0, 1.0]`, default `0.98`).",
        pub lr: f32 = 3e-4 => "AdamW learning rate (`> 0.0`, default `3e-4`).",
        pub lrf: f32 = 0.1 => "Final LR multiplier for [`ValueHeadLrSchedule::Cosine`] in `(0.0, 1.0]` (default `0.1`).",
        pub lr_schedule: ValueHeadLrSchedule = ValueHeadLrSchedule::Cosine => "Learning-rate schedule (`Cosine` or `Constant`).",
        pub weight_decay: f32 = 1e-4 => "AdamW decoupled weight decay (`>= 0.0`, default `1e-4`).",
        pub grad_clip: f32 = 10.0 => "Global gradient-norm clip threshold (`> 0.0`, default `10.0`).",
        pub amp: bool = false => "Enable `F16` automatic mixed precision with [`folo_nn::amp::GradScaler`] (two-hot loss & decode always stay in `F32`).",
        pub seed: u64 = 0 => "Deterministic RNG seed for initialisation and epoch transition shuffling.",
        #[serde(skip)] pub device: Device = Device::Cpu => "Execution device (`Device::Cpu` or GPU).",
        pub encode_batch_size: usize = 32 => "Chunk size used when pre-encoding episodes through an optional [`crate::SpatialCodec`].",
        pub context_len: usize = 1 => "Number of stacked frames `L >= 1` per state (`model.in_channels == C_z * context_len`, default `1`). When planning with [`crate::ValueBootstrappedScorer`], `context_len` must be `<=` the world model's `context_len` (trailing `context_len` post-step context frames are sliced directly on device; direct `BranchScorer::score_step` calls without post-step context require `context_len == 1`).",
    }
}

impl ValueHeadTrainConfig {
    /// Construct a [`ValueHeadTrainConfig`] for `model` and `image_size`.
    pub fn new(model: WorldValueHeadConfig, image_size: [u32; 2]) -> Self {
        Self { model, image_size, ..Self::default() }
    }

    /// Set `(gamma, lambda)` for TD(λ) return computation.
    pub fn with_td_lambda(mut self, gamma: f32, lambda: f32) -> Self {
        self.gamma = gamma;
        self.lambda = lambda;
        self
    }

    /// Set the peak learning rate and schedule kind.
    pub fn with_lr(mut self, lr: f32, schedule: ValueHeadLrSchedule) -> Self {
        self.lr = lr;
        self.lr_schedule = schedule;
        self
    }

    /// Validate all training hyperparameters.
    pub fn validate(&self) -> Result<()> {
        self.model.validate()?;
        invalid_if!(
            self.image_size[0] == 0 || self.image_size[1] == 0,
            "ValueHeadTrainConfig: image_size {:?} must be non-zero",
            self.image_size
        );
        for (v, n) in [
            (self.epochs, "ValueHeadTrainConfig: epochs"),
            (self.batch_size, "ValueHeadTrainConfig: batch_size"),
            (self.encode_batch_size, "ValueHeadTrainConfig: encode_batch_size"),
            (self.context_len, "ValueHeadTrainConfig: context_len"),
        ] {
            check_pos_usize(v, n)?;
        }
        for (v, n) in [
            (self.gamma, "ValueHeadTrainConfig: gamma"),
            (self.lambda, "ValueHeadTrainConfig: lambda"),
            (self.target_ema_decay, "ValueHeadTrainConfig: target_ema_decay"),
        ] {
            check_unit_f32(v, n)?;
        }
        check_finite_pos_f32(self.lr, "ValueHeadTrainConfig: lr")?;
        check_half_open_f32(self.lrf, 1.0, "ValueHeadTrainConfig: lrf")?;
        check_finite_nonneg_f32(self.weight_decay, "ValueHeadTrainConfig: weight_decay")?;
        check_finite_pos_f32(self.grad_clip, "ValueHeadTrainConfig: grad_clip")
    }
}

impl_with_setters!(ValueHeadTrainConfig {
    with_device(device: Device) => device: "Set the training device.",
    with_epochs(epochs: usize) => epochs: "Set the number of epochs.",
    with_batch_size(batch_size: usize) => batch_size: "Set the minibatch size.",
    with_target_ema_decay(decay: f32) => target_ema_decay: "Set the slow target EMA decay (`0.98` by default).",
    with_amp(amp: bool) => amp: "Enable or disable `F16` AMP + `GradScaler`.",
    with_seed(seed: u64) => seed: "Set the deterministic seed.",
    with_context_len(context_len: usize) => context_len: "Set the number of stacked frames `L >= 1` per input state.",
});

folo_data::data_structs! {
    /// One pre-encoded episode of latent (or pixel) frames plus transitions for [`ValueHeadTrainer`].
    @plain Debug, Clone ValueEpisode {
        pub num_frames: usize => "Number of frames `N >= 2` in this episode.",
        pub frame_shape: [usize; 3] => "Per-frame shape `[C_z, H_z, W_z]`.",
        pub frames: Vec<f32> => "Contiguous `[N, C_z, H_z, W_z]` `f32` frames.",
        pub rewards: Vec<f32> => "Per-transition scalar rewards (length `N - 1`).",
        pub dones: Vec<DoneFlag> => "Per-transition termination flags (length `N - 1`).",
    }
}

impl ValueEpisode {
    /// Validate internal shapes, transition counts, and finiteness.
    pub fn validate(&self) -> Result<()> {
        invalid_if!(self.num_frames < 2, "ValueEpisode: num_frames must be >= 2, got {}", self.num_frames);
        let [c, h, w] = self.frame_shape;
        invalid_if!(
            c == 0 || h == 0 || w == 0,
            "ValueEpisode: frame_shape {:?} must be non-zero",
            self.frame_shape
        );
        let expected_elems = self
            .num_frames
            .checked_mul(c)
            .and_then(|v| v.checked_mul(h))
            .and_then(|v| v.checked_mul(w))
            .ok_or_else(|| WorldError::Invalid("ValueEpisode: frame buffer size overflow".into()))?;
        invalid_if!(
            self.frames.len() != expected_elems,
            "ValueEpisode: frames len {} != expected {expected_elems} for {}x{:?}",
            self.frames.len(),
            self.num_frames,
            self.frame_shape
        );
        let t_len = self.num_frames - 1;
        invalid_if!(
            self.rewards.len() != t_len || self.dones.len() != t_len,
            "ValueEpisode: rewards len ({}) and dones len ({}) must equal num_frames - 1 ({t_len})",
            self.rewards.len(),
            self.dones.len()
        );
        check_all_finite_f32(&self.rewards, "ValueEpisode", "rewards")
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

/// Read and validate episode rewards and done flags for value training.
pub(super) fn extract_value_transitions(
    id: &str,
    num_frames: usize,
    rewards: Option<Vec<f32>>,
    dones: Option<Vec<DoneFlag>>,
    kind: &str,
) -> Result<(Vec<f32>, Vec<DoneFlag>)> {
    let rewards = rewards
        .ok_or_else(|| WorldError::Invalid(format!("ValueHeadTrainer: {kind} `{id}` is missing rewards")))?;
    let dones = dones.unwrap_or_else(|| vec![DoneFlag::Running; num_frames.saturating_sub(1)]);
    Ok((rewards, dones))
}

folo_data::data_structs! {
    /// Metrics summary returned by [`ValueHeadTrainer::train`].
    ValueHeadTrainReport {
        pub epoch_losses: Vec<f32> => "Per-epoch mean two-hot cross-entropy loss across finite training minibatches (`NaN` if all minibatches in an epoch were non-finite and skipped).",
        pub steps_completed: u64 => "Total completed optimizer steps.",
        pub final_twohot_ce: f32 => "Final dataset-wide two-hot cross-entropy against the final TD(λ) targets.",
        pub final_mse: f32 => "Final value-space MSE `mean((V(s) - G^lambda)^2)` against the final TD(λ) targets.",
        pub final_mae: f32 => "Final value-space MAE `mean(|V(s) - G^lambda|)` against the final TD(λ) targets.",
        pub mean_predicted_value: f32 => "Mean predicted scalar value `mean(V(s))` across dataset states.",
        pub mean_target_value: f32 => "Mean final TD(λ) target return `mean(G^lambda)` across dataset states.",
    }
}
