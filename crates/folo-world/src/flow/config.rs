//! Configuration and validation for [`super::FlowObjective`].

use serde::{Deserialize, Serialize};

use crate::error::{
    Result, WorldError, check_finite_nonneg_f32, check_finite_pos_f32, check_half_open_f32, check_unit_f32,
};

/// Hyperparameters for [`super::FlowObjective`].
///
/// Deserializing a legacy JSON config that omits newer fields (`t_zero_prob`, `x1_loss_weighting`,
/// `done_pos_weight`, `aux_low_t_weighting`, `l1_loss_weight`, `edge_loss_weight`,
/// `shortcut_consistency_weight`, `shortcut_dt`, `shortcut_batch_fraction`, `meanflow_weight`,
/// `meanflow_batch_fraction`, `meanflow_split_ratio`) preserves prior objective semantics (`0.0`,
/// `false`, `1.0`, `false`, `0.0`, `0.0`, `0.0`, `0.25`, `0.25`, `0.0`, `0.25`, `0.25`) so resumed
/// checkpoints keep their exact loss and RNG sequence, while [`FlowObjectiveConfig::default`]
/// provides the recommended defaults for fresh runs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlowObjectiveConfig {
    /// Mean `mu` of the logit-normal flow-time distribution `u ~ N(mu, sigma^2)`, `t = sigmoid(u)`.
    #[serde(default)]
    pub logit_normal_mean: f32,
    /// Standard deviation `sigma > 0` of the logit-normal flow-time distribution.
    #[serde(default = "default_one")]
    pub logit_normal_std: f32,
    /// Probability of sampling exact `t = 0.0` so step-0 of 1-step and few-step Euler rollouts is
    /// densely supervised (`0.0` disables boundary sampling).
    #[serde(default)]
    pub t_zero_prob: f32,
    /// When `true` (default in [`Self::default`]), weight the velocity residual by `(1 - t)` so the flow MSE
    /// operates in clean `x1`-space (`mean(((v_pred - v*) * (1 - t))^2) == mean((x1_hat - x1)^2)`), eliminating
    /// the `1 / (1 - t)^2` (up to 400×) gradient skew near `t = 0.95`.
    #[serde(default)]
    pub x1_loss_weighting: bool,
    /// Weight multiplying the zero-anchored smooth Charbonnier L1 `x1`-space loss
    /// `mean(sqrt((x1_hat - x1)^2 + 1e-4) - 1e-2)` (`0.0` disables; default `0.10` in
    /// [`Self::default`], `0.0` for legacy deserialised JSON).
    #[serde(default)]
    pub l1_loss_weight: f32,
    /// Weight multiplying the spatial-gradient edge-preserving `x1`-space MSE loss on horizontal/vertical
    /// finite differences `dx(x1_hat - x1)` and `dy(x1_hat - x1)` (`0.0` disables; default `0.20` in
    /// [`Self::default`], `0.0` for legacy deserialised JSON).
    #[serde(default)]
    pub edge_loss_weight: f32,
    /// Probability of applying context noise augmentation (`tau ~ U(0, max_context_noise)`) to a sample.
    #[serde(default = "default_half")]
    pub context_noise_prob: f32,
    /// Upper bound `tau_max` in `[0.0, 1.0]` for context noise augmentation.
    #[serde(default = "default_max_context_noise")]
    pub max_context_noise: f32,
    /// Probability of replacing the action with the CFG null token during training (`0.0` disables dropout).
    #[serde(default = "default_cfg_drop_prob")]
    pub cfg_drop_prob: f32,
    /// Weight multiplying the auxiliary symlog reward MSE loss when reward head & targets are present.
    #[serde(default = "default_half")]
    pub reward_loss_weight: f32,
    /// Weight multiplying the auxiliary 2-class done cross-entropy loss when done head & targets are present.
    #[serde(default = "default_half")]
    pub done_loss_weight: f32,
    /// Positive-class (`Terminated`) weight multiplier in the 2-class done cross-entropy loss (`> 0.0`,
    /// default `1.0`; paired with `WorldTrainConfig::terminal_oversample = 4` so rare terminations are
    /// lifted via data oversampling without stacking an additional class-weight multiplier).
    #[serde(default = "default_one")]
    pub done_pos_weight: f32,
    /// When `true` (default in [`Self::default`]), weight per-sample auxiliary reward & done losses by
    /// `(1 - t)` so high-`t` samples where `x_t` leaks ground-truth `x_1` do not dominate auxiliary head
    /// gradients (forcing accurate predictions at `t = 0.0` and low `t`).
    #[serde(default)]
    pub aux_low_t_weighting: bool,
    /// Weight multiplying the Rectified-Flow Self-Consistency / Shortcut distillation velocity MSE loss
    /// (`0.0` disables shortcut distillation with zero extra forward passes or RNG draws).
    #[serde(default)]
    pub shortcut_consistency_weight: f32,
    /// Half-step size `dt` in `(0.0, 0.5]` used by the two-step detached teacher integration
    /// (`t -> t + dt -> t + 2 * dt`, default `0.25`; e.g., `0.5` distills 1-step from 2-step,
    /// `0.25` distills 2-step from 4-step).
    #[serde(default = "default_quarter")]
    pub shortcut_dt: f32,
    /// Fraction of each training batch in `(0.0, 1.0]` supervised by the shortcut self-consistency
    /// loss when `shortcut_consistency_weight > 0.0` (default `0.25`, selecting a deterministic
    /// leading slice of at least 1 sample so training throughput stays high).
    #[serde(default = "default_quarter", alias = "shortcut_fraction")]
    pub shortcut_batch_fraction: f32,
    /// Weight multiplying the Split-MeanFlow algebraic interval-splitting consistency loss
    /// (`0.0` disables Split-MeanFlow with zero extra forward passes or RNG draws; omitted on
    /// serialisation when `0.0` for full backward compatibility).
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub meanflow_weight: f32,
    /// Fraction of each training batch in `(0.0, 1.0]` supervised by Split-MeanFlow when
    /// `meanflow_weight > 0.0` (default `0.25`, selecting a deterministic leading slice of at
    /// least 1 sample).
    #[serde(default = "default_quarter", skip_serializing_if = "is_default_quarter")]
    pub meanflow_batch_fraction: f32,
    /// Split-ratio margin `s` in `(0.0, 0.5]` controlling random interval split fraction
    /// `lambda ~ U[s, 1 - s]` (default `0.25`, sampling `lambda in [0.25, 0.75]`; setting `0.5`
    /// fixes an exact midpoint split `lambda = 0.5`).
    #[serde(default = "default_quarter", skip_serializing_if = "is_default_quarter")]
    pub meanflow_split_ratio: f32,
}

const fn default_one() -> f32 {
    1.0
}
const fn default_half() -> f32 {
    0.5
}
const fn default_quarter() -> f32 {
    0.25
}
fn is_zero_f32(v: &f32) -> bool {
    *v == 0.0
}
fn is_default_quarter(v: &f32) -> bool {
    *v == default_quarter()
}
const fn default_max_context_noise() -> f32 {
    0.7
}
const fn default_cfg_drop_prob() -> f32 {
    0.1
}

impl Default for FlowObjectiveConfig {
    fn default() -> Self {
        Self {
            logit_normal_mean: -0.55,
            logit_normal_std: 1.0,
            t_zero_prob: 0.20,
            x1_loss_weighting: true,
            l1_loss_weight: 0.10,
            edge_loss_weight: 0.20,
            context_noise_prob: 0.15,
            max_context_noise: 0.10,
            cfg_drop_prob: 0.1,
            reward_loss_weight: 0.05,
            done_loss_weight: 0.02,
            done_pos_weight: 1.0,
            aux_low_t_weighting: true,
            shortcut_consistency_weight: 0.0,
            shortcut_dt: default_quarter(),
            shortcut_batch_fraction: default_quarter(),
            meanflow_weight: 0.0,
            meanflow_batch_fraction: default_quarter(),
            meanflow_split_ratio: default_quarter(),
        }
    }
}

impl FlowObjectiveConfig {
    /// Configure Rectified-Flow Self-Consistency / Shortcut distillation loss parameters.
    pub fn with_shortcut_consistency(mut self, weight: f32, dt: f32, batch_fraction: f32) -> Self {
        self.shortcut_consistency_weight = weight;
        self.shortcut_dt = dt;
        self.shortcut_batch_fraction = batch_fraction;
        self
    }

    /// Set `shortcut_consistency_weight` (`0.0` disables).
    pub fn with_shortcut_consistency_weight(mut self, weight: f32) -> Self {
        self.shortcut_consistency_weight = weight;
        self
    }

    /// Set `shortcut_dt` (teacher half-step size in `(0.0, 0.5]`).
    pub fn with_shortcut_dt(mut self, dt: f32) -> Self {
        self.shortcut_dt = dt;
        self
    }

    /// Set `shortcut_batch_fraction` (sub-batch fraction in `(0.0, 1.0]`).
    pub fn with_shortcut_batch_fraction(mut self, fraction: f32) -> Self {
        self.shortcut_batch_fraction = fraction;
        self
    }

    /// Configure Split-MeanFlow algebraic interval-splitting consistency loss parameters.
    pub fn with_meanflow(mut self, weight: f32, batch_fraction: f32, split_ratio: f32) -> Self {
        self.meanflow_weight = weight;
        self.meanflow_batch_fraction = batch_fraction;
        self.meanflow_split_ratio = split_ratio;
        self
    }

    /// Set `meanflow_weight` (`0.0` disables Split-MeanFlow).
    pub fn with_meanflow_weight(mut self, weight: f32) -> Self {
        self.meanflow_weight = weight;
        self
    }

    /// Set `meanflow_batch_fraction` (sub-batch fraction in `(0.0, 1.0]`).
    pub fn with_meanflow_batch_fraction(mut self, fraction: f32) -> Self {
        self.meanflow_batch_fraction = fraction;
        self
    }

    /// Set `meanflow_split_ratio` (split margin `s` in `(0.0, 0.5]`, sampling `lambda in [s, 1 - s]`).
    pub fn with_meanflow_split_ratio(mut self, split_ratio: f32) -> Self {
        self.meanflow_split_ratio = split_ratio;
        self
    }

    /// Validate every probability, scale, and weight.
    pub fn validate(&self) -> Result<()> {
        if !self.logit_normal_mean.is_finite()
            || !self.logit_normal_std.is_finite()
            || self.logit_normal_std <= 0.0
        {
            return Err(WorldError::Invalid(format!(
                "invalid logit-normal params mean={}, std={}",
                self.logit_normal_mean, self.logit_normal_std
            )));
        }
        for (name, p) in [
            ("t_zero_prob", self.t_zero_prob),
            ("context_noise_prob", self.context_noise_prob),
            ("max_context_noise", self.max_context_noise),
            ("cfg_drop_prob", self.cfg_drop_prob),
        ] {
            check_unit_f32(p, name)?;
        }
        for (name, w) in [
            ("l1_loss_weight", self.l1_loss_weight),
            ("edge_loss_weight", self.edge_loss_weight),
            ("reward_loss_weight", self.reward_loss_weight),
            ("done_loss_weight", self.done_loss_weight),
            ("shortcut_consistency_weight", self.shortcut_consistency_weight),
            ("meanflow_weight", self.meanflow_weight),
        ] {
            check_finite_nonneg_f32(w, name)?;
        }
        check_finite_pos_f32(self.done_pos_weight, "done_pos_weight")?;
        check_half_open_f32(self.shortcut_dt, 0.5, "shortcut_dt")?;
        check_half_open_f32(self.shortcut_batch_fraction, 1.0, "shortcut_batch_fraction")?;
        check_half_open_f32(self.meanflow_batch_fraction, 1.0, "meanflow_batch_fraction")?;
        check_half_open_f32(self.meanflow_split_ratio, 0.5, "meanflow_split_ratio")?;
        Ok(())
    }
}
