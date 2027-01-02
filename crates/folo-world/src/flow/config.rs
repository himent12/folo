//! Configuration and validation for [`super::FlowObjective`].

use crate::error::{
    Result, check_finite_nonneg_f32, check_finite_pos_f32, check_half_open_f32, check_unit_f32,
};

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

folo_data::data_structs! {
    /// Hyperparameters for [`super::FlowObjective`].
    ///
    /// Deserializing a legacy JSON config that omits newer fields (`t_zero_prob`, `x1_loss_weighting`,
    /// `done_pos_weight`, `aux_low_t_weighting`, `l1_loss_weight`, `edge_loss_weight`,
    /// `shortcut_consistency_weight`, `shortcut_dt`, `shortcut_batch_fraction`, `meanflow_weight`,
    /// `meanflow_batch_fraction`, `meanflow_split_ratio`) preserves prior objective semantics (`0.0`,
    /// `false`, `1.0`, `false`, `0.0`, `0.0`, `0.0`, `0.25`, `0.25`, `0.0`, `0.25`, `0.25`) so resumed
    /// checkpoints keep their exact loss and RNG sequence, while [`FlowObjectiveConfig::default`]
    /// provides the recommended defaults for fresh runs.
    @default FlowObjectiveConfig {
        @def pub logit_normal_mean: f32 = -0.55 => "Mean `mu` of the logit-normal flow-time distribution `u ~ N(mu, sigma^2)`, `t = sigmoid(u)`.",
        @def("default_one") pub logit_normal_std: f32 = 1.0 => "Standard deviation `sigma > 0` of the logit-normal flow-time distribution.",
        @def pub t_zero_prob: f32 = 0.20 => "Probability of sampling exact `t = 0.0` so step-0 of 1-step and few-step Euler rollouts is densely supervised (`0.0` disables boundary sampling).",
        @def pub x1_loss_weighting: bool = true => "When `true` (default in [`Self::default`]), weight the velocity residual by `(1 - t)` so the flow MSE operates in clean `x1`-space (`mean(((v_pred - v*) * (1 - t))^2) == mean((x1_hat - x1)^2)`), eliminating the `1 / (1 - t)^2` (up to 400×) gradient skew near `t = 0.95`.",
        @def pub l1_loss_weight: f32 = 0.10 => "Weight multiplying the zero-anchored smooth Charbonnier L1 `x1`-space loss `mean(sqrt((x1_hat - x1)^2 + 1e-4) - 1e-2)` (`0.0` disables; default `0.10` in [`Self::default`], `0.0` for legacy deserialised JSON).",
        @def pub edge_loss_weight: f32 = 0.20 => "Weight multiplying the spatial-gradient edge-preserving `x1`-space MSE loss on horizontal/vertical finite differences `dx(x1_hat - x1)` and `dy(x1_hat - x1)` (`0.0` disables; default `0.20` in [`Self::default`], `0.0` for legacy deserialised JSON).",
        @def("default_half") pub context_noise_prob: f32 = 0.15 => "Probability of applying context noise augmentation (`tau ~ U(0, max_context_noise)`) to a sample.",
        @def("default_max_context_noise") pub max_context_noise: f32 = 0.10 => "Upper bound `tau_max` in `[0.0, 1.0]` for context noise augmentation.",
        @def("default_cfg_drop_prob") pub cfg_drop_prob: f32 = 0.1 => "Probability of replacing the action with the CFG null token during training (`0.0` disables dropout).",
        @def("default_half") pub reward_loss_weight: f32 = 0.05 => "Weight multiplying the auxiliary symlog reward MSE loss when reward head & targets are present.",
        @def("default_half") pub done_loss_weight: f32 = 0.02 => "Weight multiplying the auxiliary 2-class done cross-entropy loss when done head & targets are present.",
        @def("default_one") pub done_pos_weight: f32 = 1.0 => "Positive-class (`Terminated`) weight multiplier in the 2-class done cross-entropy loss (`> 0.0`, default `1.0`; paired with `WorldTrainConfig::terminal_oversample = 4` so rare terminations are lifted via data oversampling without stacking an additional class-weight multiplier).",
        @def pub aux_low_t_weighting: bool = true => "When `true` (default in [`Self::default`]), weight per-sample auxiliary reward & done losses by `(1 - t)` so high-`t` samples where `x_t` leaks ground-truth `x_1` do not dominate auxiliary head gradients (forcing accurate predictions at `t = 0.0` and low `t`).",
        @def pub shortcut_consistency_weight: f32 = 0.0 => "Weight multiplying the Rectified-Flow Self-Consistency / Shortcut distillation velocity MSE loss (`0.0` disables shortcut distillation with zero extra forward passes or RNG draws).",
        @def("default_quarter") pub shortcut_dt: f32 = default_quarter() => "Half-step size `dt` in `(0.0, 0.5]` used by the two-step detached teacher integration (`t -> t + dt -> t + 2 * dt`, default `0.25`; e.g., `0.5` distills 1-step from 2-step, `0.25` distills 2-step from 4-step).",
        #[serde(default = "default_quarter", alias = "shortcut_fraction")] pub shortcut_batch_fraction: f32 = default_quarter() => "Fraction of each training batch in `(0.0, 1.0]` supervised by the shortcut self-consistency loss when `shortcut_consistency_weight > 0.0` (default `0.25`, selecting a deterministic leading slice of at least 1 sample so training throughput stays high).",
        #[serde(default, skip_serializing_if = "is_zero_f32")] pub meanflow_weight: f32 = 0.0 => "Weight multiplying the Split-MeanFlow algebraic interval-splitting consistency loss (`0.0` disables Split-MeanFlow with zero extra forward passes or RNG draws; omitted on serialisation when `0.0` for full backward compatibility).",
        #[serde(default = "default_quarter", skip_serializing_if = "is_default_quarter")] pub meanflow_batch_fraction: f32 = default_quarter() => "Fraction of each training batch in `(0.0, 1.0]` supervised by Split-MeanFlow when `meanflow_weight > 0.0` (default `0.25`, selecting a deterministic leading slice of at least 1 sample).",
        #[serde(default = "default_quarter", skip_serializing_if = "is_default_quarter")] pub meanflow_split_ratio: f32 = default_quarter() => "Split-ratio margin `s` in `(0.0, 0.5]` controlling random interval split fraction `lambda ~ U[s, 1 - s]` (default `0.25`, sampling `lambda in [0.25, 0.75]`; setting `0.5` fixes an exact midpoint split `lambda = 0.5`).",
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

    /// Configure Split-MeanFlow algebraic interval-splitting consistency loss parameters.
    pub fn with_meanflow(mut self, weight: f32, batch_fraction: f32, split_ratio: f32) -> Self {
        self.meanflow_weight = weight;
        self.meanflow_batch_fraction = batch_fraction;
        self.meanflow_split_ratio = split_ratio;
        self
    }

    /// Validate every probability, scale, and weight.
    pub fn validate(&self) -> Result<()> {
        invalid_if!(
            !self.logit_normal_mean.is_finite()
                || !self.logit_normal_std.is_finite()
                || self.logit_normal_std <= 0.0,
            "invalid logit-normal params mean={}, std={}",
            self.logit_normal_mean,
            self.logit_normal_std
        );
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

impl_with_setters!(FlowObjectiveConfig {
    with_shortcut_consistency_weight(weight: f32) => shortcut_consistency_weight: "Set `shortcut_consistency_weight` (`0.0` disables).",
    with_shortcut_dt(dt: f32) => shortcut_dt: "Set `shortcut_dt` (teacher half-step size in `(0.0, 0.5]`).",
    with_shortcut_batch_fraction(fraction: f32) => shortcut_batch_fraction: "Set `shortcut_batch_fraction` (sub-batch fraction in `(0.0, 1.0]`).",
    with_meanflow_weight(weight: f32) => meanflow_weight: "Set `meanflow_weight` (`0.0` disables Split-MeanFlow).",
    with_meanflow_batch_fraction(fraction: f32) => meanflow_batch_fraction: "Set `meanflow_batch_fraction` (sub-batch fraction in `(0.0, 1.0]`).",
    with_meanflow_split_ratio(split_ratio: f32) => meanflow_split_ratio: "Set `meanflow_split_ratio` (split margin `s` in `(0.0, 0.5]`, sampling `lambda in [s, 1 - s]`).",
});
