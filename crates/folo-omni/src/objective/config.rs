//! Configuration and validation for [`super::OmniObjective`].

use folo_vision::loss::{BoxLossKind, LossConfig};
use folo_vision::train::{DEFAULT_DFL_OT_WEIGHT, FOLO2_RPIOU_BOX_GAIN};
use folo_world::FlowObjectiveConfig;
use serde::{Deserialize, Serialize};

use crate::error::{OmniError, Result};

const fn default_t_zero_prob() -> f32 {
    0.20
}
const fn default_logit_mean() -> f32 {
    -0.55
}
const fn default_logit_std() -> f32 {
    1.0
}
const fn default_context_noise_prob() -> f32 {
    0.15
}
const fn default_max_context_noise() -> f32 {
    0.10
}
const fn default_cfg_drop_prob() -> f32 {
    0.10
}
const fn default_true() -> bool {
    true
}
const fn default_l1_loss_weight() -> f32 {
    0.10
}
const fn default_edge_loss_weight() -> f32 {
    0.20
}
const fn default_reward_loss_weight() -> f32 {
    0.12
}
const fn default_done_loss_weight() -> f32 {
    0.05
}
const fn default_done_pos_weight() -> f32 {
    1.0
}
const fn default_shortcut_dt() -> f32 {
    0.25
}
const fn default_shortcut_batch_fraction() -> f32 {
    0.25
}
const fn default_straightness_batch_fraction() -> f32 {
    0.25
}
const fn default_prior_grad_scale() -> f32 {
    1.0
}
const fn default_det_loss_weight() -> f32 {
    0.12
}
const fn default_iou_loss_weight() -> f32 {
    0.25
}
const fn default_obj_flow_weight() -> f32 {
    2.0
}
const fn default_obj_mask_feather_px() -> f32 {
    2.0
}
const fn default_future_feat_weight() -> f32 {
    0.05
}
const fn default_future_det_weight() -> f32 {
    0.03
}
const fn default_temporal_corrupt_prob() -> f32 {
    0.50
}
const fn default_temporal_det_weight() -> f32 {
    0.05
}
fn default_omni_loss_cfg() -> LossConfig {
    let mut lc = LossConfig::default();
    lc.tal.eps_free = true;
    lc.tal.nwd_weight = 0.5;
    lc.nwd_weight = 0.5;
    lc.box_loss = BoxLossKind::Rpiou;
    lc.box_gain = FOLO2_RPIOU_BOX_GAIN;
    lc.dfl_ot_weight = DEFAULT_DFL_OT_WEIGHT;
    lc
}

/// Hyperparameters for [`super::OmniObjective`]: Rectified Flow world dynamics, Object-Aware spatial
/// flow weighting, multi-scale Laplacian pyramid detail loss, two-point Straight-Flow trajectory
/// rectification, gradient-conflict-free Vision → World soft gradient scaling, multi-scale detection
/// (TAL/MAL/VFL/QFL + CIoU/R-PIoU + DFL + IoU quality), JEPA future feature prediction, anticipatory
/// future detection, and temporal occlusion recovery.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OmniObjectiveConfig {
    /// Probability of sampling exact `t = 0.0` so 1-step and step-0 Euler rollouts are densely supervised.
    #[serde(default = "default_t_zero_prob")]
    pub t_zero_prob: f32,
    /// Mean `mu` of the logit-normal flow-time distribution `u ~ N(mu, sigma^2)`, `t = sigmoid(u)`.
    #[serde(default = "default_logit_mean", alias = "logit_normal_mean")]
    pub logit_mean: f32,
    /// Standard deviation `sigma > 0` of the logit-normal flow-time distribution.
    #[serde(default = "default_logit_std", alias = "logit_normal_std")]
    pub logit_std: f32,
    /// Probability of applying context noise augmentation (`tau ~ U(0, max_context_noise)`) to a sample.
    #[serde(default = "default_context_noise_prob")]
    pub context_noise_prob: f32,
    /// Upper bound `tau_max` in `[0.0, 1.0]` for context noise augmentation.
    #[serde(default = "default_max_context_noise")]
    pub max_context_noise: f32,
    /// Probability of replacing the action with the CFG null token during training (`0.0` disables).
    #[serde(default = "default_cfg_drop_prob")]
    pub cfg_drop_prob: f32,
    /// When `true`, weight the velocity residual by `(1 - t)` so flow MSE operates in clean `x1`-space.
    #[serde(default = "default_true")]
    pub x1_loss_weighting: bool,
    /// Weight multiplying the zero-anchored smooth Charbonnier L1 `x1`-space loss (`0.0` disables).
    #[serde(default = "default_l1_loss_weight")]
    pub l1_loss_weight: f32,
    /// Weight multiplying the spatial-gradient edge-preserving `x1`-space MSE loss (`0.0` disables).
    #[serde(default = "default_edge_loss_weight")]
    pub edge_loss_weight: f32,
    /// Weight multiplying the 2-octave multi-scale spectral Laplacian pyramid Charbonnier `x1`-space
    /// flow loss (`0.0` disables; sharpens mid-frequency structure, tiny sprites, and crisp edges).
    #[serde(default)]
    pub laplacian_flow_weight: f32,
    /// Weight multiplying the two-point Straight-Flow trajectory rectification MSE loss aligning the
    /// student's `x1_pred` toward a detached higher-time (`t_hi = min(t + 0.25, 0.5 + 0.5 * t)`,
    /// clamped to `[0.25, 0.99]`) teacher endpoint along the same `(z0, x1)` interpolant ray
    /// (`0.0` disables).
    #[serde(default)]
    pub flow_straightness_weight: f32,
    /// Fraction of each training batch in `(0.0, 1.0]` supervised by two-point Straight-Flow
    /// trajectory rectification (default `0.25`).
    #[serde(default = "default_straightness_batch_fraction")]
    pub straightness_batch_fraction: f32,
    /// Straight-through soft gradient scale `alpha in [0.0, 1.0]` applied to `OmniPerceptionContext`
    /// entering `ObjectPriorInjector` / dynamics (default `1.0` = unscaled; e.g. `0.25` preserves
    /// bit-identical Vision → World forward priors while attenuating conflicting flow gradients
    /// into shared `encoder + neck` detection features).
    #[serde(default = "default_prior_grad_scale")]
    pub prior_grad_scale: f32,
    /// Weight multiplying the multi-scale (`P3 + P4 + P5`) self-perceptual feature matching loss
    /// evaluated through the frozen EMA teacher encoder on `x1_pred = x_t + (1 - t) * v_pred`
    /// (`0.0` disables; active for pixel-space models when an independent `teacher` is provided).
    #[serde(default)]
    pub perceptual_loss_weight: f32,
    /// When `true`, weight per-sample auxiliary reward & done losses by `(1 - t)`.
    #[serde(default = "default_true")]
    pub aux_low_t_weighting: bool,
    /// Weight multiplying the auxiliary symlog reward MSE loss when reward head & targets are present.
    #[serde(default = "default_reward_loss_weight")]
    pub reward_loss_weight: f32,
    /// Weight multiplying the auxiliary 2-class done cross-entropy loss when done head & targets are present.
    #[serde(default = "default_done_loss_weight")]
    pub done_loss_weight: f32,
    /// Positive-class (`Terminated`) weight multiplier in the 2-class done cross-entropy loss (`> 0.0`).
    #[serde(default = "default_done_pos_weight")]
    pub done_pos_weight: f32,
    /// Weight multiplying the Rectified-Flow Self-Consistency / Shortcut distillation velocity MSE loss.
    #[serde(default)]
    pub shortcut_consistency_weight: f32,
    /// Half-step size `dt` in `(0.0, 0.5]` used by the two-step detached shortcut teacher integration.
    #[serde(default = "default_shortcut_dt")]
    pub shortcut_dt: f32,
    /// Fraction of each training batch in `(0.0, 1.0]` supervised by shortcut consistency loss.
    #[serde(default = "default_shortcut_batch_fraction", alias = "shortcut_fraction")]
    pub shortcut_batch_fraction: f32,

    /// Weight applied to the current-frame object detection loss in `Joint` mode (`>= 0.0`).
    #[serde(default = "default_det_loss_weight")]
    pub det_loss_weight: f32,
    /// Weight applied to the separate geometric IoU quality head loss when `model.config().iou_head` is true.
    #[serde(default = "default_iou_loss_weight")]
    pub iou_loss_weight: f32,
    /// Spatial importance boost `lambda_obj >= 0.0` on object pixels in Object-Aware Rectified Flow.
    ///
    /// Mask `W(y, x) = (1 + lambda_obj * M(y, x)) / mean(1 + lambda_obj * M)` normalized per batch so
    /// mean weight is `1.0` while object pixels receive up to `(1 + lambda_obj)x` gradient focus.
    #[serde(default = "default_obj_flow_weight")]
    pub obj_flow_weight: f32,
    /// Smooth feathering radius in pixels passed to [`folo_data::world::render_object_mask`].
    #[serde(default = "default_obj_mask_feather_px")]
    pub obj_mask_feather_px: f32,
    /// Additive spatial importance boost `lambda_motion >= 0.0` on per-pixel frame-to-frame motion
    /// salience `|x1 - c_last|` in Object- + Motion-Aware Rectified Flow (`0.0` disables; works in
    /// both `Joint` and `WorldSelfSupervised` modes while keeping `mean_all(W) == 1.0`).
    #[serde(default)]
    pub motion_flow_weight: f32,
    /// Weight multiplying the calibrated JEPA future feature pyramid Smooth-L1 loss (per-sample
    /// weighted by `(1 - t).max(0.5)` across low-`t` main rows and causal high-`t` rows).
    #[serde(default = "default_future_feat_weight")]
    pub future_feat_weight: f32,
    /// Additive weight multiplying the epsilon-normalized channel cosine direction distance
    /// `0.5 * ||p_hat - q_hat||^2` inside the JEPA `future_feat` loss (`0.0` disables).
    #[serde(default)]
    pub jepa_cosine_weight: f32,
    /// When `true` and an independent frozen EMA `teacher` is provided, compute JEPA future feature
    /// targets from `teacher.encoder` + `teacher.neck` (true V-JEPA target network, reusing
    /// `teacher.encoder(&x1)` when `perceptual_loss_weight > 0` is also active).
    #[serde(default)]
    pub jepa_use_ema_target: bool,
    /// Weight multiplying the calibrated direct future detection loss on `decode_future_head`
    /// (full-batch detection loss scaled by the batch mean `mean((1 - t).max(0.5))`).
    #[serde(default = "default_future_det_weight")]
    pub future_det_weight: f32,
    /// Probability in `[0.0, 1.0]` of corrupting target frames `x1` during `TemporalOcclusionTraining`.
    #[serde(default = "default_temporal_corrupt_prob")]
    pub temporal_corrupt_prob: f32,
    /// Probability in `[0.0, 1.0]` of ALSO corrupting the immediately preceding context frame
    /// `c_last` on samples whose target frame `x1` is corrupted during `TemporalOcclusionTraining`,
    /// training `PredictiveFusionGate` to recover across sustained 2-frame blackouts and persistent
    /// low-light drops with strictly zero `x1` leakage (`0.0` disables).
    #[serde(default)]
    pub context_corrupt_prob: f32,
    /// Probability in `[0.0, 1.0]` on corrupted boxed frames during `TemporalOcclusionTraining` of
    /// applying localized 100%-coverage small/minority entity knockout (padded by 2–4 px so zero
    /// edge pixels leak, optionally paired with spatial dimming/blur) so `PredictiveFusionGate`
    /// learns to recover tiny moving sprites from the causal world prior (`0.0` disables).
    #[serde(default)]
    pub small_entity_knockout_prob: f32,
    /// Weight multiplying the temporal occlusion/recovery detection loss through `PredictiveFusionGate`.
    #[serde(default = "default_temporal_det_weight")]
    pub temporal_det_weight: f32,
    /// Detection loss configuration (TAL/MAL, BCE/VFL/QFL, CIoU/R-PIoU, DFL).
    #[serde(default = "default_omni_loss_cfg")]
    pub loss_cfg: LossConfig,
}

impl Default for OmniObjectiveConfig {
    fn default() -> Self {
        Self {
            t_zero_prob: default_t_zero_prob(),
            logit_mean: default_logit_mean(),
            logit_std: default_logit_std(),
            context_noise_prob: default_context_noise_prob(),
            max_context_noise: default_max_context_noise(),
            cfg_drop_prob: default_cfg_drop_prob(),
            x1_loss_weighting: true,
            l1_loss_weight: default_l1_loss_weight(),
            edge_loss_weight: default_edge_loss_weight(),
            laplacian_flow_weight: 0.0,
            flow_straightness_weight: 0.0,
            straightness_batch_fraction: default_straightness_batch_fraction(),
            prior_grad_scale: default_prior_grad_scale(),
            perceptual_loss_weight: 0.0,
            aux_low_t_weighting: true,
            reward_loss_weight: default_reward_loss_weight(),
            done_loss_weight: default_done_loss_weight(),
            done_pos_weight: default_done_pos_weight(),
            shortcut_consistency_weight: 0.0,
            shortcut_dt: default_shortcut_dt(),
            shortcut_batch_fraction: default_shortcut_batch_fraction(),
            det_loss_weight: default_det_loss_weight(),
            iou_loss_weight: default_iou_loss_weight(),
            obj_flow_weight: default_obj_flow_weight(),
            obj_mask_feather_px: default_obj_mask_feather_px(),
            motion_flow_weight: 0.0,
            future_feat_weight: default_future_feat_weight(),
            jepa_cosine_weight: 0.0,
            jepa_use_ema_target: false,
            future_det_weight: default_future_det_weight(),
            temporal_corrupt_prob: default_temporal_corrupt_prob(),
            context_corrupt_prob: 0.0,
            small_entity_knockout_prob: 0.0,
            temporal_det_weight: default_temporal_det_weight(),
            loss_cfg: default_omni_loss_cfg(),
        }
    }
}

impl OmniObjectiveConfig {
    /// Curated SOTA accuracy preset enabling Motion- + Object-Aware Rectified Flow
    /// (`motion_flow_weight = 2.0`), V-JEPA directional cosine + frozen EMA target alignment
    /// (`jepa_cosine_weight = 0.5`, `jepa_use_ema_target = true`), multi-frame context corruption
    /// for 2-frame blackout recovery (`context_corrupt_prob = 0.25`), and EMA self-perceptual
    /// `P3 + P4 + P5` sharpening (`perceptual_loss_weight = 0.05`).
    pub fn sota() -> Self {
        Self {
            motion_flow_weight: 2.0,
            jepa_cosine_weight: 0.5,
            jepa_use_ema_target: true,
            context_corrupt_prob: 0.25,
            perceptual_loss_weight: 0.05,
            ..Self::default()
        }
    }

    /// Curated SOTA v2 accuracy preset extending [`Self::sota`] with:
    /// - 2-octave spectral Laplacian pyramid flow loss (`laplacian_flow_weight = 0.25`),
    /// - Two-point Straight-Flow trajectory rectification (`flow_straightness_weight = 0.15`,
    ///   `straightness_batch_fraction = 0.25`),
    /// - Gradient-conflict-free Vision → World soft gradient scaling (`prior_grad_scale = 0.25`), and
    /// - Small/minority entity-focused temporal occlusion knockout (`small_entity_knockout_prob = 0.35`).
    pub fn sota_v2() -> Self {
        Self {
            laplacian_flow_weight: 0.25,
            flow_straightness_weight: 0.15,
            straightness_batch_fraction: 0.25,
            prior_grad_scale: 0.25,
            small_entity_knockout_prob: 0.35,
            ..Self::sota()
        }
    }

    /// Convert the Rectified Flow subset of this config into a [`FlowObjectiveConfig`].
    pub fn to_flow_config(&self) -> FlowObjectiveConfig {
        FlowObjectiveConfig {
            logit_normal_mean: self.logit_mean,
            logit_normal_std: self.logit_std,
            t_zero_prob: self.t_zero_prob,
            x1_loss_weighting: self.x1_loss_weighting,
            l1_loss_weight: self.l1_loss_weight,
            edge_loss_weight: self.edge_loss_weight,
            context_noise_prob: self.context_noise_prob,
            max_context_noise: self.max_context_noise,
            cfg_drop_prob: self.cfg_drop_prob,
            reward_loss_weight: self.reward_loss_weight,
            done_loss_weight: self.done_loss_weight,
            done_pos_weight: self.done_pos_weight,
            aux_low_t_weighting: self.aux_low_t_weighting,
            shortcut_consistency_weight: self.shortcut_consistency_weight,
            shortcut_dt: self.shortcut_dt,
            shortcut_batch_fraction: self.shortcut_batch_fraction,
        }
    }

    /// Validate every probability, scale, weight, and nested [`LossConfig`] parameter.
    pub fn validate(&self) -> Result<()> {
        self.to_flow_config().validate()?;
        for (name, p) in [
            ("temporal_corrupt_prob", self.temporal_corrupt_prob),
            ("context_corrupt_prob", self.context_corrupt_prob),
            ("small_entity_knockout_prob", self.small_entity_knockout_prob),
            ("prior_grad_scale", self.prior_grad_scale),
        ] {
            if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                return Err(OmniError::Invalid(format!("{name} must be finite and in [0.0, 1.0], got {p}")));
            }
        }
        if !self.straightness_batch_fraction.is_finite()
            || self.straightness_batch_fraction <= 0.0
            || self.straightness_batch_fraction > 1.0
        {
            return Err(OmniError::Invalid(format!(
                "straightness_batch_fraction must be finite and in (0.0, 1.0], got {}",
                self.straightness_batch_fraction
            )));
        }
        for (name, w) in [
            ("laplacian_flow_weight", self.laplacian_flow_weight),
            ("flow_straightness_weight", self.flow_straightness_weight),
            ("perceptual_loss_weight", self.perceptual_loss_weight),
            ("det_loss_weight", self.det_loss_weight),
            ("iou_loss_weight", self.iou_loss_weight),
            ("obj_flow_weight", self.obj_flow_weight),
            ("obj_mask_feather_px", self.obj_mask_feather_px),
            ("motion_flow_weight", self.motion_flow_weight),
            ("future_feat_weight", self.future_feat_weight),
            ("jepa_cosine_weight", self.jepa_cosine_weight),
            ("future_det_weight", self.future_det_weight),
            ("temporal_det_weight", self.temporal_det_weight),
            ("loss_cfg.box_gain", self.loss_cfg.box_gain),
            ("loss_cfg.cls_gain", self.loss_cfg.cls_gain),
            ("loss_cfg.dfl_gain", self.loss_cfg.dfl_gain),
        ] {
            if !w.is_finite() || w < 0.0 {
                return Err(OmniError::Invalid(format!("{name} must be finite and >= 0.0, got {w}")));
            }
        }
        if self.loss_cfg.reg_max < 2 {
            return Err(OmniError::Invalid(format!(
                "loss_cfg.reg_max must be >= 2, got {}",
                self.loss_cfg.reg_max
            )));
        }
        self.loss_cfg.validate_params().map_err(OmniError::Invalid)?;
        Ok(())
    }
}
