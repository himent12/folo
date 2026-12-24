//! Configuration and validation for [`super::OmniObjective`].

use folo_vision::loss::{BoxLossKind, LossConfig};
use folo_vision::train::{DEFAULT_DFL_OT_WEIGHT, FOLO2_RPIOU_BOX_GAIN};
use folo_world::FlowObjectiveConfig;
use serde::{Deserialize, Serialize};

use crate::error::{
    OmniError, Result, check_nonneg_f32, check_prob_f32, check_unit_open_lo_f32, ensure_omni,
};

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
    pub t_zero_prob: f32,
    /// Mean `mu` of the logit-normal flow-time distribution `u ~ N(mu, sigma^2)`, `t = sigmoid(u)`.
    #[serde(alias = "logit_normal_mean")]
    pub logit_mean: f32,
    /// Standard deviation `sigma > 0` of the logit-normal flow-time distribution.
    #[serde(alias = "logit_normal_std")]
    pub logit_std: f32,
    /// Probability of applying context noise augmentation (`tau ~ U(0, max_context_noise)`) to a sample.
    pub context_noise_prob: f32,
    /// Upper bound `tau_max` in `[0.0, 1.0]` for context noise augmentation.
    pub max_context_noise: f32,
    /// Probability of replacing the action with the CFG null token during training (`0.0` disables).
    pub cfg_drop_prob: f32,
    /// Probability in `[0.0, 1.0]` of dropping ONLY the current/future action slot `L - 1` while
    /// keeping past slots `0..L-1` intact (`0.0` disables; matches `TemporalDetectEngine`'s
    /// `[a_{t-L+2}, ..., a_t, NULL]` inference distribution).
    #[serde(default)]
    pub current_action_drop_prob: f32,
    /// Weight multiplying the causal [`crate::ActionPriorHead`] supervision loss against the
    /// un-dropped current action slot `L - 1` (`0.0` disables; active when
    /// `model.action_prior.is_some()`).
    #[serde(default)]
    pub action_prior_loss_weight: f32,
    /// When `true`, weight the velocity residual by `(1 - t)` so flow MSE operates in clean `x1`-space.
    pub x1_loss_weighting: bool,
    /// Weight multiplying the zero-anchored smooth Charbonnier L1 `x1`-space loss (`0.0` disables).
    pub l1_loss_weight: f32,
    /// Weight multiplying the spatial-gradient edge-preserving `x1`-space MSE loss (`0.0` disables).
    pub edge_loss_weight: f32,
    /// Weight multiplying the 2-octave multi-scale spectral Laplacian pyramid Charbonnier `x1`-space
    /// flow loss (`0.0` disables; sharpens mid-frequency structure, tiny sprites, and crisp edges).
    pub laplacian_flow_weight: f32,
    /// Weight multiplying the two-point Straight-Flow trajectory rectification MSE loss aligning the
    /// student's `x1_pred` toward a detached higher-time (`t_hi = min(t + 0.25, 0.5 + 0.5 * t)`,
    /// clamped to `[0.25, 0.99]`) teacher endpoint along the same `(z0, x1)` interpolant ray
    /// (`0.0` disables).
    pub flow_straightness_weight: f32,
    /// Fraction of each training batch in `(0.0, 1.0]` supervised by two-point Straight-Flow
    /// trajectory rectification (default `0.25`).
    pub straightness_batch_fraction: f32,
    /// Straight-through soft gradient scale `alpha in [0.0, 1.0]` applied to `OmniPerceptionContext`
    /// entering `ObjectPriorInjector` / dynamics (default `1.0` = unscaled; e.g. `0.25` preserves
    /// bit-identical Vision → World forward priors while attenuating conflicting flow gradients
    /// into shared `encoder + neck` detection features).
    pub prior_grad_scale: f32,
    /// Weight multiplying the multi-scale (`P3 + P4 + P5`) self-perceptual feature matching loss
    /// evaluated through the frozen EMA teacher encoder on `x1_pred = x_t + (1 - t) * v_pred`
    /// (`0.0` disables; active for pixel-space models when an independent `teacher` is provided).
    pub perceptual_loss_weight: f32,
    /// When `true`, weight per-sample auxiliary reward & done losses by `(1 - t)`.
    pub aux_low_t_weighting: bool,
    /// Weight multiplying the auxiliary symlog reward MSE loss when reward head & targets are present.
    pub reward_loss_weight: f32,
    /// Weight multiplying the auxiliary 2-class done cross-entropy loss when done head & targets are present.
    pub done_loss_weight: f32,
    /// Positive-class (`Terminated`) weight multiplier in the 2-class done cross-entropy loss (`> 0.0`).
    pub done_pos_weight: f32,
    /// Weight multiplying the Rectified-Flow Self-Consistency / Shortcut distillation velocity MSE loss.
    pub shortcut_consistency_weight: f32,
    /// Half-step size `dt` in `(0.0, 0.5]` used by the two-step detached shortcut teacher integration.
    pub shortcut_dt: f32,
    /// Fraction of each training batch in `(0.0, 1.0]` supervised by shortcut consistency loss.
    #[serde(alias = "shortcut_fraction")]
    pub shortcut_batch_fraction: f32,

    /// Weight applied to the current-frame object detection loss in `Joint` mode (`>= 0.0`).
    pub det_loss_weight: f32,
    /// Current-image location loss for classes whose boxes all fit inside one P3 cell.
    /// Zero disables this extra supervision in both joint and vision-only training.
    pub subcell_weight: f32,
    /// Weight applied to the separate geometric IoU quality head loss when `model.config().iou_head` is true.
    pub iou_loss_weight: f32,
    /// Spatial importance boost `lambda_obj >= 0.0` on object pixels in Object-Aware Rectified Flow.
    ///
    /// Mask `W(y, x) = (1 + lambda_obj * M(y, x)) / mean(1 + lambda_obj * M)` normalized per batch so
    /// mean weight is `1.0` while object pixels receive up to `(1 + lambda_obj)x` gradient focus.
    pub obj_flow_weight: f32,
    /// Smooth feathering radius in pixels passed to [`folo_data::world::render_object_mask`].
    pub obj_mask_feather_px: f32,
    /// Additive spatial importance boost `lambda_motion >= 0.0` on per-pixel frame-to-frame motion
    /// salience `|x1 - c_last|` in Object- + Motion-Aware Rectified Flow (`0.0` disables; works in
    /// both `Joint` and `WorldSelfSupervised` modes while keeping `mean_all(W) == 1.0`).
    pub motion_flow_weight: f32,
    /// Weight multiplying the calibrated JEPA future feature pyramid Smooth-L1 loss (per-sample
    /// weighted by `(1 - t).max(0.5)` across low-`t` main rows and causal high-`t` rows).
    pub future_feat_weight: f32,
    /// Additive weight multiplying the epsilon-normalized channel cosine direction distance
    /// `0.5 * ||p_hat - q_hat||^2` inside the JEPA `future_feat` loss (`0.0` disables).
    pub jepa_cosine_weight: f32,
    /// When `true` and an independent frozen EMA `teacher` is provided, compute JEPA future feature
    /// targets from `teacher.encoder` + `teacher.neck` (true V-JEPA target network, reusing
    /// `teacher.encoder(&x1)` when `perceptual_loss_weight > 0` is also active).
    pub jepa_use_ema_target: bool,
    /// Weight multiplying the calibrated direct future detection loss on `decode_future_head`
    /// (full-batch detection loss scaled by the batch mean `mean((1 - t).max(0.5))`).
    pub future_det_weight: f32,
    /// Probability in `[0.0, 1.0]` of corrupting target frames `x1` during `TemporalOcclusionTraining`.
    pub temporal_corrupt_prob: f32,
    /// Probability in `[0.0, 1.0]` of ALSO corrupting the immediately preceding context frame
    /// `c_last` on samples whose target frame `x1` is corrupted during `TemporalOcclusionTraining`,
    /// training `PredictiveFusionGate` to recover across sustained 2-frame blackouts and persistent
    /// low-light drops with strictly zero `x1` leakage (`0.0` disables).
    pub context_corrupt_prob: f32,
    /// Probability in `[0.0, 1.0]` on corrupted boxed frames during `TemporalOcclusionTraining` of
    /// applying localized 100%-coverage small/minority entity knockout (padded by 2–4 px so zero
    /// edge pixels leak, optionally paired with spatial dimming/blur) so `PredictiveFusionGate`
    /// learns to recover tiny moving sprites from the causal world prior (`0.0` disables).
    pub small_entity_knockout_prob: f32,
    /// Weight multiplying the temporal occlusion/recovery detection loss through `PredictiveFusionGate`.
    pub temporal_det_weight: f32,
    /// Probability in `[0.0, 1.0]` during BPTT (`bptt_steps >= 2`) of selecting batch lanes for a
    /// consistent multi-frame entity occlusion span masking a target GT object across consecutive
    /// BPTT steps and their rolling context slots (`0.0` disables).
    pub sustained_occlusion_prob: f32,
    /// Minimum number of detached O(1)-VRAM `SpatialMemoryCell` gap-carry steps rolled forward
    /// after the visible cue step during BPTT (`0` disables; validated
    /// `memory_gap_steps_min <= memory_gap_steps_max <= 512`).
    pub memory_gap_steps_min: usize,
    /// Maximum number of detached O(1)-VRAM `SpatialMemoryCell` gap-carry steps rolled forward
    /// after the visible cue step during BPTT (`0` disables; validated
    /// `memory_gap_steps_min <= memory_gap_steps_max <= 512`).
    pub memory_gap_steps_max: usize,
    /// When `true`, removes the `no_grad()` wall on the causal `t = 0, z0 = 0` temporal prior pass
    /// in `TemporalOcclusionTraining` (scaling Vision → World perception gradients via `scale_grad`
    /// by `prior_grad_scale` while guaranteeing zero `x1` leakage) so `temporal_det_loss` directly
    /// backpropagates into `SpatialMemoryCell`, `OmniDynamicsCore`, and `FuturePyramidAdapter`
    /// (default `false` for bit-identical legacy parity).
    pub temporal_prior_grad: bool,
    /// Probability in `[0.0, 1.0]` of applying training-time MixStyle channel-statistic jitter to
    /// `n3`/`n4`/`n5` neck features before detection and prior extraction (`0.0` disables; works
    /// in both pixel-space and pre-encoded `WorldVae` latent training).
    pub feature_style_jitter_prob: f32,
    /// MixStyle interpolation strength `alpha` in `(0.0, 1.0]` (`lam ~ U[1 - alpha, 1]`, default `0.3`).
    pub feature_style_jitter_alpha: f32,
    /// Detection loss configuration (TAL/MAL, BCE/VFL/QFL, CIoU/R-PIoU, DFL).
    pub loss_cfg: LossConfig,
}

impl Default for OmniObjectiveConfig {
    fn default() -> Self {
        Self {
            t_zero_prob: 0.20,
            logit_mean: -0.55,
            logit_std: 1.0,
            context_noise_prob: 0.15,
            max_context_noise: 0.10,
            cfg_drop_prob: 0.10,
            current_action_drop_prob: 0.0,
            action_prior_loss_weight: 0.0,
            x1_loss_weighting: true,
            l1_loss_weight: 0.10,
            edge_loss_weight: 0.20,
            laplacian_flow_weight: 0.0,
            flow_straightness_weight: 0.0,
            straightness_batch_fraction: 0.25,
            prior_grad_scale: 1.0,
            perceptual_loss_weight: 0.0,
            aux_low_t_weighting: true,
            reward_loss_weight: 0.12,
            done_loss_weight: 0.05,
            done_pos_weight: 1.0,
            shortcut_consistency_weight: 0.0,
            shortcut_dt: 0.25,
            shortcut_batch_fraction: 0.25,
            det_loss_weight: 0.12,
            subcell_weight: 0.0,
            iou_loss_weight: 0.25,
            obj_flow_weight: 2.0,
            obj_mask_feather_px: 2.0,
            motion_flow_weight: 0.0,
            future_feat_weight: 0.05,
            jepa_cosine_weight: 0.0,
            jepa_use_ema_target: false,
            future_det_weight: 0.03,
            temporal_corrupt_prob: 0.50,
            context_corrupt_prob: 0.0,
            small_entity_knockout_prob: 0.0,
            temporal_det_weight: 0.05,
            sustained_occlusion_prob: 0.0,
            memory_gap_steps_min: 0,
            memory_gap_steps_max: 0,
            temporal_prior_grad: false,
            feature_style_jitter_prob: 0.0,
            feature_style_jitter_alpha: 0.3,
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

    /// Curated long-horizon temporal memory preset extending [`Self::sota_v2`] with:
    /// - Multi-frame entity occlusion spans during BPTT (`sustained_occlusion_prob = 0.50`),
    /// - O(1)-VRAM detached `SpatialMemoryCell` gap-carry roll-forwards
    ///   (`memory_gap_steps_min = 16`, `memory_gap_steps_max = 64`), and
    /// - Differentiable causal temporal prior supervision (`temporal_prior_grad = true`) so
    ///   `temporal_det_loss` directly trains `SpatialMemoryCell`, `OmniDynamicsCore`, and
    ///   `FuturePyramidAdapter` with strictly zero `x1` leakage.
    pub fn long_horizon_memory() -> Self {
        Self {
            sustained_occlusion_prob: 0.50,
            memory_gap_steps_min: 16,
            memory_gap_steps_max: 64,
            temporal_prior_grad: true,
            ..Self::sota_v2()
        }
    }

    /// Multimodal-preserving Rectified Flow preset giving full gradient budget to high-`t`
    /// probability-flow ODE mode disambiguation (pure velocity MSE with centered `logit_mean = 0.0`,
    /// `t_zero_prob = 0.0`, `x1_loss_weighting = false`, and zero deterministic collapse terms).
    pub fn multimodal() -> Self {
        Self {
            t_zero_prob: 0.0,
            logit_mean: 0.0,
            logit_std: 1.0,
            x1_loss_weighting: false,
            flow_straightness_weight: 0.0,
            shortcut_consistency_weight: 0.0,
            l1_loss_weight: 0.0,
            edge_loss_weight: 0.0,
            laplacian_flow_weight: 0.0,
            ..Self::default()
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
            ..FlowObjectiveConfig::default()
        }
    }

    /// Validate every probability, scale, weight, and nested [`LossConfig`] parameter.
    pub fn validate(&self) -> Result<()> {
        const C: &str = "OmniObjectiveConfig";
        self.to_flow_config().validate()?;
        for (name, p) in [
            ("current_action_drop_prob", self.current_action_drop_prob),
            ("temporal_corrupt_prob", self.temporal_corrupt_prob),
            ("context_corrupt_prob", self.context_corrupt_prob),
            ("small_entity_knockout_prob", self.small_entity_knockout_prob),
            ("sustained_occlusion_prob", self.sustained_occlusion_prob),
            ("prior_grad_scale", self.prior_grad_scale),
            ("feature_style_jitter_prob", self.feature_style_jitter_prob),
        ] {
            check_prob_f32(C, name, p)?;
        }
        ensure_omni!(
            self.memory_gap_steps_min <= self.memory_gap_steps_max,
            "{C}: memory_gap_steps_min ({}) must be <= memory_gap_steps_max ({})",
            self.memory_gap_steps_min,
            self.memory_gap_steps_max
        );
        ensure_omni!(
            self.memory_gap_steps_max <= 512,
            "{C}: memory_gap_steps_max ({}) must be <= 512",
            self.memory_gap_steps_max
        );
        check_unit_open_lo_f32(C, "straightness_batch_fraction", self.straightness_batch_fraction)?;
        check_unit_open_lo_f32(C, "feature_style_jitter_alpha", self.feature_style_jitter_alpha)?;
        for (name, w) in [
            ("action_prior_loss_weight", self.action_prior_loss_weight),
            ("laplacian_flow_weight", self.laplacian_flow_weight),
            ("flow_straightness_weight", self.flow_straightness_weight),
            ("perceptual_loss_weight", self.perceptual_loss_weight),
            ("det_loss_weight", self.det_loss_weight),
            ("subcell_weight", self.subcell_weight),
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
            check_nonneg_f32(C, name, w)?;
        }
        // Preserve acceptance of finite negative legacy values saved via the Rust API (e.g. -1.0
        // disabling candidate widening); CLI `--min-box-size` enforces `>= 0` separately.
        ensure_omni!(
            self.loss_cfg.tal.min_box_size.is_finite(),
            "{C}: loss_cfg.tal.min_box_size must be finite, got {}",
            self.loss_cfg.tal.min_box_size
        );
        ensure_omni!(
            self.loss_cfg.reg_max >= 2,
            "loss_cfg.reg_max must be >= 2, got {}",
            self.loss_cfg.reg_max
        );
        self.loss_cfg.validate_params().map_err(OmniError::Invalid)?;
        Ok(())
    }
}
