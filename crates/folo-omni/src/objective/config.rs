//! Configuration and validation for [`super::OmniObjective`].

use folo_vision::loss::{BoxLossKind, LossConfig};
use folo_vision::train::{DEFAULT_DFL_OT_WEIGHT, FOLO2_RPIOU_BOX_GAIN};
use folo_world::FlowObjectiveConfig;

use crate::error::{OmniError, Result, check_fields, check_nonneg_f32, ensure_omni};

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

folo_data::data_structs! {
    /// Hyperparameters for [`super::OmniObjective`]: Rectified Flow world dynamics, Object-Aware spatial flow weighting, multi-scale Laplacian pyramid detail loss, Straight-Flow rectification, Vision → World soft gradient scaling, detection, JEPA future feature/detection, and temporal occlusion recovery.
    #[serde(default)]
    @default OmniObjectiveConfig {
        pub t_zero_prob: f32 = 0.20 => "Probability of sampling exact `t = 0.0` so 1-step and step-0 Euler rollouts are densely supervised.",
        #[serde(alias = "logit_normal_mean")] pub logit_mean: f32 = -0.55 => "Mean `mu` of the logit-normal flow-time distribution `u ~ N(mu, sigma^2)`, `t = sigmoid(u)`.",
        #[serde(alias = "logit_normal_std")] pub logit_std: f32 = 1.0 => "Standard deviation `sigma > 0` of the logit-normal flow-time distribution.",
        pub context_noise_prob: f32 = 0.15 => "Probability of applying context noise augmentation (`tau ~ U(0, max_context_noise)`) to a sample.",
        pub max_context_noise: f32 = 0.10 => "Upper bound `tau_max` in `[0.0, 1.0]` for context noise augmentation.",
        pub cfg_drop_prob: f32 = 0.10 => "Probability of replacing the action with the CFG null token during training (`0.0` disables).",
        @def pub current_action_drop_prob: f32 => "Probability in `[0.0, 1.0]` of dropping ONLY the current/future action slot `L - 1`.",
        @def pub action_prior_loss_weight: f32 => "Weight multiplying the causal `ActionPriorHead` supervision loss (`0.0` disables).",
        pub x1_loss_weighting: bool = true => "When `true`, weight the velocity residual by `(1 - t)` so flow MSE operates in clean `x1`-space.",
        pub l1_loss_weight: f32 = 0.10 => "Weight multiplying the zero-anchored smooth Charbonnier L1 `x1`-space loss (`0.0` disables).",
        pub edge_loss_weight: f32 = 0.20 => "Weight multiplying the spatial-gradient edge-preserving `x1`-space MSE loss (`0.0` disables).",
        pub laplacian_flow_weight: f32 => "Weight multiplying the 2-octave multi-scale spectral Laplacian pyramid Charbonnier `x1`-space flow loss.",
        pub flow_straightness_weight: f32 => "Weight multiplying the two-point Straight-Flow trajectory rectification MSE loss (`0.0` disables).",
        pub straightness_batch_fraction: f32 = 0.25 => "Fraction of each training batch in `(0.0, 1.0]` supervised by two-point Straight-Flow rectification.",
        pub prior_grad_scale: f32 = 1.0 => "Straight-through soft gradient scale `alpha in [0.0, 1.0]` applied to `OmniPerceptionContext` entering dynamics.",
        pub perceptual_loss_weight: f32 => "Weight multiplying the multi-scale (`P3 + P4 + P5`) self-perceptual feature matching loss via EMA teacher.",
        pub aux_low_t_weighting: bool = true => "When `true`, weight per-sample auxiliary reward & done losses by `(1 - t)`.",
        pub reward_loss_weight: f32 = 0.12 => "Weight multiplying the auxiliary symlog reward MSE loss when reward head & targets are present.",
        pub done_loss_weight: f32 = 0.05 => "Weight multiplying the auxiliary 2-class done cross-entropy loss when done head & targets are present.",
        pub done_pos_weight: f32 = 1.0 => "Positive-class (`Terminated`) weight multiplier in the 2-class done cross-entropy loss (`> 0.0`).",
        pub shortcut_consistency_weight: f32 => "Weight multiplying the Rectified-Flow Self-Consistency / Shortcut distillation velocity MSE loss.",
        pub shortcut_dt: f32 = 0.25 => "Half-step size `dt` in `(0.0, 0.5]` used by the two-step detached shortcut teacher integration.",
        #[serde(alias = "shortcut_fraction")] pub shortcut_batch_fraction: f32 = 0.25 => "Fraction of each training batch in `(0.0, 1.0]` supervised by shortcut consistency loss.",
        pub det_loss_weight: f32 = 0.12 => "Weight applied to the current-frame object detection loss in `Joint` mode (`>= 0.0`).",
        pub subcell_weight: f32 => "Current-image location loss for classes whose boxes all fit inside one P3 cell (`0.0` disables).",
        pub iou_loss_weight: f32 = 0.25 => "Weight applied to the separate geometric IoU quality head loss when `model.config().iou_head` is true.",
        pub obj_flow_weight: f32 = 2.0 => "Spatial importance boost `lambda_obj >= 0.0` on object pixels in Object-Aware Rectified Flow.",
        pub obj_mask_feather_px: f32 = 2.0 => "Smooth feathering radius in pixels passed to `render_object_mask`.",
        pub motion_flow_weight: f32 => "Additive spatial importance boost `lambda_motion >= 0.0` on per-pixel frame-to-frame motion salience.",
        pub future_feat_weight: f32 = 0.05 => "Weight multiplying the calibrated JEPA future feature pyramid Smooth-L1 loss.",
        pub jepa_cosine_weight: f32 => "Additive weight multiplying the epsilon-normalized channel cosine direction distance inside JEPA `future_feat` loss.",
        pub jepa_use_ema_target: bool => "When `true` and an EMA `teacher` is provided, compute JEPA future feature targets from `teacher.encoder + teacher.neck`.",
        pub future_det_weight: f32 = 0.03 => "Weight multiplying the calibrated direct future detection loss on `decode_future_head`.",
        pub temporal_corrupt_prob: f32 = 0.50 => "Probability in `[0.0, 1.0]` of corrupting target frames `x1` during `TemporalOcclusionTraining`.",
        pub context_corrupt_prob: f32 => "Probability in `[0.0, 1.0]` of also corrupting `c_last` on corrupted samples during `TemporalOcclusionTraining`.",
        pub small_entity_knockout_prob: f32 => "Probability in `[0.0, 1.0]` on corrupted boxed frames of localized 100%-coverage small/minority entity knockout.",
        pub temporal_det_weight: f32 = 0.05 => "Weight multiplying the temporal occlusion/recovery detection loss through `PredictiveFusionGate`.",
        pub sustained_occlusion_prob: f32 => "Probability in `[0.0, 1.0]` during BPTT (`bptt_steps >= 2`) of consistent multi-frame entity occlusion spans.",
        pub memory_gap_steps_min: usize => "Minimum detached O(1)-VRAM `SpatialMemoryCell` gap-carry steps during BPTT (`0` disables).",
        pub memory_gap_steps_max: usize => "Maximum detached O(1)-VRAM `SpatialMemoryCell` gap-carry steps during BPTT (`0` disables).",
        pub temporal_prior_grad: bool => "When `true`, removes `no_grad()` on the causal `t = 0, z0 = 0` temporal prior pass in `TemporalOcclusionTraining`.",
        pub feature_style_jitter_prob: f32 => "Probability in `[0.0, 1.0]` of training-time MixStyle channel-statistic jitter on neck features.",
        pub feature_style_jitter_alpha: f32 = 0.3 => "MixStyle interpolation strength `alpha` in `(0.0, 1.0]` (default `0.3`).",
        pub loss_cfg: LossConfig = default_omni_loss_cfg() => "Detection loss configuration (TAL/MAL, BCE/VFL/QFL, CIoU/R-PIoU, DFL).",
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
        check_fields!(
            self, C,
            prob: [
                current_action_drop_prob, temporal_corrupt_prob, context_corrupt_prob,
                small_entity_knockout_prob, sustained_occlusion_prob, prior_grad_scale,
                feature_style_jitter_prob,
            ],
        );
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
        check_fields!(
            self, C,
            unit_open_lo: [straightness_batch_fraction, feature_style_jitter_alpha],
            nonneg: [
                action_prior_loss_weight, laplacian_flow_weight, flow_straightness_weight,
                perceptual_loss_weight, det_loss_weight, subcell_weight, iou_loss_weight,
                obj_flow_weight, obj_mask_feather_px, motion_flow_weight, future_feat_weight,
                jepa_cosine_weight, future_det_weight, temporal_det_weight,
            ],
        );
        for (name, w) in [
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
