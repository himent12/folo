//! Configuration and `ceil16`-aligned channel scaling for the FOLO v2 detector family (`folo2-n/s/m/l/x`).

use folo_nn::io::{FOLO2_SPEC, FOLO2_SPEC_LEGACY, VALID_VIT_BACKBONES};
use folo_nn::{BN_EPS, BN_MOMENTUM, Error, Result};
use serde::{Deserialize, Serialize};

use crate::model::HeadMode;

/// Focal classification bias prior `ln(0.01 / 0.99) = -4.59512`, coupled strictly to MAL-trained runs.
pub const MAL_CLS_BIAS_PRIOR: f32 = -4.595_12;

fn default_true() -> bool {
    true
}

fn default_v2_spec() -> u32 {
    FOLO2_SPEC
}

fn is_zero_usize(v: &usize) -> bool {
    *v == 0
}

/// Configuration of a [`super::FoloV2Model`].
///
/// Defaults build the locked compact `FOLO v2-Iso` architecture:
/// - `ceil16`-aligned widths across every scale (`n`, `s`, `m`, `l`, `x`),
/// - shared `c_box = 32, c_cls = 64` across `n` and `s` for zero-adapter Box + Cls CrossKD,
/// - lossless `SPD-P2→P3` cross-scale neck injection (keeping 8,400 anchors at 640×640),
/// - `HyperContext` (`HyperACE-Lite`) at P5 + relocated `FullPAD-Lite` FiLM on `f32` head inputs only,
/// - uniform `FoloBlock` (`WS-QARepConv3x3`) across stages 2–5 and neck, with `LazyAlignHead`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FoloV2Config {
    /// Scale name: `"n"`, `"s"`, `"m"`, `"l"`, or `"x"`.
    pub scale: String,
    /// Architecture spec (`3` = current compact layout, `2` = legacy pre-compaction layout for loading existing
    /// `.folo` checkpoints/weights).
    #[serde(default = "default_v2_spec")]
    pub spec: u32,
    /// Number of detection classes.
    pub num_classes: usize,
    /// Input image channels (default `3`).
    pub in_channels: usize,
    /// DFL bins per box side (default `16`, giving `4 * reg_max = 64` box channels).
    pub reg_max: usize,
    /// Pixels subtracted from each predicted side distance (0 through 4).
    #[serde(default)]
    pub dfl_margin: u32,
    /// Detection head strides (default `[8, 16, 32]`).
    pub strides: [u32; 3],
    /// Detection head mode (`O2m` or dual `O2m + O2o` with `PeakSuppress`).
    pub head: HeadMode,
    /// Enable the opt-in separate `iou_out: Conv1×1(c_box → 1)` localization-quality head branch.
    /// Keeps `box.out` strictly `4 * reg_max = 64` channels (`% 16 == 0`).
    #[serde(default)]
    pub iou_head: bool,
    /// Use lossless `SPD(2×2) + Conv1×1(4·in_channels → c0)` stem (`true`) or standard `Conv3×3 s=2`
    /// stem (`false`, pairing with CPU `u8-stem`).
    #[serde(default = "default_true")]
    pub spd_stem: bool,
    /// High-capacity `v2-Plus` tier (`+1` `WS-QARepConv3x3` in `stage3/4`, `stage5`, `neck.out3`, and
    /// `neck.out5` on spec 3; `stage3/4/5` and `neck.out3` on legacy spec 2).
    #[serde(default)]
    pub plus: bool,
    /// Enable relocated `FullPAD-Lite` global-context FiLM gates on `P3` and `P4` head inputs only
    /// (applied after `neck.down3`/`neck.down4` taps so the neck stays contiguous int8).
    #[serde(default = "default_true")]
    pub fullpad: bool,
    /// Initialise `cls.out.bias` to [`MAL_CLS_BIAS_PRIOR`] (`-4.595`, `p0 = 0.01`, for MAL runs) instead
    /// of FOLO v1's per-level `cls_bias_prior` (for plain-BCE runs).
    #[serde(default)]
    pub mal_bias_prior: bool,
    /// Number of weight-shared Looped Fine-Grained Distribution Refinement iterations (`0` = disabled,
    /// bit-exact legacy v2; omitted on serde when `0`).
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub fdr_loops: usize,
    /// Enable Birkhoff doubly-stochastic multi-scale neck context mixing (`false` = disabled, exact legacy v2;
    /// omitted on serde when `false`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub mhc_neck: bool,
    /// Spec 3 channel-width reallocation with wider P5 channels (`n/s: max_channels=1024, stage5_m=1`,
    /// `m: 896 / stage5_m=2`, `l: 512 / stage5_m=3`, `x: 768 / stage5_m=3`; omitted on serde when `false`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub wide_p5: bool,
    /// Add fused-friendly depthwise `5×5` spatial positional encoding on `V` inside `HyperContext`
    /// (`false` = disabled; omitted on serde when `false`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub spatial_pe: bool,
    /// Add YOLO12-style P4 Area Self-Attention (`A2`) with `DWConv7×7` PE after `backbone.stage4`
    /// (`false` = disabled; omitted on serde when `false`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub area_attn: bool,
    /// Number of RT-DETR / D-FINE style P5 AIFI 2-D sinusoidal-PE transformer encoder layers after
    /// `backbone.hyper` (`0..=4`; `0` = disabled; omitted on serde when `0`).
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub aifi_layers: usize,
    /// V1's attention stage `C2PSA` at P5 in place of `HyperContext` (`false` = disabled; omitted on serde when `false`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub psa_p5: bool,
    /// Width of V1's depthwise-separable class branch, used in place of the dense branch (`0` = the dense branch;
    /// omitted on serde when `0`).
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub light_cls: usize,
    /// Nested `C3k` blocks (V1's stage) in place of the dense `3×3` layers of `backbone.stage4` and `backbone.stage5`
    /// (`0` = the dense layers; omitted on serde when `0`).
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub deep_stages: usize,
    /// Inject zero-initialized `ClsBranchV2` feature context (`Conv1×1(c_cls → c_box, bias=false)`) into
    /// `LoopedFdrHead::step_hidden` when `fdr_loops > 0` (`false` = disabled; omitted on serde when `false`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub fdr_cls_ctx: bool,
    /// Enable differentiable 4-edge bilinear feature sampling inside `LoopedFdrHead` (requires `fdr_loops > 0`;
    /// `false` = disabled; omitted on serde when `false`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub fdr_edge_sample: bool,
    /// Opt-in Windowed+Global ViT + Spatial Tuning Adapter (STA) hybrid backbone (`"dinov2_s"`,
    /// `"dinov2_s_reg4"`, `"dinov2_b"`, `"dinov2_b_reg4"`, `"dinov2_l_reg4"`, or `"vit_t"`;
    /// `None` = standard CNN `BackboneV2`, omitted on serde).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vit_backbone: Option<String>,
    /// Top-K candidate count for the opt-in `SparseQueryRefiner` (`0` = disabled, valid `0` or `16..=512`;
    /// omitted on serde when `0`).
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub sparse_refine_k: usize,
    /// Number of geometry-biased self-attention + FFN decoder layers in `SparseQueryRefiner` (`0..=4`;
    /// omitted on serde when `0`).
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub sparse_refine_layers: usize,
    /// Opt-in iterative per-layer multi-scale box re-sampling inside `SparseQueryRefiner` (requires
    /// `sparse_refine_k > 0` and `sparse_refine_layers >= 2`; `false` = disabled, omitted on serde).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub sparse_refine_iter: bool,
    /// BatchNorm epsilon (default `1e-3`).
    pub bn_eps: f64,
    /// BatchNorm momentum (default `0.03`).
    pub bn_momentum: f64,
}

macro_rules! v2_builders {
    ($($(#[$meta:meta])* pub fn $name:ident($field:ident: $ty:ty);)*) => {
        $($(#[$meta])* pub fn $name(mut self, $field: $ty) -> Self { self.$field = $field; self })*
    };
}

impl FoloV2Config {
    /// Build a default `FOLO v2-Iso` config for `scale` (`"n" | "s" | "m" | "l" | "x"`) and `num_classes`.
    pub fn new(scale: &str, num_classes: usize) -> Result<Self> {
        let cfg = FoloV2Config {
            scale: scale.to_ascii_lowercase(),
            spec: FOLO2_SPEC,
            num_classes,
            in_channels: 3,
            reg_max: 16,
            dfl_margin: 0,
            strides: [8, 16, 32],
            head: HeadMode::O2m,
            iou_head: false,
            spd_stem: true,
            plus: false,
            fullpad: true,
            mal_bias_prior: false,
            fdr_loops: 0,
            mhc_neck: false,
            wide_p5: false,
            spatial_pe: false,
            area_attn: false,
            aifi_layers: 0,
            psa_p5: false,
            light_cls: 0,
            deep_stages: 0,
            fdr_cls_ctx: false,
            fdr_edge_sample: false,
            vit_backbone: None,
            sparse_refine_k: 0,
            sparse_refine_layers: 0,
            sparse_refine_iter: false,
            bn_eps: BN_EPS,
            bn_momentum: BN_MOMENTUM,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Whether this config selects the legacy pre-compaction `spec: 2` layout.
    pub fn is_legacy_spec(&self) -> bool {
        self.spec == FOLO2_SPEC_LEGACY
    }

    v2_builders! {
        /// Select an explicit architecture spec (`2` = legacy pre-compaction layout, `3` = current compact layout).
        pub fn with_spec(spec: u32);
        /// Enable or disable the one-to-one (`PeakSuppress`) head branch.
        pub fn with_head(head: HeadMode);
        /// Enable or disable the separate `iou_out: Conv1×1(c_box → 1)` branch.
        pub fn with_iou_head(iou_head: bool);
        /// Select `SPD-Stem` (`true`) or standard `Conv3×3 s=2` stem (`false`).
        pub fn with_spd_stem(spd_stem: bool);
        /// Select `v2-Plus` (`true`) or `v2-Iso` (`false`).
        pub fn with_plus(plus: bool);
        /// Enable or disable relocated `FullPAD-Lite` FiLM gates on `P3`/`P4` head inputs.
        pub fn with_fullpad(fullpad: bool);
        /// Use MAL focal bias prior (`-4.595`) instead of the plain-BCE prior.
        pub fn with_mal_bias_prior(mal_bias_prior: bool);
        /// Set the number of weight-shared Looped-FDR refinement iterations (`0` disables).
        pub fn with_fdr_loops(fdr_loops: usize);
        /// Enable or disable Birkhoff doubly-stochastic multi-scale neck context mixing.
        pub fn with_mhc_neck(mhc_neck: bool);
        /// Enable or disable spec-3 wide-P5 channel-width reallocation.
        pub fn with_wide_p5(wide_p5: bool);
        /// Enable or disable depthwise `5×5` spatial positional encoding inside `HyperContext`.
        pub fn with_spatial_pe(spatial_pe: bool);
        /// Enable or disable P4 Area Self-Attention (`A2`) after `backbone.stage4`.
        pub fn with_area_attn(area_attn: bool);
        /// Set the number of P5 AIFI 2-D sinusoidal-PE transformer encoder layers (`0..=4`).
        pub fn with_aifi_layers(aifi_layers: usize);
        /// Use V1's attention stage `C2PSA` at P5 (`true`) or `HyperContext` (`false`).
        pub fn with_psa_p5(psa_p5: bool);
        /// Set the width of V1's depthwise-separable class branch (`0` = the dense branch).
        pub fn with_light_cls(light_cls: usize);
        /// Put this many nested `C3k` blocks into stages 4 and 5 (`0` = the dense `3×3` layers).
        pub fn with_deep_stages(deep_stages: usize);
        /// Enable or disable classification-context injection into `LoopedFdrHead`.
        pub fn with_fdr_cls_ctx(fdr_cls_ctx: bool);
        /// Enable or disable differentiable 4-edge bilinear feature sampling inside `LoopedFdrHead`.
        pub fn with_fdr_edge_sample(fdr_edge_sample: bool);
        /// Select an opt-in ViT + STA hybrid backbone (`Some("dinov2_s" | "dinov2_s_reg4" | "dinov2_b" | "dinov2_b_reg4" | "dinov2_l_reg4" | "vit_t")`, or `None` for CNN).
        pub fn with_vit_backbone(vit_backbone: Option<String>);
        /// Set the top-K candidate count for `SparseQueryRefiner` (`0` disables, else `16..=512`).
        pub fn with_sparse_refine_k(sparse_refine_k: usize);
        /// Set the geometry-biased decoder layer count for `SparseQueryRefiner` (`0..=4`).
        pub fn with_sparse_refine_layers(sparse_refine_layers: usize);
        /// Enable or disable iterative per-layer multi-scale box re-sampling in `SparseQueryRefiner`.
        pub fn with_sparse_refine_iter(sparse_refine_iter: bool);
    }

    /// Whether the config builds the dual `o2m + o2o` head.
    pub fn has_o2o(&self) -> bool {
        self.head == HeadMode::O2o
    }

    /// Convert this v2 config into a serialisable `.folo` [`folo_nn::io::ModelConfig`] (`family: "folo2"`,
    /// `spec: self.spec`).
    pub fn to_model_config(&self) -> Result<folo_nn::io::ModelConfig> {
        self.validate()?;
        let mut mc = folo_nn::io::ModelConfig::new_v2_spec(&self.scale, self.num_classes, self.spec)?;
        mc.in_channels = self.in_channels;
        mc.strides = self.strides.to_vec();
        mc.reg_max = self.reg_max as u32;
        mc.dfl_margin = self.dfl_margin;
        mc.head = self.head.as_str().into();
        mc.bn_eps = self.bn_eps;
        mc.bn_momentum = self.bn_momentum;
        mc.iou_head = Some(self.iou_head);
        mc.spd_stem = Some(self.spd_stem);
        mc.plus = Some(self.plus);
        mc.fullpad = Some(self.fullpad);
        mc.mal_bias_prior = Some(self.mal_bias_prior);
        mc.fdr_loops = (self.fdr_loops > 0).then_some(self.fdr_loops as u32);
        mc.mhc_neck = self.mhc_neck.then_some(true);
        if self.wide_p5 {
            mc.wide_p5 = Some(true);
            if let Some((_, _, m)) = folo_nn::io::scale_row_v2_spec_wide(&self.scale, self.spec, true) {
                mc.max_channels = m;
            }
        }
        mc.spatial_pe = self.spatial_pe.then_some(true);
        mc.area_attn = self.area_attn.then_some(true);
        mc.aifi_layers = (self.aifi_layers > 0).then_some(self.aifi_layers as u32);
        mc.psa_p5 = self.psa_p5.then_some(true);
        mc.light_cls = (self.light_cls > 0).then_some(self.light_cls as u32);
        mc.deep_stages = (self.deep_stages > 0).then_some(self.deep_stages as u32);
        mc.fdr_cls_ctx = self.fdr_cls_ctx.then_some(true);
        mc.fdr_edge_sample = self.fdr_edge_sample.then_some(true);
        mc.vit_backbone = self.vit_backbone.clone();
        mc.sparse_refine_k = (self.sparse_refine_k > 0).then_some(self.sparse_refine_k as u32);
        mc.sparse_refine_layers = (self.sparse_refine_layers > 0).then_some(self.sparse_refine_layers as u32);
        mc.sparse_refine_iter = self.sparse_refine_iter.then_some(true);
        mc.validate()?;
        Ok(mc)
    }

    /// Recover a [`FoloV2Config`] from a `.folo` [`folo_nn::io::ModelConfig`] (`family: "folo2"`).
    pub fn from_model_config(mc: &folo_nn::io::ModelConfig) -> Result<Self> {
        mc.validate()?;
        if !mc.is_v2() {
            return Err(Error::Metadata(format!("expected folo2 model config, got family `{}`", mc.family)));
        }
        let head = match mc.head.as_str() {
            "o2m" => HeadMode::O2m,
            "o2o" => HeadMode::O2o,
            other => return Err(Error::Metadata(format!("unknown head `{other}`"))),
        };
        let strides: [u32; 3] = mc
            .strides
            .as_slice()
            .try_into()
            .map_err(|_| Error::Metadata(format!("expected 3 strides, got {:?}", mc.strides)))?;
        let cfg = FoloV2Config {
            scale: mc.scale.clone(),
            spec: mc.spec,
            num_classes: mc.num_classes,
            in_channels: mc.in_channels,
            reg_max: mc.reg_max as usize,
            dfl_margin: mc.dfl_margin,
            strides,
            head,
            iou_head: mc.iou_head.unwrap_or(false),
            spd_stem: mc.spd_stem.unwrap_or(true),
            plus: mc.plus.unwrap_or(false),
            fullpad: mc.fullpad.unwrap_or(true),
            mal_bias_prior: mc.mal_bias_prior.unwrap_or(false),
            fdr_loops: mc.fdr_loops.unwrap_or(0) as usize,
            mhc_neck: mc.mhc_neck.unwrap_or(false),
            wide_p5: mc.wide_p5.unwrap_or(false),
            spatial_pe: mc.spatial_pe.unwrap_or(false),
            area_attn: mc.area_attn.unwrap_or(false),
            aifi_layers: mc.aifi_layers.unwrap_or(0) as usize,
            psa_p5: mc.psa_p5.unwrap_or(false),
            light_cls: mc.light_cls.unwrap_or(0) as usize,
            deep_stages: mc.deep_stages.unwrap_or(0) as usize,
            fdr_cls_ctx: mc.fdr_cls_ctx.unwrap_or(false),
            fdr_edge_sample: mc.fdr_edge_sample.unwrap_or(false),
            vit_backbone: mc.vit_backbone.clone(),
            sparse_refine_k: mc.sparse_refine_k.unwrap_or(0) as usize,
            sparse_refine_layers: mc.sparse_refine_layers.unwrap_or(0) as usize,
            sparse_refine_iter: mc.sparse_refine_iter.unwrap_or(false),
            bn_eps: mc.bn_eps,
            bn_momentum: mc.bn_momentum,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validate all fields before constructing a model.
    pub fn validate(&self) -> Result<()> {
        macro_rules! check {
            ($cond:expr, $($msg:tt)+) => {
                if !($cond) {
                    return Err(Error::Invalid(format!("FoloV2Config: {}", format_args!($($msg)+))));
                }
            };
        }
        check!(
            matches!(self.scale.as_str(), "n" | "s" | "m" | "l" | "x"),
            "unknown scale `{}` (expected n, s, m, l or x)",
            self.scale
        );
        check!(
            matches!(self.spec, FOLO2_SPEC_LEGACY | FOLO2_SPEC),
            "unsupported spec {} (expected {FOLO2_SPEC_LEGACY} or {FOLO2_SPEC})",
            self.spec
        );
        check!(self.num_classes > 0, "num_classes must be positive");
        check!(self.in_channels > 0, "in_channels must be positive");
        check!(self.reg_max >= 2, "reg_max must be at least 2, got {}", self.reg_max);
        check!(self.dfl_margin <= 4, "dfl_margin must be in 0..=4, got {}", self.dfl_margin);
        check!(self.fdr_loops <= 8, "fdr_loops must be in 0..=8, got {}", self.fdr_loops);
        check!(!self.fdr_edge_sample || self.fdr_loops > 0, "fdr_edge_sample requires fdr_loops > 0");
        check!(self.aifi_layers <= 4, "aifi_layers must be in 0..=4, got {}", self.aifi_layers);
        check!(
            self.light_cls == 0 || (16..=4096).contains(&self.light_cls),
            "light_cls must be 0 or in 16..=4096, got {}",
            self.light_cls
        );
        check!(
            self.deep_stages <= 4 && (self.deep_stages == 0 || self.vit_backbone.is_none()),
            "deep_stages must be in 0..=4 and needs the CNN backbone, got {}",
            self.deep_stages
        );
        check!(
            !self.psa_p5 || (!self.spatial_pe && self.vit_backbone.is_none()),
            "psa_p5 replaces HyperContext of the CNN backbone: it excludes spatial_pe and vit_backbone"
        );
        check!(
            self.sparse_refine_k == 0 || (16..=512).contains(&self.sparse_refine_k),
            "sparse_refine_k must be 0 or in 16..=512, got {}",
            self.sparse_refine_k
        );
        check!(
            self.sparse_refine_layers <= 4,
            "sparse_refine_layers must be in 0..=4, got {}",
            self.sparse_refine_layers
        );
        check!(
            !(self.sparse_refine_k == 0 && self.sparse_refine_layers > 0),
            "sparse_refine_layers ({}) requires sparse_refine_k in 16..=512",
            self.sparse_refine_layers
        );
        check!(
            !self.sparse_refine_iter || (self.sparse_refine_k > 0 && self.sparse_refine_layers >= 2),
            "sparse_refine_iter requires sparse_refine_k in 16..=512 and sparse_refine_layers >= 2 (got k={}, layers={})",
            self.sparse_refine_k,
            self.sparse_refine_layers
        );
        check!(
            !(self.is_legacy_spec() && self.wide_p5),
            "wide_p5 requires spec {FOLO2_SPEC} (not supported on legacy spec {FOLO2_SPEC_LEGACY})"
        );
        if let Some(vit) = &self.vit_backbone {
            check!(
                VALID_VIT_BACKBONES.contains(&vit.as_str()),
                "unknown vit_backbone `{vit}` (expected {})",
                VALID_VIT_BACKBONES.join(", ")
            );
            check!(
                !self.is_legacy_spec(),
                "vit_backbone requires spec {FOLO2_SPEC} (not supported on legacy spec {FOLO2_SPEC_LEGACY})"
            );
            check!(
                !self.wide_p5 && !self.spatial_pe && !self.area_attn && self.aifi_layers == 0,
                "vit_backbone cannot be combined with CNN backbone extensions (wide_p5, spatial_pe, area_attn, aifi_layers)"
            );
        }
        check!(
            self.bn_eps.is_finite() && self.bn_eps > 0.0,
            "bn_eps must be finite and > 0, got {}",
            self.bn_eps
        );
        check!(
            self.bn_momentum.is_finite() && (0.0..=1.0).contains(&self.bn_momentum),
            "bn_momentum must be finite and in [0, 1], got {}",
            self.bn_momentum
        );
        check!(self.strides == [8, 16, 32], "unsupported strides {:?} (expected [8, 16, 32])", self.strides);
        Ok(())
    }
}

/// Resolved `ceil16`-aligned widths and depths for a [`FoloV2Config`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScalingV2 {
    /// Width multiplier.
    pub width: f64,
    /// Pre-multiplier channel cap.
    pub max_channels: usize,
    /// Number of `WS-QARepConv3x3` layers in `backbone.stage2` (P2/4).
    pub stage2_m: usize,
    /// Number of `WS-QARepConv3x3` layers in `backbone.stage3/4`.
    pub bb_m: usize,
    /// Number of `WS-QARepConv3x3` layers in `backbone.stage5` (enables multi-tap ELAN at P5 when `>= 3`).
    pub stage5_m: usize,
    /// Number of `WS-QARepConv3x3` layers in `neck.td4` and `neck.out4`.
    pub neck_m: usize,
    /// Number of `WS-QARepConv3x3` layers in `neck.out3`.
    pub out3_m: usize,
    /// Number of `WS-QARepConv3x3` layers in `neck.out5`.
    pub out5_m: usize,
    /// Hyperedges `M` in `HyperContext` at P5.
    pub hyper_edges: usize,
    /// Box branch hidden width (`% 16 == 0`; locked to `32` on both `n` and `s`).
    pub c_box: usize,
    /// Class branch hidden width (`% 16 == 0`; locked to `64` on both `n` and `s`).
    pub c_cls: usize,
}

impl ScalingV2 {
    /// Resolve scale parameters for a validated [`FoloV2Config`].
    pub fn of(cfg: &FoloV2Config) -> Self {
        let legacy = cfg.is_legacy_spec();
        let (
            width,
            mut max_channels,
            stage2_m,
            bb_m,
            mut stage5_m,
            mut neck_m,
            mut out3_m,
            mut out5_m,
            hyper_edges,
            c_box,
            c_cls,
        ) = match (legacy, cfg.scale.as_str()) {
            (true, "n") => (0.25, 1024, 1, 2, 2, 1, 1, 2, 16, 48, 64),
            (true, "s") => (0.50, 1024, 1, 2, 2, 1, 1, 2, 32, 48, 64),
            (true, "m") => (0.75, 768, 2, 3, 3, 2, 2, 3, 32, 64, 128),
            (true, "l") => (1.00, 768, 2, 4, 4, 2, 2, 3, 48, 64, 160),
            (true, "x") => (1.25, 1024, 2, 4, 4, 2, 2, 4, 64, 80, 192),
            (false, "n") => (0.25, 768, 1, 2, 3, 1, 1, 1, 16, 32, 64),
            (false, "s") => (0.50, 768, 1, 2, 3, 1, 1, 1, 32, 32, 64),
            (false, "m") => (0.75, 768, 2, 3, 3, 2, 2, 2, 32, 48, 96),
            (false, "l") => (1.00, 512, 2, 4, 4, 2, 2, 2, 48, 64, 128),
            (false, "x") => (1.25, 640, 2, 4, 4, 2, 2, 3, 64, 64, 160),
            (_, other) => panic!("FoloV2Config::validate must be called first (got `{other}`)"),
        };
        if !legacy && cfg.wide_p5 {
            (max_channels, stage5_m) = match cfg.scale.as_str() {
                "n" => (1024, 1),
                "s" => (1024, 1),
                "m" => (896, 2),
                "l" => (512, 3),
                "x" => (768, 3),
                _ => unreachable!("validated above"),
            };
        }
        if cfg.vit_backbone.is_some() {
            // ViT-STA holds the backbone capacity in its 12 Transformer layers; cap large-scale neck width
            // to match the ViT embedding dimension (e.g. 384 for DINOv2-S on `folo2-l`) and keep neck depth
            // compact (`m = 1` + `plus`), keeping `folo2-l + dinov2_s` ~29M and `folo2-s + vit_t` ~9.1M.
            (max_channels, neck_m, out3_m, out5_m) = match cfg.scale.as_str() {
                "n" => (768, 1, 1, 1),
                "s" => (768, 1, 1, 1),
                "m" => (512, 1, 1, 1),
                "l" => (384, 1, 1, 1),
                "x" => (384, 1, 1, 1),
                _ => unreachable!("validated above"),
            };
        }
        let plus = usize::from(cfg.plus);
        ScalingV2 {
            width,
            max_channels,
            stage2_m,
            bb_m: bb_m + plus,
            stage5_m: stage5_m + plus,
            neck_m,
            out3_m: out3_m + plus,
            out5_m: out5_m + if legacy { 0 } else { plus },
            hyper_edges,
            c_box,
            c_cls: if cfg.light_cls > 0 { cfg.light_cls } else { c_cls },
        }
    }

    /// `ceil16(min(base, max_channels) * width)` — strictly 16-channel aligned for `16×16×16` tensor cores.
    pub fn ch(&self, base: usize) -> usize {
        ((base.min(self.max_channels) as f64 * self.width / 16.0).ceil() as usize).max(1) * 16
    }
}
