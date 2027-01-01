//! `.folo` metadata (`__metadata__`, docs/FORMAT.md) and model configs (docs/MODEL.md §3, §11).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::task::TaskKind;
use super::{ensure_err, parse_json, to_json};
use crate::{Error, Result};

/// `folo.format`.
pub const FORMAT_VERSION: &str = "1";

/// Keys only checkpoints (and mid-epoch step snapshots) carry. Dropped when metadata is reused for a weights file.
pub(crate) const CHECKPOINT_KEYS: [&str; 9] = [
    "folo.train",
    "folo.optim",
    "folo.sched",
    "folo.ema",
    "folo.rng",
    "folo.epoch",
    "folo.step",
    "folo.best",
    "folo.amp",
];

pub(super) fn write_optional_meta(
    m: &mut BTreeMap<String, String>,
    fused: bool,
    metrics: Option<String>,
    created: &Option<String>,
    version: &Option<String>,
) {
    for (k, v) in [
        ("folo.fused", fused.then(|| "true".into())),
        ("folo.metrics", metrics),
        ("folo.created", created.clone()),
        ("folo.version", version.clone()),
    ] {
        if let Some(v) = v {
            m.insert(k.into(), v);
        }
    }
}

pub(super) fn drop_checkpoint_keys(extra: &mut BTreeMap<String, String>) {
    extra.retain(|k, _| !CHECKPOINT_KEYS.contains(&k.as_str()));
}

pub(super) fn parse_format(extra: &mut BTreeMap<String, String>) -> Result<()> {
    let format = extra.remove("folo.format").ok_or_else(|| {
        Error::Metadata(
            "no `folo.format`: this is a plain safetensors file; load it with ModelFile::import \
             (`folo import --config <json> --classes <json>`), supplying the config and class names"
                .into(),
        )
    })?;
    ensure_err!(
        format.split('.').next() == Some(FORMAT_VERSION),
        Metadata,
        "folo.format `{format}` is not supported (this reader reads version {FORMAT_VERSION})"
    );
    Ok(())
}

pub(super) fn take_req(extra: &mut BTreeMap<String, String>, key: &str) -> Result<String> {
    extra.remove(key).ok_or_else(|| Error::Metadata(format!("missing required key `{key}`")))
}

pub(super) fn parse_kind(extra: &mut BTreeMap<String, String>) -> Result<FileKind> {
    match take_req(extra, "folo.kind")?.as_str() {
        "weights" => Ok(FileKind::Weights),
        "checkpoint" => Ok(FileKind::Checkpoint),
        k => Err(Error::Metadata(format!("unknown folo.kind `{k}`"))),
    }
}

pub(super) struct CommonOpt<M> {
    pub fused: bool,
    pub dtype: FloatDType,
    pub metrics: Option<M>,
    pub created: Option<String>,
    pub version: Option<String>,
}

pub(super) fn parse_common_opt<M: serde::de::DeserializeOwned>(
    extra: &mut BTreeMap<String, String>,
) -> Result<CommonOpt<M>> {
    let fused = match extra.remove("folo.fused").as_deref() {
        None | Some("false") => false,
        Some("true") => true,
        Some(v) => {
            return Err(Error::Metadata(format!("folo.fused must be \"true\" or \"false\", got `{v}`")));
        }
    };
    let dtype = match extra.remove("folo.dtype").as_deref() {
        None | Some("F32") => FloatDType::F32,
        Some("F16") => FloatDType::F16,
        Some(v) => return Err(Error::Metadata(format!("folo.dtype must be F32 or F16, got `{v}`"))),
    };
    let metrics = extra.remove("folo.metrics").map(|s| parse_json("folo.metrics", &s)).transpose()?;
    let (created, version) = (extra.remove("folo.created"), extra.remove("folo.version"));
    Ok(CommonOpt { fused, dtype, metrics, created, version })
}

/// `folo.kind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileKind {
    /// Inference / transfer weights: model namespace only.
    Weights,
    /// Resumable training state.
    Checkpoint,
}

impl FileKind {
    /// `"weights"` or `"checkpoint"`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Weights => "weights",
            Self::Checkpoint => "checkpoint",
        }
    }
}

/// Floating dtype of a file's parameters and buffers (`folo.dtype`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FloatDType {
    /// 32-bit (training, default).
    F32,
    /// 16-bit (exported inference files).
    F16,
}

impl FloatDType {
    /// `"F32"` or `"F16"`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
        }
    }

    /// The core dtype.
    pub fn core(self) -> folo_core::DType {
        match self {
            Self::F32 => folo_core::DType::F32,
            Self::F16 => folo_core::DType::F16,
        }
    }
}

/// `(depth, width, max_channels)` of a v1 scale (docs/MODEL.md §3).
pub fn scale_row(scale: &str) -> Option<(f64, f64, u32)> {
    Some(match scale {
        "n" => (0.50, 0.25, 1024),
        "s" => (0.50, 0.50, 1024),
        "m" => (0.50, 1.00, 512),
        "l" => (1.00, 1.00, 512),
        "x" => (1.00, 1.50, 512),
        _ => return None,
    })
}

/// Legacy FOLO v2 architecture spec (`folo2` pre-compaction layout).
pub const FOLO2_SPEC_LEGACY: u32 = 2;

/// Current compact FOLO v2 architecture spec (`folo2`, docs/MODEL.md §11).
pub const FOLO2_SPEC: u32 = 3;

/// Supported opt-in ViT + Spatial Tuning Adapter (STA) hybrid backbones for FOLO v2 (`folo.config.vit_backbone`).
pub const VALID_VIT_BACKBONES: [&str; 6] =
    ["dinov2_s", "dinov2_s_reg4", "dinov2_b", "dinov2_b_reg4", "dinov2_l_reg4", "vit_t"];

/// `(depth, width, max_channels)` of a v2 scale for `spec` (`2` legacy or `3` compact) and `wide_p5`.
///
/// `wide_p5 = true` is valid only on `spec = 3` and reallocates P5 capacity (`"n": 1024`, `"s": 1024`,
/// `"m": 896`, `"l": 512`, `"x": 768`).
pub fn scale_row_v2_spec_wide(scale: &str, spec: u32, wide_p5: bool) -> Option<(f64, f64, u32)> {
    let (w, m_legacy, m_compact, m_wide) = match scale {
        "n" => (0.25, 1024, 768, 1024),
        "s" => (0.50, 1024, 768, 1024),
        "m" => (0.75, 768, 768, 896),
        "l" => (1.00, 768, 512, 512),
        "x" => (1.25, 1024, 640, 768),
        _ => return None,
    };
    match spec {
        FOLO2_SPEC_LEGACY if !wide_p5 => Some((1.00, w, m_legacy)),
        FOLO2_SPEC => Some((1.00, w, if wide_p5 { m_wide } else { m_compact })),
        _ => None,
    }
}

/// `(depth, width, max_channels)` of a v2 scale for `spec` (`2` legacy or `3` compact).
pub fn scale_row_v2_spec(scale: &str, spec: u32) -> Option<(f64, f64, u32)> {
    scale_row_v2_spec_wide(scale, spec, false)
}

/// `(depth, width, max_channels)` of the current compact v2-Iso scale (`spec = 3`).
pub fn scale_row_v2(scale: &str) -> Option<(f64, f64, u32)> {
    scale_row_v2_spec(scale, FOLO2_SPEC)
}

fn default_bn_eps() -> f64 {
    crate::BN_EPS
}
fn default_bn_momentum() -> f64 {
    crate::BN_MOMENTUM
}

fn zero_margin(pixels: &u32) -> bool {
    *pixels == 0
}

/// The model config, `folo.config` (docs/MODEL.md §3 for `"folo"`, §11 for `"folo2"`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelConfig {
    /// `"folo"` (v1, spec 1) or `"folo2"` (v2-Iso, spec 2 or 3).
    pub family: String,
    /// Spec version (`1` for `"folo"`, `2` or `3` for `"folo2"`).
    pub spec: u32,
    /// `n s m l x`.
    pub scale: String,
    /// Depth multiplier.
    pub depth: f64,
    /// Width multiplier.
    pub width: f64,
    /// Channel cap before width multiplier.
    pub max_channels: u32,
    /// Number of classes (`len(folo.classes)`).
    pub num_classes: usize,
    /// Input channels, 3.
    pub in_channels: usize,
    /// Head strides, `[8, 16, 32]`.
    pub strides: Vec<u32>,
    /// DFL bins, 16.
    pub reg_max: u32,
    /// Pixels subtracted from each predicted side distance, at most half the finest stride.
    #[serde(default, skip_serializing_if = "zero_margin")]
    pub dfl_margin: u32,
    /// Use the Nano detector's 24 → 32 channel localization tower, preserving all 16 bins per side.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub compact_box: bool,
    /// FOLO v1 only: optional classification-branch width overriding `max(C_P3, min(num_classes, 100))`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cls_channels: Option<usize>,
    /// Head type: `"o2m"` (NMS) or `"o2o"` (dual branches, NMS-free).
    pub head: String,
    /// BatchNorm ε.
    #[serde(default = "default_bn_eps")]
    pub bn_eps: f64,
    /// BatchNorm momentum.
    #[serde(default = "default_bn_momentum")]
    pub bn_momentum: f64,
    /// FOLO v2 only: separate `iou_out` branch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub iou_head: Option<bool>,
    /// FOLO v2 only: lossless `SPD(2×2) + Conv1×1` stem.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spd_stem: Option<bool>,
    /// FOLO v2 only: high-capacity `v2-Plus` depth tier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plus: Option<bool>,
    /// FOLO v2 only: relocated `FullPAD-Lite` FiLM gates on P3/P4 head inputs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fullpad: Option<bool>,
    /// FOLO v2 only: MAL focal bias prior on `cls.out.bias`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mal_bias_prior: Option<bool>,
    /// FOLO v2 only: weight-shared Looped-FDR refinement iterations (`None` or `Some(0)` = disabled).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fdr_loops: Option<u32>,
    /// FOLO v2 only: Birkhoff doubly-stochastic cross-scale neck context mixing (`None` or `Some(false)` = disabled).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mhc_neck: Option<bool>,
    /// FOLO v2 only (spec 3): channel-width reallocation with wider P5 channels (`None` or `Some(false)` = disabled).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wide_p5: Option<bool>,
    /// FOLO v2 only: depthwise `5×5` spatial positional encoding inside `HyperContext` (`None` or `Some(false)` = disabled).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spatial_pe: Option<bool>,
    /// FOLO v2 only: P4 Area Self-Attention (`A2`) with `DWConv7×7` PE (`None` or `Some(false)` = disabled).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub area_attn: Option<bool>,
    /// FOLO v2 only: number of P5 AIFI 2-D sinusoidal-PE transformer encoder layers (`0..=4`; `None` or `Some(0)` = disabled).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aifi_layers: Option<u32>,
    /// FOLO v2 only: V1's attention stage `C2PSA` at P5 in place of `HyperContext` (`None` or `Some(false)` = disabled).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub psa_p5: Option<bool>,
    /// FOLO v2 only: V1's depthwise-separable class branch with this many channels (`None` = the dense branch).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub light_cls: Option<u32>,
    /// FOLO v2 only: this many nested `C3k` blocks (V1's stage) in place of the dense `3×3` layers of `backbone.stage4`
    /// and `backbone.stage5` (`None` = the dense layers).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deep_stages: Option<u32>,
    /// FOLO v2 only: inject `ClsBranchV2` feature context into `LoopedFdrHead` (`None` or `Some(false)` = disabled).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fdr_cls_ctx: Option<bool>,
    /// FOLO v2 only: differentiable 4-edge bilinear feature sampling inside `LoopedFdrHead` (`None` or `Some(false)` = disabled; requires `fdr_loops > 0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fdr_edge_sample: Option<bool>,
    /// FOLO v2 only (spec 3): opt-in Windowed+Global ViT + Spatial Tuning Adapter (STA) hybrid backbone
    /// (`"dinov2_s"`, `"dinov2_s_reg4"`, `"dinov2_b"`, `"dinov2_b_reg4"`, `"dinov2_l_reg4"`, or `"vit_t"`;
    /// `None` = standard CNN `BackboneV2`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vit_backbone: Option<String>,
    /// FOLO v2 only: top-K proposal count for `SparseQueryRefiner` (`None` or `Some(0)` = disabled, else `16..=512`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sparse_refine_k: Option<u32>,
    /// FOLO v2 only: geometry-biased decoder layer count for `SparseQueryRefiner` (`0..=4`; `None` or `Some(0)` = 0).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sparse_refine_layers: Option<u32>,
    /// FOLO v2 only: iterative per-layer multi-scale 9-point box re-sampling in `SparseQueryRefiner`
    /// (`None` or `Some(false)` = disabled; requires `sparse_refine_k in 16..=512` and `sparse_refine_layers >= 2`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sparse_refine_iter: Option<bool>,
}

impl ModelConfig {
    fn build(family: &str, spec: u32, scale: &str, row: (f64, f64, u32), num_classes: usize) -> Result<Self> {
        let v2 = family == "folo2";
        let c = Self {
            family: family.into(),
            spec,
            scale: scale.into(),
            depth: row.0,
            width: row.1,
            max_channels: row.2,
            num_classes,
            in_channels: 3,
            strides: vec![8, 16, 32],
            reg_max: 16,
            dfl_margin: 0,
            compact_box: false,
            cls_channels: None,
            head: "o2m".into(),
            bn_eps: crate::BN_EPS,
            bn_momentum: crate::BN_MOMENTUM,
            iou_head: v2.then_some(false),
            spd_stem: v2.then_some(true),
            plus: v2.then_some(false),
            fullpad: v2.then_some(true),
            mal_bias_prior: v2.then_some(false),
            fdr_loops: None,
            mhc_neck: None,
            wide_p5: None,
            spatial_pe: None,
            area_attn: None,
            aifi_layers: None,
            psa_p5: None,
            light_cls: None,
            deep_stages: None,
            fdr_cls_ctx: None,
            fdr_edge_sample: None,
            vit_backbone: None,
            sparse_refine_k: None,
            sparse_refine_layers: None,
            sparse_refine_iter: None,
        };
        c.validate()?;
        Ok(c)
    }

    /// The v1 config of `scale` with `num_classes` classes.
    pub fn new(scale: &str, num_classes: usize) -> Result<Self> {
        let row = scale_row(scale)
            .ok_or_else(|| Error::Metadata(format!("unknown scale `{scale}` (expected n, s, m, l or x)")))?;
        Self::build("folo", 1, scale, row, num_classes)
    }

    /// The compact v2-Iso (`folo2-<scale>`) config with `num_classes` classes.
    pub fn new_v2(scale: &str, num_classes: usize) -> Result<Self> {
        Self::new_v2_spec(scale, num_classes, FOLO2_SPEC)
    }

    /// The v2-Iso config for an explicit `spec` (`2` legacy or `3` compact).
    pub fn new_v2_spec(scale: &str, num_classes: usize, spec: u32) -> Result<Self> {
        ensure_err!(
            matches!(spec, FOLO2_SPEC_LEGACY | FOLO2_SPEC),
            Metadata,
            "spec {spec} is not supported for family `folo2` (expected {FOLO2_SPEC_LEGACY} or {FOLO2_SPEC})"
        );
        let row = scale_row_v2_spec(scale, spec)
            .ok_or_else(|| Error::Metadata(format!("unknown scale `{scale}` (expected n, s, m, l or x)")))?;
        Self::build("folo2", spec, scale, row, num_classes)
    }

    /// Whether this config describes a FOLO v2 (`folo2-*`) model.
    pub fn is_v2(&self) -> bool {
        self.family == "folo2"
    }

    /// Whether the model has the one-to-one (NMS-free) branch, `head = "o2o"`.
    pub fn has_o2o(&self) -> bool {
        self.head == "o2o"
    }

    /// Validate against docs/MODEL.md §3 (`"folo"`) or §11 (`"folo2"`).
    pub fn validate(&self) -> Result<()> {
        let mut bad = Vec::new();
        macro_rules! check {
            ($ok:expr, $($t:tt)+) => { if !$ok { bad.push(format!($($t)+)); } };
        }
        check!(self.dfl_margin <= 4, "dfl_margin must be in 0..=4, got {}", self.dfl_margin);
        check!(
            !self.compact_box || (self.family == "folo" && self.scale == "n"),
            "compact_box requires folo-n"
        );
        let row = match self.family.as_str() {
            "folo" => {
                check!(self.spec == 1, "spec {} is not supported for family `folo` (expected 1)", self.spec);
                if let Some(c) = self.cls_channels {
                    check!((1..=4096).contains(&c), "cls_channels must be in 1..=4096, got {c}");
                }
                let v2_flags = [
                    self.iou_head,
                    self.spd_stem,
                    self.plus,
                    self.fullpad,
                    self.mal_bias_prior,
                    self.mhc_neck,
                    self.wide_p5,
                    self.spatial_pe,
                    self.area_attn,
                    self.psa_p5,
                    self.fdr_cls_ctx,
                    self.fdr_edge_sample,
                    self.sparse_refine_iter,
                ];
                check!(
                    v2_flags.iter().all(Option::is_none)
                        && self.fdr_loops.is_none()
                        && self.aifi_layers.is_none()
                        && self.light_cls.is_none()
                        && self.deep_stages.is_none()
                        && self.vit_backbone.is_none()
                        && self.sparse_refine_k.is_none()
                        && self.sparse_refine_layers.is_none(),
                    "v2-only fields (iou_head, spd_stem, plus, fullpad, mal_bias_prior, fdr_loops, mhc_neck, wide_p5, spatial_pe, area_attn, aifi_layers, psa_p5, light_cls, deep_stages, fdr_cls_ctx, fdr_edge_sample, vit_backbone, sparse_refine_k, sparse_refine_layers, sparse_refine_iter) are not valid for family `folo`"
                );
                Some(scale_row(&self.scale))
            }
            "folo2" if matches!(self.spec, FOLO2_SPEC_LEGACY | FOLO2_SPEC) => {
                check!(self.cls_channels.is_none(), "cls_channels is not valid for family `folo2`");
                let wide = self.wide_p5.unwrap_or(false);
                check!(
                    self.fdr_loops.unwrap_or(0) <= 8,
                    "fdr_loops {} (requires <= 8)",
                    self.fdr_loops.unwrap_or(0)
                );
                check!(
                    !self.fdr_edge_sample.unwrap_or(false) || self.fdr_loops.unwrap_or(0) > 0,
                    "fdr_edge_sample requires fdr_loops > 0"
                );
                check!(
                    self.aifi_layers.unwrap_or(0) <= 4,
                    "aifi_layers {} (requires <= 4)",
                    self.aifi_layers.unwrap_or(0)
                );
                check!(
                    self.light_cls.is_none_or(|c| (16..=4096).contains(&c)),
                    "light_cls must be in 16..=4096, got {:?}",
                    self.light_cls
                );
                check!(
                    self.deep_stages.is_none_or(|n| (1..=4).contains(&n) && self.vit_backbone.is_none()),
                    "deep_stages must be in 1..=4 and needs the CNN backbone, got {:?}",
                    self.deep_stages
                );
                check!(
                    !self.psa_p5.unwrap_or(false)
                        || (!self.spatial_pe.unwrap_or(false) && self.vit_backbone.is_none()),
                    "psa_p5 replaces HyperContext of the CNN backbone: it excludes spatial_pe and vit_backbone"
                );
                let sr_k = self.sparse_refine_k.unwrap_or(0);
                let sr_l = self.sparse_refine_layers.unwrap_or(0);
                check!(
                    sr_k == 0 || (16..=512).contains(&sr_k),
                    "sparse_refine_k {sr_k} (requires 0 or 16..=512)"
                );
                check!(sr_l <= 4, "sparse_refine_layers {sr_l} (requires <= 4)");
                check!(
                    !(sr_k == 0 && sr_l > 0),
                    "sparse_refine_layers {sr_l} requires sparse_refine_k in 16..=512"
                );
                check!(
                    !self.sparse_refine_iter.unwrap_or(false) || (sr_k > 0 && sr_l >= 2),
                    "sparse_refine_iter requires sparse_refine_k in 16..=512 and sparse_refine_layers in 2..=4"
                );
                check!(
                    !(self.spec == FOLO2_SPEC_LEGACY && wide),
                    "wide_p5 is not supported for legacy folo2 spec {FOLO2_SPEC_LEGACY} (requires spec {FOLO2_SPEC})"
                );
                if let Some(vit) = &self.vit_backbone {
                    check!(
                        VALID_VIT_BACKBONES.contains(&vit.as_str()),
                        "unknown vit_backbone `{vit}` (expected {})",
                        VALID_VIT_BACKBONES.join(", ")
                    );
                    check!(
                        self.spec == FOLO2_SPEC,
                        "vit_backbone is not supported for legacy folo2 spec {FOLO2_SPEC_LEGACY} (requires spec {FOLO2_SPEC})"
                    );
                    check!(
                        !wide
                            && !self.spatial_pe.unwrap_or(false)
                            && !self.area_attn.unwrap_or(false)
                            && self.aifi_layers.unwrap_or(0) == 0,
                        "vit_backbone cannot be combined with CNN backbone extensions (wide_p5, spatial_pe, area_attn, aifi_layers)"
                    );
                }
                if self.spec == FOLO2_SPEC_LEGACY && wide {
                    None
                } else {
                    Some(scale_row_v2_spec_wide(&self.scale, self.spec, wide))
                }
            }
            "folo2" => {
                check!(
                    false,
                    "spec {} is not supported for family `folo2` (expected {FOLO2_SPEC_LEGACY} or {FOLO2_SPEC})",
                    self.spec
                );
                None
            }
            other => {
                check!(false, "family is `{other}`, expected `folo` or `folo2`");
                None
            }
        };
        if let Some(row) = row {
            match row {
                None => check!(false, "unknown scale `{}`", self.scale),
                Some((d, w, m)) => check!(
                    (self.depth, self.width, self.max_channels) == (d, w, m),
                    "scale `{}` requires depth {d}, width {w}, max_channels {m}; got {}, {}, {}",
                    self.scale,
                    self.depth,
                    self.width,
                    self.max_channels
                ),
            }
        }
        check!(self.num_classes > 0, "num_classes must be at least 1");
        if self.is_v2() {
            check!(self.in_channels > 0, "in_channels must be at least 1");
            check!(self.reg_max >= 2, "reg_max {} (requires >= 2)", self.reg_max);
        } else {
            check!(self.in_channels == 3, "in_channels {} (requires 3)", self.in_channels);
            check!(self.reg_max == 16, "reg_max {} (requires 16)", self.reg_max);
        }
        check!(self.strides == [8, 16, 32], "strides {:?} (requires [8, 16, 32])", self.strides);
        check!(
            matches!(self.head.as_str(), "o2m" | "o2o"),
            "unknown head `{}` (expected `o2m` or `o2o`)",
            self.head
        );
        check!(
            self.bn_eps > 0.0 && self.bn_eps.is_finite() && self.bn_momentum > 0.0 && self.bn_momentum < 1.0,
            "invalid BatchNorm eps {} / momentum {}",
            self.bn_eps,
            self.bn_momentum
        );
        ensure_err!(bad.is_empty(), Metadata, "folo.config: {}", bad.join("; "));
        Ok(())
    }
}

/// `folo.metrics`: best validation metrics.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Metrics {
    /// mAP@0.5.
    pub map50: f64,
    /// mAP@0.5:0.95.
    pub map50_95: f64,
    /// Precision at `best_f1_conf`.
    pub precision: f64,
    /// Recall at `best_f1_conf`.
    pub recall: f64,
    /// Confidence threshold at best class-mean F1 (docs/METRICS.md).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_f1_conf: Option<f64>,
}

/// Typed metadata every `.folo` file carries; unmodelled keys stay verbatim in `extra`.
#[derive(Debug, Clone, PartialEq)]
pub struct Metadata {
    /// `folo.kind`.
    pub kind: FileKind,
    /// `folo.arch` (e.g. `folo-n`).
    pub arch: String,
    /// `folo.config`, validated.
    pub config: ModelConfig,
    /// `folo.classes`: class names, index = class id.
    pub classes: Vec<String>,
    /// `folo.imgsz`.
    pub imgsz: u32,
    /// `folo.fused`.
    pub fused: bool,
    /// `folo.dtype`.
    pub dtype: FloatDType,
    /// `folo.metrics`.
    pub metrics: Option<Metrics>,
    /// `folo.created` (RFC 3339).
    pub created: Option<String>,
    /// `folo.version`.
    pub version: Option<String>,
    /// Every other key.
    pub extra: BTreeMap<String, String>,
}

impl Metadata {
    /// Optional compact JSON for a 25- or 27-feature DFL-Rank table.
    pub const RANK_TABLE: &str = "folo.rank_table";
    /// Optional compact JSON for a Box-Edges v1 table.
    pub const EDGE_TABLE: &str = "folo.edge_table";

    /// Raw DFL-Rank JSON. Only the inference consumer validates the table schema.
    pub fn rank_table_json(&self) -> Option<&str> {
        self.extra.get(Self::RANK_TABLE).map(String::as_str)
    }

    /// Raw Box-Edges JSON. Only the inference consumer validates the table schema.
    pub fn edge_table_json(&self) -> Option<&str> {
        self.extra.get(Self::EDGE_TABLE).map(String::as_str)
    }

    /// Metadata for a file of `kind` (`F32`, unfused, current crate version).
    pub fn new(kind: FileKind, config: ModelConfig, classes: Vec<String>, imgsz: u32) -> Result<Self> {
        let m = Self {
            kind,
            arch: format!("{}-{}", config.family, config.scale),
            config,
            classes,
            imgsz,
            fused: false,
            dtype: FloatDType::F32,
            metrics: None,
            created: None,
            version: Some(env!("CARGO_PKG_VERSION").to_string()),
            extra: BTreeMap::new(),
        };
        m.validate()?;
        Ok(m)
    }

    pub(crate) fn validate(&self) -> Result<()> {
        self.config.validate()?;
        ensure_err!(
            self.config.num_classes == self.classes.len(),
            Metadata,
            "folo.config.num_classes is {} but folo.classes has {} names",
            self.config.num_classes,
            self.classes.len()
        );
        ensure_err!(self.imgsz > 0, Metadata, "folo.imgsz must be positive");
        if let Some(task) = self.extra.get("folo.task") {
            let parsed = TaskKind::parse(task)?;
            ensure_err!(
                parsed.is_detect(),
                Metadata,
                "folo.task is `{task}`, not a detection model; use CustomMetadata / FoloFile instead"
            );
        }
        Ok(())
    }

    /// Parse and validate a `__metadata__` map.
    pub fn from_map(map: &BTreeMap<String, String>) -> Result<Self> {
        let mut extra = map.clone();
        parse_format(&mut extra)?;
        if let Some(raw_task) = extra.remove("folo.task") {
            let task = TaskKind::parse(&raw_task)?;
            ensure_err!(
                task.is_detect(),
                Metadata,
                "folo.task is `{task}`, not a detection model; open it with FoloFile instead of ModelFile"
            );
        }
        let kind = parse_kind(&mut extra)?;
        let arch = take_req(&mut extra, "folo.arch")?;
        let config = parse_json("folo.config", &take_req(&mut extra, "folo.config")?)?;
        let classes = parse_json("folo.classes", &take_req(&mut extra, "folo.classes")?)?;
        let imgsz = take_req(&mut extra, "folo.imgsz")?
            .parse()
            .map_err(|_| Error::Metadata("folo.imgsz is not a positive integer".into()))?;
        let CommonOpt { fused, dtype, metrics, created, version } = parse_common_opt(&mut extra)?;
        let m = Self { kind, arch, config, classes, imgsz, fused, dtype, metrics, created, version, extra };
        m.validate()?;
        Ok(m)
    }

    /// The `__metadata__` map to write.
    pub fn to_map(&self) -> BTreeMap<String, String> {
        let mut m = self.extra.clone();
        m.remove("folo.task");
        m.extend([
            ("folo.format".into(), FORMAT_VERSION.into()),
            ("folo.kind".into(), self.kind.as_str().into()),
            ("folo.arch".into(), self.arch.clone()),
            ("folo.config".into(), to_json(&self.config)),
            ("folo.classes".into(), to_json(&self.classes)),
            ("folo.imgsz".into(), self.imgsz.to_string()),
            ("folo.dtype".into(), self.dtype.as_str().into()),
        ]);
        write_optional_meta(
            &mut m,
            self.fused,
            self.metrics.as_ref().map(to_json),
            &self.created,
            &self.version,
        );
        m
    }

    /// Copy as `weights` metadata: current crate version, checkpoint-only keys dropped.
    pub fn for_weights(&self) -> Self {
        let mut m = self.clone();
        m.kind = FileKind::Weights;
        m.version = Some(env!("CARGO_PKG_VERSION").to_string());
        drop_checkpoint_keys(&mut m.extra);
        m
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_v1_v2_and_metadata_rules() {
        let rt = |cfg: &ModelConfig| {
            let s = serde_json::to_string(cfg).unwrap();
            assert_eq!(serde_json::from_str::<ModelConfig>(&s).unwrap(), *cfg);
            s
        };
        let c = ModelConfig::new("n", 80).unwrap();
        let s = rt(&c);
        for k in [
            "iou_head",
            "spd_stem",
            "fullpad",
            "wide_p5",
            "spatial_pe",
            "area_attn",
            "aifi_layers",
            "fdr_cls_ctx",
            "fdr_edge_sample",
            "vit_backbone",
            "sparse_refine_k",
            "sparse_refine_layers",
            "sparse_refine_iter",
        ] {
            assert!(!s.contains(k), "v1 json must omit `{k}`");
        }
        let mut bad = ModelConfig { head: "dual".into(), ..c.clone() };
        assert!(bad.validate().unwrap_err().to_string().contains("unknown head `dual`"));
        bad.head = "o2o".into();
        assert!(bad.validate().is_ok() && bad.has_o2o() && !c.has_o2o());
        for bad_v1 in [
            ModelConfig { width: 0.5, ..c.clone() },
            ModelConfig { iou_head: Some(true), ..c.clone() },
            ModelConfig { fdr_loops: Some(1), ..c.clone() },
            ModelConfig { mhc_neck: Some(true), ..c.clone() },
            ModelConfig { wide_p5: Some(true), ..c.clone() },
            ModelConfig { spatial_pe: Some(true), ..c.clone() },
            ModelConfig { area_attn: Some(true), ..c.clone() },
            ModelConfig { aifi_layers: Some(1), ..c.clone() },
            ModelConfig { fdr_cls_ctx: Some(true), ..c.clone() },
            ModelConfig { fdr_edge_sample: Some(true), ..c.clone() },
            ModelConfig { vit_backbone: Some("dinov2_s".into()), ..c.clone() },
            ModelConfig { sparse_refine_k: Some(300), ..c.clone() },
            ModelConfig { sparse_refine_layers: Some(2), ..c.clone() },
            ModelConfig { sparse_refine_iter: Some(true), ..c.clone() },
        ] {
            assert!(bad_v1.validate().is_err());
        }
        assert!(serde_json::from_str::<ModelConfig>(&s.replace("\"family\"", "\"x\":1,\"family\"")).is_err());
        assert!(Metadata::new(FileKind::Weights, c, vec!["a".into()], 640).is_err());

        let m = Metadata::new(
            FileKind::Weights,
            ModelConfig::new("s", 2).unwrap(),
            vec!["a".into(), "b".into()],
            320,
        )
        .unwrap();
        let mut map = m.to_map();
        map.insert("folo.future".into(), "x".into());
        let back = Metadata::from_map(&map).unwrap();
        assert_eq!(
            (back.extra.get("folo.future").map(String::as_str), back.to_map()),
            (Some("x"), map.clone())
        );
        map.insert("folo.format".into(), "2".into());
        assert!(Metadata::from_map(&map).unwrap_err().to_string().contains("not supported"));
        assert!(Metadata::from_map(&BTreeMap::new()).unwrap_err().to_string().contains("import"));

        for scale in ["n", "s", "m", "l", "x"] {
            let mut v2 = ModelConfig::new_v2(scale, 10).unwrap();
            assert!(v2.is_v2() && v2.family == "folo2" && v2.spec == FOLO2_SPEC);
            v2.head = "o2o".into();
            (v2.iou_head, v2.plus, v2.spd_stem, v2.fullpad, v2.mal_bias_prior) =
                (Some(true), Some(false), Some(true), Some(true), Some(true));
            v2.validate().unwrap();
            rt(&v2);
            let meta = Metadata::new(FileKind::Weights, v2, (0..10).map(|i| format!("c{i}")).collect(), 640)
                .unwrap();
            assert_eq!(meta.arch, format!("folo2-{scale}"));
            assert_eq!(Metadata::from_map(&meta.to_map()).unwrap(), meta);
            assert_eq!(
                ModelConfig::new_v2_spec(scale, 10, FOLO2_SPEC_LEGACY).unwrap().spec,
                FOLO2_SPEC_LEGACY
            );
        }
        for spec in [1, 4, FOLO2_SPEC_LEGACY] {
            assert!(ModelConfig { spec, ..ModelConfig::new_v2("n", 4).unwrap() }.validate().is_err());
        }
        let v2_default_json = serde_json::to_string(&ModelConfig::new_v2("n", 80).unwrap()).unwrap();
        for k in [
            "wide_p5",
            "spatial_pe",
            "area_attn",
            "aifi_layers",
            "fdr_cls_ctx",
            "fdr_edge_sample",
            "vit_backbone",
            "sparse_refine_k",
            "sparse_refine_layers",
            "sparse_refine_iter",
        ] {
            assert!(!v2_default_json.contains(k), "default v2 json must omit `{k}`");
        }
        for vit in VALID_VIT_BACKBONES {
            let v2_vit =
                ModelConfig { vit_backbone: Some(vit.into()), ..ModelConfig::new_v2("l", 80).unwrap() };
            v2_vit.validate().unwrap();
            assert!(rt(&v2_vit).contains(vit));
        }
        for bad_vit in [
            ModelConfig { vit_backbone: Some("vit_huge".into()), ..ModelConfig::new_v2("l", 4).unwrap() },
            ModelConfig {
                vit_backbone: Some("dinov2_s".into()),
                ..ModelConfig::new_v2_spec("l", 4, FOLO2_SPEC_LEGACY).unwrap()
            },
            ModelConfig {
                vit_backbone: Some("dinov2_s".into()),
                aifi_layers: Some(1),
                ..ModelConfig::new_v2("l", 4).unwrap()
            },
        ] {
            assert!(bad_vit.validate().is_err());
        }
        for (scale, wide_max) in [("n", 1024), ("s", 1024), ("m", 896), ("l", 512), ("x", 768)] {
            let v2w = ModelConfig {
                wide_p5: Some(true),
                max_channels: wide_max,
                spatial_pe: Some(true),
                area_attn: Some(true),
                aifi_layers: Some(2),
                fdr_loops: Some(1),
                fdr_cls_ctx: Some(true),
                fdr_edge_sample: Some(true),
                sparse_refine_k: Some(300),
                sparse_refine_layers: Some(2),
                sparse_refine_iter: Some(true),
                ..ModelConfig::new_v2(scale, 80).unwrap()
            };
            v2w.validate().unwrap();
            rt(&v2w);
        }
        assert!(
            ModelConfig { fdr_edge_sample: Some(true), ..ModelConfig::new_v2("n", 4).unwrap() }
                .validate()
                .is_err()
        );
        assert!(
            ModelConfig {
                fdr_loops: Some(0),
                fdr_edge_sample: Some(true),
                ..ModelConfig::new_v2("n", 4).unwrap()
            }
            .validate()
            .is_err()
        );
        assert!(
            ModelConfig { fdr_edge_sample: Some(false), ..ModelConfig::new_v2("n", 4).unwrap() }
                .validate()
                .is_ok()
        );
        assert!(
            ModelConfig { aifi_layers: Some(5), ..ModelConfig::new_v2("n", 4).unwrap() }.validate().is_err()
        );
        for bad_sr in [
            ModelConfig { sparse_refine_k: Some(15), ..ModelConfig::new_v2("n", 4).unwrap() },
            ModelConfig { sparse_refine_k: Some(513), ..ModelConfig::new_v2("n", 4).unwrap() },
            ModelConfig {
                sparse_refine_k: Some(32),
                sparse_refine_layers: Some(5),
                ..ModelConfig::new_v2("n", 4).unwrap()
            },
            ModelConfig { sparse_refine_layers: Some(1), ..ModelConfig::new_v2("n", 4).unwrap() },
            ModelConfig {
                sparse_refine_k: Some(0),
                sparse_refine_layers: Some(2),
                ..ModelConfig::new_v2("n", 4).unwrap()
            },
            ModelConfig { sparse_refine_iter: Some(true), ..ModelConfig::new_v2("n", 4).unwrap() },
            ModelConfig {
                sparse_refine_k: Some(32),
                sparse_refine_iter: Some(true),
                ..ModelConfig::new_v2("n", 4).unwrap()
            },
            ModelConfig {
                sparse_refine_k: Some(32),
                sparse_refine_layers: Some(1),
                sparse_refine_iter: Some(true),
                ..ModelConfig::new_v2("n", 4).unwrap()
            },
        ] {
            assert!(bad_sr.validate().is_err());
        }
        assert!(
            ModelConfig { sparse_refine_iter: Some(false), ..ModelConfig::new_v2("n", 4).unwrap() }
                .validate()
                .is_ok()
        );
        assert!(
            ModelConfig {
                wide_p5: Some(true),
                ..ModelConfig::new_v2_spec("n", 4, FOLO2_SPEC_LEGACY).unwrap()
            }
            .validate()
            .is_err()
        );

        let mut ckpt = Metadata::new(
            FileKind::Checkpoint,
            ModelConfig::new("n", 2).unwrap(),
            vec!["a".into(), "b".into()],
            64,
        )
        .unwrap();
        (ckpt.created, ckpt.version) = (Some("2026-11-21T00:00:00Z".into()), Some("0.0.1".into()));
        ckpt.extra.extend(CHECKPOINT_KEYS.into_iter().map(|k| (k.into(), "1".into())));
        ckpt.extra
            .extend([("folo.nonfinite_streak".into(), "2".into()), ("folo.custom".into(), "keep".into())]);
        let w = ckpt.for_weights();
        assert_eq!(
            (w.kind, w.version.as_deref(), w.created.as_deref()),
            (FileKind::Weights, Some(env!("CARGO_PKG_VERSION")), Some("2026-11-21T00:00:00Z"))
        );
        assert_eq!(
            (
                w.extra.get("folo.nonfinite_streak").map(String::as_str),
                w.extra.get("folo.custom").map(String::as_str)
            ),
            (Some("2"), Some("keep"))
        );
        assert!(CHECKPOINT_KEYS.iter().all(|k| !w.extra.contains_key(*k)));

        let mut custom = super::super::CustomMetadata::new(
            super::super::TaskKind::World,
            FileKind::Checkpoint,
            "folo-world-n",
            serde_json::json!({ "family": "folo-world", "spec": 1 }),
        )
        .unwrap();
        custom.extra.extend(CHECKPOINT_KEYS.into_iter().map(|k| (k.into(), "1".into())));
        custom.extra.insert("folo.custom".into(), "keep".into());
        let cw = custom.for_weights();
        assert_eq!(cw.extra.get("folo.custom").map(String::as_str), Some("keep"));
        assert!(CHECKPOINT_KEYS.iter().all(|k| !cw.extra.contains_key(*k)));
    }
}
