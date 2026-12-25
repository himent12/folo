//! Centralized checkpoint-aware inference preset resolution.
//!
//! Resolves `fast`, `balanced`, and `accurate` presets (or raw legacy settings when `preset` is `None`)
//! against a checkpoint's capabilities, task defaults (`predict` vs `val`), multi-view context, and
//! explicit caller overrides.

use std::sync::Arc;

use folo_api::{EffectiveInference, InferencePreset, InferenceTask};
use folo_nn::io::{Metadata, ModelFile};

use crate::edges::LoadedEdgeTable;
use crate::error::{Error, Result};
use crate::fusion::{BoxFusion, FUSION_IOU, LoadedRankTable, ScoreRule};
use crate::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use crate::model::{Detector, HeadMode};
use crate::nms::{NmsConfig, NmsKind};
use crate::predict::{PredictConfig, validate_nms_rules};
use crate::val::ValConfig;

use super::coco::{file_has_coco_fit, is_coco_classes, metadata_coco_fit};

/// Standard NMS IoU threshold used by `fast` and legacy plain post-processing (`docs/BENCHMARKS.md`).
pub const FAST_IOU: f32 = 0.70;
/// NMS IoU threshold paired with SEBF + DFL-Loop / DFL-Rank (`docs/BENCHMARKS.md`, `docs/notes/rank-decoder.md`).
pub const RANK_IOU: f32 = 0.78;
/// Default prediction confidence threshold (`MODEL.md` §9.3).
pub const PREDICT_CONF: f32 = 0.25;
/// Default validation confidence threshold (`MODEL.md` §8.7).
pub const VAL_CONF: f32 = 0.001;
/// Default maximum detections per image.
pub const DEFAULT_MAX_DET: usize = 300;
/// Canonical COCO DFL bin count and pyramid strides expected by frozen COCO-fitted post-processing.
const COCO_REG_MAX: usize = 16;
const COCO_STRIDES: [u32; 3] = [8, 16, 32];

/// Checkpoint capability tier that guides checkpoint-aware preset selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CheckpointTier {
    /// Standard 3-channel `o2m` DFL checkpoint (`reg_max = 16`, strides `[8, 16, 32]`, no `iou_head`)
    /// with the 80 canonical COCO classes (e.g. `models-v2` `folo-n` and `folo-s`).
    CocoO2m,
    /// `o2m` DFL checkpoint (`reg_max >= 2`, no `iou_head`) with custom/non-COCO classes or non-standard geometry.
    CustomO2m,
    /// FOLO v2 `o2m` checkpoint with its own `iou_head` localization-quality branch.
    IouHeadO2m,
    /// One-to-one (`o2o`) NMS-free evaluation head.
    O2o,
    /// Non-standard `o2m` checkpoint without usable DFL bins (`reg_max < 2`).
    NonStandard,
}

impl CheckpointTier {
    /// Wire / diagnostic identifier for this capability tier.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::CocoO2m => "coco_o2m",
            Self::CustomO2m => "custom_o2m",
            Self::IouHeadO2m => "iou_head",
            Self::O2o => "o2o",
            Self::NonStandard => "non_standard",
        }
    }
}

/// Static capabilities of a detector checkpoint, extracted from a loaded [`Detector`] or `.folo` [`Metadata`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckpointProfile {
    /// Architecture identifier (`"folo-n"`, `"folo2-s"`, ...).
    pub arch: String,
    /// Model family (`"folo"` or `"folo2"`).
    pub family: String,
    /// Scale suffix (`"n"`, `"s"`, `"m"`, `"l"`, `"x"`).
    pub scale: String,
    /// Default evaluation head mode (`O2m` or `O2o`).
    pub default_head: HeadMode,
    /// Whether the checkpoint contains a one-to-one (`o2o`) branch.
    pub has_o2o: bool,
    /// Whether the checkpoint has a FOLO v2 `iou_head` quality branch.
    pub has_iou_head: bool,
    /// Number of DFL bins per side (`reg_max`).
    pub reg_max: usize,
    /// Expected input channels (`3` for RGB).
    pub in_channels: usize,
    /// Detection head strides (`[8, 16, 32]`).
    pub strides: [u32; 3],
    /// Model's default/training square image size (`folo.imgsz`).
    pub imgsz: u32,
    /// True when class names match the 80 canonical MS COCO classes.
    pub is_coco_classes: bool,
    /// True when this checkpoint is a known published COCO release or explicitly carries
    /// `folo.coco_fit = "true"` compatibility metadata.
    ///
    /// Prevents custom checkpoints fine-tuned on non-COCO data while retaining the 80 COCO class
    /// names from silently inheriting COCO-fitted `dfl-rank` and RGB `refine_edges` rules.
    pub coco_fit: bool,
    /// True when the loaded detector has an active CPU int8 calibration plan.
    pub is_int8: bool,
}

impl CheckpointProfile {
    /// Inspect capabilities directly from a loaded [`Detector`].
    pub fn from_detector(det: &Detector) -> Self {
        Self {
            arch: det.arch(),
            family: det.family().to_string(),
            scale: det.scale().to_string(),
            default_head: det.head_mode(),
            has_o2o: det.has_o2o(),
            has_iou_head: det.has_iou_head(),
            reg_max: det.reg_max(),
            in_channels: det.in_channels(),
            strides: det.strides(),
            imgsz: det.imgsz(),
            is_coco_classes: is_coco_classes(det.classes()),
            coco_fit: det.coco_fit(),
            is_int8: det.int8().is_some(),
        }
    }

    /// Inspect capabilities from an opened `.folo` [`ModelFile`] without loading tensor weights.
    ///
    /// Recognizes explicit `folo.coco_fit` metadata as well as known published COCO checkpoint digests.
    pub fn from_file(file: &ModelFile) -> Self {
        let mut profile = Self::from_metadata(file.metadata());
        profile.coco_fit = file_has_coco_fit(file);
        profile
    }

    /// Inspect capabilities from a `.folo` file's [`Metadata`] without loading weights.
    ///
    /// Without the file bytes, `coco_fit` is enabled only when explicit `folo.coco_fit = "true"`
    /// metadata is present. Use [`Self::from_file`] or [`Self::from_detector`] when loading from a
    /// `.folo` file so published COCO release digests are also recognized.
    pub fn from_metadata(meta: &Metadata) -> Self {
        let has_o2o = meta.config.has_o2o();
        let strides = if meta.config.strides.len() == 3 {
            [meta.config.strides[0], meta.config.strides[1], meta.config.strides[2]]
        } else {
            // Non-3-level pyramids (e.g. a 4-stride P2 head) must never match `COCO_STRIDES`.
            [0, 0, 0]
        };
        Self {
            arch: meta.arch.clone(),
            family: meta.config.family.clone(),
            scale: meta.config.scale.clone(),
            default_head: if has_o2o { HeadMode::O2o } else { HeadMode::O2m },
            has_o2o,
            has_iou_head: meta.config.iou_head.unwrap_or(false),
            reg_max: meta.config.reg_max as usize,
            in_channels: meta.config.in_channels,
            strides,
            imgsz: meta.imgsz,
            is_coco_classes: is_coco_classes(&meta.classes),
            coco_fit: metadata_coco_fit(meta).unwrap_or(false),
            is_int8: false,
        }
    }

    /// Classify the capability tier for `head`.
    pub fn tier_for(&self, head: HeadMode) -> CheckpointTier {
        if head == HeadMode::O2o {
            return CheckpointTier::O2o;
        }
        if self.reg_max < 2 {
            return CheckpointTier::NonStandard;
        }
        if self.has_iou_head {
            return CheckpointTier::IouHeadO2m;
        }
        if self.coco_fit
            && self.is_coco_classes
            && self.reg_max == COCO_REG_MAX
            && self.strides == COCO_STRIDES
            && self.in_channels == 3
        {
            CheckpointTier::CocoO2m
        } else {
            CheckpointTier::CustomO2m
        }
    }
}

/// Multi-view inference context, used to detect combinations incompatible with single-pass RGB edge refinement.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MultiViewMode {
    /// One detector pass per image (square, `rect`, `fit_area`, or `auto_size`).
    #[default]
    SinglePass,
    /// SAHI overlapping tiled inference (`--tile`).
    Tile,
    /// Multi-scale / horizontal-flip Test-Time Augmentation (`--tta`).
    Tta,
    /// Two-view paired mirrored inference (`--paired-imgsz`).
    Paired,
    /// Four-view image pyramid inference (`--pyramid-sizes`).
    Pyramid,
}

impl MultiViewMode {
    /// True when single-pass RGB edge refinement (`refine_edges`) can run in this mode.
    #[inline]
    pub fn supports_refine_edges(self) -> bool {
        matches!(self, Self::SinglePass)
    }

    /// Human-readable name for error and advisory messages.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SinglePass => "single-pass",
            Self::Tile => "SAHI tiled inference",
            Self::Tta => "TTA",
            Self::Paired => "paired views",
            Self::Pyramid => "pyramid views",
        }
    }
}

/// Explicit per-field caller overrides that supersede preset and task defaults.
///
/// Any `None` field takes the resolved preset/task default; any `Some(v)` field is treated as an
/// explicit user override and recorded in [`ResolvedInference::overrides`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PresetOverrides {
    /// Explicit input size (`imgsz`).
    pub imgsz: Option<u32>,
    /// Explicit rectangular letterbox policy (`true` trims padding to stride 32; `false` forces square).
    pub rect: Option<bool>,
    /// Explicit confidence threshold.
    pub conf: Option<f32>,
    /// Explicit NMS IoU threshold.
    pub iou: Option<f32>,
    /// Explicit maximum detections per image.
    pub max_det: Option<usize>,
    /// Explicit multi-label candidate extraction override.
    pub multi_label: Option<bool>,
    /// Explicit detection head branch override (`o2m` or `o2o`).
    pub head: Option<HeadMode>,
    /// Explicit post-NMS box fusion override.
    pub fusion: Option<BoxFusion>,
    /// Explicit cluster IoU threshold for box fusion.
    pub fusion_iou: Option<f32>,
    /// Explicit post-NMS score rule override.
    pub score: Option<ScoreRule>,
    /// Explicit NMS suppression rule override.
    pub nms_kind: Option<NmsKind>,
    /// Explicit FOLO v2 localization-quality fusion exponent override.
    pub iou_alpha: Option<f32>,
    /// Explicit post-rank IoU logit calibration blend weight override (`0..=1`; requires `iou_alpha == 0.0`).
    pub iou_rank_blend: Option<f32>,
    /// Explicit runtime DFL-Rank readout table override (requires `score == ScoreRule::DflRank`).
    pub rank_table: Option<Arc<LoadedRankTable>>,
    /// Explicit RGB edge refinement override.
    pub refine_edges: Option<bool>,
    /// Explicit Box-Edges area-fraction gate (`(0.0, 1.0]`; requires `refine_edges == true`).
    pub edge_max_area_frac: Option<f32>,
    /// Explicit runtime Box-Edges coefficient table override (requires `refine_edges == true`).
    pub edge_table: Option<Arc<LoadedEdgeTable>>,
    /// Multi-view inference context (`SinglePass` by default).
    pub multi_view: MultiViewMode,
}

/// Fully resolved, validated inference settings ready to execute on `Predictor`, `validate_*`, or WASM.
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedInference {
    /// Requested preset (`None` for raw legacy / explicit-only compatibility mode).
    pub preset: Option<InferencePreset>,
    /// Inference task whose baseline defaults (`conf`, `rect`, `multi_label`) applied.
    pub task: InferenceTask,
    /// Checkpoint capability tier that guided preset resolution.
    pub tier: CheckpointTier,
    /// Effective input size (`imgsz`).
    pub imgsz: u32,
    /// Effective rectangular letterbox policy.
    pub rect: bool,
    /// Effective confidence threshold.
    pub conf: f32,
    /// Effective NMS IoU threshold.
    pub iou: f32,
    /// Effective maximum detections per image.
    pub max_det: usize,
    /// Effective multi-label candidate selection flag.
    pub multi_label: bool,
    /// Effective detection head branch (`o2m` or `o2o`).
    pub head: HeadMode,
    /// Effective box fusion rule.
    pub fusion: BoxFusion,
    /// Effective box fusion cluster IoU threshold.
    pub fusion_iou: f32,
    /// Effective score rescoring rule.
    pub score: ScoreRule,
    /// Effective NMS suppression rule.
    pub nms_kind: NmsKind,
    /// Effective FOLO v2 localization-quality fusion exponent.
    pub iou_alpha: f32,
    /// Effective post-rank IoU logit calibration blend weight (`0..=1`).
    pub iou_rank_blend: f32,
    /// Optional runtime DFL-Rank readout table.
    pub rank_table: Option<Arc<LoadedRankTable>>,
    /// Whether single-pass RGB edge refinement runs.
    pub refine_edges: bool,
    /// Optional Box-Edges area-fraction gate (`(0.0, 1.0]`).
    pub edge_max_area_frac: Option<f32>,
    /// Optional runtime Box-Edges coefficient table.
    pub edge_table: Option<Arc<LoadedEdgeTable>>,
    /// Explicit override names applied on top of preset/task defaults.
    pub overrides: Vec<String>,
    /// Human-readable explanations of checkpoint-aware adaptations, skipped features, or caveats.
    pub notes: Vec<String>,
}

/// Wire name for [`NmsKind`] matching `folo-server`'s `nms_kind` strings.
pub fn nms_kind_as_str(kind: NmsKind) -> &'static str {
    match kind {
        NmsKind::Standard => "standard",
        NmsKind::Diou => "diou",
        NmsKind::SoftLinear => "soft_linear",
        NmsKind::SoftGaussian { .. } => "soft_gaussian",
        NmsKind::MatrixLinear => "matrix_linear",
        NmsKind::MatrixGaussian { .. } => "matrix_gaussian",
    }
}

impl ResolvedInference {
    /// Build a [`PredictConfig`] carrying these resolved settings.
    pub fn predict_config(&self) -> PredictConfig {
        PredictConfig {
            imgsz: self.imgsz,
            conf: self.conf,
            iou: self.iou,
            max_det: self.max_det,
            rect: self.rect,
            head: Some(self.head),
            fusion: self.fusion,
            fusion_iou: self.fusion_iou,
            score: self.score,
            nms_kind: self.nms_kind,
            iou_alpha: self.iou_alpha,
            iou_rank_blend: self.iou_rank_blend,
            tta_hflip: false,
            rank_table: self.rank_table.clone(),
            edge_max_area_frac: self.edge_max_area_frac,
            edge_table: self.edge_table.clone(),
        }
    }

    /// Build an [`NmsConfig`] carrying these resolved post-processing settings.
    pub fn nms_config(&self) -> NmsConfig {
        NmsConfig {
            conf: self.conf,
            iou: self.iou,
            max_det: self.max_det,
            multi_label: self.multi_label,
            fusion: self.fusion,
            fusion_iou: self.fusion_iou,
            score: self.score,
            nms_kind: self.nms_kind,
            iou_rank_blend: self.iou_rank_blend,
            rank_table: self.rank_table.clone(),
            ..NmsConfig::default()
        }
    }

    /// Build a [`ValConfig`] carrying these resolved NMS, size, head, and `iou_alpha` settings at `batch`
    /// images per forward pass.
    ///
    /// Note: [`ValConfig`] does not encode letterbox shape (`self.rect`) or single-pass RGB edge refinement
    /// (`self.refine_edges`). Callers validating a resolved preset should check `self.rect` first and
    /// dispatch to [`crate::val::validate_rect_detector`] passing `self.refine_edges` when `self.rect` is
    /// `true`, otherwise [`crate::val::validate_refined_edges_detector`] when `self.refine_edges` is `true`,
    /// or [`crate::val::validate_detector`] for plain square validation.
    pub fn val_config(&self, batch: usize) -> ValConfig {
        ValConfig {
            nms: self.nms_config(),
            head: Some(self.head),
            iou_alpha: self.iou_alpha,
            edge_max_area_frac: self.edge_max_area_frac,
            edge_table: self.edge_table.clone(),
            ..ValConfig::new(self.imgsz, batch)
        }
    }

    /// Convert to the shared wire type [`EffectiveInference`].
    pub fn to_api(&self) -> EffectiveInference {
        EffectiveInference {
            preset: self.preset,
            task: self.task,
            imgsz: self.imgsz,
            rect: self.rect,
            conf: self.conf,
            iou: self.iou,
            max_det: self.max_det.min(u32::MAX as usize) as u32,
            multi_label: self.multi_label,
            head: self.head.as_str().to_string(),
            fusion: self.fusion.as_str().to_string(),
            fusion_iou: self.fusion_iou,
            score: self.score.as_str().to_string(),
            nms_kind: nms_kind_as_str(self.nms_kind).to_string(),
            nms_sigma: self.nms_kind.gaussian_sigma(),
            iou_alpha: self.iou_alpha,
            refine_edges: self.refine_edges,
            checkpoint_profile: self.tier.as_str().to_string(),
            overrides: self.overrides.clone(),
            notes: self.notes.clone(),
        }
    }

    /// True when `self` and `other` execute the exact same numerical inference pipeline
    /// (ignoring preset label, override list, and advisory notes).
    pub fn same_execution_as(&self, other: &Self) -> bool {
        self.imgsz == other.imgsz
            && self.rect == other.rect
            && self.conf.to_bits() == other.conf.to_bits()
            && self.iou.to_bits() == other.iou.to_bits()
            && self.max_det == other.max_det
            && self.multi_label == other.multi_label
            && self.head == other.head
            && self.fusion == other.fusion
            && self.fusion_iou.to_bits() == other.fusion_iou.to_bits()
            && self.score == other.score
            && self.nms_kind == other.nms_kind
            && self.iou_alpha.to_bits() == other.iou_alpha.to_bits()
            && self.iou_rank_blend.to_bits() == other.iou_rank_blend.to_bits()
            && self.rank_table == other.rank_table
            && self.refine_edges == other.refine_edges
            && self.edge_max_area_frac.map(f32::to_bits) == other.edge_max_area_frac.map(f32::to_bits)
            && self.edge_table == other.edge_table
    }
}

/// Resolve an optional [`InferencePreset`] and explicit [`PresetOverrides`] for a checkpoint and task.
///
/// - `preset == None` preserves legacy plain post-processing (`fusion = none`, `score = none`,
///   `iou = 0.70`, `refine_edges = false`) while still enforcing task defaults and validating
///   overrides and unsupported combinations.
/// - `preset == Some(Fast | Balanced | Accurate)` applies the checkpoint-aware policy for
///   `profile` without conflating `predict` and `val` confidence/canvas defaults or blindly
///   applying COCO-fitted post-processing (`dfl-rank`, `refine_edges`) to incompatible heads
///   (`o2o`, `iou_head`) or custom non-COCO models.
pub fn resolve_inference(
    profile: &CheckpointProfile,
    preset: Option<InferencePreset>,
    task: InferenceTask,
    ov: &PresetOverrides,
) -> Result<ResolvedInference> {
    if preset == Some(InferencePreset::Unknown) {
        return Err(Error::Config("unknown inference preset (expected fast, balanced, or accurate)".into()));
    }
    if task == InferenceTask::Unknown {
        return Err(Error::Config("unknown inference task (expected predict or val)".into()));
    }

    let head = ov.head.unwrap_or(profile.default_head);
    if head == HeadMode::O2o && !profile.has_o2o {
        return Err(Error::Config(format!(
            "head `o2o` requires a model with a one-to-one head; {} only has `o2m`",
            profile.arch
        )));
    }

    let tier = profile.tier_for(head);
    let mut notes = Vec::new();
    let mut overrides = Vec::new();

    let (default_conf, default_rect, default_multi_label) = match task {
        InferenceTask::Predict => (PREDICT_CONF, true, false),
        InferenceTask::Val => (VAL_CONF, false, true),
        InferenceTask::Unknown => unreachable!(),
    };

    let (mut fusion, mut iou, mut score, mut refine_edges) = match (preset, tier) {
        (None, _) => (BoxFusion::None, FAST_IOU, ScoreRule::None, false),
        (Some(InferencePreset::Fast), CheckpointTier::O2o) => {
            notes.push("fast preset uses the checkpoint's NMS-free o2o head (top-k)".into());
            (BoxFusion::None, FAST_IOU, ScoreRule::None, false)
        }
        (Some(InferencePreset::Fast), _) => (BoxFusion::None, FAST_IOU, ScoreRule::None, false),
        (Some(InferencePreset::Balanced), CheckpointTier::CocoO2m) => {
            (BoxFusion::Sebf, RANK_IOU, ScoreRule::DflRank, false)
        }
        (Some(InferencePreset::Balanced), CheckpointTier::CustomO2m) => {
            notes.push(
                "balanced preset enables model-free SEBF box fusion and skips COCO-fitted dfl-rank for non-COCO checkpoints (pass score=dfl-loop or score=dfl-rank explicitly to override)"
                    .into(),
            );
            (BoxFusion::Sebf, FAST_IOU, ScoreRule::None, false)
        }
        (Some(InferencePreset::Balanced), CheckpointTier::IouHeadO2m) => {
            notes.push(
                "balanced preset enables model-free SEBF box fusion while preserving the checkpoint's native iou_head scoring (skipping COCO-fitted dfl-rank)"
                    .into(),
            );
            (BoxFusion::Sebf, FAST_IOU, ScoreRule::None, false)
        }
        (Some(InferencePreset::Balanced), CheckpointTier::O2o) => {
            notes.push(
                "o2o head is NMS-free (top-k); NMS fusion and score rescoring do not apply (pass head=o2m to use the one-to-many branch)"
                    .into(),
            );
            (BoxFusion::None, FAST_IOU, ScoreRule::None, false)
        }
        (Some(InferencePreset::Balanced), CheckpointTier::NonStandard) => {
            notes.push(
                "checkpoint has reg_max < 2; DFL-based fusion and score rescoring are unavailable".into(),
            );
            (BoxFusion::None, FAST_IOU, ScoreRule::None, false)
        }
        (Some(InferencePreset::Accurate), CheckpointTier::CocoO2m) => {
            let edges = if ov.multi_view.supports_refine_edges() {
                true
            } else {
                if ov.refine_edges.is_none() {
                    notes.push(format!(
                        "refine_edges skipped for accurate preset: RGB edge refinement only applies to single-pass inference (incompatible with {})",
                        ov.multi_view.as_str()
                    ));
                }
                false
            };
            (BoxFusion::Sebf, RANK_IOU, ScoreRule::DflRank, edges)
        }
        (Some(InferencePreset::Accurate), CheckpointTier::CustomO2m) => {
            notes.push(
                "accurate preset uses analytical SEBF + dfl-loop for non-COCO checkpoints; COCO-fitted dfl-rank and refine_edges are not auto-enabled (pass them explicitly after validating on your dataset)"
                    .into(),
            );
            (BoxFusion::Sebf, RANK_IOU, ScoreRule::DflLoop, false)
        }
        (Some(InferencePreset::Accurate), CheckpointTier::IouHeadO2m) => {
            notes.push(
                "accurate preset preserves the checkpoint's native iou_head scoring with model-free SEBF; COCO-fitted dfl-rank and refine_edges are not auto-enabled (pass them explicitly to override)"
                    .into(),
            );
            (BoxFusion::Sebf, FAST_IOU, ScoreRule::None, false)
        }
        (Some(InferencePreset::Accurate), CheckpointTier::O2o) => {
            notes.push(
                "o2o head is NMS-free (top-k); NMS fusion/rescoring do not apply and COCO-fitted refine_edges is not auto-enabled (pass refine_edges=true explicitly for RGB single-pass runs, or head=o2m for NMS post-processing)"
                    .into(),
            );
            (BoxFusion::None, FAST_IOU, ScoreRule::None, false)
        }
        (Some(InferencePreset::Accurate), CheckpointTier::NonStandard) => {
            notes.push(
                "checkpoint has reg_max < 2; DFL-based fusion and score rescoring are unavailable, and COCO-fitted refine_edges is not auto-enabled"
                    .into(),
            );
            (BoxFusion::None, FAST_IOU, ScoreRule::None, false)
        }
        (Some(InferencePreset::Unknown), _) => unreachable!(),
    };

    let preset_set_rank_iou = (iou - RANK_IOU).abs() < 1e-6;
    let preset_set_score = score != ScoreRule::None;

    let imgsz = if let Some(v) = ov.imgsz {
        overrides.push("imgsz".into());
        v
    } else {
        profile.imgsz
    };
    let rect = if let Some(v) = ov.rect {
        overrides.push("rect".into());
        v
    } else {
        default_rect
    };
    let conf = if let Some(v) = ov.conf {
        overrides.push("conf".into());
        v
    } else {
        default_conf
    };
    let max_det = if let Some(v) = ov.max_det {
        overrides.push("max_det".into());
        v
    } else {
        DEFAULT_MAX_DET
    };
    let multi_label = if let Some(v) = ov.multi_label {
        overrides.push("multi_label".into());
        v
    } else {
        default_multi_label
    };
    if ov.head.is_some() {
        overrides.push("head".into());
    }
    let fusion_iou = if let Some(v) = ov.fusion_iou {
        overrides.push("fusion_iou".into());
        v
    } else {
        FUSION_IOU
    };
    let nms_kind = if let Some(v) = ov.nms_kind {
        overrides.push("nms_kind".into());
        v
    } else {
        NmsKind::Standard
    };
    let iou_alpha = if let Some(v) = ov.iou_alpha {
        overrides.push("iou_alpha".into());
        v
    } else {
        DEFAULT_IOU_FUSION_ALPHA
    };
    let iou_rank_blend = if let Some(v) = ov.iou_rank_blend {
        overrides.push("iou_rank_blend".into());
        v
    } else {
        0.0
    };
    let rank_table = if let Some(t) = &ov.rank_table {
        overrides.push("rank_table".into());
        Some(Arc::clone(t))
    } else {
        None
    };
    let edge_max_area_frac = if let Some(v) = ov.edge_max_area_frac {
        overrides.push("edge_max_area_frac".into());
        Some(v)
    } else {
        None
    };
    let edge_table = if let Some(t) = &ov.edge_table {
        overrides.push("edge_table".into());
        Some(Arc::clone(t))
    } else {
        None
    };

    if let Some(v) = ov.fusion {
        overrides.push("fusion".into());
        fusion = v;
    }
    if let Some(v) = ov.score {
        overrides.push("score".into());
        score = v;
    }
    if let Some(v) = ov.iou {
        overrides.push("iou".into());
        iou = v;
    }
    if let Some(v) = ov.refine_edges {
        overrides.push("refine_edges".into());
        refine_edges = v;
    }

    // Soft/Matrix NMS cannot combine with exclusive-cluster box fusion or score rescoring.
    // Clear preset-provided defaults cleanly when the user only overrode `nms_kind`; reject explicit conflicts below.
    if nms_kind.is_soft() {
        let mut adjusted = false;
        if ov.fusion.is_none() && fusion.wants_owner() {
            fusion = BoxFusion::None;
            adjusted = true;
        }
        if ov.score.is_none() && score != ScoreRule::None {
            score = ScoreRule::None;
            adjusted = true;
        }
        if adjusted && ov.iou.is_none() && preset_set_rank_iou {
            iou = FAST_IOU;
        }
        if adjusted {
            notes.push(
                "soft/matrix NMS override disables preset exclusive-cluster fusion and score rescoring"
                    .into(),
            );
        }
    }

    // If the user explicitly turned off preset score rescoring without pinning IoU, avoid leaving
    // the higher repulsion IoU (0.78) active under plain or soft/matrix NMS.
    if ov.score == Some(ScoreRule::None)
        && preset_set_score
        && preset_set_rank_iou
        && ov.iou.is_none()
        && (iou - RANK_IOU).abs() < 1e-6
    {
        iou = FAST_IOU;
        notes.push("using standard NMS iou 0.70 because score rescoring was explicitly disabled".into());
    }

    // Explicit `refine_edges = true` validation and compatibility notices.
    if ov.refine_edges == Some(true) {
        if !ov.multi_view.supports_refine_edges() {
            return Err(Error::Config(format!(
                "refine_edges cannot be combined with {}; RGB edge refinement only applies to single-pass inference",
                ov.multi_view.as_str()
            )));
        }
        if profile.in_channels != 3 {
            return Err(Error::Config(format!(
                "refine_edges requires a 3-channel RGB model, got in_channels = {}",
                profile.in_channels
            )));
        }
        if tier != CheckpointTier::CocoO2m && edge_table.is_none() {
            notes.push(format!(
                "explicit refine_edges enabled on {} checkpoint (fitted on COCO 640px o2m + SEBF + DFL-Rank; validate on your dataset)",
                tier.as_str()
            ));
        }
    }

    // Advisory notices for explicit overrides on incompatible or non-COCO checkpoints.
    if head == HeadMode::O2o
        && (ov.fusion.is_some_and(|f| f != BoxFusion::None) || ov.score.is_some_and(|s| s != ScoreRule::None))
    {
        notes.push(
            "head o2o uses NMS-free top-k selection; explicit fusion and score settings are ignored".into(),
        );
    }
    if ov.score == Some(ScoreRule::DflRank) && tier != CheckpointTier::CocoO2m && head == HeadMode::O2m {
        notes.push(format!(
            "explicit score=dfl-rank enabled on {} checkpoint (fitted on COCO o2m with reg_max=16 and strides [8, 16, 32])",
            tier.as_str()
        ));
    }

    validate_resolved(
        profile,
        task,
        imgsz,
        conf,
        iou,
        fusion_iou,
        iou_alpha,
        iou_rank_blend,
        rank_table.as_deref(),
        refine_edges,
        edge_max_area_frac,
        edge_table.as_deref(),
        max_det,
        nms_kind,
        score,
        fusion,
    )?;

    Ok(ResolvedInference {
        preset,
        task,
        tier,
        imgsz,
        rect,
        conf,
        iou,
        max_det,
        multi_label,
        head,
        fusion,
        fusion_iou,
        score,
        nms_kind,
        iou_alpha,
        iou_rank_blend,
        rank_table,
        refine_edges,
        edge_max_area_frac,
        edge_table,
        overrides,
        notes,
    })
}

#[allow(clippy::too_many_arguments)]
fn validate_resolved(
    profile: &CheckpointProfile,
    task: InferenceTask,
    imgsz: u32,
    conf: f32,
    iou: f32,
    fusion_iou: f32,
    iou_alpha: f32,
    iou_rank_blend: f32,
    rank_table: Option<&LoadedRankTable>,
    refine_edges: bool,
    edge_max_area_frac: Option<f32>,
    edge_table: Option<&LoadedEdgeTable>,
    max_det: usize,
    nms_kind: NmsKind,
    score: ScoreRule,
    fusion: BoxFusion,
) -> Result<()> {
    let imgsz_ok = match task {
        InferenceTask::Predict => imgsz > 0 && imgsz.is_multiple_of(32) && imgsz <= 8192,
        InferenceTask::Val => imgsz > 0 && imgsz.is_multiple_of(32),
        InferenceTask::Unknown => false,
    };
    if !imgsz_ok {
        let range = if task == InferenceTask::Predict { "in 32..=8192" } else { ">= 32" };
        return Err(Error::Config(format!("imgsz must be a multiple of 32 {range}, got {imgsz}")));
    }
    let unit = |x: f32| x.is_finite() && (0.0..=1.0).contains(&x);
    if !unit(conf) {
        return Err(Error::Config(format!("conf must be in 0..=1, got {conf}")));
    }
    if !unit(iou) {
        return Err(Error::Config(format!("iou must be in 0..=1, got {iou}")));
    }
    if !unit(fusion_iou) {
        return Err(Error::Config(format!("fusion_iou must be in 0..=1, got {fusion_iou}")));
    }
    if !iou_alpha.is_finite() || !(0.0..1.0).contains(&iou_alpha) {
        return Err(Error::Config(format!("iou_alpha must be in [0, 1), got {iou_alpha}")));
    }
    if !unit(iou_rank_blend) {
        return Err(Error::Config(format!("iou_rank_blend must be in 0..=1, got {iou_rank_blend}")));
    }
    if iou_rank_blend > 0.0 && iou_alpha > 0.0 {
        return Err(Error::Config(format!(
            "iou_rank_blend ({iou_rank_blend}) requires iou_alpha == 0.0, got iou_alpha = {iou_alpha}"
        )));
    }
    if let Some(table) = rank_table {
        if score != ScoreRule::DflRank {
            return Err(Error::Config(format!(
                "rank_table requires score == ScoreRule::DflRank, got {}",
                score.as_str()
            )));
        }
        if table.is_iou_aware() {
            if iou_alpha > 0.0 {
                return Err(Error::Config(format!(
                    "27-feature IoU rank_table requires iou_alpha == 0.0, got iou_alpha = {iou_alpha}"
                )));
            }
            if !profile.has_iou_head {
                return Err(Error::Config(
                    "27-feature IoU rank_table requires a FOLO v2 model with an iou_head".into(),
                ));
            }
        }
    }
    crate::edges::validate_edge_max_area_frac(edge_max_area_frac)?;
    if edge_max_area_frac.is_some() && !refine_edges {
        return Err(Error::Config("edge_max_area_frac requires refine_edges = true".into()));
    }
    if let Some(table) = edge_table {
        table.validate()?;
        if !refine_edges {
            return Err(Error::Config("edge_table requires refine_edges = true".into()));
        }
    }
    if max_det == 0 {
        return Err(Error::Config("max_det must be at least 1".into()));
    }
    validate_nms_rules(nms_kind, score, fusion)
}
