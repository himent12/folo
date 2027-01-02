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
use crate::predict::{PredictConfig, validate_nms_rules, validate_ranking};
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

pub_enums! {
    /// Checkpoint capability tier that guides checkpoint-aware preset selection.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum CheckpointTier {
        CocoO2m => "Standard 3-channel `o2m` DFL checkpoint (`reg_max = 16`, strides `[8, 16, 32]`, no `iou_head`) with the 80 canonical COCO classes (e.g. `models-v2` `folo-n` and `folo-s`).",
        CustomO2m => "`o2m` DFL checkpoint (`reg_max >= 2`, no `iou_head`) with custom/non-COCO classes or non-standard geometry.",
        IouHeadO2m => "FOLO v2 `o2m` checkpoint with its own `iou_head` localization-quality branch.",
        O2o => "One-to-one (`o2o`) NMS-free evaluation head.",
        NonStandard => "Non-standard `o2m` checkpoint without usable DFL bins (`reg_max < 2`).",
    }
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

pub_structs! {
    /// Static capabilities of a detector checkpoint, extracted from a loaded [`Detector`] or `.folo` [`Metadata`].
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct CheckpointProfile {
        pub arch: String => "Architecture identifier (`\"folo-n\"`, `\"folo2-s\"`, ...).", pub family: String => "Model family (`\"folo\"` or `\"folo2\"`).",
        pub scale: String => "Scale suffix (`\"n\"`, `\"s\"`, `\"m\"`, `\"l\"`, `\"x\"`).", pub default_head: HeadMode => "Default evaluation head mode (`O2m` or `O2o`).",
        pub has_o2o: bool => "Whether the checkpoint contains a one-to-one (`o2o`) branch.", pub has_iou_head: bool => "Whether the checkpoint has a FOLO v2 `iou_head` quality branch.",
        pub reg_max: usize => "Number of DFL bins per side (`reg_max`).", pub in_channels: usize => "Expected input channels (`3` for RGB).",
        pub strides: [u32; 3] => "Detection head strides (`[8, 16, 32]`).", pub imgsz: u32 => "Model's default/training square image size (`folo.imgsz`).",
        pub is_coco_classes: bool => "True when class names match the 80 canonical MS COCO classes.",
        pub coco_fit: bool => "True when this checkpoint is a known published COCO release or explicitly carries `folo.coco_fit = \"true\"` compatibility metadata. Prevents custom checkpoints fine-tuned on non-COCO data while retaining the 80 COCO class names from silently inheriting COCO-fitted `dfl-rank` and RGB `refine_edges` rules.",
        pub is_int8: bool => "True when the loaded detector has an active CPU int8 calibration plan.",
    }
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
        // A non-three-level pyramid must never match COCO_STRIDES.
        let strides = meta.config.strides.as_slice().try_into().unwrap_or([0; 3]);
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
        if self.coco_fit && self.coco_mismatches().is_empty() {
            CheckpointTier::CocoO2m
        } else {
            CheckpointTier::CustomO2m
        }
    }

    /// What keeps the COCO-fitted score and edge rules from fitting this model, whether or not it is marked with
    /// `folo.coco_fit`. Empty for a model with the geometry and the classes the rules were fitted on.
    pub fn coco_mismatches(&self) -> Vec<String> {
        [
            (!self.is_coco_classes, "its classes are not the 80 COCO classes in their order".into()),
            (self.reg_max != COCO_REG_MAX, format!("reg_max is {}, not {COCO_REG_MAX}", self.reg_max)),
            (
                self.strides != COCO_STRIDES,
                format!("the strides are {:?}, not {COCO_STRIDES:?}", self.strides),
            ),
            (self.in_channels != 3, format!("it takes {} input channels, not 3", self.in_channels)),
            (self.has_iou_head, "it has an iou_head, which scores its boxes itself".into()),
        ]
        .into_iter()
        .filter_map(|(differs, what)| differs.then_some(what))
        .collect()
    }
}

pub_enums! {
    /// Multi-view inference context, used to detect combinations incompatible with single-pass RGB edge refinement.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub enum MultiViewMode {
        #[default] SinglePass => "One detector pass per image (square, `rect`, `fit_area`, or `auto_size`).",
        Tile => "SAHI overlapping tiled inference (`--tile`).",
        Tta => "Multi-scale / horizontal-flip Test-Time Augmentation (`--tta`).",
        Paired => "Two-view paired mirrored inference (`--paired-imgsz`).",
        Pyramid => "Four-view image pyramid inference (`--pyramid-sizes`).",
    }
}

impl MultiViewMode {
    short_fns!(#[inline] pub fn supports_refine_edges(self) -> bool => matches!(self, Self::SinglePass) => "True when single-pass RGB edge refinement (`refine_edges`) can run in this mode.";);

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

pub_structs! {
    /// Explicit per-field caller overrides that supersede preset and task defaults.
    ///
    /// Any `None` field takes the resolved preset/task default; any `Some(v)` field is treated as an
    /// explicit user override and recorded in [`ResolvedInference::overrides`].
    #[derive(Clone, Debug, Default, PartialEq)]
    pub struct PresetOverrides {
        pub imgsz: Option<u32> => "Explicit input size (`imgsz`).",
        pub rect: Option<bool> => "Explicit rectangular letterbox policy (`true` trims padding to stride 32; `false` forces square).",
        pub conf: Option<f32> => "Explicit confidence threshold.", pub iou: Option<f32> => "Explicit NMS IoU threshold.",
        pub max_det: Option<usize> => "Explicit maximum detections per image.", pub multi_label: Option<bool> => "Explicit multi-label candidate extraction override.",
        pub head: Option<HeadMode> => "Explicit detection head branch override (`o2m` or `o2o`).", pub fusion: Option<BoxFusion> => "Explicit post-NMS box fusion override.",
        pub fusion_iou: Option<f32> => "Explicit cluster IoU threshold for box fusion.", pub score: Option<ScoreRule> => "Explicit post-NMS score rule override.",
        pub nms_kind: Option<NmsKind> => "Explicit NMS suppression rule override.", pub iou_alpha: Option<f32> => "Explicit FOLO v2 localization-quality fusion exponent override.",
        pub iou_rank_blend: Option<f32> => "Explicit post-rank IoU logit calibration blend weight override (`0..=1`; requires `iou_alpha == 0.0`).",
        pub rank_table: Option<Arc<LoadedRankTable>> => "Explicit runtime DFL-Rank readout table override (requires `score == ScoreRule::DflRank`).",
        pub refine_edges: Option<bool> => "Explicit RGB edge refinement override.",
        pub edge_max_area_frac: Option<f32> => "Explicit Box-Edges area-fraction gate (`(0.0, 1.0]`; requires `refine_edges == true`).",
        pub edge_table: Option<Arc<LoadedEdgeTable>> => "Explicit runtime Box-Edges coefficient table override (requires `refine_edges == true`).",
        pub ignore_embedded_tables: bool => "Ignore embedded checkpoint tables without disabling explicit overrides.",
        pub multi_view: MultiViewMode => "Multi-view inference context (`SinglePass` by default).",
    }
    /// Fully resolved, validated inference settings ready to execute on `Predictor`, `validate_*`, or WASM.
    #[derive(Clone, Debug, PartialEq)]
    pub struct ResolvedInference {
        pub preset: Option<InferencePreset> => "Requested preset (`None` for raw legacy / explicit-only compatibility mode).",
        pub task: InferenceTask => "Inference task whose baseline defaults (`conf`, `rect`, `multi_label`) applied.",
        pub tier: CheckpointTier => "Checkpoint capability tier that guided preset resolution.", pub imgsz: u32 => "Effective input size (`imgsz`).",
        pub rect: bool => "Effective rectangular letterbox policy.", pub conf: f32 => "Effective confidence threshold.",
        pub iou: f32 => "Effective NMS IoU threshold.", pub max_det: usize => "Effective maximum detections per image.",
        pub multi_label: bool => "Effective multi-label candidate selection flag.", pub head: HeadMode => "Effective detection head branch (`o2m` or `o2o`).",
        pub fusion: BoxFusion => "Effective box fusion rule.", pub fusion_iou: f32 => "Effective box fusion cluster IoU threshold.",
        pub score: ScoreRule => "Effective score rescoring rule.", pub nms_kind: NmsKind => "Effective NMS suppression rule.",
        pub iou_alpha: f32 => "Effective FOLO v2 localization-quality fusion exponent.", pub iou_rank_blend: f32 => "Effective post-rank IoU logit calibration blend weight (`0..=1`).",
        pub rank_table: Option<Arc<LoadedRankTable>> => "Optional runtime DFL-Rank readout table.", pub refine_edges: bool => "Whether single-pass RGB edge refinement runs.",
        pub edge_max_area_frac: Option<f32> => "Optional Box-Edges area-fraction gate (`(0.0, 1.0]`).", pub edge_table: Option<Arc<LoadedEdgeTable>> => "Optional runtime Box-Edges coefficient table.",
        pub ignore_embedded_tables: bool => "Ignore embedded checkpoint tables without disabling explicit overrides.",
        pub(crate) multi_view: MultiViewMode => "Multi-view context recorded during preset resolution (governs single-pass embedded edge refinement).",
        pub overrides: Vec<String> => "Explicit override names applied on top of preset/task defaults.",
        pub notes: Vec<String> => "Human-readable explanations of checkpoint-aware adaptations, skipped features, or caveats.",
    }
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

const EDGE_ADVISORY: &str = "explicit refine_edges enabled on";
const RANK_ADVISORY: &str = "explicit score=dfl-rank enabled on";
/// For a model that could be COCO-fitted but is not marked. Any other custom model gets the notes that name no command,
/// because `folo weights tables --coco-fit` would refuse it.
const UNMARKED_BALANCED: &str = "this model has the 80 COCO classes but is not marked as fitted to COCO, so by default the balanced preset uses SEBF box fusion without dfl-rank (if it was trained on COCO, `folo weights tables FILE -o OUT --coco-fit` marks a copy)";
const UNMARKED_ACCURATE: &str = "this model has the 80 COCO classes but is not marked as fitted to COCO, so by default the accurate preset uses SEBF + dfl-loop without dfl-rank and refine_edges (if it was trained on COCO, `folo weights tables FILE -o OUT --coco-fit` marks a copy)";

impl ResolvedInference {
    fn has_override(&self, name: &str) -> bool {
        self.overrides.iter().any(|o| o == name)
    }

    /// Resolve active model-specific readouts for reporting, auto-activation, and threshold calibration.
    ///
    /// Under `balanced` and `accurate` presets (default auto-resolution), embedded `folo.rank_table`
    /// and `folo.edge_table` metadata unlock automatically unless `--no-embedded-tables` or a conflicting
    /// explicit override was given:
    /// - Embedded `folo.rank_table` on an `o2m` DFL model enables `score = dfl-rank`, `fusion = sebf`,
    ///   and `iou = 0.78` for unoverridden fields (and auto-sets `iou_alpha = 0.0` with an advisory note
    ///   for 27-feature IoU-aware tables when `iou_alpha` was not explicitly overridden).
    /// - Embedded `folo.edge_table` on a single-pass 3-channel RGB model enables `refine_edges = true`
    ///   unless `refine_edges` was explicitly overridden.
    /// - Explicit `fast` preset stays fast (embedded tables are not forced on unless explicitly requested).
    ///
    /// Predictors and validators also perform table lookup when given a bare config.
    pub fn with_model_tables(mut self, model: &Detector) -> Result<Self> {
        if self.ignore_embedded_tables {
            return Ok(self);
        }
        let tables = model.embedded_tables();
        let profile = model.checkpoint_profile();
        let auto_unlock = matches!(self.preset, Some(InferencePreset::Balanced | InferencePreset::Accurate));

        let mut auto_enabled_rank = false;
        let allow_rank_auto = !self.has_override("score") || self.score == ScoreRule::DflRank;
        if auto_unlock
            && tables.has_rank()
            && self.rank_table.is_none()
            && self.head == HeadMode::O2m
            && profile.reg_max >= 2
            && !self.nms_kind.is_soft()
            && allow_rank_auto
        {
            if self.score != ScoreRule::DflRank {
                self.score = ScoreRule::DflRank;
                auto_enabled_rank = true;
            }
            if !self.has_override("fusion") && self.fusion != BoxFusion::Sebf {
                self.fusion = BoxFusion::Sebf;
                auto_enabled_rank = true;
            }
            if !self.has_override("iou") && (self.iou - RANK_IOU).abs() > 1e-6 {
                self.iou = RANK_IOU;
                auto_enabled_rank = true;
            }
        }

        if self.head == HeadMode::O2m
            && self.score == ScoreRule::DflRank
            && self.rank_table.is_none()
            && let Some(rank) = tables.parse_rank()?
        {
            config_error_if!(
                rank.is_iou_aware() && !model.has_iou_head(),
                "embedded 27-feature IoU folo.rank_table requires a FOLO v2 model with an iou_head"
            );
            if rank.is_iou_aware() && self.iou_alpha > 0.0 {
                if !self.has_override("iou_alpha") {
                    self.iou_alpha = 0.0;
                    self.notes.push(
                        "auto-set iou_alpha=0.0 for embedded 27-feature IoU folo.rank_table (pass --iou-alpha or --no-embedded-tables to override)"
                            .into(),
                    );
                } else {
                    return Err(Error::Config(LoadedRankTable::EMBEDDED_ALPHA_ERROR.into()));
                }
            }
            if auto_enabled_rank {
                self.notes.push(format!(
                    "auto-enabled embedded {}-feature folo.rank_table (score=dfl-rank, fusion={}, iou={:.2})",
                    rank.num_features(),
                    self.fusion.as_str(),
                    self.iou
                ));
            }
            self.rank_table = Some(rank);
        }

        let mut auto_enabled_edges = false;
        if auto_unlock
            && !self.refine_edges
            && self.edge_table.is_none()
            && tables.has_edge()
            && !self.has_override("refine_edges")
            && profile.in_channels == 3
        {
            if self.multi_view.supports_refine_edges() {
                self.refine_edges = true;
                auto_enabled_edges = true;
            } else {
                self.notes.push(format!(
                    "embedded folo.edge_table skipped: RGB edge refinement only applies to single-pass inference (incompatible with {})",
                    self.multi_view.as_str()
                ));
            }
        }
        if self.refine_edges
            && self.edge_table.is_none()
            && let Some(edge) = tables.edge()?
        {
            if auto_enabled_edges {
                self.notes.push("auto-enabled embedded folo.edge_table (refine_edges=true)".into());
            }
            self.edge_table = Some(edge);
        }

        self.notes.retain(|note| {
            !(self.rank_table.is_some() && note.starts_with(RANK_ADVISORY)
                || self.edge_table.is_some() && note.starts_with(EDGE_ADVISORY)
                || (auto_enabled_rank || auto_enabled_edges) && note == UNMARKED_ACCURATE
                || auto_enabled_rank
                    && (note == UNMARKED_BALANCED
                        || note.contains("skipping COCO-fitted dfl-rank")
                        || note.contains("skips COCO-fitted dfl-rank")
                        || note.contains("COCO-fitted dfl-rank and refine_edges are not auto-enabled"))
                || auto_enabled_edges
                    && (note.contains("refine_edges is not auto-enabled")
                        || note.contains("refine_edges are not auto-enabled")))
        });
        self.validate(&profile)?;
        Ok(self)
    }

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
            classes: None,
            agnostic: false,
            rank_table: self.rank_table.clone(),
            edge_max_area_frac: self.edge_max_area_frac,
            edge_table: self.edge_table.clone(),
            ignore_embedded_tables: self.ignore_embedded_tables,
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
            ignore_embedded_tables: self.ignore_embedded_tables,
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
            && self.ignore_embedded_tables == other.ignore_embedded_tables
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

    let (default_conf, default_rect, default_multi_label) = match task {
        InferenceTask::Predict => (PREDICT_CONF, true, false),
        InferenceTask::Val => (VAL_CONF, false, true),
        InferenceTask::Unknown => {
            return Err(Error::Config("unknown inference task (expected predict or val)".into()));
        }
    };

    // Record explicit values in API order, including overrides equal to the default.
    let mut overrides = Vec::new();
    macro_rules! pick {
        ($field:ident) => {
            ov.$field.as_ref().inspect(|_| overrides.push(stringify!($field).into())).cloned()
        };
    }
    let imgsz = pick!(imgsz).unwrap_or(profile.imgsz);
    let rect = pick!(rect).unwrap_or(default_rect);
    let conf = pick!(conf).unwrap_or(default_conf);
    let max_det = pick!(max_det).unwrap_or(DEFAULT_MAX_DET);
    let multi_label = pick!(multi_label).unwrap_or(default_multi_label);
    let head = pick!(head).unwrap_or(profile.default_head);
    config_error_if!(
        head == HeadMode::O2o && !profile.has_o2o,
        "head `o2o` requires a model with a one-to-one head; {} only has `o2m`",
        profile.arch
    );

    let tier = profile.tier_for(head);
    let unmarked = !profile.coco_fit && profile.coco_mismatches().is_empty();
    let mut notes = Vec::new();
    let fusion_iou = pick!(fusion_iou).unwrap_or(FUSION_IOU);
    let nms_kind = pick!(nms_kind).unwrap_or_default();
    let iou_alpha = pick!(iou_alpha).unwrap_or(DEFAULT_IOU_FUSION_ALPHA);
    let iou_rank_blend = pick!(iou_rank_blend).unwrap_or_default();
    let rank_table = pick!(rank_table);
    let edge_max_area_frac = pick!(edge_max_area_frac);
    let edge_table = pick!(edge_table);

    let plain = (BoxFusion::None, FAST_IOU, ScoreRule::None, false);
    let sebf_plain = (BoxFusion::Sebf, FAST_IOU, ScoreRule::None, false);
    let mut noted = |msg: &str, v| {
        notes.push(msg.into());
        v
    };
    let (fusion, iou, score, refine_edges) = match (preset, tier) {
        (None, _) => plain,
        (Some(InferencePreset::Fast), CheckpointTier::O2o) => {
            noted("fast preset uses the checkpoint's NMS-free o2o head (top-k)", plain)
        }
        (Some(InferencePreset::Fast), _) => plain,
        (Some(InferencePreset::Balanced), CheckpointTier::CocoO2m) => {
            (BoxFusion::Sebf, RANK_IOU, ScoreRule::DflRank, false)
        }
        (Some(InferencePreset::Balanced), CheckpointTier::CustomO2m) if unmarked => {
            noted(UNMARKED_BALANCED, sebf_plain)
        }
        (Some(InferencePreset::Balanced), CheckpointTier::CustomO2m) => noted(
            "balanced preset enables model-free SEBF box fusion and skips COCO-fitted dfl-rank for non-COCO checkpoints (pass score=dfl-loop or score=dfl-rank explicitly to override)",
            sebf_plain,
        ),
        (Some(InferencePreset::Balanced), CheckpointTier::IouHeadO2m) => noted(
            "balanced preset enables model-free SEBF box fusion while preserving the checkpoint's native iou_head scoring (skipping COCO-fitted dfl-rank)",
            sebf_plain,
        ),
        (Some(InferencePreset::Balanced), CheckpointTier::O2o) => noted(
            "o2o head is NMS-free (top-k); NMS fusion and score rescoring do not apply (pass head=o2m to use the one-to-many branch)",
            plain,
        ),
        (Some(InferencePreset::Balanced), CheckpointTier::NonStandard) => {
            noted("checkpoint has reg_max < 2; DFL-based fusion and score rescoring are unavailable", plain)
        }
        (Some(InferencePreset::Accurate), CheckpointTier::CocoO2m) => {
            let edges = ov.multi_view.supports_refine_edges();
            if !edges && ov.refine_edges.is_none() {
                notes.push(format!(
                    "refine_edges skipped for accurate preset: RGB edge refinement only applies to single-pass inference (incompatible with {})",
                    ov.multi_view.as_str()
                ));
            }
            (BoxFusion::Sebf, RANK_IOU, ScoreRule::DflRank, edges)
        }
        (Some(InferencePreset::Accurate), CheckpointTier::CustomO2m) if unmarked => {
            noted(UNMARKED_ACCURATE, (BoxFusion::Sebf, RANK_IOU, ScoreRule::DflLoop, false))
        }
        (Some(InferencePreset::Accurate), CheckpointTier::CustomO2m) => noted(
            "accurate preset uses analytical SEBF + dfl-loop for non-COCO checkpoints; COCO-fitted dfl-rank and refine_edges are not auto-enabled (pass them explicitly after validating on your dataset)",
            (BoxFusion::Sebf, RANK_IOU, ScoreRule::DflLoop, false),
        ),
        (Some(InferencePreset::Accurate), CheckpointTier::IouHeadO2m) => noted(
            "accurate preset preserves the checkpoint's native iou_head scoring with model-free SEBF; COCO-fitted dfl-rank and refine_edges are not auto-enabled (pass them explicitly to override)",
            sebf_plain,
        ),
        (Some(InferencePreset::Accurate), CheckpointTier::O2o) => noted(
            "o2o head is NMS-free (top-k); NMS fusion/rescoring do not apply and COCO-fitted refine_edges is not auto-enabled (pass refine_edges=true explicitly for RGB single-pass runs, or head=o2m for NMS post-processing)",
            plain,
        ),
        (Some(InferencePreset::Accurate), CheckpointTier::NonStandard) => noted(
            "checkpoint has reg_max < 2; DFL-based fusion and score rescoring are unavailable, and COCO-fitted refine_edges is not auto-enabled",
            plain,
        ),
        (Some(InferencePreset::Unknown), _) => unreachable!(),
    };

    let preset_set_rank_iou = (iou - RANK_IOU).abs() < 1e-6;
    let preset_set_score = score != ScoreRule::None;

    let mut fusion = pick!(fusion).unwrap_or(fusion);
    let mut score = pick!(score).unwrap_or(score);
    let mut iou = pick!(iou).unwrap_or(iou);
    let refine_edges = pick!(refine_edges).unwrap_or(refine_edges);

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
        config_error_if!(
            !ov.multi_view.supports_refine_edges(),
            "refine_edges cannot be combined with {}; RGB edge refinement only applies to single-pass inference",
            ov.multi_view.as_str()
        );
        crate::predict::check_refinement(true, profile.in_channels)?;
        if tier != CheckpointTier::CocoO2m && ov.edge_table.is_none() {
            notes.push(format!(
                "{EDGE_ADVISORY} {} checkpoint (the built-in table was fitted on COCO 640px o2m + SEBF + DFL-Rank; validate on your dataset)",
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
    if ov.score == Some(ScoreRule::DflRank)
        && ov.rank_table.is_none()
        && tier != CheckpointTier::CocoO2m
        && head == HeadMode::O2m
    {
        notes.push(format!(
            "{RANK_ADVISORY} {} checkpoint (the built-in table was fitted on COCO o2m with reg_max=16 and strides [8, 16, 32])",
            tier.as_str()
        ));
    }

    let resolved = ResolvedInference {
        preset,
        task,
        tier,
        head,
        imgsz,
        rect,
        conf,
        max_det,
        multi_label,
        iou,
        fusion,
        score,
        nms_kind,
        fusion_iou,
        iou_alpha,
        iou_rank_blend,
        rank_table,
        refine_edges,
        edge_max_area_frac,
        edge_table,
        ignore_embedded_tables: ov.ignore_embedded_tables,
        multi_view: ov.multi_view,
        overrides,
        notes,
    };
    resolved.validate(profile)?;
    Ok(resolved)
}

impl ResolvedInference {
    fn validate(&self, profile: &CheckpointProfile) -> Result<()> {
        let (imgsz, task, conf, iou) = (self.imgsz, self.task, self.conf, self.iou);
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
        config_error_if!(!unit(conf), "conf must be in 0..=1, got {conf}");
        config_error_if!(!unit(iou), "iou must be in 0..=1, got {iou}");
        validate_ranking(
            self.fusion_iou,
            self.iou_alpha,
            self.iou_rank_blend,
            self.score,
            self.rank_table.as_deref(),
        )?;
        if self.rank_table.as_deref().is_some_and(LoadedRankTable::is_iou_aware) && !profile.has_iou_head {
            return Err(Error::Config(
                "27-feature IoU rank_table requires a FOLO v2 model with an iou_head".into(),
            ));
        }
        crate::edges::EdgeRefineOptions {
            max_area_frac: self.edge_max_area_frac,
            table: self.edge_table.as_deref(),
        }
        .validate(self.refine_edges)?;
        if self.max_det == 0 {
            return Err(Error::Config("max_det must be at least 1".into()));
        }
        validate_nms_rules(self.nms_kind, self.score, self.fusion)
    }
}
