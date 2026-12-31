//! Prediction configuration, timing breakdown, prediction output, and precision types.

use std::sync::Arc;

use folo_core::{DType, Device};
use serde::{Deserialize, Serialize};

use crate::edges::LoadedEdgeTable;
use crate::error::{Error, Result};
use crate::fusion::{BoxFusion, FUSION_IOU, LoadedRankTable, ScoreRule};
use crate::model::HeadMode;
use crate::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use crate::nms::{Detection, NmsConfig, NmsKind};

/// Prediction settings; defaults are MODEL.md §9.3's `predict` column at `imgsz = 640`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PredictConfig {
    /// Target size `S` of the letterbox (a multiple of 32).
    pub imgsz: u32,
    /// Score threshold.
    pub conf: f32,
    /// NMS IoU threshold.
    pub iou: f32,
    /// Detections kept per image.
    pub max_det: usize,
    /// Pad only to the next multiple of 32 (`rect`, default) instead of `S × S`.
    pub rect: bool,
    /// Head branch (`None`: model default; `o2m` forces NMS; `o2o` requires an `o2o` head).
    pub head: Option<HeadMode>,
    /// Refine each kept box from its NMS cluster ([`NmsConfig::fusion`]).
    pub fusion: BoxFusion,
    /// Cluster IoU of [`PredictConfig::fusion`].
    pub fusion_iou: f32,
    /// How kept boxes are re-scored ([`NmsConfig::score`]).
    pub score: ScoreRule,
    /// NMS suppression rule ([`NmsKind::Standard`] by default).
    #[serde(default, skip_serializing_if = "NmsKind::is_standard")]
    pub nms_kind: NmsKind,
    /// FOLO v2 localization-quality fusion exponent `alpha` in `[0, 1)` (`p_cls^(1 - alpha) * p_iou^alpha`, default `0.5`).
    pub iou_alpha: f32,
    /// Optional post-rescoring localization-quality logit blend `beta` in `[0, 1]` (`0.0` disables; see [`NmsConfig::iou_rank_blend`]).
    #[serde(default, skip_serializing_if = "crate::is_zero_f32")]
    pub iou_rank_blend: f32,
    /// Opt-in horizontal-flip Test-Time Augmentation: evaluate both original and horizontally
    /// flipped views (`2` views on single-scale, `2 × K` views on pyramid/paired schedules) and
    /// merge detections symmetrically (`false` by default; zero overhead when disabled).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub tta_hflip: bool,
    /// Keep only these class ids ([`NmsConfig::classes`]: filtered before NMS; `None` keeps every class).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub classes: Option<Vec<u32>>,
    /// Let boxes of different classes suppress each other ([`NmsConfig::agnostic`]; an `o2o` head runs no NMS).
    ///
    /// Tiled and multi-scale runs merge their passes by [`crate::TileConfig::class_agnostic`] and
    /// [`crate::TtaConfig::class_agnostic`], so set those as well.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub agnostic: bool,
    /// Optional runtime JSON-loaded DFL-Rank readout table (`None` uses embedded then built-in 25-feature COCO weights).
    #[serde(skip)]
    pub rank_table: Option<Arc<LoadedRankTable>>,
    /// Skip checkpoint calibration tables. Explicit tables still take precedence.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub ignore_embedded_tables: bool,
    /// Optional scale gate for RGB Box-Edges refinement (`(0.0, 1.0]`; `None` refines all eligible boxes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edge_max_area_frac: Option<f32>,
    /// Optional runtime JSON-loaded Box-Edges coefficient table (`None` uses embedded then built-in COCO weights).
    #[serde(skip)]
    pub edge_table: Option<Arc<LoadedEdgeTable>>,
}

impl Default for PredictConfig {
    fn default() -> Self {
        PredictConfig {
            imgsz: 640,
            conf: 0.25,
            iou: 0.7,
            max_det: 300,
            rect: true,
            head: None,
            fusion: BoxFusion::None,
            fusion_iou: FUSION_IOU,
            score: ScoreRule::None,
            nms_kind: NmsKind::Standard,
            iou_alpha: DEFAULT_IOU_FUSION_ALPHA,
            iou_rank_blend: 0.0,
            tta_hflip: false,
            classes: None,
            agnostic: false,
            rank_table: None,
            edge_max_area_frac: None,
            edge_table: None,
            ignore_embedded_tables: false,
        }
    }
}

/// Validate NMS suppression kind against score rescoring and box fusion rules (shared by `PredictConfig` and `ValConfig`).
pub(crate) fn validate_nms_rules(nms_kind: NmsKind, score: ScoreRule, fusion: BoxFusion) -> Result<()> {
    if let Some(sigma) = nms_kind.gaussian_sigma()
        && (!sigma.is_finite() || sigma <= 0.0)
    {
        return Err(Error::Config(format!("Gaussian NMS sigma must be finite and > 0; got {sigma}")));
    }
    if nms_kind.is_soft() && (score != ScoreRule::None || fusion.wants_owner()) {
        return Err(Error::Config(
            "cannot combine Soft-NMS or Matrix-NMS with ScoreRule rescoring or exclusive-cluster box fusion \
             (BoxFusion::Sebf / BoxFusion::W2; score-decaying NMS has no hard suppression clusters)"
                .into(),
        ));
    }
    Ok(())
}

/// Check scoring options before considering the capabilities of a particular detector.
pub(crate) fn validate_ranking(
    fusion_iou: f32,
    iou_alpha: f32,
    iou_rank_blend: f32,
    score: ScoreRule,
    rank_table: Option<&LoadedRankTable>,
) -> Result<()> {
    config_error_if!(!(0.0..=1.0).contains(&fusion_iou), "fusion_iou must be in 0..=1, got {fusion_iou}");
    config_error_if!(!(0.0..1.0).contains(&iou_alpha), "iou_alpha must be in [0, 1), got {iou_alpha}");
    config_error_if!(
        !(0.0..=1.0).contains(&iou_rank_blend),
        "iou_rank_blend must be in 0..=1, got {iou_rank_blend}"
    );
    config_error_if!(
        iou_rank_blend > 0.0 && iou_alpha > 0.0,
        "iou_rank_blend ({iou_rank_blend}) requires iou_alpha == 0.0, got iou_alpha = {iou_alpha}"
    );
    if let Some(table) = rank_table {
        config_error_if!(
            score != ScoreRule::DflRank,
            "rank_table requires score == ScoreRule::DflRank, got {}",
            score.as_str()
        );
        config_error_if!(
            table.is_iou_aware() && iou_alpha > 0.0,
            "27-feature IoU rank_table requires iou_alpha == 0.0, got iou_alpha = {iou_alpha}"
        );
    }
    Ok(())
}

impl PredictConfig {
    /// Builder attaching a runtime Box-Edges coefficient table ([`LoadedEdgeTable`]).
    pub fn with_edge_table(mut self, edge_table: Arc<LoadedEdgeTable>) -> Self {
        self.edge_table = Some(edge_table);
        self
    }

    pub(crate) fn validate(&self) -> Result<()> {
        config_error_if!(
            self.imgsz == 0 || !self.imgsz.is_multiple_of(32) || self.imgsz > 8192,
            "imgsz must be a multiple of 32 in 32..=8192, got {}",
            self.imgsz
        );
        config_error_if!(
            !(0.0..=1.0).contains(&self.conf) || !(0.0..=1.0).contains(&self.iou),
            "conf and iou must be in 0..=1, got {} and {}",
            self.conf,
            self.iou
        );
        validate_ranking(
            self.fusion_iou,
            self.iou_alpha,
            self.iou_rank_blend,
            self.score,
            self.rank_table.as_deref(),
        )?;
        // Direct prediction can request edge refinement at call time.
        self.edge_options().validate(true)?;
        if self.max_det == 0 {
            return Err(Error::Config("max_det must be at least 1".into()));
        }
        validate_nms_rules(self.nms_kind, self.score, self.fusion)
    }

    pub(super) fn edge_options(&self) -> crate::edges::EdgeRefineOptions<'_> {
        crate::edges::EdgeRefineOptions {
            max_area_frac: self.edge_max_area_frac,
            table: self.edge_table.as_deref(),
        }
    }

    pub(super) fn nms(&self) -> NmsConfig {
        NmsConfig {
            conf: self.conf,
            iou: self.iou,
            max_det: self.max_det,
            classes: self.classes.clone(),
            agnostic: self.agnostic,
            fusion: self.fusion,
            fusion_iou: self.fusion_iou,
            score: self.score,
            nms_kind: self.nms_kind,
            iou_rank_blend: self.iou_rank_blend,
            rank_table: self.rank_table.clone(),
            ..NmsConfig::default()
        }
    }
}

/// Wall time of a prediction in milliseconds (`docs/API.md` `timing`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Timing {
    /// Letterbox and conversion to the input tensor.
    pub preprocess_ms: f64,
    /// Forward pass.
    pub inference_ms: f64,
    /// Decode of head outputs, readback, NMS and rescale.
    pub postprocess_ms: f64,
    /// Sum of the above.
    pub total_ms: f64,
}

impl Timing {
    /// A timing from its three parts (`total_ms` is their sum).
    pub fn new(pre: f64, inf: f64, post: f64) -> Self {
        Timing { preprocess_ms: pre, inference_ms: inf, postprocess_ms: post, total_ms: pre + inf + post }
    }

    /// Convert to `docs/API.md`'s [`folo_api::Timing`].
    pub fn to_api(self) -> folo_api::Timing {
        folo_api::Timing {
            preprocess_ms: self.preprocess_ms,
            inference_ms: self.inference_ms,
            postprocess_ms: self.postprocess_ms,
            total_ms: self.total_ms,
        }
    }
}

/// The detections of one image.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Prediction {
    /// Original width.
    pub width: u32,
    /// Original height.
    pub height: u32,
    /// Detections in original-image pixels, highest score first.
    pub detections: Vec<Detection>,
    /// Wall time (for a batch: the batch's time divided by its size).
    pub timing: Timing,
}

impl Prediction {
    /// The detections as `docs/API.md` `ScoredBox`es, naming each class from `classes`.
    pub fn scored_boxes(&self, classes: &[String]) -> Vec<folo_api::ScoredBox> {
        self.detections
            .iter()
            .map(|d| folo_api::ScoredBox {
                class: d.class,
                name: classes.get(d.class as usize).cloned().unwrap_or_else(|| format!("class{}", d.class)),
                score: d.score,
                x1: d.bbox.x1,
                y1: d.bbox.y1,
                x2: d.bbox.x2,
                y2: d.bbox.y2,
            })
            .collect()
    }
}

/// The numeric precision a [`super::Predictor`] runs in (`docs/API.md` `precision`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Precision {
    /// f32 weights and activations (every device).
    #[default]
    F32,
    /// f16 weights and activations with f32 accumulation (a GPU with `shader-f16`).
    F16,
}

impl Precision {
    /// `"f32"` or `"f16"`.
    pub fn as_str(self) -> &'static str {
        match self {
            Precision::F32 => "f32",
            Precision::F16 => "f16",
        }
    }

    /// The tensor dtype of the weights and activations.
    pub fn dtype(self) -> DType {
        match self {
            Precision::F32 => DType::F32,
            Precision::F16 => DType::F16,
        }
    }
}

impl std::fmt::Display for Precision {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for Precision {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "f32" | "fp32" | "float32" => Ok(Precision::F32),
            "f16" | "fp16" | "half" | "float16" => Ok(Precision::F16),
            other => Err(Error::Config(format!("precision must be f32 or f16, got `{other}`"))),
        }
    }
}

/// Why f16 inference cannot run on `device` (so it falls back to f32), or `None` when it can.
pub fn f16_unavailable(device: Device) -> Option<String> {
    if device.is_cpu() {
        return Some("f16 inference needs a GPU; running in f32 on the CPU".into());
    }
    (!folo_core::backend::computes_f16(device)).then(|| {
        format!("{device} has no f16 compute (the adapter lacks shader-f16, or FOLO_GPU_NO_F16 is set); running in f32")
    })
}
