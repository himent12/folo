//! Test-Time Augmentation ([`Detector::detect_tta`]) for `folo-wasm`.
//!
//! Mirrors [`folo_vision::Predictor::predict_tta`] over browser RGBA inputs:
//! - resolves presets and overrides with [`folo_vision::preset::MultiViewMode::Tta`] (skipping preset
//!   `refine_edges` with an advisory note, and rejecting explicit `refineEdges: true`);
//! - resolves `scales` against the detector's base `imgsz` into unique stride-32 sizes (`32..=8192`);
//! - on the CPU, horizontally mirrors RGBA via SIMD128 `flip_rgba_h` into a reusable scratch buffer (zero
//!   intermediate RGB allocation) and runs each scale through [`Detector::detect_cpu_raw`], matching
//!   `Predictor::predict_tta` bit for bit;
//! - on WebGPU, batches `[orig, flipped]` together per scale through [`Detector::detect_gpu_batch`] without
//!   cloning the pooled original RGB image (compact async candidate readback with OOM split fallback);
//! - un-flips mirrored detections (`unflip_xyxy_h`) and merges all views deterministically via
//!   [`folo_vision::tta::merge_tta_detections`].

use std::collections::BTreeMap;

use folo_api::InferencePreset;
use folo_data::Image;
use folo_vision::PredictConfig;
use folo_vision::fusion::{BoxFusion, ScoreRule};
use folo_vision::model::HeadMode;
use folo_vision::nms::{Detection, NmsKind};
use folo_vision::preset::{CheckpointProfile, MultiViewMode, ResolvedInference};
use folo_vision::tta::{DEFAULT_TTA_SCALES, TtaConfig, merge_tta_detections, unflip_xyxy_h};
use serde::{Deserialize, Deserializer};

use crate::simd::flip_rgba_h;

use super::options::{
    DEFAULT_CONF, DEFAULT_IOU, DEFAULT_MAX_DET, deserialize_opt_head, deserialize_opt_nms_kind,
    deserialize_opt_preset, deserialize_per_class_conf, resolve_call_inference,
};
use super::{
    DetectResult, Detector, Instant, PooledRgb, PooledRgbaWork, TimingAcc, err, ms, nms_from_resolved,
    validate_rgba,
};

/// Per-call options for Test-Time Augmentation ([`Detector::detect_tta`]).
#[derive(Clone, Debug, PartialEq)]
pub struct TtaDetectOptions {
    /// Score threshold in `0..=1` (default `0.25`; fallback for classes absent from `per_class_conf`).
    pub conf: f32,
    /// Per-view NMS IoU threshold in `0..=1` (default `0.7`).
    pub iou: f32,
    /// Maximum detections kept per view and after cross-view merging, at least `1` (default `300`).
    pub max_det: usize,
    /// Optional per-class confidence thresholds (`class_id -> conf`, each finite in `0..=1`).
    pub per_class_conf: Option<BTreeMap<u32, f32>>,
    /// Use inclusive (`score >= conf`) thresholding matching `folo val`'s calibrated F1 operating points
    /// (default `false`: strict `score > conf`).
    pub conf_inclusive: bool,
    /// Also evaluate a horizontally flipped mirror at each scale (default `true`).
    pub hflip: bool,
    /// Multi-scale multipliers applied to the detector's `imgsz` (default `[0.83, 1.0, 1.17]`).
    pub scales: Vec<f32>,
    /// Cross-view merge IoU threshold in `0..=1` (defaults to resolved `iou` when omitted).
    pub merge_iou: Option<f32>,
    /// Cross-view box fusion rule: `"vote"` (default), `"none"`, `"dfl"`, or `"sebf"`.
    pub merge_fusion: BoxFusion,
    /// Merge overlapping detections across different classes (default `false`).
    pub class_agnostic: bool,
    /// Inference preset (`fast`, `balanced`, or `accurate`).
    pub preset: Option<InferencePreset>,
    /// Rectangular stride-32 letterboxing (`Some(false)` forces square; default `true`).
    pub rect: Option<bool>,
    /// Optional evaluation head branch override (`o2m` or `o2o`).
    pub head: Option<HeadMode>,
    /// Optional per-view post-NMS box fusion override.
    pub fusion: Option<BoxFusion>,
    /// Optional per-view box fusion cluster IoU threshold in `0..=1`.
    pub fusion_iou: Option<f32>,
    /// Optional per-view post-NMS score rescoring rule override.
    pub score: Option<ScoreRule>,
    /// Optional per-view NMS suppression rule override.
    pub nms_kind: Option<NmsKind>,
    /// Optional FOLO v2 localization-quality fusion exponent in `[0, 1)`.
    pub iou_alpha: Option<f32>,
    /// Optional post-rank IoU logit calibration blend weight in `0..=1` (requires `iou_alpha == 0.0`).
    pub iou_rank_blend: Option<f32>,
    /// Optional RGB edge refinement flag (explicit `true` is rejected in TTA mode).
    pub refine_edges: Option<bool>,
    /// True when `conf` was supplied explicitly (even if equal to `0.25`).
    pub conf_explicit: bool,
    /// True when `iou` was supplied explicitly (even if equal to `0.70`).
    pub iou_explicit: bool,
    /// True when `max_det` was supplied explicitly (even if equal to `300`).
    pub max_det_explicit: bool,
}

impl Default for TtaDetectOptions {
    fn default() -> Self {
        let def = TtaConfig::default();
        TtaDetectOptions {
            conf: DEFAULT_CONF,
            iou: DEFAULT_IOU,
            max_det: DEFAULT_MAX_DET,
            per_class_conf: None,
            conf_inclusive: false,
            hflip: def.hflip,
            scales: DEFAULT_TTA_SCALES.to_vec(),
            merge_iou: def.merge_iou,
            merge_fusion: def.merge_fusion,
            class_agnostic: def.class_agnostic,
            preset: None,
            rect: None,
            head: None,
            fusion: None,
            fusion_iou: None,
            score: None,
            nms_kind: None,
            iou_alpha: None,
            iou_rank_blend: None,
            refine_edges: None,
            conf_explicit: false,
            iou_explicit: false,
            max_det_explicit: false,
        }
    }
}

#[derive(Deserialize)]
#[serde(default, rename_all = "camelCase")]
struct TtaDetectOptionsRaw {
    conf: Option<f32>,
    iou: Option<f32>,
    max_det: Option<usize>,
    #[serde(default, deserialize_with = "deserialize_per_class_conf")]
    per_class_conf: Option<BTreeMap<u32, f32>>,
    conf_inclusive: bool,
    hflip: bool,
    scales: Vec<f32>,
    merge_iou: Option<f32>,
    merge_fusion: BoxFusion,
    class_agnostic: bool,
    #[serde(default, deserialize_with = "deserialize_opt_preset")]
    preset: Option<InferencePreset>,
    rect: Option<bool>,
    #[serde(default, deserialize_with = "deserialize_opt_head")]
    head: Option<HeadMode>,
    fusion: Option<BoxFusion>,
    fusion_iou: Option<f32>,
    score: Option<ScoreRule>,
    #[serde(default, deserialize_with = "deserialize_opt_nms_kind")]
    nms_kind: Option<NmsKind>,
    iou_alpha: Option<f32>,
    iou_rank_blend: Option<f32>,
    refine_edges: Option<bool>,
}

impl Default for TtaDetectOptionsRaw {
    fn default() -> Self {
        let def = TtaConfig::default();
        Self {
            conf: None,
            iou: None,
            max_det: None,
            per_class_conf: None,
            conf_inclusive: false,
            hflip: def.hflip,
            scales: DEFAULT_TTA_SCALES.to_vec(),
            merge_iou: def.merge_iou,
            merge_fusion: def.merge_fusion,
            class_agnostic: def.class_agnostic,
            preset: None,
            rect: None,
            head: None,
            fusion: None,
            fusion_iou: None,
            score: None,
            nms_kind: None,
            iou_alpha: None,
            iou_rank_blend: None,
            refine_edges: None,
        }
    }
}

impl<'de> Deserialize<'de> for TtaDetectOptions {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = TtaDetectOptionsRaw::deserialize(deserializer)?;
        Ok(TtaDetectOptions {
            conf: raw.conf.unwrap_or(DEFAULT_CONF),
            iou: raw.iou.unwrap_or(DEFAULT_IOU),
            max_det: raw.max_det.unwrap_or(DEFAULT_MAX_DET),
            per_class_conf: raw.per_class_conf,
            conf_inclusive: raw.conf_inclusive,
            hflip: raw.hflip,
            scales: raw.scales,
            merge_iou: raw.merge_iou,
            merge_fusion: raw.merge_fusion,
            class_agnostic: raw.class_agnostic,
            preset: raw.preset,
            rect: raw.rect,
            head: raw.head,
            fusion: raw.fusion,
            fusion_iou: raw.fusion_iou,
            score: raw.score,
            nms_kind: raw.nms_kind,
            iou_alpha: raw.iou_alpha,
            iou_rank_blend: raw.iou_rank_blend,
            refine_edges: raw.refine_edges,
            conf_explicit: raw.conf.is_some(),
            iou_explicit: raw.iou.is_some(),
            max_det_explicit: raw.max_det.is_some(),
        })
    }
}

impl TtaDetectOptions {
    /// Select an inference preset (`fast`, `balanced`, or `accurate`).
    pub fn with_preset(mut self, preset: InferencePreset) -> Self {
        self.preset = Some(preset);
        self
    }

    /// Explicitly override the confidence threshold (even when matching the default `0.25`).
    pub fn with_conf(mut self, conf: f32) -> Self {
        self.conf = conf;
        self.conf_explicit = true;
        self
    }

    /// Explicitly override the per-view NMS IoU threshold (even when matching the legacy default `0.70`).
    pub fn with_iou(mut self, iou: f32) -> Self {
        self.iou = iou;
        self.iou_explicit = true;
        self
    }

    /// Explicitly override the maximum detections per view and after merging (even when matching `300`).
    pub fn with_max_det(mut self, max_det: usize) -> Self {
        self.max_det = max_det;
        self.max_det_explicit = true;
        self
    }

    /// Validate and resolve into a [`TtaConfig`].
    pub fn to_tta_config(&self) -> Result<TtaConfig, String> {
        let tta_cfg = TtaConfig {
            hflip: self.hflip,
            scales: self.scales.clone(),
            merge_iou: self.merge_iou,
            merge_fusion: self.merge_fusion,
            class_agnostic: self.class_agnostic,
            max_det: Some(self.max_det),
        };
        tta_cfg.validate().map_err(err)?;
        Ok(tta_cfg)
    }

    /// Resolve per-view preset and overrides against `profile` using [`MultiViewMode::Tta`].
    pub(crate) fn resolve(
        &self,
        profile: &CheckpointProfile,
        loaded_imgsz: u32,
    ) -> Result<ResolvedInference, String> {
        resolve_call_inference(
            profile,
            loaded_imgsz,
            self.preset,
            self.conf,
            self.conf_explicit,
            self.iou,
            self.iou_explicit,
            self.max_det,
            self.max_det_explicit,
            self.rect,
            self.head,
            self.fusion,
            self.fusion_iou,
            self.score,
            self.nms_kind,
            self.iou_alpha,
            self.iou_rank_blend,
            self.refine_edges,
            MultiViewMode::Tta,
        )
    }
}

fn extend_unflipped(dets: Vec<Detection>, width: u32, out: &mut Vec<Detection>) {
    out.extend(dets.into_iter().map(|d| Detection { bbox: unflip_xyxy_h(d.bbox, width), ..d }));
}

/// Owns the WebGPU TTA view slice (`[orig]` or `[orig, flipped]`) without cloning `orig`, returning `orig`'s RGB
/// buffer to `Detector`'s scratch pool on drop.
struct PooledTtaViews<'a> {
    detector: &'a Detector,
    views: Vec<Image>,
}

impl<'a> PooledTtaViews<'a> {
    fn new(pooled: PooledRgb<'a>, detector: &'a Detector, hflip: bool) -> Self {
        let orig = pooled.into_image();
        let views = if hflip {
            let flipped = orig.oriented(2);
            vec![orig, flipped]
        } else {
            vec![orig]
        };
        PooledTtaViews { detector, views }
    }

    fn as_slice(&self) -> &[Image] {
        &self.views
    }
}

impl Drop for PooledTtaViews<'_> {
    fn drop(&mut self) {
        if let Some(orig) = self.views.drain(..).next() {
            self.detector.return_rgb_buffer(orig.data);
        }
    }
}

impl Detector {
    /// Detect objects using Test-Time Augmentation (multi-scale and/or horizontal-flip ensembling).
    pub async fn detect_tta(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
        opts: TtaDetectOptions,
    ) -> Result<DetectResult, String> {
        let t0 = Instant::now();
        validate_rgba(rgba, width, height)?;
        let tta_cfg = opts.to_tta_config()?;
        let profile = self.checkpoint_profile();
        let resolved = opts.resolve(&profile, self.base_cfg.imgsz)?;
        let nms = nms_from_resolved(&resolved, opts.per_class_conf, opts.conf_inclusive)?;
        let cfg = resolved.predict_config();
        let mut effective = resolved.to_api();
        let imgszs = tta_cfg.resolve_imgszs(cfg.imgsz).map_err(err)?;

        // Single unflipped view: degrade cleanly to one pass at that size, skipping cross-view merge.
        if !tta_cfg.hflip && imgszs.len() == 1 {
            let single_cfg = PredictConfig { imgsz: imgszs[0], ..cfg };
            effective.imgsz = imgszs[0];
            return self
                .detect_single_with_cfg(rgba, width, height, &single_cfg, &nms, false, effective, t0)
                .await;
        }

        let mut timing = TimingAcc::default();
        let mut all_dets: Vec<Detection> = Vec::new();

        if let Some(ctx) = &self.gpu {
            let t_rgb = Instant::now();
            let pooled = PooledRgb::new(self, rgba, width, height)?;
            let views = PooledTtaViews::new(pooled, self, tta_cfg.hflip);
            timing.pre += ms(t_rgb);

            for &imgsz in &imgszs {
                let scale_cfg = PredictConfig { imgsz, ..cfg.clone() };
                let (mut preds, t) =
                    self.detect_gpu_batch(ctx, views.as_slice(), &scale_cfg, &nms, false).await?;
                timing.add(t);

                let t_collect = Instant::now();
                if tta_cfg.hflip {
                    let flip_dets = preds.pop().expect("two views in, two out");
                    let orig_dets = preds.pop().expect("two views in, two out");
                    all_dets.extend(orig_dets);
                    extend_unflipped(flip_dets, width, &mut all_dets);
                } else {
                    all_dets.extend(preds.pop().expect("one view in, one out"));
                }
                timing.post += ms(t_collect);
            }
        } else {
            // Direct CPU RGBA path: reuse `scratch.rgba_work` for the horizontally flipped RGBA image.
            let flipped_rgba = tta_cfg.hflip.then(|| {
                let t_flip = Instant::now();
                let mut work = PooledRgbaWork::take(self);
                flip_rgba_h(rgba, width, height, &mut work.buf);
                timing.pre += ms(t_flip);
                work
            });

            for &imgsz in &imgszs {
                let t_orig = Instant::now();
                let (orig_dets, t) = self.detect_cpu_raw(
                    rgba,
                    width,
                    height,
                    imgsz,
                    cfg.rect,
                    resolved.head,
                    cfg.iou_alpha,
                    false,
                    &nms,
                    t_orig,
                )?;
                timing.add(t);
                all_dets.extend(orig_dets);

                if let Some(fl) = &flipped_rgba {
                    let t_fl = Instant::now();
                    let (flip_dets, t) = self.detect_cpu_raw(
                        &fl.buf,
                        width,
                        height,
                        imgsz,
                        cfg.rect,
                        resolved.head,
                        cfg.iou_alpha,
                        false,
                        &nms,
                        t_fl,
                    )?;
                    timing.add(t);
                    let t_unflip = Instant::now();
                    extend_unflipped(flip_dets, width, &mut all_dets);
                    timing.post += ms(t_unflip);
                }
            }
        }

        let t_merge = Instant::now();
        let detections =
            merge_tta_detections(all_dets, width, height, &tta_cfg, cfg.iou, cfg.max_det).map_err(err)?;
        timing.post += ms(t_merge);

        Ok(self.build_result(width, height, detections, timing.finish(), effective))
    }
}
