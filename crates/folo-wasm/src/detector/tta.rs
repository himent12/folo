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
use folo_vision::fusion::{BoxFusion, ScoreRule};
use folo_vision::model::HeadMode;
use folo_vision::nms::{Detection, NmsKind};
use folo_vision::preset::MultiViewMode;
use folo_vision::tta::{TtaConfig, merge_tta_detections, unflip_xyxy_h};
use serde::{Deserialize, Deserializer};

use crate::simd::flip_rgba_h;

use super::options::{
    deserialize_name, deserialize_opt_nms_kind, deserialize_per_class_conf, impl_detect_options,
};
use super::{DetectResult, Detector, Instant, PooledRgb, PooledRgbaWork, TimingAcc, err, ms, validate_rgba};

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
    #[serde(default, deserialize_with = "deserialize_name")]
    preset: Option<InferencePreset>,
    rect: Option<bool>,
    #[serde(default, deserialize_with = "deserialize_name")]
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
            scales: def.scales,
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

impl_detect_options!(
    TtaDetectOptions,
    TtaDetectOptionsRaw,
    hflip,
    scales,
    merge_iou,
    merge_fusion,
    class_agnostic
);

impl TtaDetectOptions {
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
}

fn extend_unflipped(dets: Vec<Detection>, width: u32, out: &mut Vec<Detection>) {
    out.extend(dets.into_iter().map(|d| Detection { bbox: unflip_xyxy_h(d.bbox, width), ..d }));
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
        let (mut resolved, nms) = opts.into_call().prepare(self, MultiViewMode::Tta)?;
        let imgszs = tta_cfg.resolve_imgszs(resolved.imgsz).map_err(err)?;

        // Single unflipped view: degrade cleanly to one pass at that size, skipping cross-view merge.
        if !tta_cfg.hflip && imgszs.len() == 1 {
            resolved.imgsz = imgszs[0];
            return self.detect_single_resolved(rgba, width, height, &resolved, &nms, t0).await;
        }

        let effective = resolved.to_api();
        let mut timing = TimingAcc::default();
        let mut all_dets: Vec<Detection> = Vec::new();

        if let Some(ctx) = &self.gpu {
            let mut cfg = resolved.predict_config();
            let t_rgb = Instant::now();
            let views = PooledRgb::new(&self.scratch, rgba, width, height, tta_cfg.hflip);
            timing.pre += ms(t_rgb);

            for &imgsz in &imgszs {
                cfg.imgsz = imgsz;
                let (mut preds, t) = self.detect_gpu_batch(ctx, views.as_slice(), &cfg, &nms).await?;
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
                resolved.imgsz = imgsz;
                let t_orig = Instant::now();
                let (orig_dets, t) = self.detect_cpu_raw(rgba, width, height, &resolved, &nms, t_orig)?;
                timing.add(t);
                all_dets.extend(orig_dets);

                if let Some(fl) = &flipped_rgba {
                    let t_fl = Instant::now();
                    let (flip_dets, t) =
                        self.detect_cpu_raw(&fl.buf, width, height, &resolved, &nms, t_fl)?;
                    timing.add(t);
                    let t_unflip = Instant::now();
                    extend_unflipped(flip_dets, width, &mut all_dets);
                    timing.post += ms(t_unflip);
                }
            }
        }

        let t_merge = Instant::now();
        let detections =
            merge_tta_detections(all_dets, width, height, &tta_cfg, resolved.iou, resolved.max_det)
                .map_err(err)?;
        timing.post += ms(t_merge);

        Ok(self.build_result(width, height, detections, timing.finish(), effective))
    }
}
