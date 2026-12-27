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

use folo_vision::fusion::BoxFusion;
use folo_vision::nms::Detection;
use folo_vision::preset::MultiViewMode;
use folo_vision::tta::{TtaConfig, merge_tta_detections, unflip_xyxy_h};

use crate::simd::flip_rgba_h;

use super::options::define_detect_options;
use super::{DetectResult, Detector, Instant, PooledRgb, PooledRgbaWork, TimingAcc, err, ms, validate_rgba};

define_detect_options! {
    /// Per-call options for Test-Time Augmentation ([`Detector::detect_tta`]).
    pub struct TtaDetectOptions(TtaDetectOptionsRaw) {
        /// Also evaluate a horizontally flipped mirror at each scale (default `true`).
        pub hflip: bool = TtaConfig::default().hflip,
        /// Multi-scale multipliers applied to the detector's `imgsz` (default `[0.83, 1.0, 1.17]`).
        pub scales: Vec<f32> = TtaConfig::default().scales,
        /// Cross-view merge IoU threshold in `0..=1` (defaults to resolved `iou` when omitted).
        pub merge_iou: Option<f32> = TtaConfig::default().merge_iou,
        /// Cross-view box fusion rule: `"vote"` (default), `"none"`, `"dfl"`, or `"sebf"`.
        pub merge_fusion: BoxFusion = TtaConfig::default().merge_fusion,
        /// Merge overlapping detections across different classes (default `false`).
        pub class_agnostic: bool = TtaConfig::default().class_agnostic,
    }
}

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
