//! Test-Time Augmentation ([`Detector::detect_tta`]) for `folo-wasm`.
//!
//! Mirrors [`folo_vision::Predictor::predict_tta`] over browser RGBA inputs:
//! - resolves `scales` against the detector's base `imgsz` into unique stride-32 sizes (`32..=8192`);
//! - on the CPU, horizontally mirrors RGBA via SIMD128 `flip_rgba_h` into a reusable scratch buffer (zero
//!   intermediate RGB allocation) and runs each scale through [`Detector::detect_cpu_raw`], matching
//!   `Predictor::predict_tta` bit for bit;
//! - on WebGPU, batches `[orig, flipped]` together per scale through [`Detector::detect_gpu_batch`] without
//!   cloning the pooled original RGB image (compact async candidate readback with OOM split fallback);
//! - un-flips mirrored detections (`unflip_xyxy_h`) and merges all views deterministically via
//!   [`folo_vision::tta::merge_tta_detections`].

use folo_data::Image;
use folo_vision::nms::Detection;
use folo_vision::tta::{merge_tta_detections, unflip_xyxy_h};

use crate::simd::flip_rgba_h;

use super::{
    DetectResult, Detector, Instant, PooledRgb, PooledRgbaWork, TimingAcc, TtaDetectOptions, err, ms,
    validate_rgba,
};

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
        let (cfg, nms) = self.build_predict_and_nms(
            opts.conf,
            opts.iou,
            opts.max_det,
            opts.per_class_conf,
            opts.conf_inclusive,
            self.base_cfg.imgsz,
        )?;
        let imgszs = tta_cfg.resolve_imgszs(self.base_cfg.imgsz).map_err(err)?;

        // Single unflipped view: degrade cleanly to one pass at that size, skipping cross-view merge.
        if !tta_cfg.hflip && imgszs.len() == 1 {
            let single_cfg = self.predict_config(opts.conf, opts.iou, opts.max_det, imgszs[0])?;
            return self.detect_single_with_cfg(rgba, width, height, &single_cfg, &nms, t0).await;
        }

        let mut timing = TimingAcc::default();
        let mut all_dets: Vec<Detection> = Vec::new();

        if let Some(ctx) = &self.gpu {
            let t_rgb = Instant::now();
            let pooled = PooledRgb::new(self, rgba, width, height)?;
            let views = PooledTtaViews::new(pooled, self, tta_cfg.hflip);
            timing.pre += ms(t_rgb);

            for &imgsz in &imgszs {
                let scale_cfg = self.predict_config(opts.conf, opts.iou, opts.max_det, imgsz)?;
                let (mut preds, t) = self.detect_gpu_batch(ctx, views.as_slice(), &scale_cfg, &nms).await?;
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
                let (orig_dets, t) =
                    self.detect_cpu_raw(rgba, width, height, imgsz, cfg.rect, &nms, t_orig)?;
                timing.add(t);
                all_dets.extend(orig_dets);

                if let Some(fl) = &flipped_rgba {
                    let t_fl = Instant::now();
                    let (flip_dets, t) =
                        self.detect_cpu_raw(&fl.buf, width, height, imgsz, cfg.rect, &nms, t_fl)?;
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

        Ok(self.build_result(width, height, detections, timing.finish()))
    }
}
