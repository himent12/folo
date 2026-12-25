//! Test-Time Augmentation (TTA) over [`crate::Predictor`].

pub(crate) mod paired;
mod pyramid;

use std::ops::Range;
use std::path::Path;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

#[cfg(target_arch = "wasm32")]
use web_time::Instant;

use folo_core::Tensor;
use folo_data::Image;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::boxes::Xyxy;
use crate::error::{Error, Result};
use crate::fusion::BoxFusion;
use crate::nms::Detection;
use crate::predict::{
    NmsOverride, Prediction, Predictor, Timing, add_preds_timing, ms, one_canvas, upload_images_on_device,
};
use crate::tile::{MergeOptions, TileConfig, TileMergeMetric, check_image, check_unit, merge_detections};

/// Default multi-scale factors for Test-Time Augmentation (`[0.83, 1.0, 1.17]`).
pub const DEFAULT_TTA_SCALES: &[f32] = &[0.83, 1.0, 1.17];
const MIN_IMGSZ: u32 = 32;
const MAX_IMGSZ: u32 = 8192;

/// Settings for Test-Time Augmentation ([`Predictor::predict_tta`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TtaConfig {
    /// Also evaluate a horizontally flipped copy of every image at each scale.
    pub hflip: bool,
    /// Multi-scale multipliers applied to [`crate::PredictConfig::imgsz`] (rounded to stride 32, deduplicated).
    pub scales: Vec<f32>,
    /// IoU threshold in `[0.0, 1.0]` used to merge detections across augmented views (`None` inherits `PredictConfig::iou`).
    pub merge_iou: Option<f32>,
    /// Cross-view box refinement ([`BoxFusion::Vote`] by default).
    pub merge_fusion: BoxFusion,
    /// Merge across different classes (`false`: class-aware).
    pub class_agnostic: bool,
    /// Maximum merged detections kept per image (`None` inherits `PredictConfig::max_det`).
    pub max_det: Option<usize>,
}

impl Default for TtaConfig {
    fn default() -> Self {
        TtaConfig {
            hflip: true,
            scales: DEFAULT_TTA_SCALES.to_vec(),
            merge_iou: None,
            merge_fusion: BoxFusion::Vote,
            class_agnostic: false,
            max_det: None,
        }
    }
}

impl TtaConfig {
    /// Fast 2-view horizontal-flip TTA at native `imgsz` (`scales = [1.0]`, `hflip = true`).
    pub fn flip_only() -> Self {
        TtaConfig { hflip: true, scales: vec![1.0], ..Self::default() }
    }

    /// Multi-scale + horizontal-flip TTA with custom `scales`.
    pub fn multi_scale(scales: Vec<f32>) -> Self {
        TtaConfig { hflip: true, scales, ..Self::default() }
    }

    /// Validate all fields independent of a specific `imgsz`.
    pub fn validate(&self) -> Result<()> {
        if self.scales.is_empty() {
            return Err(Error::Config("tta scales must not be empty".into()));
        }
        for &s in &self.scales {
            if !s.is_finite() || s <= 0.0 {
                return Err(Error::Config(format!("tta scales must be finite and positive, got {s}")));
            }
        }
        if let Some(iou) = self.merge_iou {
            check_unit("tta merge_iou", iou, true)?;
        }
        if self.max_det == Some(0) {
            return Err(Error::Config("tta max_det must be at least 1".into()));
        }
        Ok(())
    }

    /// Resolve `self.scales` against `base_imgsz` into unique stride-32 inference sizes in `32..=8192`.
    pub fn resolve_imgszs(&self, base_imgsz: u32) -> Result<Vec<u32>> {
        self.validate()?;
        if !(MIN_IMGSZ..=MAX_IMGSZ).contains(&base_imgsz) || !base_imgsz.is_multiple_of(32) {
            return Err(Error::Config(format!(
                "base imgsz must be a multiple of 32 in {MIN_IMGSZ}..={MAX_IMGSZ}, got {base_imgsz}"
            )));
        }
        let mut sizes = Vec::with_capacity(self.scales.len());
        for &scale in &self.scales {
            let rounded = ((base_imgsz as f64) * (scale as f64) / 32.0).round() * 32.0;
            if !rounded.is_finite() || rounded < MIN_IMGSZ as f64 || rounded > MAX_IMGSZ as f64 {
                return Err(Error::Config(format!(
                    "tta scale {scale} on imgsz {base_imgsz} resolves outside {MIN_IMGSZ}..={MAX_IMGSZ} ({rounded})"
                )));
            }
            let sz = rounded as u32;
            if !sizes.contains(&sz) {
                sizes.push(sz);
            }
        }
        Ok(sizes)
    }
}

/// Optional inference-time extensions (`tta` and `tile` are mutually exclusive).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PredictOptions {
    /// Test-Time Augmentation (multi-scale and/or horizontal-flip ensembling).
    pub tta: Option<TtaConfig>,
    /// SAHI tiled inference for small objects in large images.
    pub tile: Option<TileConfig>,
}

impl PredictOptions {
    /// Options with Test-Time Augmentation enabled.
    pub fn with_tta(tta: TtaConfig) -> Self {
        PredictOptions { tta: Some(tta), tile: None }
    }

    /// Options with SAHI tiled inference enabled.
    pub fn with_tile(tile: TileConfig) -> Self {
        PredictOptions { tta: None, tile: Some(tile) }
    }

    /// Validate all configured options against `base_imgsz`.
    pub fn validate(&self, base_imgsz: u32) -> Result<()> {
        if self.tta.is_some() && self.tile.is_some() {
            return Err(Error::Config(
                "PredictOptions cannot combine `tta` and `tile`; enable either TTA or tiled inference".into(),
            ));
        }
        if let Some(tta) = &self.tta {
            tta.resolve_imgszs(base_imgsz)?;
        }
        if let Some(tile) = &self.tile {
            tile.validate()?;
        }
        Ok(())
    }
}

/// Map a box from a horizontally flipped `img_w`-wide image back to original pixel coordinates.
#[inline]
pub fn unflip_xyxy_h(bbox: Xyxy, img_w: u32) -> Xyxy {
    let fw = img_w as f32;
    let x1 = if bbox.x2.is_finite() { (fw - bbox.x2).clamp(0.0, fw) } else { f32::NAN };
    let x2 = if bbox.x1.is_finite() { (fw - bbox.x1).clamp(0.0, fw) } else { f32::NAN };
    Xyxy::new(x1, bbox.y1, x2, bbox.y2)
}

/// Merge detections gathered across augmented TTA views in original-image pixel coordinates.
pub fn merge_tta_detections(
    dets: Vec<Detection>,
    img_w: u32,
    img_h: u32,
    cfg: &TtaConfig,
    default_iou: f32,
    default_max_det: usize,
) -> Result<Vec<Detection>> {
    cfg.validate()?;
    merge_detections(
        dets,
        img_w,
        img_h,
        MergeOptions {
            metric: TileMergeMetric::Iou,
            threshold: cfg.merge_iou.unwrap_or(default_iou),
            fusion: cfg.merge_fusion,
            class_agnostic: cfg.class_agnostic,
            max_det: cfg.max_det.unwrap_or(default_max_det),
        },
    )
}

fn run_range_with_oom_fallback<T>(
    range: Range<usize>,
    run_chunk: &mut impl FnMut(Range<usize>) -> Result<Vec<T>>,
) -> Result<Vec<T>> {
    match run_chunk(range.clone()) {
        Ok(out) => Ok(out),
        Err(e) if range.len() > 1 && e.is_gpu_out_of_memory() => {
            let mid = range.start + range.len() / 2;
            let mut left = run_range_with_oom_fallback(range.start..mid, run_chunk)?;
            left.extend(run_range_with_oom_fallback(mid..range.end, run_chunk)?);
            Ok(left)
        }
        Err(e) => Err(e),
    }
}

/// Execute `views`, recursively splitting in half on GPU OOM / buffer-limit errors.
pub(crate) fn run_views_with_oom_fallback<T>(
    views: &[&Image],
    run_chunk: &mut impl FnMut(&[&Image]) -> Result<Vec<T>>,
) -> Result<Vec<T>> {
    run_range_with_oom_fallback(0..views.len(), &mut |r| run_chunk(&views[r]))
}

fn run_scale_with_resident_fallback<T, U>(
    uploaded: &mut Option<U>,
    run_uploaded: impl FnOnce(&U) -> Result<T>,
    mut release_memory: impl FnMut(),
    run_host: impl FnOnce() -> Result<T>,
) -> Result<T> {
    if let Some(dev) = uploaded.as_ref() {
        match run_uploaded(dev) {
            Ok(out) => return Ok(out),
            Err(e) if e.is_gpu_out_of_memory() => {
                *uploaded = None;
                release_memory();
            }
            Err(e) => return Err(e),
        }
    }
    run_host()
}

/// Original RGB images and their optional device copies for a sequence of
/// scales. Keep the slices together so a retry uses the same image order.
pub(crate) struct ScaledViews<'a> {
    model: &'a Predictor,
    images: &'a [&'a Image],
    uploaded: Option<Vec<Tensor>>,
}

impl<'a> ScaledViews<'a> {
    pub(crate) fn new(model: &'a Predictor, images: &'a [&'a Image], count: usize) -> Result<(Self, f64)> {
        let (uploaded, ms) = model.upload_tta_views_once(images, count)?;
        Ok((Self { model, images, uploaded }, ms))
    }

    /// Each input needs at most one more pass. Group images by scale, moving
    /// their resident handles. On OOM discard future uploads as well, so the
    /// host retry can reclaim the complete batch.
    pub(crate) fn finish_selected(
        self,
        choices: &[Option<usize>],
        views: paired::ViewSet,
        nms: &NmsOverride,
    ) -> Result<Vec<Option<Prediction>>> {
        assert_eq!(self.images.len(), choices.len());
        let mut pending = self.uploaded.map(|all| {
            all.into_iter().zip(choices).map(|(t, slot)| slot.is_some().then_some(t)).collect::<Vec<_>>()
        });
        let mut out: Vec<_> = (0..choices.len()).map(|_| None).collect();
        for (slot, (size, mirror)) in views.iter().enumerate().skip(views.fixed_count()) {
            let ids: Vec<_> =
                choices.iter().enumerate().filter_map(|(i, &s)| (s == Some(slot)).then_some(i)).collect();
            if ids.is_empty() {
                continue;
            }
            let images: Vec<_> = ids.iter().map(|&i| self.images[i]).collect();
            let uploaded = pending
                .as_mut()
                .map(|all| ids.iter().map(|&i| all[i].take().expect("one extra pass")).collect());
            let mut pass = ScaledViews { model: self.model, images: &images, uploaded };
            let rows = pass.run_releasing(false, [size; 2], nms, mirror.is_some(), || pending = None)?;
            assert_eq!(ids.len(), rows.len());
            for (i, row) in ids.into_iter().zip(rows) {
                out[i] = Some(row);
            }
        }
        Ok(out)
    }

    /// Run both unflipped and horizontally mirrored passes for every image's selected extra slot.
    pub(crate) fn finish_selected_hflip(
        self,
        choices: &[Option<usize>],
        views: paired::ViewSet,
        nms: &NmsOverride,
    ) -> Result<Vec<Option<(Prediction, Prediction)>>> {
        assert_eq!(self.images.len(), choices.len());
        let mut pending = self.uploaded.map(|all| {
            all.into_iter().zip(choices).map(|(t, slot)| slot.is_some().then_some(t)).collect::<Vec<_>>()
        });
        let mut out: Vec<_> = (0..choices.len()).map(|_| None).collect();
        for (slot, (size, _)) in views.iter().enumerate().skip(views.fixed_count()) {
            let ids: Vec<_> =
                choices.iter().enumerate().filter_map(|(i, &s)| (s == Some(slot)).then_some(i)).collect();
            if ids.is_empty() {
                continue;
            }
            let images: Vec<_> = ids.iter().map(|&i| self.images[i]).collect();
            let uploaded = pending
                .as_mut()
                .map(|all| ids.iter().map(|&i| all[i].take().expect("one extra pass")).collect());
            let mut pass = ScaledViews { model: self.model, images: &images, uploaded };
            let orig = pass.run_releasing(false, [size; 2], nms, false, || pending = None)?;
            let flip = pass.run_releasing(false, [size; 2], nms, true, || pending = None)?;
            assert_eq!((ids.len(), orig.len()), (flip.len(), ids.len()));
            for ((i, a), b) in ids.into_iter().zip(orig).zip(flip) {
                out[i] = Some((a, b));
            }
        }
        Ok(out)
    }

    pub(crate) fn run(
        &mut self,
        rect: bool,
        size: u32,
        nms: &NmsOverride,
        mirror: bool,
    ) -> Result<Vec<Prediction>> {
        self.run_canvas(rect, [size; 2], nms, mirror)
    }

    pub(crate) fn run_canvas(
        &mut self,
        rect: bool,
        target: [u32; 2],
        nms: &NmsOverride,
        mirror: bool,
    ) -> Result<Vec<Prediction>> {
        self.run_releasing(rect, target, nms, mirror, || {})
    }

    fn run_releasing(
        &mut self,
        rect: bool,
        target: [u32; 2],
        nms: &NmsOverride,
        mirror: bool,
        mut release_other: impl FnMut(),
    ) -> Result<Vec<Prediction>> {
        let model = self.model;
        let images = self.images;
        run_scale_with_resident_fallback(
            &mut self.uploaded,
            |dev| {
                run_range_with_oom_fallback(0..images.len(), &mut |r| {
                    model.run_uploaded_with_canvas(
                        &dev[r.clone()],
                        &images[r],
                        rect,
                        target,
                        Some(nms),
                        mirror,
                    )
                })
            },
            || {
                release_other();
                model.release_gpu_mem()
            },
            || {
                run_views_with_oom_fallback(images, &mut |chunk| {
                    model.run_chunks(chunk, rect, target, Some(nms), mirror, false)
                })
            },
        )
    }
}

impl Predictor {
    fn release_gpu_mem(&self) {
        if let Some(ctx) = folo_gpu::context_for(self.device()) {
            let _ = ctx.release_memory();
        }
    }

    fn upload_tta_views_once(
        &self,
        views: &[&Image],
        num_scales: usize,
    ) -> Result<(Option<Vec<Tensor>>, f64)> {
        if self.device().is_cpu() || num_scales <= 1 {
            return Ok((None, 0.0));
        }
        let t_up = Instant::now();
        match upload_images_on_device(views, self.device()) {
            Ok(dev_imgs) => Ok((Some(dev_imgs), ms(t_up))),
            Err(e) if e.is_gpu_out_of_memory() => {
                self.release_gpu_mem();
                Ok((None, ms(t_up)))
            }
            Err(e) => Err(e),
        }
    }

    /// Predict one image with Test-Time Augmentation ([`TtaConfig`]).
    pub fn predict_tta(&self, img: &Image, tta_cfg: &TtaConfig) -> Result<Prediction> {
        Ok(self.predict_batch_tta(std::slice::from_ref(img), tta_cfg)?.pop().expect("one image in, one out"))
    }

    /// Predict a batch of images with Test-Time Augmentation ([`TtaConfig`]), in input order.
    pub fn predict_batch_tta(&self, imgs: &[Image], tta_cfg: &TtaConfig) -> Result<Vec<Prediction>> {
        let imgszs = tta_cfg.resolve_imgszs(self.config().imgsz)?;
        if imgs.is_empty() {
            return Ok(Vec::new());
        }
        for img in imgs {
            check_image(img)?;
        }
        let n = imgs.len();
        let max_det = tta_cfg.max_det.unwrap_or(self.config().max_det);
        let view_max_det = self.config().max_det.max(max_det);
        let ov = NmsOverride { conf: None, max_det: Some(view_max_det) };

        if !tta_cfg.hflip && imgszs.len() == 1 {
            let rect = self.config().rect && one_canvas(imgs, imgszs[0]);
            let refs: Vec<&Image> = imgs.iter().collect();
            let mut preds = self.run_with_imgsz_override(&refs, rect, imgszs[0], Some(&ov))?;
            for p in &mut preds {
                p.detections.truncate(max_det);
            }
            return Ok(preds);
        }

        let (inv_n, mut timing) = (1.0 / n as f64, [0.0f64; 3]);
        let flipped: Vec<Image> = if tta_cfg.hflip {
            let t_flip = Instant::now();
            let fl = if n == 1 {
                vec![imgs[0].oriented(2)]
            } else {
                imgs.par_iter().map(|i| i.oriented(2)).collect()
            };
            timing[0] += ms(t_flip) * inv_n;
            fl
        } else {
            Vec::new()
        };
        let mut views: Vec<&Image> = Vec::with_capacity(n + flipped.len());
        views.extend(imgs.iter().chain(&flipped));

        let (mut batch, up_ms) = ScaledViews::new(self, &views, imgszs.len())?;
        timing[0] += up_ms * inv_n;

        let mut per_img_dets: Vec<Vec<Detection>> = vec![Vec::new(); n];
        for &imgsz in &imgszs {
            let rect = self.config().rect && one_canvas(imgs, imgsz);
            let t_scale = Instant::now();
            let preds = batch.run(rect, imgsz, &ov, false)?;
            add_preds_timing(&mut timing, &preds, ms(t_scale) * inv_n);

            let t_collect = Instant::now();
            let mut iter = preds.into_iter();
            for dets in &mut per_img_dets {
                dets.extend(iter.next().expect("batch size matches").detections);
            }
            if tta_cfg.hflip {
                for (i, dets) in per_img_dets.iter_mut().enumerate() {
                    let w = imgs[i].width;
                    dets.extend(
                        iter.next()
                            .expect("flipped batch matches")
                            .detections
                            .into_iter()
                            .map(|d| Detection { bbox: unflip_xyxy_h(d.bbox, w), ..d }),
                    );
                }
            }
            timing[2] += ms(t_collect) * inv_n;
        }
        drop(batch);

        let t_merge = Instant::now();
        let (default_iou, default_max_det) = (self.config().iou, self.config().max_det);
        let merge_one = |(dets, img): (Vec<Detection>, &Image)| {
            merge_tta_detections(dets, img.width, img.height, tta_cfg, default_iou, default_max_det)
        };
        let merged: Vec<Vec<Detection>> = if n == 1 {
            vec![merge_one((per_img_dets.pop().unwrap(), &imgs[0]))?]
        } else {
            per_img_dets.into_par_iter().zip(imgs.par_iter()).map(merge_one).collect::<Result<_>>()?
        };
        timing[2] += ms(t_merge) * inv_n;

        let timing = Timing::new(timing[0], timing[1], timing[2]);
        Ok(imgs
            .iter()
            .zip(merged)
            .map(|(img, detections)| Prediction { width: img.width, height: img.height, detections, timing })
            .collect())
    }

    /// Decode an image file and predict it with Test-Time Augmentation ([`Predictor::predict_tta`]).
    pub fn predict_file_tta(&self, path: impl AsRef<Path>, tta_cfg: &TtaConfig) -> Result<Prediction> {
        tta_cfg.resolve_imgszs(self.config().imgsz)?;
        self.predict_file_with(path.as_ref(), |img| self.predict_tta(img, tta_cfg))
    }

    /// Predict one image using [`PredictOptions`] (TTA, SAHI tiling, or plain single-pass).
    pub fn predict_with_options(&self, img: &Image, opts: &PredictOptions) -> Result<Prediction> {
        opts.validate(self.config().imgsz)?;
        match (&opts.tta, &opts.tile) {
            (Some(t), _) => self.predict_tta(img, t),
            (_, Some(t)) => self.predict_tiled(img, t),
            _ => self.predict(img),
        }
    }

    /// Predict a batch of images using [`PredictOptions`], in input order.
    pub fn predict_batch_with_options(
        &self,
        imgs: &[Image],
        opts: &PredictOptions,
    ) -> Result<Vec<Prediction>> {
        opts.validate(self.config().imgsz)?;
        match (&opts.tta, &opts.tile) {
            (Some(t), _) => self.predict_batch_tta(imgs, t),
            (_, Some(t)) => self.predict_batch_tiled(imgs, t),
            _ => self.predict_batch(imgs),
        }
    }

    /// Decode an image file and predict it using [`PredictOptions`].
    pub fn predict_file_with_options(
        &self,
        path: impl AsRef<Path>,
        opts: &PredictOptions,
    ) -> Result<Prediction> {
        opts.validate(self.config().imgsz)?;
        match (&opts.tta, &opts.tile) {
            (Some(t), _) => self.predict_file_tta(path, t),
            (_, Some(t)) => self.predict_file_tiled(path, t),
            _ => self.predict_file(path),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det(x1: f32, y1: f32, x2: f32, y2: f32, score: f32, class: u32) -> Detection {
        Detection { bbox: Xyxy::new(x1, y1, x2, y2), score, class }
    }

    #[test]
    fn unflip_scale_validation_options_and_serde() {
        let orig = Xyxy::new(100.25, 42.5, 260.75, 198.0);
        let fl = unflip_xyxy_h(orig, 640);
        assert_eq!((fl, unflip_xyxy_h(fl, 640)), (Xyxy::new(379.25, 42.5, 539.75, 198.0), orig));
        let left = Xyxy::new(0., 10., 50., 40.);
        assert_eq!(unflip_xyxy_h(unflip_xyxy_h(left, 200), 200), left);
        assert_eq!(unflip_xyxy_h(Xyxy::new(-5., 10., 210., 40.), 200), Xyxy::new(0., 10., 200., 40.));
        assert!(unflip_xyxy_h(Xyxy::new(f32::NAN, 10., 50., 40.), 200).x2.is_nan());

        let def = TtaConfig::default();
        for (cfg, base, want) in [
            (&def, 640, &[544, 640, 736][..]),
            (&def, 320, &[256, 320, 384]),
            (&def, 64, &[64]),
            (&TtaConfig::multi_scale(vec![1.5, 1.0, 0.5, 1.0]), 64, &[96, 64, 32]),
        ] {
            assert_eq!(cfg.resolve_imgszs(base).unwrap(), want);
        }
        for bad in [vec![], vec![0.], vec![-1.], vec![f32::NAN], vec![f32::INFINITY], vec![0.01], vec![20.]] {
            assert!(TtaConfig { scales: bad, ..Default::default() }.resolve_imgszs(640).is_err());
        }
        assert!([0, 50, 8224].into_iter().all(|sz| def.resolve_imgszs(sz).is_err()));
        assert!(
            [-0.1, 1.1, f32::NAN]
                .into_iter()
                .all(|v| TtaConfig { merge_iou: Some(v), ..Default::default() }.validate().is_err())
        );
        assert!(TtaConfig { max_det: Some(0), ..Default::default() }.validate().is_err());

        assert!(
            PredictOptions { tta: Some(def.clone()), tile: Some(TileConfig::default()) }
                .validate(640)
                .is_err()
        );
        for ok in [
            PredictOptions::with_tta(def.clone()),
            PredictOptions::with_tile(TileConfig::default()),
            PredictOptions::default(),
        ] {
            assert!(ok.validate(640).is_ok());
        }
        assert_eq!(serde_json::from_str::<TtaConfig>("{}").unwrap(), def);
        assert_eq!(serde_json::from_str::<TtaConfig>(&serde_json::to_string(&def).unwrap()).unwrap(), def);
        assert_eq!(serde_json::from_str::<PredictOptions>("{}").unwrap(), PredictOptions::default());
        assert_eq!(
            serde_json::from_str::<PredictOptions>(r#"{"tta":{}}"#).unwrap(),
            PredictOptions::with_tta(def)
        );
    }

    #[test]
    fn merge_tta_order_independence_caps_and_guards() {
        let orig = det(40., 20., 100., 80., 0.90, 0);
        let flipped =
            Detection { bbox: unflip_xyxy_h(Xyxy::new(96., 22., 156., 82.), 200), score: 0.70, class: 0 };
        let other = det(42., 21., 102., 81., 0.80, 1);
        for fusion in [BoxFusion::Vote, BoxFusion::Sebf, BoxFusion::None] {
            let cfg = TtaConfig { merge_iou: Some(0.5), merge_fusion: fusion, ..Default::default() };
            let (a, b) = (
                merge_tta_detections(vec![orig, flipped, other], 200, 120, &cfg, 0.7, 300).unwrap(),
                merge_tta_detections(vec![other, flipped, orig], 200, 120, &cfg, 0.7, 300).unwrap(),
            );
            assert!(a == b && a.len() == 2);
            if fusion == BoxFusion::None {
                assert_eq!(a[0].bbox, orig.bbox);
            } else {
                assert!(
                    a[0].bbox.x1 > 40.0 && a[0].bbox.x1 < 44.0 && a[0].bbox.y1 > 20.0 && a[0].bbox.y1 < 22.0
                );
            }
        }
        for cfg in [
            TtaConfig { max_det: Some(1), ..Default::default() },
            TtaConfig { class_agnostic: true, merge_iou: Some(0.5), ..Default::default() },
        ] {
            let out = merge_tta_detections(vec![orig, other], 200, 120, &cfg, 0.5, 300).unwrap();
            assert!(out.len() == 1 && out[0].class == 0);
        }

        let def = TtaConfig::default();
        assert!(
            merge_tta_detections(vec![det(f32::NAN, 0., 10., 10., 0.9, 0)], 200, 120, &def, 0.7, 300)
                .unwrap()
                .is_empty()
        );
        assert!(
            [(0, 0.7, 300), (200, f32::NAN, 300), (200, 1.5, 300), (200, 0.7, 0)]
                .into_iter()
                .all(|(w, iou, md)| merge_tta_detections(vec![orig], w, 120, &def, iou, md).is_err())
        );

        let mut dets = vec![det(10., 10., 50., 50., 0.95, 0), det(100., 10., 140., 50., 0.90, 0)];
        dets.extend(
            (0..8).map(|k| {
                det(200. + k as f32 * 50., 10., 230. + k as f32 * 50., 40., 0.80 - k as f32 * 0.02, 0)
            }),
        );
        dets.extend([det(14., 12., 54., 52., 0.50, 0), det(104., 12., 144., 52., 0.45, 0)]);
        for fusion in [BoxFusion::None, BoxFusion::Vote, BoxFusion::Sebf] {
            let uncapped = TtaConfig {
                merge_iou: Some(0.5),
                merge_fusion: fusion,
                max_det: Some(100),
                ..Default::default()
            };
            let capped = TtaConfig { max_det: Some(2), ..uncapped.clone() };
            let (full, got) = (
                merge_tta_detections(dets.clone(), 1000, 200, &uncapped, 0.5, 100).unwrap(),
                merge_tta_detections(dets.clone(), 1000, 200, &capped, 0.5, 100).unwrap(),
            );
            assert_eq!(got, full[..2]);
            if fusion != BoxFusion::None {
                assert!(
                    got[0].bbox.x1 > 10.0
                        && got[0].bbox.x1 < 14.0
                        && got[1].bbox.x1 > 100.0
                        && got[1].bbox.x1 < 104.0
                );
            }
        }
    }

    #[test]
    fn oom_and_resident_fallbacks() {
        use std::sync::Arc;
        let imgs: Vec<Image> = (0..6).map(|i| Image::new(8 + i, 8, [i as u8; 3])).collect();
        let refs: Vec<&Image> = imgs.iter().collect();
        let oom = |msg: &str| Error::Core(folo_core::Error::Backend { backend: "wgpu", msg: msg.into() });

        let mut seen = Vec::new();
        let out = run_views_with_oom_fallback(&refs, &mut |c| {
            seen.push(c.len());
            if c.len() > 2 {
                return Err(oom(
                    "device limit exceeded: buffer of 200 bytes exceeds the device limit (128 bytes)",
                ));
            }
            Ok(c.iter().map(|im| im.width).collect())
        })
        .unwrap();
        assert!(out == [8, 9, 10, 11, 12, 13] && seen.contains(&6));

        let mut calls = 0usize;
        assert!(
            run_views_with_oom_fallback::<u32>(&refs, &mut |_| {
                calls += 1;
                Err(Error::Config("bad".into()))
            })
            .is_err()
        );
        assert_eq!(calls, 1);
        assert!(run_views_with_oom_fallback::<u32>(&refs[..1], &mut |_| Err(oom("Out of Memory"))).is_err());

        let devs: Vec<Tensor> = (0..6).map(|i| Tensor::full([1], i as f32)).collect();
        let out_up = run_range_with_oom_fallback(0..6, &mut |r| {
            if r.len() > 2 {
                return Err(oom("Out of Memory"));
            }
            Ok(devs[r.clone()]
                .iter()
                .zip(&refs[r])
                .map(|(t, im)| (t.to_vec::<f32>().unwrap()[0] as u32, im.width))
                .collect())
        })
        .unwrap();
        assert_eq!(out_up, [(0, 8), (1, 9), (2, 10), (3, 11), (4, 12), (5, 13)]);

        let sentinel = Arc::new(());
        let weak = Arc::downgrade(&sentinel);
        let (mut uploaded, mut released, mut host_calls) = (Some(sentinel), 0usize, 0usize);
        let res = run_scale_with_resident_fallback(
            &mut uploaded,
            |_| Err(oom("Out of Memory")),
            || {
                assert_eq!(weak.strong_count(), 0);
                released += 1;
            },
            || {
                assert_eq!(weak.strong_count(), 0);
                host_calls += 1;
                Ok(42usize)
            },
        )
        .unwrap();
        assert!(res == 42 && uploaded.is_none() && (released, host_calls) == (1, 1));
        assert_eq!(
            run_scale_with_resident_fallback(
                &mut uploaded,
                |_| unreachable!(),
                || released += 1,
                || {
                    host_calls += 1;
                    Ok(99)
                }
            )
            .unwrap(),
            99
        );
        assert_eq!((released, host_calls), (1, 2));

        let (mut ok_up, mut rel2) = (Some(7u32), 0usize);
        assert!(
            run_scale_with_resident_fallback::<usize, u32>(
                &mut ok_up,
                |_| Err(Error::Config("bad".into())),
                || rel2 += 1,
                || unreachable!()
            )
            .is_err()
        );
        assert_eq!((ok_up, rel2), (Some(7), 0));
    }
}
