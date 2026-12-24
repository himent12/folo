//! The predictor: `.folo` weights → detections in original-image pixels (`docs/MODEL.md` §9).

mod area;
mod auto_size;
mod config;
mod letterbox;
mod paired;

use std::collections::BTreeMap;
use std::path::Path;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

#[cfg(target_arch = "wasm32")]
use web_time::Instant;

use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::{Image, Letterbox, LetterboxOptions};
use folo_nn::io::ModelFile;
use rayon::prelude::*;

pub(crate) use area::area_canvas;
pub(crate) use auto_size::AutoSize;
pub(crate) use config::validate_nms_rules;
pub use config::{Precision, PredictConfig, Prediction, Timing, f16_unavailable};
pub(crate) use letterbox::upload_images_on_device;
pub use letterbox::{letterbox_on_device, letterbox_on_device_as, letterbox_on_host};
use letterbox::{letterbox_on_device_as_refs, letterbox_on_host_refs, letterbox_on_host_rgb0};

use crate::boxes::Xyxy;
use crate::error::{Error, Result};
use crate::eval::{ThresholdCalibration, validate_per_class_conf};
use crate::model::v2::FoloV2Model;
use crate::model::{Detector, DetectorOutput, FoloModel, HeadOutput};
use crate::nms::{Detection, NmsConfig, postprocess};
use crate::tta::paired::ViewPair;

pub(crate) struct ConfOverride {
    pub conf: f32,
    pub per_class_conf: Option<BTreeMap<u32, f32>>,
    pub conf_inclusive: bool,
}

#[derive(Default)]
pub(crate) struct NmsOverride {
    pub conf: Option<ConfOverride>,
    pub max_det: Option<usize>,
}

/// A fused, eval-mode detector ready for inference (`folo-*` or `folo2-*`).
pub struct Predictor {
    model: Detector,
    cfg: PredictConfig,
    per_class_conf: Option<BTreeMap<u32, f32>>,
    conf_inclusive: bool,
    multi_label: bool,
    refine_edges: bool,
    max_nms: Option<usize>,
    detailed_timing: bool,
    fallback: Option<String>,
}

fn rect_opts(rect: bool) -> LetterboxOptions {
    LetterboxOptions { stride: rect.then_some(32), ..LetterboxOptions::default() }
}

fn compute_letterboxes(imgs: &[&Image], rect: bool, size: [u32; 2]) -> Result<Vec<Letterbox>> {
    if imgs.is_empty() {
        return Err(Error::Config("cannot predict an empty batch".into()));
    }
    for img in imgs {
        if img.width == 0 || img.height == 0 {
            return Err(Error::Config("cannot predict an empty image".into()));
        }
    }
    let opts = rect_opts(rect && one_canvas_iter(imgs.iter().copied(), size));
    Ok(imgs.iter().map(|i| Letterbox::compute(i.width, i.height, size[0], size[1], &opts)).collect())
}

/// Both corrections operate in the exact canvas coordinates returned by NMS.
#[derive(Clone, Copy)]
enum ViewOutput<'a> {
    Standard(Option<ViewPair>),
    Edges(&'a [&'a Image]),
}

impl ViewOutput<'_> {
    fn adjust_with_tensor(self, dets: &mut [Vec<Detection>], letterboxes: &[Letterbox], input: &Tensor) {
        match self {
            Self::Standard(Some(pair)) => pair.reflect_detections(dets),
            Self::Standard(None) => {}
            Self::Edges(imgs) => {
                if input.device().is_cpu()
                    && input.dtype() == DType::F32
                    && let [_, 3, h, w] = input.dims()
                {
                    let (h, w) = (*h, *w);
                    if input
                        .with_f32_slice(|pixels| {
                            crate::edges::refine_batch_planar_f32(pixels, h, w, letterboxes, dets);
                        })
                        .is_ok()
                    {
                        return;
                    }
                }
                crate::edges::refine_batch(imgs, letterboxes, dets);
            }
        }
    }

    fn adjust_with_rgb0(
        self,
        dets: &mut [Vec<Detection>],
        letterboxes: &[Letterbox],
        rgb0: &[u32],
        h: usize,
        w: usize,
    ) {
        match self {
            Self::Standard(Some(pair)) => pair.reflect_detections(dets),
            Self::Standard(None) => {}
            Self::Edges(_) => crate::edges::refine_batch_rgb0(rgb0, h, w, letterboxes, dets),
        }
    }
}

fn unmap_detections(dets: Vec<Vec<Detection>>, letterboxes: &[Letterbox]) -> Vec<Vec<Detection>> {
    dets.into_par_iter()
        .zip(letterboxes.par_iter())
        .map(|(d, lb)| {
            d.into_iter()
                .map(|d| {
                    let [x1, y1, x2, y2] = lb.unmap_xyxy([d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2]);
                    Detection { bbox: Xyxy::new(x1, y1, x2, y2), ..d }
                })
                .collect()
        })
        .collect()
}

fn host_fallback_tensor(
    imgs: &[&Image],
    letterboxes: &[Letterbox],
    device: Device,
    dtype: DType,
) -> Result<Tensor> {
    let x = letterbox_on_host_refs(imgs, letterboxes)?;
    let x = if device.is_cpu() { x } else { x.to_device(device)? };
    Ok(x.to_dtype(dtype)?)
}

fn resolve_precision(device: Device, precision: Precision) -> (DType, Option<String>) {
    let fallback = (precision == Precision::F16).then(|| f16_unavailable(device)).flatten();
    (if fallback.is_some() { DType::F32 } else { precision.dtype() }, fallback)
}

impl Predictor {
    /// Load `.folo` weights (`folo-*` or `folo2-*`; EMA when present) and fuse them.
    pub fn open(path: impl AsRef<Path>, cfg: PredictConfig) -> Result<Self> {
        Self::from_detector(Detector::open(path)?, cfg)
    }

    /// Load a quantized `.folo` file carrying `folo.quant` metadata for CPU int8 inference.
    pub fn open_int8(path: impl AsRef<Path>, cfg: PredictConfig) -> Result<Self> {
        Self::from_detector(Detector::open_int8(path)?, cfg)
    }

    /// Load `.folo` weights onto `device` at `precision` (falling back to f32 when f16 is unavailable).
    pub fn open_on(
        path: impl AsRef<Path>,
        cfg: PredictConfig,
        device: Device,
        precision: Precision,
    ) -> Result<Self> {
        cfg.validate()?;
        let (dtype, fallback) = resolve_precision(device, precision);
        let mut p = Self::from_detector(
            Detector::from_file_for_inference(&ModelFile::open(path)?, device, dtype)?,
            cfg,
        )?;
        p.fallback = fallback;
        Ok(p)
    }

    /// Wrap a FOLO v1 model (fused and in eval mode).
    pub fn new(model: FoloModel, cfg: PredictConfig) -> Result<Self> {
        Self::from_detector(Detector::from(model), cfg)
    }

    /// Wrap a FOLO v2-Iso model ([`FoloV2Model`], fused and in eval mode).
    pub fn new_v2(model: FoloV2Model, cfg: PredictConfig) -> Result<Self> {
        Self::from_detector(Detector::from(model), cfg)
    }

    /// Wrap any [`Detector`] (`folo-*` or `folo2-*`), fusing it and enabling forward plans.
    pub fn from_detector(mut model: Detector, cfg: PredictConfig) -> Result<Self> {
        cfg.validate()?;
        if let Some(h) = cfg.head {
            model.set_head_mode(h)?;
        }
        model.fuse()?;
        model.set_forward_plans(true);
        Ok(Predictor {
            model,
            cfg,
            per_class_conf: None,
            conf_inclusive: false,
            multi_label: false,
            refine_edges: false,
            max_nms: None,
            detailed_timing: false,
            fallback: None,
        })
    }

    /// [`Predictor::new`] in half precision (with automatic f32 fallback).
    pub fn new_f16(model: FoloModel, cfg: PredictConfig) -> Result<Self> {
        Self::with_precision(model, cfg, Precision::F16)
    }

    /// [`Predictor::new`] at `precision`, turning off any int8 plan.
    pub fn with_precision(model: FoloModel, cfg: PredictConfig, precision: Precision) -> Result<Self> {
        Self::from_detector_with_precision(Detector::from(model), cfg, precision)
    }

    /// [`Predictor::from_detector`] at `precision` (`F32` or `F16` with automatic fallback).
    pub fn from_detector_with_precision(
        model: Detector,
        cfg: PredictConfig,
        precision: Precision,
    ) -> Result<Self> {
        let mut p = Self::from_detector(model, cfg)?;
        p.model.set_int8(None)?;
        let (dtype, fallback) = resolve_precision(p.device(), precision);
        p.model.to_dtype(dtype)?;
        p.fallback = fallback;
        Ok(p)
    }

    /// Build a [`Predictor`] configured from a [`crate::preset::ResolvedInference`] (including `multi_label`
    /// and `refine_edges`).
    pub fn from_resolved(model: Detector, resolved: &crate::preset::ResolvedInference) -> Result<Self> {
        let mut p = Self::from_detector(model, resolved.predict_config())?;
        p.set_refine_edges(resolved.refine_edges)?;
        p.set_multi_label(resolved.multi_label);
        Ok(p)
    }

    /// [`Predictor::from_resolved`] at `precision` (`F32` or `F16` with automatic fallback).
    pub fn from_resolved_with_precision(
        model: Detector,
        resolved: &crate::preset::ResolvedInference,
        precision: Precision,
    ) -> Result<Self> {
        let mut p = Self::from_detector_with_precision(model, resolved.predict_config(), precision)?;
        p.set_refine_edges(resolved.refine_edges)?;
        p.set_multi_label(resolved.multi_label);
        Ok(p)
    }

    /// The precision the model runs in.
    pub fn precision(&self) -> Precision {
        if self.model.dtype() == DType::F16 { Precision::F16 } else { Precision::F32 }
    }

    /// Why an f16 request runs in f32 ([`f16_unavailable`]), or `None`.
    pub fn fallback(&self) -> Option<&str> {
        self.fallback.as_deref()
    }

    /// The (fused) v1 model (panics on a `folo2-*` predictor).
    pub fn model(&self) -> &FoloModel {
        self.model
            .as_v1()
            .expect("Predictor::model() requires a FOLO v1 model; use Predictor::detector() or Predictor::model_v2() for folo2-*")
    }

    /// The (fused) detector (`folo-*` or `folo2-*`).
    pub fn detector(&self) -> &Detector {
        &self.model
    }

    /// The (fused) FOLO v2 model, if predicting with `folo2-*`.
    pub fn model_v2(&self) -> Option<&FoloV2Model> {
        self.model.as_v2()
    }

    /// Model architecture identifier (`"folo-n"`, `"folo2-n"`, ...).
    pub fn arch(&self) -> String {
        self.model.arch()
    }

    /// Model default image size (`folo.imgsz`).
    pub fn imgsz(&self) -> u32 {
        self.model.imgsz()
    }

    /// Class names.
    pub fn classes(&self) -> &[String] {
        self.model.classes()
    }

    /// The settings.
    pub fn config(&self) -> &PredictConfig {
        &self.cfg
    }

    /// Change the settings. `head: None` keeps the current branch.
    pub fn set_config(&mut self, cfg: PredictConfig) -> Result<()> {
        cfg.validate()?;
        if let Some(h) = cfg.head {
            self.model.set_head_mode(h)?;
        }
        self.cfg = cfg;
        Ok(())
    }

    /// Optional per-class confidence thresholds (`class_id -> conf`).
    pub fn per_class_conf(&self) -> Option<&BTreeMap<u32, f32>> {
        self.per_class_conf.as_ref()
    }

    /// Set or clear optional per-class confidence thresholds (`class_id -> conf`).
    pub fn set_per_class_conf(&mut self, thresholds: Option<BTreeMap<u32, f32>>) -> Result<()> {
        if let Some(map) = &thresholds {
            validate_per_class_conf(map)?;
        }
        self.per_class_conf = thresholds;
        Ok(())
    }

    /// Builder attaching per-class confidence thresholds.
    pub fn with_per_class_conf(mut self, thresholds: BTreeMap<u32, f32>) -> Result<Self> {
        self.set_per_class_conf(Some(thresholds))?;
        Ok(self)
    }

    /// Whether confidence thresholding uses inclusive (`score >= conf`) final-score semantics.
    pub fn conf_inclusive(&self) -> bool {
        self.conf_inclusive
    }

    /// Enable or disable inclusive (`score >= conf`) final-score thresholding.
    pub fn set_conf_inclusive(&mut self, inclusive: bool) {
        self.conf_inclusive = inclusive;
    }

    /// Apply every inference setting from a [`crate::preset::ResolvedInference`] (including `multi_label`
    /// and `refine_edges`).
    pub fn apply_resolved(&mut self, resolved: &crate::preset::ResolvedInference) -> Result<()> {
        if resolved.refine_edges && self.model.in_channels() != 3 {
            return Err(Error::Config(format!(
                "refine_edges requires a 3-channel RGB model, got in_channels = {}",
                self.model.in_channels()
            )));
        }
        self.set_config(resolved.predict_config())?;
        self.set_multi_label(resolved.multi_label);
        self.refine_edges = resolved.refine_edges;
        Ok(())
    }

    /// Whether single-pass RGB edge refinement runs by default in [`Self::predict`], [`Self::predict_file`],
    /// and [`Self::predict_batch`].
    pub fn refine_edges(&self) -> bool {
        self.refine_edges
    }

    /// Enable or disable default single-pass RGB edge refinement in [`Self::predict`], [`Self::predict_file`],
    /// and [`Self::predict_batch`] (requires a 3-channel RGB model).
    pub fn set_refine_edges(&mut self, refine_edges: bool) -> Result<()> {
        if refine_edges && self.model.in_channels() != 3 {
            return Err(Error::Config(format!(
                "refine_edges requires a 3-channel RGB model, got in_channels = {}",
                self.model.in_channels()
            )));
        }
        self.refine_edges = refine_edges;
        Ok(())
    }

    /// Whether multi-label candidate extraction is enabled (`false` by default for `predict`, `true` for `val`).
    pub fn multi_label(&self) -> bool {
        self.multi_label
    }

    /// Enable or disable multi-label candidate extraction on the `o2m` path.
    pub fn set_multi_label(&mut self, multi_label: bool) {
        self.multi_label = multi_label;
    }

    /// Optional pre-NMS candidate cap (`None` uses [`NmsConfig::default`]'s `max_candidates`).
    pub fn max_nms(&self) -> Option<usize> {
        self.max_nms
    }

    /// Cap pre-NMS candidate count (`None` uses [`NmsConfig::default`]'s `max_nms`).
    pub fn set_max_nms(&mut self, max_nms: Option<usize>) {
        self.max_nms = max_nms;
    }

    /// Whether GPU stages synchronize after preprocess and forward for per-stage [`Timing`].
    pub fn detailed_timing(&self) -> bool {
        self.detailed_timing
    }

    /// Enable or disable per-stage GPU synchronization for [`Timing`] breakdown.
    pub fn set_detailed_timing(&mut self, on: bool) {
        self.detailed_timing = on;
    }

    /// Builder enabling or disabling per-stage GPU synchronization for [`Timing`] breakdown.
    pub fn with_detailed_timing(mut self, on: bool) -> Self {
        self.detailed_timing = on;
        self
    }

    /// Apply a [`ThresholdCalibration`] to this predictor (installing global fallback, per-class map, and inclusive thresholding).
    pub fn apply_calibrated_thresholds(&mut self, cal: &ThresholdCalibration) -> Result<()> {
        cal.validate()?;
        if cal.is_empty() {
            self.per_class_conf = None;
            self.conf_inclusive = false;
        } else {
            self.cfg.conf = cal.global.best_conf;
            self.per_class_conf = Some(cal.per_class_map());
            self.conf_inclusive = true;
        }
        Ok(())
    }

    /// Builder applying a [`ThresholdCalibration`].
    pub fn with_calibrated_thresholds(mut self, cal: &ThresholdCalibration) -> Result<Self> {
        self.apply_calibrated_thresholds(cal)?;
        Ok(self)
    }

    pub(crate) fn nms_config(&self, nms_override: Option<&NmsOverride>) -> NmsConfig {
        let mut nms = self.cfg.nms();
        nms.multi_label = self.multi_label;
        if let Some(c) = nms_override.and_then(|ov| ov.conf.as_ref()) {
            (nms.conf, nms.per_class_conf, nms.conf_inclusive) =
                (c.conf, c.per_class_conf.clone(), c.conf_inclusive);
        } else {
            (nms.per_class_conf, nms.conf_inclusive) = (self.per_class_conf.clone(), self.conf_inclusive);
        }
        if let Some(max_det) = nms_override.and_then(|ov| ov.max_det) {
            nms.max_det = max_det;
        }
        if let Some(max_nms) = self.max_nms {
            nms.max_candidates = max_nms;
        }
        nms
    }

    /// The device the model runs on.
    pub fn device(&self) -> Device {
        self.model.device()
    }

    pub(crate) fn predict_file_with(
        &self,
        path: &Path,
        run: impl FnOnce(&Image) -> Result<Prediction>,
    ) -> Result<Prediction> {
        let t = Instant::now();
        let img = folo_data::read_image(path)?;
        let decode_ms = ms(t);
        let mut p = run(&img)?;
        p.timing =
            Timing::new(p.timing.preprocess_ms + decode_ms, p.timing.inference_ms, p.timing.postprocess_ms);
        Ok(p)
    }

    /// Decode an image file and predict it.
    pub fn predict_file(&self, path: impl AsRef<Path>) -> Result<Prediction> {
        self.predict_file_with(path.as_ref(), |img| self.predict(img))
    }

    /// Predict one image (honoring [`Self::refine_edges`]).
    pub fn predict(&self, img: &Image) -> Result<Prediction> {
        self.predict_with_edges(img, self.refine_edges)
    }

    /// Predict one image, explicitly choosing whether single-pass RGB edge refinement
    /// ([`Self::predict_refined_edges`]) runs.
    pub fn predict_with_edges(&self, img: &Image, refine_edges: bool) -> Result<Prediction> {
        if refine_edges {
            self.predict_refined_edges(img)
        } else {
            Ok(self
                .run_with_imgsz(&[img], self.cfg.rect, self.cfg.imgsz)?
                .pop()
                .expect("one image in, one out"))
        }
    }

    /// Predict a batch of images, in input order (honoring [`Self::refine_edges`]).
    pub fn predict_batch(&self, imgs: &[Image]) -> Result<Vec<Prediction>> {
        self.predict_images(imgs, self.refine_edges)
    }

    /// Predict a batch of images, optionally applying single-pass RGB edge refinement.
    pub fn predict_batch_with_edges(&self, imgs: &[Image], refine_edges: bool) -> Result<Vec<Prediction>> {
        self.predict_images(imgs, refine_edges)
    }

    pub(super) fn predict_images(&self, imgs: &[Image], edges: bool) -> Result<Vec<Prediction>> {
        if imgs.is_empty() {
            return Ok(Vec::new());
        }
        let refs: Vec<&Image> = imgs.iter().collect();
        let rect = self.cfg.rect && one_canvas(imgs, self.cfg.imgsz);
        self.run_chunks(&refs, rect, [self.cfg.imgsz; 2], None, None, edges)
    }

    pub(crate) fn run_with_imgsz(&self, imgs: &[&Image], rect: bool, imgsz: u32) -> Result<Vec<Prediction>> {
        self.run_with_imgsz_override(imgs, rect, imgsz, None)
    }

    pub(crate) fn run_with_imgsz_override(
        &self,
        imgs: &[&Image],
        rect: bool,
        imgsz: u32,
        nms_override: Option<&NmsOverride>,
    ) -> Result<Vec<Prediction>> {
        self.run_view(imgs, rect, imgsz, nms_override, None)
    }

    pub(crate) fn run_view(
        &self,
        imgs: &[&Image],
        rect: bool,
        imgsz: u32,
        nms_override: Option<&NmsOverride>,
        mirrored: Option<ViewPair>,
    ) -> Result<Vec<Prediction>> {
        self.run_chunks(imgs, rect, [imgsz; 2], nms_override, mirrored, false)
    }

    fn run_chunks(
        &self,
        imgs: &[&Image],
        rect: bool,
        target: [u32; 2],
        nms_override: Option<&NmsOverride>,
        mirrored: Option<ViewPair>,
        edges: bool,
    ) -> Result<Vec<Prediction>> {
        const CPU_BATCH_CHUNK: usize = 2;
        let run = |chunk: &[&Image]| {
            let output = if edges { ViewOutput::Edges(chunk) } else { ViewOutput::Standard(mirrored) };
            if self.model.has_int8_u8_stem() {
                return self.run_here_rgb0_u8(chunk, rect, target, nms_override, output);
            }
            let t0 = Instant::now();
            let batch = self.prepare_for_canvas(chunk, rect, target)?;
            self.run_prepared(batch, t0, nms_override, output)
        };
        if self.model.device().is_cpu() {
            folo_core::cpu::in_pool(|| {
                if imgs.len() > CPU_BATCH_CHUNK {
                    let parts: Vec<_> = imgs.par_chunks(CPU_BATCH_CHUNK).map(run).collect::<Result<_>>()?;
                    Ok(parts.into_iter().flatten().collect())
                } else {
                    run(imgs)
                }
            })
        } else {
            run(imgs)
        }
    }

    pub(crate) fn run_uploaded_with_imgsz(
        &self,
        dev_imgs: &[Tensor],
        imgs: &[&Image],
        rect: bool,
        imgsz: u32,
        nms_override: Option<&NmsOverride>,
        mirrored: Option<ViewPair>,
    ) -> Result<Vec<Prediction>> {
        if dev_imgs.len() != imgs.len() {
            return Err(Error::Config(format!(
                "run_uploaded_with_imgsz: {} device images for {} host images",
                dev_imgs.len(),
                imgs.len()
            )));
        }
        let t0 = Instant::now();
        let letterboxes = compute_letterboxes(imgs, rect, [imgsz; 2])?;
        let (device, dtype) = (self.model.device(), self.model.dtype());
        let input =
            letterbox::sample_uploaded(dev_imgs, imgs, &letterboxes, device, dtype, mirrored.is_some())?;
        let sizes = imgs.iter().map(|i| [i.width, i.height]).collect();
        let output = ViewOutput::Standard(mirrored);
        if let Some(input) = input {
            self.run_oriented(PreparedBatch { input, letterboxes, sizes }, t0, nms_override, output)
        } else {
            let input = host_fallback_tensor(imgs, &letterboxes, device, dtype)?;
            self.run_prepared(PreparedBatch { input, letterboxes, sizes }, t0, nms_override, output)
        }
    }

    fn run_prepared(
        &self,
        mut batch: PreparedBatch,
        start: Instant,
        nms_override: Option<&NmsOverride>,
        output: ViewOutput<'_>,
    ) -> Result<Vec<Prediction>> {
        if let ViewOutput::Standard(Some(pair)) = output {
            batch.input = pair.reflect_input(batch.input)?;
        }
        self.run_oriented(batch, start, nms_override, output)
    }

    // The tensor is already in the chosen view. Only detections need adjusting.
    fn run_oriented(
        &self,
        batch: PreparedBatch,
        start: Instant,
        nms_override: Option<&NmsOverride>,
        output: ViewOutput<'_>,
    ) -> Result<Vec<Prediction>> {
        self.wait_for_device()?;
        let pre = ms(start);
        let (nms, n) = (self.nms_config(nms_override), batch.len() as f64);
        let finish = |mut dets: Vec<Vec<Detection>>| {
            output.adjust_with_tensor(&mut dets, &batch.letterboxes, &batch.input);
            self.finish_detections(&batch, dets)
        };
        macro_rules! run_cands {
            ($m:expr) => {{
                let t1 = Instant::now();
                let cands = $m.predict_candidates(&batch.input, &nms)?;
                let inf = ms(t1);
                let t2 = Instant::now();
                let dets = cands.into_par_iter().map(|c| $m.finish_candidates(&c, &nms)).collect();
                (finish(dets), inf, ms(t2))
            }};
        }
        let default_iou_alpha =
            (self.cfg.iou_alpha - crate::model::v2::DEFAULT_IOU_FUSION_ALPHA).abs() == 0.0;
        let (dets, inf, post) = match &self.model {
            Detector::V1(m) if m.candidates_first_applies(batch.input.device(), &nms) => run_cands!(m),
            Detector::V2(m)
                if (!m.head.has_iou_head || (default_iou_alpha && !nms.wants_iou_logits()))
                    && m.candidates_first_applies(batch.input.device(), &nms) =>
            {
                run_cands!(m)
            }
            _ => {
                let t1 = Instant::now();
                let out = self.forward_detector(&batch)?;
                self.wait_for_device()?;
                let inf = ms(t1);
                let t2 = Instant::now();
                let dets = finish(out.detections(&nms, self.cfg.iou_alpha)?);
                (dets, inf, ms(t2))
            }
        };
        Ok(batch.predictions(dets, Timing::new(pre / n, inf / n, post / n)))
    }

    fn run_here_rgb0_u8(
        &self,
        imgs: &[&Image],
        rect: bool,
        target: [u32; 2],
        nms_override: Option<&NmsOverride>,
        output: ViewOutput<'_>,
    ) -> Result<Vec<Prediction>> {
        let t0 = Instant::now();
        let letterboxes = compute_letterboxes(imgs, rect, target)?;
        let (mut rgb0, h, w) = letterbox_on_host_rgb0(imgs, &letterboxes)?;
        let Some(plan) = self.model.int8_u8_stem_plan() else {
            folo_core::cpu::q8::recycle(rgb0);
            let batch = self.prepare_for_canvas(imgs, rect, target)?;
            return self.run_prepared(batch, t0, nms_override, output);
        };
        if matches!(output, ViewOutput::Standard(Some(_))) {
            // The direct int8 stem consumes one packed u32 per pixel.
            rgb0[..imgs.len() * h * w].chunks_exact_mut(w).for_each(<[_]>::reverse);
        }
        let (pre, nms, b) = (ms(t0), self.nms_config(nms_override), imgs.len());
        let default_iou_alpha =
            (self.cfg.iou_alpha - crate::model::v2::DEFAULT_IOU_FUSION_ALPHA).abs() == 0.0;
        macro_rules! run_rgb0 {
            ($m:expr, $allow_lazy:expr, $decode:expr) => {
                if $allow_lazy && $m.candidates_first_applies(Device::Cpu, &nms) {
                    let t1 = Instant::now();
                    let cands = $m.predict_candidates_rgb0_u8_with_plan(&plan, &rgb0, b, h, w, &nms)?;
                    let inf = ms(t1);
                    let t2 = Instant::now();
                    let dets = cands.into_par_iter().map(|c| $m.finish_candidates(&c, &nms)).collect();
                    (dets, inf, ms(t2))
                } else {
                    let t1 = Instant::now();
                    let out = {
                        let _g = no_grad();
                        $m.forward_rgb0_u8_with_plan(&plan, &rgb0, b, h, w)?
                    };
                    let inf = ms(t1);
                    let t2 = Instant::now();
                    ($decode(out)?, inf, ms(t2))
                }
            };
        }
        let (mut dets, inf, post) = match &self.model {
            Detector::V1(m) => run_rgb0!(m, true, |o: HeadOutput| o.detections(&nms)),
            Detector::V2(m) => {
                run_rgb0!(
                    m,
                    !m.head.has_iou_head || (default_iou_alpha && !nms.wants_iou_logits()),
                    |o: crate::model::v2::HeadOutputV2| o.detections(&nms, self.cfg.iou_alpha)
                )
            }
        };
        let t_unmap = Instant::now();
        output.adjust_with_rgb0(&mut dets, &letterboxes, &rgb0[..b * h * w], h, w);
        folo_core::cpu::q8::recycle(rgb0);
        let mapped = unmap_detections(dets, &letterboxes);
        let (post, n) = (post + ms(t_unmap), imgs.len() as f64);
        let timing = Timing::new(pre / n, inf / n, post / n);
        Ok(imgs
            .iter()
            .zip(mapped)
            .map(|(img, detections)| Prediction { width: img.width, height: img.height, detections, timing })
            .collect())
    }

    fn wait_for_device(&self) -> Result<()> {
        if self.detailed_timing && !self.model.device().is_cpu() {
            folo_core::backend::synchronize(self.model.device())?;
        }
        Ok(())
    }

    /// Letterbox `imgs` into a [`PreparedBatch`] on the model's device and dtype.
    pub fn prepare(&self, imgs: &[Image], rect: bool) -> Result<PreparedBatch> {
        let refs: Vec<&Image> = imgs.iter().collect();
        self.prepare_for_canvas(&refs, rect, [self.cfg.imgsz; 2])
    }

    fn prepare_for_canvas(&self, imgs: &[&Image], rect: bool, target: [u32; 2]) -> Result<PreparedBatch> {
        let letterboxes = compute_letterboxes(imgs, rect, target)?;
        let (device, dtype) = (self.model.device(), self.model.dtype());
        let on_device = if device.is_cpu() {
            None
        } else {
            letterbox_on_device_as_refs(imgs, &letterboxes, device, dtype)?
        };
        let input = match on_device {
            Some(x) => x,
            None => host_fallback_tensor(imgs, &letterboxes, device, dtype)?,
        };
        Ok(PreparedBatch { input, letterboxes, sizes: imgs.iter().map(|i| [i.width, i.height]).collect() })
    }

    /// Forward pass of a [`PreparedBatch`] under `no_grad`.
    pub fn forward(&self, batch: &PreparedBatch) -> Result<HeadOutput> {
        Ok(self.forward_detector(batch)?.head)
    }

    /// Like [`Predictor::forward`], preserving optional FOLO v2 `iou_raw` logits in [`DetectorOutput`].
    pub fn forward_detector(&self, batch: &PreparedBatch) -> Result<DetectorOutput> {
        let _g = no_grad();
        Ok(self.model.forward(&batch.input)?)
    }

    /// Run NMS / top-k post-processing on decoded `(boxes, scores)` and unmap boxes back to original pixels.
    pub fn finish(
        &self,
        batch: &PreparedBatch,
        decoded: Vec<(Vec<Xyxy>, Vec<f32>)>,
        nc: usize,
    ) -> Vec<Vec<Detection>> {
        let (nms, mode) = (self.nms_config(None), self.model.head_mode());
        let dets = decoded.into_par_iter().map(|(b, sc)| postprocess(&b, &sc, nc, &nms, mode)).collect();
        self.finish_detections(batch, dets)
    }

    /// Unmap network-input detections back through each image's letterbox.
    pub fn finish_detections(&self, batch: &PreparedBatch, dets: Vec<Vec<Detection>>) -> Vec<Vec<Detection>> {
        unmap_detections(dets, &batch.letterboxes)
    }
}

/// Letterboxed images and their input tensor ([`Predictor::prepare`]).
pub struct PreparedBatch {
    /// `[B, 3, H, W]` in `0..1`, on the model's device, in the model's dtype.
    pub input: Tensor,
    letterboxes: Vec<Letterbox>,
    sizes: Vec<[u32; 2]>,
}

impl PreparedBatch {
    /// Images in the batch.
    pub fn len(&self) -> usize {
        self.sizes.len()
    }

    /// Whether the batch is empty.
    pub fn is_empty(&self) -> bool {
        self.sizes.is_empty()
    }

    /// Per-image letterbox geometry matching `input` (used by browser WebGPU edge refinement).
    pub fn letterboxes(&self) -> &[Letterbox] {
        &self.letterboxes
    }

    /// One [`Prediction`] per image from detections and a per-image timing.
    pub fn predictions(&self, dets: Vec<Vec<Detection>>, timing: Timing) -> Vec<Prediction> {
        self.sizes
            .iter()
            .zip(dets)
            .map(|(&[width, height], detections)| Prediction { width, height, detections, timing })
            .collect()
    }
}

#[inline]
pub(crate) fn rect_canvas(w: u32, h: u32, s: u32, rect: bool) -> [u32; 2] {
    if rect { Letterbox::compute(w, h, s, s, &rect_opts(true)).out } else { [s, s] }
}

fn one_canvas_iter<'a>(mut imgs: impl Iterator<Item = &'a Image>, [w, h]: [u32; 2]) -> bool {
    let opts = rect_opts(true);
    let canvas = |i: &Image| {
        (i.width > 0 && i.height > 0).then(|| Letterbox::compute(i.width, i.height, w, h, &opts).out)
    };
    let Some(first) = imgs.next().and_then(canvas) else { return false };
    imgs.all(|i| canvas(i) == Some(first))
}

pub(crate) fn one_canvas(imgs: &[Image], s: u32) -> bool {
    one_canvas_iter(imgs.iter(), [s; 2])
}

#[inline]
pub(crate) fn add_preds_timing<'a>(
    acc: &mut [f64; 3],
    preds: impl IntoIterator<Item = &'a Prediction>,
    wall_ms: f64,
) {
    let (b_pre, b_inf, b_post) = preds.into_iter().fold((0.0, 0.0, 0.0), |(a, b, c), p| {
        (a + p.timing.preprocess_ms, b + p.timing.inference_ms, c + p.timing.postprocess_ms)
    });
    let b_sum = b_pre + b_inf + b_post;
    if b_sum > 0.0 {
        let scale = wall_ms / b_sum;
        acc[0] += b_pre * scale;
        acc[1] += b_inf * scale;
        acc[2] += b_post * scale;
    } else {
        acc[1] += wall_ms;
    }
}

pub(crate) fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ModelConfig;

    #[test]
    fn detailed_timing_defaults_false_and_toggles() {
        let model = FoloModel::new(ModelConfig::new("n", 3).unwrap()).unwrap();
        let mut pred =
            Predictor::new(model, PredictConfig { imgsz: 64, ..PredictConfig::default() }).unwrap();
        assert!(!pred.detailed_timing());
        let img = Image::new(64, 48, [120, 80, 40]);
        let p0 = pred.predict(&img).unwrap();
        pred.set_detailed_timing(true);
        assert!(pred.detailed_timing());
        let p1 = pred.predict(&img).unwrap();
        let pred2 = pred.with_detailed_timing(false);
        assert!(!pred2.detailed_timing() && p0.detections == p1.detections);
        assert!(p0.timing.total_ms >= 0.0 && p1.timing.total_ms >= 0.0);
    }

    #[test]
    fn predict_config_validates_iou_alpha_and_nms_kind_and_runs_v2_iou_head() {
        use crate::fusion::{BoxFusion, ScoreRule};
        use crate::model::v2::{DEFAULT_IOU_FUSION_ALPHA, FoloV2Config};
        use crate::nms::NmsKind;

        let def = PredictConfig::default();
        assert_eq!((def.iou_alpha, def.nms_kind), (DEFAULT_IOU_FUSION_ALPHA, NmsKind::Standard));
        let back: PredictConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(back, def);

        for bad_alpha in [-0.01, 1.0, 1.01, f32::NAN, f32::INFINITY] {
            let cfg = PredictConfig { iou_alpha: bad_alpha, ..def.clone() };
            assert!(matches!(cfg.validate(), Err(Error::Config(_))), "alpha={bad_alpha}");
        }
        for bad_sigma in [0.0, -0.5, f32::NAN, f32::INFINITY] {
            for nms_kind in
                [NmsKind::SoftGaussian { sigma: bad_sigma }, NmsKind::MatrixGaussian { sigma: bad_sigma }]
            {
                let cfg = PredictConfig { nms_kind, ..def.clone() };
                assert!(matches!(cfg.validate(), Err(Error::Config(_))));
            }
        }
        for nms_kind in [NmsKind::SoftLinear, NmsKind::MatrixLinear] {
            assert!(matches!(
                (PredictConfig { nms_kind, score: ScoreRule::DflCgr, ..def.clone() }).validate(),
                Err(Error::Config(_))
            ));
            assert!(matches!(
                (PredictConfig { nms_kind, fusion: BoxFusion::Sebf, ..def.clone() }).validate(),
                Err(Error::Config(_))
            ));
        }

        // FOLO v2 with `iou_head = true`: `iou_alpha` controls fusion between class and IoU logits.
        let mut v2_cfg = FoloV2Config::new("n", 2).unwrap();
        v2_cfg.iou_head = true;
        let model = FoloV2Model::new(v2_cfg).unwrap();
        // Bias `iou_out` strongly positive so `sigmoid(iou_raw) ~= 0.98`, cleanly separating alpha 0 / 0.5 / 1.0.
        {
            let _g = no_grad();
            for lv in &model.head.levels {
                if let Some(iou_out) = &lv.box_branch.iou_out
                    && let Some(bias) = &iou_out.bias
                {
                    bias.copy_from(&Tensor::from_vec(vec![4.0f32], [1]).unwrap()).unwrap();
                }
            }
        }
        let opts = |alpha: f32, nms_kind| PredictConfig {
            imgsz: 64,
            conf: 0.0,
            max_det: 5,
            iou_alpha: alpha,
            nms_kind,
            ..def.clone()
        };
        let img = Image::new(64, 64, [110, 90, 70]);
        let mut pred = Predictor::new_v2(model, opts(0.0, NmsKind::Standard)).unwrap();
        let d0 = pred.predict(&img).unwrap().detections;
        pred.set_config(opts(0.5, NmsKind::Diou)).unwrap();
        let d5 = pred.predict(&img).unwrap().detections;
        pred.set_config(opts(0.9, NmsKind::SoftLinear)).unwrap();
        let d9 = pred.predict(&img).unwrap().detections;
        assert!(!d0.is_empty() && !d5.is_empty() && !d9.is_empty());
        assert!(
            d0[0].score < d5[0].score && d5[0].score < d9[0].score,
            "expected monotonic score increase with positive iou bias: a0={} a0.5={} a0.9={}",
            d0[0].score,
            d5[0].score,
            d9[0].score
        );
    }
}
