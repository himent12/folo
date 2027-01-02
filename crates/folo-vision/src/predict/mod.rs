//! The predictor: `.folo` weights → detections in original-image pixels (`docs/MODEL.md` §9).

mod area;
mod auto_size;
mod config;
mod ensemble;
mod input_size;
mod letterbox;
mod paired;
mod view;

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::{Image, Letterbox, LetterboxOptions};
use folo_nn::io::ModelFile;
use rayon::prelude::*;

use crate::Instant;

pub(crate) use area::area_canvas;
pub(crate) use auto_size::AutoSize;
pub use config::{Precision, PredictConfig, Prediction, Timing, f16_unavailable};
pub(crate) use config::{validate_nms_rules, validate_ranking};
pub use ensemble::{EnsembleConfig, EnsembleFusion, EnsemblePredictor, merge_ensemble_detections};
pub use input_size::InputSize;
pub(crate) use letterbox::upload_images_on_device;
pub use letterbox::{letterbox_on_device, letterbox_on_device_as, letterbox_on_host};
use letterbox::{letterbox_on_device_views, letterbox_on_host_rgb0, letterbox_on_host_views};
pub use view::ImageView;

use crate::boxes::Xyxy;
use crate::edges::EdgeRefineOptions;
use crate::error::{Error, Result};
use crate::eval::{ThresholdCalibration, validate_per_class_conf};
use crate::fusion::LoadedRankTable;
use crate::model::v2::FoloV2Model;
use crate::model::{Detector, DetectorOutput, FoloModel, HeadMode, HeadOutput};
use crate::nms::{Detection, NmsConfig, postprocess};
use crate::tta::paired::{reflect_detections_h, reflect_tensor_h};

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
    options: RuntimeOptions,
    fallback: Option<String>,
}

// Per-predictor overrides outside PredictConfig. Profiling temporarily clears them as a unit.
#[derive(Default)]
struct RuntimeOptions {
    per_class_conf: Option<BTreeMap<u32, f32>>,
    conf_inclusive: bool,
    multi_label: bool,
    refine_edges: bool,
    max_nms: Option<usize>,
    detailed_timing: bool,
}

/// Temporarily use the profiler's settings, restoring the caller's state even on cancellation or panic.
pub(crate) struct ProfileGuard<'a> {
    pub(crate) predictor: &'a mut Predictor,
    cfg: PredictConfig,
    options: RuntimeOptions,
    head: HeadMode,
}

impl<'a> ProfileGuard<'a> {
    pub(crate) fn new(predictor: &'a mut Predictor) -> Self {
        Self {
            cfg: std::mem::take(&mut predictor.cfg),
            options: std::mem::take(&mut predictor.options),
            head: predictor.model.head_mode(),
            predictor,
        }
    }
}

impl Drop for ProfileGuard<'_> {
    fn drop(&mut self) {
        // A head override of None leaves the active branch unchanged, so save it separately.
        let _ = self.predictor.model.set_head_mode(self.head);
        std::mem::swap(&mut self.predictor.cfg, &mut self.cfg);
        std::mem::swap(&mut self.predictor.options, &mut self.options);
    }
}

fn rect_opts(rect: bool) -> LetterboxOptions {
    LetterboxOptions { stride: rect.then_some(32), ..LetterboxOptions::default() }
}

fn compute_letterboxes(imgs: &[ImageView<'_>], rect: bool, size: [u32; 2]) -> Result<Vec<Letterbox>> {
    if imgs.is_empty() {
        return Err(Error::Config("cannot predict an empty batch".into()));
    }
    imgs.iter().try_for_each(ImageView::check)?;
    let opts = rect_opts(rect && one_canvas_iter(imgs.iter().map(ImageView::size), size));
    Ok(imgs.iter().map(|i| Letterbox::compute(i.width(), i.height(), size[0], size[1], &opts)).collect())
}

/// Both corrections operate in the exact canvas coordinates returned by NMS.
#[derive(Clone, Copy)]
struct ViewOutput<'a> {
    mirror: bool,
    edges: Option<(&'a [ImageView<'a>], EdgeRefineOptions<'a>)>,
}

enum EdgeInput<'a> {
    Tensor(&'a Tensor),
    Rgb0(&'a [u32], usize, usize),
}

fn mirrored_letterboxes(letterboxes: &[Letterbox]) -> Vec<Letterbox> {
    letterboxes
        .iter()
        .map(|lb| Letterbox { pad: [lb.out[0] as f32 - lb.resized[0] as f32 - lb.pad[0], lb.pad[1]], ..*lb })
        .collect()
}

impl EdgeInput<'_> {
    // Try reusing the letterboxed input before falling back to the source images.
    fn refine(self, boxes: &[Letterbox], dets: &mut [Vec<Detection>], opts: EdgeRefineOptions<'_>) -> bool {
        let EdgeRefineOptions { max_area_frac, table } = opts;
        match self {
            Self::Rgb0(words, h, w) => {
                crate::edges::refine_batch_rgb0(words, h, w, boxes, dets, max_area_frac, table);
                true
            }
            Self::Tensor(x) if x.device().is_cpu() && x.dtype() == DType::F32 => {
                let [_, 3, h, w] = x.dims() else { return false };
                x.with_f32_slice(|pixels| {
                    crate::edges::refine_batch_planar_f32(pixels, *h, *w, boxes, dets, max_area_frac, table);
                })
                .is_ok()
            }
            Self::Tensor(_) => false,
        }
    }
}

impl ViewOutput<'_> {
    fn adjust(self, dets: &mut [Vec<Detection>], letterboxes: &[Letterbox], input: EdgeInput<'_>) {
        if let Some((imgs, opts)) = self.edges {
            let mirrored = self.mirror.then(|| mirrored_letterboxes(letterboxes));
            let boxes = mirrored.as_deref().unwrap_or(letterboxes);
            if !input.refine(boxes, dets, opts) {
                refine_on_sources(imgs, self.mirror, boxes, dets, opts);
            }
        }
        if self.mirror {
            reflect_detections_h(dets, letterboxes);
        }
    }
}

/// Edge refinement for an input that stays on the device.
fn refine_on_sources(
    imgs: &[ImageView<'_>],
    mirror: bool,
    boxes: &[Letterbox],
    dets: &mut [Vec<Detection>],
    opts: EdgeRefineOptions<'_>,
) {
    if dets.iter().all(Vec::is_empty) {
        return;
    }
    let refine = |sources: &[&Image], boxes: &[Letterbox], dets: &mut [Vec<Detection>]| {
        crate::edges::refine_batch(sources, boxes, dets, opts.max_area_frac, opts.table);
    };
    if mirror {
        let flipped: Vec<_> = imgs.iter().map(|i| i.image().oriented(2)).collect();
        refine(&flipped.iter().collect::<Vec<_>>(), boxes, dets);
    } else if let Some(images) = imgs.iter().map(ImageView::as_image).collect::<Option<Vec<_>>>() {
        refine(&images, boxes, dets);
    } else {
        for ((img, lb), dets) in imgs.iter().zip(boxes).zip(dets).filter(|(_, dets)| !dets.is_empty()) {
            let (lb, dets) = (std::slice::from_ref(lb), std::slice::from_mut(dets));
            if let Some(image) = img.as_image() {
                refine(&[image], lb, dets);
                continue;
            }
            // Borrowed pixels: the canvas is smaller than a copy of the frame, with the same pixels in the window.
            let (words, h, w) = letterbox_on_host_rgb0(&[*img], lb).expect("the box of this image");
            EdgeInput::Rgb0(&words[..h * w], h, w).refine(lb, dets, opts);
            folo_core::cpu::q8::recycle(words);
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
    imgs: &[ImageView<'_>],
    letterboxes: &[Letterbox],
    device: Device,
    dtype: DType,
) -> Result<Tensor> {
    let x = letterbox_on_host_views(imgs, letterboxes)?;
    let x = if device.is_cpu() { x } else { x.to_device(device)? };
    Ok(x.to_dtype(dtype)?)
}

fn resolve_precision(device: Device, precision: Precision) -> (DType, Option<String>) {
    let fallback = (precision == Precision::F16).then(|| f16_unavailable(device)).flatten();
    (if fallback.is_some() { DType::F32 } else { precision.dtype() }, fallback)
}

pub(crate) fn check_refinement(enabled: bool, in_channels: usize) -> Result<()> {
    config_error_if!(
        enabled && in_channels != 3,
        "refine_edges requires a 3-channel RGB model, got in_channels = {in_channels}"
    );
    Ok(())
}

// A strict load through model().load() can replace the tables without changing the
// predictor settings. Resolve against the current model, which caches the parsed JSON.
fn embedded_rank(model: &Detector, cfg: &PredictConfig) -> Result<Option<Arc<LoadedRankTable>>> {
    if cfg.ignore_embedded_tables
        || cfg.rank_table.is_some()
        || cfg.score != crate::fusion::ScoreRule::DflRank
    {
        return Ok(None);
    }
    model.embedded_tables().rank(
        cfg.head.unwrap_or(model.head_mode()),
        cfg.score,
        cfg.iou_alpha,
        model.has_iou_head(),
    )
}

fn validate_config_for_model(model: &Detector, cfg: &PredictConfig) -> Result<()> {
    cfg.validate()?;
    embedded_rank(model, cfg)?;
    if cfg.rank_table.as_deref().is_some_and(LoadedRankTable::is_iou_aware) && !model.has_iou_head() {
        return Err(Error::Config(
            "27-feature IoU rank_table requires a FOLO v2 model with an iou_head".into(),
        ));
    }
    config_error_if!(
        cfg.edge_table.is_some() && model.in_channels() != 3,
        "edge_table requires a 3-channel RGB model, got in_channels = {}",
        model.in_channels()
    );
    Ok(())
}

macro_rules! predict_accessors {
    ($s:ident;
     get { $($(#[$gm:meta])* $gname:ident -> $gty:ty => $gbody:expr;)* }
     set { $($(#[$sm:meta])* $sname:ident($arg:ident: $sty:ty) => $sbody:expr;)* }) => {
        $($(#[$gm])* pub fn $gname(&$s) -> $gty { $gbody })*
        $($(#[$sm])* pub fn $sname(&mut $s, $arg: $sty) { $sbody })*
    };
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

    /// Wrap a FOLO v1 model (fused and in eval mode).
    pub fn new(model: FoloModel, cfg: PredictConfig) -> Result<Self> {
        Self::from_detector(Detector::from(model), cfg)
    }

    /// Wrap a FOLO v2-Iso model ([`FoloV2Model`], fused and in eval mode).
    pub fn new_v2(model: FoloV2Model, cfg: PredictConfig) -> Result<Self> {
        Self::from_detector(Detector::from(model), cfg)
    }

    /// [`Predictor::new`] in half precision (with automatic f32 fallback).
    pub fn new_f16(model: FoloModel, cfg: PredictConfig) -> Result<Self> {
        Self::with_precision(model, cfg, Precision::F16)
    }

    /// [`Predictor::new`] at `precision`, turning off any int8 plan.
    pub fn with_precision(model: FoloModel, cfg: PredictConfig, precision: Precision) -> Result<Self> {
        Self::from_detector_with_precision(Detector::from(model), cfg, precision)
    }

    /// Build a [`Predictor`] configured from a [`crate::preset::ResolvedInference`] (including `multi_label`
    /// and `refine_edges`).
    pub fn from_resolved(model: Detector, resolved: &crate::preset::ResolvedInference) -> Result<Self> {
        Self::from_detector(model, resolved.predict_config())?.apply_resolved_flags(resolved)
    }

    /// [`Predictor::from_resolved`] at `precision` (`F32` or `F16` with automatic fallback).
    pub fn from_resolved_with_precision(
        model: Detector,
        resolved: &crate::preset::ResolvedInference,
        precision: Precision,
    ) -> Result<Self> {
        Self::from_detector_with_precision(model, resolved.predict_config(), precision)?
            .apply_resolved_flags(resolved)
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

    /// Wrap any [`Detector`] (`folo-*` or `folo2-*`), fusing it and enabling forward plans.
    pub fn from_detector(mut model: Detector, cfg: PredictConfig) -> Result<Self> {
        validate_config_for_model(&model, &cfg)?;
        if let Some(h) = cfg.head {
            model.set_head_mode(h)?;
        }
        model.fuse()?;
        model.set_forward_plans(true);
        Ok(Predictor { model, cfg, options: RuntimeOptions::default(), fallback: None })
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

    fn apply_resolved_flags(mut self, resolved: &crate::preset::ResolvedInference) -> Result<Self> {
        self.set_refine_edges(resolved.refine_edges)?;
        self.set_multi_label(resolved.multi_label);
        Ok(self)
    }

    predict_accessors! {
        self;
        get {
            /// The precision the model runs in.
            precision -> Precision => if self.model.dtype() == DType::F16 { Precision::F16 } else { Precision::F32 };
            /// Why an f16 request runs in f32 ([`f16_unavailable`]), or `None`.
            fallback -> Option<&str> => self.fallback.as_deref();
            /// The (fused) v1 model (panics on a `folo2-*` predictor).
            model -> &FoloModel => self.model.as_v1().expect(
                "Predictor::model() requires a FOLO v1 model; use Predictor::detector() or Predictor::model_v2() for folo2-*",
            );
            /// The (fused) detector (`folo-*` or `folo2-*`).
            detector -> &Detector => &self.model;
            /// The (fused) FOLO v2 model, if predicting with `folo2-*`.
            model_v2 -> Option<&FoloV2Model> => self.model.as_v2();
            /// Model architecture identifier (`"folo-n"`, `"folo2-n"`, ...).
            arch -> String => self.model.arch();
            /// Model default image size (`folo.imgsz`).
            imgsz -> u32 => self.model.imgsz();
            /// Class names.
            classes -> &[String] => self.model.classes();
            /// The settings.
            config -> &PredictConfig => &self.cfg;
            /// Optional per-class confidence thresholds (`class_id -> conf`).
            per_class_conf -> Option<&BTreeMap<u32, f32>> => self.options.per_class_conf.as_ref();
            /// Whether confidence thresholding uses inclusive (`score >= conf`) final-score semantics.
            conf_inclusive -> bool => self.options.conf_inclusive;
            /// Whether single-pass RGB edge refinement runs by default in [`Self::predict`], [`Self::predict_file`],
            /// and [`Self::predict_batch`].
            refine_edges -> bool => self.options.refine_edges;
            /// Whether multi-label candidate extraction is enabled (`false` by default for `predict`, `true` for `val`).
            multi_label -> bool => self.options.multi_label;
            /// Optional pre-NMS candidate cap (`None` uses [`NmsConfig::default`]'s `max_candidates`).
            max_nms -> Option<usize> => self.options.max_nms;
            /// Whether GPU stages synchronize after preprocess and forward for per-stage [`Timing`].
            detailed_timing -> bool => self.options.detailed_timing;
            /// The device the model runs on.
            device -> Device => self.model.device();
        }
        set {
            /// Enable or disable inclusive (`score >= conf`) final-score thresholding.
            set_conf_inclusive(inclusive: bool) => self.options.conf_inclusive = inclusive;
            /// Enable or disable multi-label candidate extraction on the `o2m` path.
            set_multi_label(multi_label: bool) => self.options.multi_label = multi_label;
            /// Cap pre-NMS candidate count (`None` uses [`NmsConfig::default`]'s `max_nms`).
            set_max_nms(max_nms: Option<usize>) => self.options.max_nms = max_nms;
            /// Enable or disable per-stage GPU synchronization for [`Timing`] breakdown.
            set_detailed_timing(on: bool) => self.options.detailed_timing = on;
        }
    }

    /// Change the settings. `head: None` keeps the current branch.
    pub fn set_config(&mut self, cfg: PredictConfig) -> Result<()> {
        validate_config_for_model(&self.model, &cfg)?;
        if let Some(h) = cfg.head {
            self.model.set_head_mode(h)?;
        }
        self.cfg = cfg;
        Ok(())
    }

    /// Set or clear optional per-class confidence thresholds (`class_id -> conf`).
    pub fn set_per_class_conf(&mut self, thresholds: Option<BTreeMap<u32, f32>>) -> Result<()> {
        if let Some(map) = &thresholds {
            validate_per_class_conf(map)?;
        }
        self.options.per_class_conf = thresholds;
        Ok(())
    }

    /// Builder attaching per-class confidence thresholds.
    pub fn with_per_class_conf(mut self, thresholds: BTreeMap<u32, f32>) -> Result<Self> {
        self.set_per_class_conf(Some(thresholds))?;
        Ok(self)
    }

    /// Apply every inference setting from a [`crate::preset::ResolvedInference`] (including `multi_label`
    /// and `refine_edges`).
    pub fn apply_resolved(&mut self, resolved: &crate::preset::ResolvedInference) -> Result<()> {
        check_refinement(resolved.refine_edges, self.model.in_channels())?;
        self.set_config(resolved.predict_config())?;
        self.set_multi_label(resolved.multi_label);
        self.options.refine_edges = resolved.refine_edges;
        Ok(())
    }

    /// Enable or disable default single-pass RGB edge refinement in [`Self::predict`], [`Self::predict_file`],
    /// and [`Self::predict_batch`] (requires a 3-channel RGB model).
    pub fn set_refine_edges(&mut self, refine_edges: bool) -> Result<()> {
        check_refinement(refine_edges, self.model.in_channels())?;
        self.options.refine_edges = refine_edges;
        Ok(())
    }

    /// Builder enabling or disabling per-stage GPU synchronization for [`Timing`] breakdown.
    pub fn with_detailed_timing(mut self, on: bool) -> Self {
        self.options.detailed_timing = on;
        self
    }

    /// Apply a [`ThresholdCalibration`] to this predictor (installing global fallback, per-class map, and inclusive thresholding).
    pub fn apply_calibrated_thresholds(&mut self, cal: &ThresholdCalibration) -> Result<()> {
        cal.validate()?;
        if cal.is_empty() {
            (self.options.per_class_conf, self.options.conf_inclusive) = (None, false);
        } else {
            (self.cfg.conf, self.options.per_class_conf, self.options.conf_inclusive) =
                (cal.global.best_conf, Some(cal.per_class_map()), true);
        }
        Ok(())
    }

    /// Builder applying a [`ThresholdCalibration`].
    pub fn with_calibrated_thresholds(mut self, cal: &ThresholdCalibration) -> Result<Self> {
        self.apply_calibrated_thresholds(cal)?;
        Ok(self)
    }

    fn nms_config(&self, nms_override: Option<&NmsOverride>) -> Result<NmsConfig> {
        let mut nms = self.base_nms(nms_override);
        if let Some(rank) = embedded_rank(&self.model, &self.cfg)? {
            nms.rank_table = Some(rank);
        }
        Ok(nms)
    }

    fn base_nms(&self, nms_override: Option<&NmsOverride>) -> NmsConfig {
        let mut nms = self.cfg.nms();
        nms.multi_label = self.options.multi_label;
        if let Some(c) = nms_override.and_then(|ov| ov.conf.as_ref()) {
            (nms.conf, nms.per_class_conf, nms.conf_inclusive) =
                (c.conf, c.per_class_conf.clone(), c.conf_inclusive);
        } else {
            (nms.per_class_conf, nms.conf_inclusive) =
                (self.options.per_class_conf.clone(), self.options.conf_inclusive);
        }
        if let Some(max_det) = nms_override.and_then(|ov| ov.max_det) {
            nms.max_det = max_det;
        }
        if let Some(max_nms) = self.options.max_nms {
            nms.max_candidates = max_nms;
        }
        nms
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
        self.predict_with_edges(img, self.options.refine_edges)
    }

    /// Predict a batch of images, in input order (honoring [`Self::refine_edges`]).
    pub fn predict_batch(&self, imgs: &[Image]) -> Result<Vec<Prediction>> {
        self.predict_images(imgs, self.options.refine_edges)
    }

    /// Predict a batch of images, optionally applying single-pass RGB edge refinement.
    pub fn predict_batch_with_edges(&self, imgs: &[Image], refine_edges: bool) -> Result<Vec<Prediction>> {
        self.predict_images(imgs, refine_edges)
    }

    pub(crate) fn run_with_imgsz_override(
        &self,
        imgs: &[&Image],
        rect: bool,
        imgsz: u32,
        nms_override: Option<&NmsOverride>,
    ) -> Result<Vec<Prediction>> {
        self.run_view(imgs, rect, imgsz, nms_override, false)
    }

    pub(crate) fn run_view(
        &self,
        imgs: &[&Image],
        rect: bool,
        imgsz: u32,
        nms_override: Option<&NmsOverride>,
        mirrored: bool,
    ) -> Result<Vec<Prediction>> {
        self.run_chunks(imgs, rect, [imgsz; 2], nms_override, mirrored, false)
    }

    /// Predict one image, explicitly choosing whether single-pass RGB edge refinement
    /// ([`Self::predict_refined_edges`]) runs.
    pub fn predict_with_edges(&self, img: &Image, refine_edges: bool) -> Result<Prediction> {
        if self.cfg.tta_hflip {
            Ok(self.predict_images(std::slice::from_ref(img), refine_edges)?.pop().expect("one image"))
        } else if refine_edges {
            self.predict_refined_edges(img)
        } else {
            Ok(self
                .run_with_imgsz_override(&[img], self.cfg.rect, self.cfg.imgsz, None)?
                .pop()
                .expect("one image in, one out"))
        }
    }

    pub(super) fn check_edge_table(&self, edges: bool) -> Result<()> {
        config_error_if!(!edges && self.cfg.edge_table.is_some(), "edge_table requires refine_edges = true");
        Ok(())
    }

    pub(super) fn predict_images(&self, imgs: &[Image], edges: bool) -> Result<Vec<Prediction>> {
        self.predict_image_views(&imgs.iter().map(ImageView::from).collect::<Vec<_>>(), edges)
    }

    fn predict_image_views(&self, views: &[ImageView<'_>], edges: bool) -> Result<Vec<Prediction>> {
        self.check_edge_table(edges)?;
        if views.is_empty() {
            return Ok(Vec::new());
        }
        let target = [self.cfg.imgsz; 2];
        let rect = self.cfg.rect && one_canvas_iter(views.iter().map(ImageView::size), target);
        if self.cfg.tta_hflip {
            self.run_chunks_hflip(views, rect, target, edges)
        } else {
            self.run_chunks(views, rect, target, None, false, edges)
        }
    }

    pub(crate) fn run_chunks<'a, I: Copy + Into<ImageView<'a>>>(
        &self,
        imgs: &[I],
        rect: bool,
        target: [u32; 2],
        nms_override: Option<&NmsOverride>,
        mirrored: bool,
        edges: bool,
    ) -> Result<Vec<Prediction>> {
        self.check_edge_table(edges)?;
        let imgs: &[ImageView<'_>] = &imgs.iter().map(|&i| i.into()).collect::<Vec<_>>();
        // Edge refinement can be requested per call, independently of the predictor defaults.
        let mut options = self.cfg.edge_options();
        let embedded;
        if edges && !self.cfg.ignore_embedded_tables && options.table.is_none() {
            embedded = self.model.embedded_tables().edge()?;
            options.table = embedded.as_deref();
        }
        const CPU_BATCH_CHUNK: usize = 2;
        let run = |chunk: &[ImageView<'_>]| {
            let output = ViewOutput { mirror: mirrored, edges: edges.then_some((chunk, options)) };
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

    pub(crate) fn run_uploaded_with_canvas(
        &self,
        dev_imgs: &[Tensor],
        imgs: &[&Image],
        rect: bool,
        target: [u32; 2],
        nms_override: Option<&NmsOverride>,
        mirrored: bool,
    ) -> Result<Vec<Prediction>> {
        self.check_edge_table(false)?;
        config_error_if!(
            dev_imgs.len() != imgs.len(),
            "run_uploaded_with_canvas: {} device images for {} host images",
            dev_imgs.len(),
            imgs.len()
        );
        let t0 = Instant::now();
        let imgs: &[ImageView<'_>] = &imgs.iter().map(|&i| i.into()).collect::<Vec<_>>();
        let letterboxes = compute_letterboxes(imgs, rect, target)?;
        let (device, dtype) = (self.model.device(), self.model.dtype());
        let input = letterbox::sample_uploaded(dev_imgs, imgs, &letterboxes, device, dtype, mirrored)?;
        let sizes = imgs.iter().map(ImageView::size).collect();
        let output = ViewOutput { mirror: mirrored, edges: None };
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
        if output.mirror {
            batch.input = reflect_tensor_h(batch.input)?;
        }
        self.run_oriented(batch, start, nms_override, output)
    }

    fn v2_allows_lazy(&self, m: &FoloV2Model, nms: &NmsConfig) -> bool {
        !m.head.has_iou_head
            || ((self.cfg.iou_alpha - crate::model::v2::DEFAULT_IOU_FUSION_ALPHA).abs() == 0.0
                && !nms.wants_iou_logits())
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
        let (nms, n) = (self.nms_config(nms_override)?, batch.len() as f64);
        let finish = |mut dets: Vec<Vec<Detection>>| {
            output.adjust(&mut dets, &batch.letterboxes, EdgeInput::Tensor(&batch.input));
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
        let (dets, inf, post) = match &self.model {
            Detector::V1(m) if m.candidates_first_applies(batch.input.device(), &nms) => run_cands!(m),
            Detector::V2(m)
                if self.v2_allows_lazy(m, &nms) && m.candidates_first_applies(batch.input.device(), &nms) =>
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
        imgs: &[ImageView<'_>],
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
        if output.mirror {
            // The direct int8 stem consumes one packed u32 per pixel.
            rgb0[..imgs.len() * h * w].chunks_exact_mut(w).for_each(<[_]>::reverse);
        }
        let (pre, nms, b) = (ms(t0), self.nms_config(nms_override)?, imgs.len());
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
                run_rgb0!(m, self.v2_allows_lazy(m, &nms), |o: crate::model::v2::HeadOutputV2| {
                    o.detections(&nms, self.cfg.iou_alpha)
                })
            }
        };
        let t_unmap = Instant::now();
        output.adjust(&mut dets, &letterboxes, EdgeInput::Rgb0(&rgb0[..b * h * w], h, w));
        folo_core::cpu::q8::recycle(rgb0);
        let mapped = unmap_detections(dets, &letterboxes);
        let (post, n) = (post + ms(t_unmap), imgs.len() as f64);
        let timing = Timing::new(pre / n, inf / n, post / n);
        Ok(imgs
            .iter()
            .zip(mapped)
            .map(|(img, detections)| Prediction {
                width: img.width(),
                height: img.height(),
                detections,
                timing,
            })
            .collect())
    }

    fn wait_for_device(&self) -> Result<()> {
        if self.options.detailed_timing && !self.model.device().is_cpu() {
            folo_core::backend::synchronize(self.model.device())?;
        }
        Ok(())
    }

    /// Letterbox `imgs` into a [`PreparedBatch`] on the model's device and dtype.
    pub fn prepare(&self, imgs: &[Image], rect: bool) -> Result<PreparedBatch> {
        self.prepare_views(&imgs.iter().map(ImageView::from).collect::<Vec<_>>(), rect)
    }

    fn prepare_for_canvas(
        &self,
        imgs: &[ImageView<'_>],
        rect: bool,
        target: [u32; 2],
    ) -> Result<PreparedBatch> {
        let letterboxes = compute_letterboxes(imgs, rect, target)?;
        let (device, dtype) = (self.model.device(), self.model.dtype());
        let on_device = if device.is_cpu() {
            None
        } else {
            letterbox_on_device_views(imgs, &letterboxes, device, dtype)?
        };
        let input = match on_device {
            Some(x) => x,
            None => host_fallback_tensor(imgs, &letterboxes, device, dtype)?,
        };
        Ok(PreparedBatch { input, letterboxes, sizes: imgs.iter().map(ImageView::size).collect() })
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
        // Decoded boxes and scores have no DFL entropy or stride inputs for the rank readout.
        let (nms, mode) = (self.base_nms(None), self.model.head_mode());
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

fn one_canvas_iter(mut sizes: impl Iterator<Item = [u32; 2]>, [w, h]: [u32; 2]) -> bool {
    let opts = rect_opts(true);
    let canvas = |[iw, ih]: [u32; 2]| (iw > 0 && ih > 0).then(|| Letterbox::compute(iw, ih, w, h, &opts).out);
    let Some(first) = sizes.next().and_then(canvas) else { return false };
    sizes.all(|size| canvas(size) == Some(first))
}

pub(crate) fn one_canvas(imgs: &[Image], s: u32) -> bool {
    one_canvas_iter(imgs.iter().map(|i| [i.width, i.height]), [s; 2])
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
mod tests;
