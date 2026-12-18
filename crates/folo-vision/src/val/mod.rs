//! Validation: a model on a dataset split, scored with [`Evaluator`] (`docs/MODEL.md` §8.7, `docs/METRICS.md`).

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use folo_core::{DType, Device, Tensor};
use folo_data::{Batch, DataLoader, Dataset, LoaderConfig};
use folo_nn::Module;
use rayon::prelude::*;
use serde::Serialize;

use crate::boxes::Xyxy;
use crate::error::{Error, Result};
use crate::eval::{ThresholdCalibration, validate_per_class_conf};
#[cfg(test)]
use crate::fusion::BoxFusion;
use crate::metrics::{EvalConfig, EvalReport, Evaluator, Truth};
use crate::model::v2::{DEFAULT_IOU_FUSION_ALPHA, FoloV2Model, fuse_cls_iou_scores, fuse_decoded_iou_ca};
use crate::model::{Detector, DetectorOutput, DflAux, DflAuxOutputs, FoloModel, HeadMode};
use crate::nms::{Detection, DflInputs, NmsConfig};

use crate::tta::paired::{ViewPair, ViewSet};
use paired::Predicted;

mod paired;
mod rect;
mod views;

use views::Views;
pub use views::{CanvasCounts, validate_auto_size_detector};

const MIN_PAIRS: usize = 16 * 1024;

/// Validation settings. [`ValConfig::new`] gives MODEL.md §8.7's.
#[derive(Clone, Debug, PartialEq)]
pub struct ValConfig {
    /// Square input size (a multiple of 32).
    pub imgsz: u32,
    /// Images per forward pass.
    pub batch: usize,
    /// Loader worker threads.
    pub workers: usize,
    /// Post-processing: [`NmsConfig::val`].
    pub nms: NmsConfig,
    /// How many leading images of the split to return as [`ValSample`]s.
    pub samples: usize,
    /// Score threshold of the sample predictions (default `0.25`).
    pub sample_conf: f32,
    /// Also return every image's detections in original-image pixels ([`ValResult::detections`]).
    pub keep_detections: bool,
    /// Head branch to evaluate (`None` uses the model's mode).
    pub head: Option<HeadMode>,
    /// Evaluation settings forwarded to [`Evaluator::with_config`].
    pub eval: EvalConfig,
    /// FOLO v2 localization-quality fusion exponent `alpha` in `[0, 1)` (`p_cls^(1 - alpha) * p_iou^alpha`, default `0.5`).
    pub iou_alpha: f32,
}

impl ValConfig {
    /// MODEL.md §8.7 at `imgsz` with `batch` images per forward pass and 16 samples.
    pub fn new(imgsz: u32, batch: usize) -> Self {
        ValConfig {
            imgsz,
            batch,
            workers: crate::train::default_workers(),
            nms: NmsConfig::val(),
            samples: 16,
            sample_conf: 0.25,
            keep_detections: false,
            head: None,
            eval: EvalConfig::default(),
            iou_alpha: DEFAULT_IOU_FUSION_ALPHA,
        }
    }

    /// Builder setting FOLO v2 localization-quality fusion exponent `iou_alpha` in `[0, 1)`.
    pub fn with_iou_alpha(mut self, iou_alpha: f32) -> Self {
        self.iou_alpha = iou_alpha;
        self
    }

    /// Builder setting the NMS suppression rule (`self.nms.nms_kind`).
    pub fn with_nms_kind(mut self, nms_kind: crate::nms::NmsKind) -> Self {
        self.nms.nms_kind = nms_kind;
        self
    }
}

/// One validation image with its ground truth and predictions, in original-image pixels.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ValSample {
    /// Index of the image in the split.
    pub index: usize,
    /// Image file, for file-backed datasets.
    pub file: Option<String>,
    /// Original width.
    pub width: u32,
    /// Original height.
    pub height: u32,
    /// Ground truth.
    pub truth: Vec<Truth>,
    /// Predictions with `score >= sample_conf`, highest first.
    pub pred: Vec<Detection>,
}

/// What [`validate`] returns.
#[derive(Clone, Debug)]
pub struct ValResult {
    /// Evaluation metrics.
    pub report: EvalReport,
    /// Sample images.
    pub samples: Vec<ValSample>,
    /// With [`ValConfig::keep_detections`]: per image, its dataset index and detections in original pixels.
    pub detections: Vec<(usize, Vec<Detection>)>,
    /// Wall time in seconds.
    pub seconds: f64,
}

impl ValResult {
    /// Global and per-class F1-optimal confidence thresholds computed during validation.
    pub fn thresholds(&self) -> &ThresholdCalibration {
        &self.report.thresholds
    }

    /// Per-class F1-optimal confidence threshold map.
    pub fn per_class_conf(&self) -> BTreeMap<u32, f32> {
        self.report.thresholds.per_class_map()
    }
}

pub(crate) fn batch_tensor(batch: &mut Batch, device: Device, dtype: DType) -> Result<Tensor> {
    if !batch.images_u8.is_empty() {
        let t = Tensor::from_vec(std::mem::take(&mut batch.images_u8), batch.shape)?;
        return if device.is_cpu() {
            Ok(t.to_dtype(dtype)?.div_scalar(255.0)?)
        } else {
            Ok(t.to_device(device)?.u8_to_float_scale(1.0 / 255.0, dtype)?)
        };
    }
    let t = Tensor::from_vec(std::mem::take(&mut batch.images), batch.shape)?;
    let t = if device.is_cpu() { t } else { t.to_device(device)? };
    Ok(t.to_dtype(dtype)?)
}

pub(crate) fn batch_truths(batch: &Batch) -> Vec<Vec<Truth>> {
    let [n, _, h, w] = batch.shape;
    let (fw, fh) = (w as f32, h as f32);
    let mut out = vec![Vec::new(); n];
    for &[bi, cls, cx, cy, bw, bh] in &batch.targets {
        let (cx, cy, hw, hh) = (cx * fw, cy * fh, bw * fw * 0.5, bh * fh * 0.5);
        out[bi as usize]
            .push(Truth { bbox: Xyxy::new(cx - hw, cy - hh, cx + hw, cy + hh), class: cls as u32 });
    }
    out
}

pub(crate) fn clipped_to_image(dets: &[Detection], meta: &folo_data::ImageMeta) -> Vec<Detection> {
    let ([rx, ry], [px, py]) = (meta.ratio, meta.pad);
    let (x2, y2) = (px + meta.orig_size[0] as f32 * rx, py + meta.orig_size[1] as f32 * ry);
    dets.iter()
        .map(|d| Detection {
            bbox: Xyxy::new(
                d.bbox.x1.clamp(px, x2),
                d.bbox.y1.clamp(py, y2),
                d.bbox.x2.clamp(px, x2),
                d.bbox.y2.clamp(py, y2),
            ),
            ..*d
        })
        .collect()
}

enum ValModel<'a> {
    V1(&'a FoloModel),
    V2(&'a FoloV2Model),
}

macro_rules! delegate_val_model {
    ($(fn $name:ident(&self) -> $ret:ty;)*) => {
        $(fn $name(&self) -> $ret { match self { ValModel::V1(m) => m.$name(), ValModel::V2(m) => m.$name() } })*
    };
}

impl<'a> ValModel<'a> {
    fn from_detector(d: &'a Detector) -> Self {
        match d {
            Detector::V1(m) => ValModel::V1(m),
            Detector::V2(m) => ValModel::V2(m),
        }
    }
    delegate_val_model! {
        fn is_training(&self) -> bool;
        fn head_mode(&self) -> HeadMode;
        fn has_o2o(&self) -> bool;
        fn arch(&self) -> String;
        fn num_classes(&self) -> usize;
        fn device(&self) -> Device;
        fn dtype(&self) -> DType;
    }
    fn head_name(&self) -> &str {
        match self {
            ValModel::V1(m) => m.config().head.as_str(),
            ValModel::V2(m) => m.config().head.as_str(),
        }
    }
    fn forward_head(&self, x: &Tensor, mode: HeadMode) -> Result<DetectorOutput> {
        Ok(match self {
            ValModel::V1(m) => DetectorOutput::from_v1(m.forward_head(x, mode)?),
            ValModel::V2(m) => DetectorOutput::from_v2(m.forward_head(x, mode)?),
        })
    }
}

/// Evaluate a FOLO v1 `model` (in eval mode) on `ds`.
pub fn validate(model: &FoloModel, ds: Arc<dyn Dataset>, cfg: &ValConfig) -> Result<ValResult> {
    validate_counted_inner(ValModel::V1(model), ds, cfg).map(|(r, _)| r)
}

/// Evaluate a [`FoloV2Model`] (`folo2-*`) on `ds`.
pub fn validate_v2(model: &FoloV2Model, ds: Arc<dyn Dataset>, cfg: &ValConfig) -> Result<ValResult> {
    validate_counted_inner(ValModel::V2(model), ds, cfg).map(|(r, _)| r)
}

/// Evaluate a unified [`Detector`] (`folo-*` or `folo2-*`) on `ds`.
pub fn validate_detector(model: &Detector, ds: Arc<dyn Dataset>, cfg: &ValConfig) -> Result<ValResult> {
    validate_counted_inner(ValModel::from_detector(model), ds, cfg).map(|(r, _)| r)
}

/// Score one view with the RGB adjustment from [`crate::Predictor::predict_refined_edges`].
/// Like ordinary validation this uses a square canvas and the configured NMS.
pub fn validate_refined_edges_detector(
    model: &Detector,
    ds: Arc<dyn Dataset>,
    cfg: &ValConfig,
) -> Result<ValResult> {
    validate_views(ValModel::from_detector(model), ds, cfg, Views::Edges).map(|(r, _, _)| r)
}

/// Score one detector pass with the rectangular canvases used by [`crate::Predictor`].
/// Each batch keeps square inputs if its images need different stride-aligned shapes.
/// With batch size one, padding is always trimmed to the next multiple of 32.
/// Set `refine_edges` to apply the same RGB box correction as `validate_refined_edges_detector`.
pub fn validate_rect_detector(
    model: &Detector,
    ds: Arc<dyn Dataset>,
    cfg: &ValConfig,
    refine_edges: bool,
) -> Result<ValResult> {
    validate_views(ValModel::from_detector(model), ds, cfg, Views::Rect { refine_edges }).map(|(r, _, _)| r)
}

/// Run [`crate::Predictor::predict_batch_fit_area`] geometry in a single pass.
/// The loader uses [`Dataset::image_size`] to select a target before decoding.
/// Unknown dimensions request the nominal square. Use batch one for independent targets.
pub fn validate_fit_area_detector(
    model: &Detector,
    ds: Arc<dyn Dataset>,
    cfg: &ValConfig,
    refine_edges: bool,
) -> Result<ValResult> {
    if cfg.imgsz > 8192 {
        return Err(Error::Config("fit-area requires imgsz at most 8192".into()));
    }
    validate_views(ValModel::from_detector(model), ds, cfg, Views::Area { refine_edges }).map(|(r, _, _)| r)
}

/// Score an ordinary square view and a mirrored square view together.
/// The dataset must return the same image on both reads of an index.
/// This uses the same merge as [`crate::Predictor::predict_paired`].
pub fn validate_paired_detector(
    model: &Detector,
    ds: Arc<dyn Dataset>,
    cfg: &ValConfig,
    mirrored_imgsz: u32,
) -> Result<ValResult> {
    let pair = ViewSet::paired(cfg.imgsz, mirrored_imgsz)?;
    validate_views(ValModel::from_detector(model), ds, cfg, Views::Multi(pair)).map(|(r, _, _)| r)
}

/// Validate the same images at four sizes, reflecting views two and four.
/// These sizes replace `cfg.imgsz`. Each repeated read of an index must
/// return the same source image. See [`crate::Predictor::predict_pyramid`].
pub fn validate_pyramid_detector(
    model: &Detector,
    ds: Arc<dyn Dataset>,
    cfg: &ValConfig,
    sides: [u32; 4],
) -> Result<ValResult> {
    let views = ViewSet::pyramid(sides)?;
    let cfg = ValConfig { imgsz: sides[0], ..cfg.clone() };
    validate_views(ValModel::from_detector(model), ds, &cfg, Views::Multi(views)).map(|(r, _, _)| r)
}

/// Evaluate with the learned four-view confidence and edge adjustment. The
/// loader and repeated-read contract match [`validate_pyramid_detector`].
/// See [`crate::Predictor::predict_refined_pyramid`] for the fitting conditions.
pub fn validate_refined_pyramid_detector(
    model: &Detector,
    ds: Arc<dyn Dataset>,
    cfg: &ValConfig,
    sides: [u32; 4],
) -> Result<ValResult> {
    let views = ViewSet::refined_pyramid(sides)?;
    let cfg = ValConfig { imgsz: sides[0], ..cfg.clone() };
    validate_views(ValModel::from_detector(model), ds, &cfg, Views::Multi(views)).map(|(r, _, _)| r)
}

/// Validate with [`crate::Predictor::predict_adaptive_pyramid`]. Returns the
/// result and the number of images that needed all four forwards. Each
/// view is loaded for all images, as in [`validate_pyramid_detector`].
pub fn validate_adaptive_pyramid_detector(
    model: &Detector,
    ds: Arc<dyn Dataset>,
    cfg: &ValConfig,
    sides: [u32; 4],
) -> Result<(ValResult, usize)> {
    let views = ViewSet::adaptive_pyramid(sides)?;
    let cfg = ValConfig { imgsz: sides[0], ..cfg.clone() };
    validate_views(ValModel::from_detector(model), ds, &cfg, Views::Multi(views))
        .map(|(r, _, used)| (r, used[2]))
}

/// Validate with [crate::Predictor::predict_adaptive_pair]. Counts correspond
/// to the second, third and fourth requested sizes, one selection per image.
/// The validation loaders prepare all four scales before model dispatch.
pub fn validate_adaptive_pair_detector(
    model: &Detector,
    ds: Arc<dyn Dataset>,
    cfg: &ValConfig,
    sides: [u32; 4],
) -> Result<(ValResult, [usize; 3])> {
    let views = ViewSet::adaptive_pair(sides)?;
    let cfg = ValConfig { imgsz: sides[0], ..cfg.clone() };
    validate_views(ValModel::from_detector(model), ds, &cfg, Views::Multi(views))
        .map(|(r, _, used)| (r, used))
}

#[cfg(test)]
fn validate_counted(model: &FoloModel, ds: Arc<dyn Dataset>, cfg: &ValConfig) -> Result<(ValResult, usize)> {
    validate_counted_inner(ValModel::V1(model), ds, cfg)
}

fn validate_counted_inner(
    model: ValModel<'_>,
    ds: Arc<dyn Dataset>,
    cfg: &ValConfig,
) -> Result<(ValResult, usize)> {
    validate_views(model, ds, cfg, Views::Single).map(|(r, pairs, _)| (r, pairs))
}

fn validate_views(
    model: ValModel<'_>,
    ds: Arc<dyn Dataset>,
    cfg: &ValConfig,
    mut mode: Views<'_>,
) -> Result<(ValResult, usize, [usize; 3])> {
    let t0 = Instant::now();
    check_config_inner(&model, ds.class_names().len(), cfg)?;
    let (views, edges, trim) = mode.settings();
    let final_nms = &cfg.nms;
    let view_cfg = views.map(|_| ValConfig { nms: ViewPair::view_nms(final_nms), ..cfg.clone() });
    let cfg = view_cfg.as_ref().unwrap_or(cfg);
    let (head, nc) = (cfg.head.unwrap_or(model.head_mode()), model.num_classes());
    let ev = Evaluator::with_config(nc, cfg.eval.clone());
    if ds.is_empty() {
        let seconds = t0.elapsed().as_secs_f64();
        return Ok((
            ValResult { report: ev.compute(), samples: Vec::new(), detections: Vec::new(), seconds },
            0,
            [0; 3],
        ));
    }
    let device = model.device();
    // Divide the worker budget across the active views. A zero-worker
    // loader decodes inline. Limit prefetch with four independent loaders.
    let count = views.map_or(1, ViewSet::count);
    let make_loader = |size, index: usize| {
        let mut config = LoaderConfig::val(cfg.batch, size);
        config.workers = cfg.workers / count + usize::from(index >= count - cfg.workers % count);
        config.u8_images = edges || !device.is_cpu();
        if count == 4 {
            config.prefetch_batches = 1;
        }
        mode.loader(ds.clone(), config)
    };
    let loader = make_loader(cfg.imgsz, 0)?;
    let extra = views
        .into_iter()
        .flat_map(ViewSet::iter)
        .skip(1)
        .enumerate()
        .map(|(i, (size, mirror))| make_loader(size, i + 1).map(|loader| (loader, mirror)))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let (tx, rx) = std::sync::mpsc::sync_channel::<Decoded>(1);
    let (most, gpu_ctx) = (AtomicUsize::new(0), folo_gpu::context_for(device));
    let fixed = views.map_or(1, ViewSet::fixed_count);
    let (ev, samples, kept, from_pairs, used) = std::thread::scope(|scope| -> Result<_> {
        // One reply per adaptive batch. The forward thread reads it
        // before the first optional pass. With a selective fourth
        // pass this overlaps the decision with the third forward.
        let (choices, requests) = std::sync::mpsc::channel::<Vec<Option<usize>>>();
        let tx = tx;
        let edge_recycler = edges.then(|| loader.recycler());
        let post = scope.spawn(|| -> Result<Post> {
            // Own the sender so an early postprocessing error unblocks recv.
            let choices = choices;
            let mut post = Post::new(ev, &most);
            post.edge_recycler = edge_recycler;
            post.views = views.map(|p| (p, final_nms));
            for d in rx {
                post.add(d, &*ds, cfg)?;
                if let Some(views) = views.filter(|v| v.decide_after() == Some(post.waiting.len())) {
                    post.selected = Predicted::select(&post.waiting, views)?;
                    for &slot in post.selected.iter().flatten() {
                        post.used[slot - 1] += 1;
                    }
                    if choices.send(post.selected.clone()).is_err() {
                        break;
                    }
                }
            }
            if !post.waiting.is_empty() {
                return Err(Error::Dataset("incomplete multi-view validation batch".into()));
            }
            Ok(post)
        });
        let mut source = crate::train::feed::prepared_batches(loader.epoch(0), device, edges, move |b| {
            if trim {
                rect::trim(b);
            }
        })?;
        let dtype = model.dtype();
        let mut others = extra
            .into_iter()
            .enumerate()
            .map(|(index, (loader, mirror))| {
                // The GPU feeder stages the entire batch ahead of time and recycles
                // its host pixels. Keep optional views on the host until selection.
                let stage_on = if index + 1 < fixed { device } else { Device::Cpu };
                crate::train::feed::batch_source(loader.epoch(0), stage_on).map(|source| (source, mirror))
            })
            .collect::<Result<Vec<_>>>()?;
        let send = |mut batch: Batch,
                    staged: Option<folo_gpu::Staged>,
                    reflection: Option<ViewPair>,
                    first: bool,
                    mask: Option<&[bool]>|
         -> Result<bool> {
            let truths = if first { batch_truths(&batch) } else { Vec::new() };
            if let Some(selection) = mask {
                if selection.len() != batch.meta.len() || selection.len() != batch.len() {
                    return Err(Error::Dataset("adaptive view batch length mismatch".into()));
                }
                if !selection.iter().any(|&keep| keep) {
                    return Ok(tx
                        .send(Decoded {
                            images: Outputs::Host(Vec::new()),
                            edge_pixels: None,
                            aux: DflAuxOutputs::Host(DflAux::default()),
                            nc,
                            mode: head,
                            truths,
                            meta: batch.meta,
                        })
                        .is_ok());
                }
                debug_assert!(staged.is_none());
                paired::select_pixels(&mut batch, selection)?;
            }
            let edge_pixels = edges.then(|| {
                let bytes = std::mem::take(&mut batch.images_u8);
                if staged.is_none() {
                    // Same division as the loader's F32 path. GPU batches
                    // already have an independent staged input.
                    batch.images = bytes.par_iter().map(|&v| f32::from(v) / 255.).collect();
                }
                ([batch.shape[3], batch.shape[2]], bytes)
            });
            let x =
                crate::train::feed::load_batch_tensor(gpu_ctx.as_ref(), device, &mut batch, staged, dtype)?;
            let x = match reflection {
                Some(p) => p.reflect_input(x)?,
                None => x,
            };
            let det_out = {
                let _g = folo_core::no_grad();
                model.forward_head(&x, head)?
            };
            drop(x);
            let output = &det_out.head;
            let (nc, mode, a) = (output.num_classes, output.mode, output.num_anchors());
            let cap = pair_capacity(most.load(Ordering::Relaxed), a, nc);
            let aux = output.dfl_aux_outputs(&cfg.nms)?;
            let images = if cfg.iou_alpha > 0.0
                && let Some(iou_raw) = &det_out.iou_raw
            {
                if !output.box_raw.device().is_cpu()
                    && a > 0
                    && iou_raw.device() == output.box_raw.device()
                    && iou_raw.dims() == [output.batch(), 1, a]
                {
                    let _g = folo_core::no_grad();
                    let decoded_ba = output.decoded_on_device()?;
                    if let Some(cap) = cap
                        && cfg.iou_alpha == DEFAULT_IOU_FUSION_ALPHA
                        && !cfg.nms.conf_inclusive
                        && mode == HeadMode::O2m
                        && pairs_apply(&cfg.nms)
                        && cfg.nms.candidate_conf() > f32::MIN_POSITIVE.sqrt()
                        && folo_gpu::detect::supported(device)
                    {
                        let decoded = fuse_decoded_iou_ca(&decoded_ba, iou_raw, nc)?;
                        let pairs = folo_gpu::detect::multi_label_candidates(
                            &decoded,
                            cfg.nms.candidate_conf(),
                            cap,
                        )?;
                        let boxes = decoded.narrow(1, 0, 4)?;
                        Outputs::Pairs { pairs, boxes, decoded, cap, anchors: a }
                    } else {
                        Outputs::DeviceIou {
                            decoded: decoded_ba,
                            iou_raw: iou_raw.to_dtype(DType::F32)?,
                            anchors: a,
                        }
                    }
                } else {
                    Outputs::Host(det_out.decode_images(cfg.iou_alpha)?)
                }
            } else if output.box_raw.device().is_cpu() {
                Outputs::Host(output.decode_images()?)
            } else if let Some(cap) = cap
                && mode == HeadMode::O2m
                && pairs_apply(&cfg.nms)
                && folo_gpu::detect::supported(device)
            {
                let decoded = output.decoded_on_device()?.transpose(1, 2)?;
                let pairs =
                    folo_gpu::detect::multi_label_candidates(&decoded, cfg.nms.candidate_conf(), cap)?;
                let boxes = decoded.narrow(1, 0, 4)?;
                Outputs::Pairs { pairs, boxes, decoded, cap, anchors: a }
            } else {
                Outputs::Device(output.decoded_on_device()?, a)
            };
            drop(det_out);
            Ok(tx.send(Decoded { images, edge_pixels, aux, nc, mode, truths, meta: batch.meta }).is_ok())
        };
        'batches: loop {
            let Some(item) = source.next() else {
                for (iter, _) in &mut others {
                    if let Some(item) = iter.next() {
                        item?;
                        return Err(Error::Dataset("extra batch in validation view".into()));
                    }
                }
                break;
            };
            let (batch, staged) = item?;
            mode.record(&batch);
            if !send(batch, staged, None, true, None)? {
                break;
            }
            let mut chosen = Vec::new();
            for (index, (iter, mirror)) in others.iter_mut().enumerate() {
                let (batch, staged) =
                    iter.next().ok_or_else(|| Error::Dataset("validation view ended early".into()))??;
                let slot = index + 1;
                if slot == fixed {
                    let Ok(selection) = requests.recv() else {
                        break 'batches;
                    };
                    chosen = selection;
                }
                let mask =
                    (slot >= fixed).then(|| chosen.iter().map(|&s| s == Some(slot)).collect::<Vec<_>>());
                if !send(batch, staged, *mirror, false, mask.as_deref())? {
                    break 'batches;
                }
            }
        }
        drop((source, others, tx));
        let post = post.join().unwrap_or_else(|p| std::panic::resume_unwind(p))?;
        Ok((post.ev, post.samples, post.kept, post.from_pairs, post.used))
    })?;
    let seconds = t0.elapsed().as_secs_f64();
    Ok((ValResult { report: ev.compute(), samples, detections: kept, seconds }, from_pairs, used))
}

/// Validate config before reading any images (FOLO v1).
pub fn check_config(model: &FoloModel, classes: usize, cfg: &ValConfig) -> Result<()> {
    check_config_inner(&ValModel::V1(model), classes, cfg)
}

/// [`check_config`] for a unified [`Detector`] (`folo-*` or `folo2-*`).
pub fn check_config_detector(model: &Detector, classes: usize, cfg: &ValConfig) -> Result<()> {
    check_config_inner(&ValModel::from_detector(model), classes, cfg)
}

fn check_config_inner(model: &ValModel<'_>, classes: usize, cfg: &ValConfig) -> Result<()> {
    if model.is_training() {
        return Err(Error::Config("validate: the model is in training mode; call eval() first".into()));
    }
    let n = &cfg.nms;
    let unit = |x: f32| (0.0..=1.0).contains(&x);
    if !unit(n.conf)
        || !unit(n.iou)
        || !unit(n.fusion_iou)
        || !unit(cfg.sample_conf)
        || !(0.0..1.0).contains(&cfg.iou_alpha)
        || n.max_det == 0
        || n.max_candidates == 0
    {
        return Err(Error::Config(format!(
            "validation needs conf, iou, fusion_iou and sample_conf in 0..=1, iou_alpha in [0, 1) and max_det, max_candidates >= 1; got \
             conf {} iou {} fusion_iou {} sample_conf {} iou_alpha {} max_det {} max_candidates {}",
            n.conf, n.iou, n.fusion_iou, cfg.sample_conf, cfg.iou_alpha, n.max_det, n.max_candidates
        )));
    }
    if let Some(map) = &n.per_class_conf {
        validate_per_class_conf(map)?;
    }
    crate::predict::validate_nms_rules(n.nms_kind, n.score, n.fusion)?;
    if cfg.head.unwrap_or(model.head_mode()) == HeadMode::O2o && !model.has_o2o() {
        return Err(Error::Config(format!(
            "validation with head o2o needs a model with the one-to-one head; {} has head `{}`",
            model.arch(),
            model.head_name()
        )));
    }
    let nc = model.num_classes();
    if classes > nc {
        return Err(Error::Dataset(format!("the dataset has {classes} classes but the model only {nc}")));
    }
    if !cfg.imgsz.is_multiple_of(32) || cfg.imgsz == 0 || cfg.batch == 0 {
        return Err(Error::Config(format!(
            "validation needs imgsz a positive multiple of 32 and batch >= 1, got imgsz {} batch {}",
            cfg.imgsz, cfg.batch
        )));
    }
    Ok(())
}

struct Decoded {
    images: Outputs,
    edge_pixels: Option<([usize; 2], Vec<u8>)>,
    aux: DflAuxOutputs,
    nc: usize,
    mode: HeadMode,
    truths: Vec<Vec<Truth>>,
    meta: Vec<folo_data::ImageMeta>,
}

enum Outputs {
    Host(Vec<(Vec<Xyxy>, Vec<f32>)>),
    Device(Tensor, usize),
    DeviceIou { decoded: Tensor, iou_raw: Tensor, anchors: usize },
    Pairs { pairs: Tensor, boxes: Tensor, decoded: Tensor, cap: usize, anchors: usize },
}

pub(crate) fn unmap_box(meta: &folo_data::ImageMeta, b: &Xyxy) -> Xyxy {
    Xyxy::from_array(meta.unmap_xyxy(b.to_array()))
}

fn pairs_apply(nms: &NmsConfig) -> bool {
    nms.multi_label && nms.candidate_conf() >= f32::MIN_POSITIVE
}

fn pair_capacity(most: usize, a: usize, nc: usize) -> Option<usize> {
    let half = (4 + nc).saturating_mul(a) / 2;
    let (want, limit) = (most + most / 4, half.saturating_sub(1) / 3);
    if want.saturating_mul(3) > half || limit == 0 {
        return None;
    }
    Some(want.max(MIN_PAIRS).next_multiple_of(1024).min(limit))
}

/// Download `primary` tensors alongside any device DFL stats in `aux` in one GPU round-trip when possible.
fn download_with_aux(primary: &[&Tensor], aux: DflAuxOutputs) -> Result<(Vec<Tensor>, DflAux)> {
    let dev = primary[0].device();
    if let Some(ctx) = folo_gpu::context_for(dev)
        && primary.iter().all(|t| t.device() == dev)
    {
        let stats_t = aux.device_stats_tensor().filter(|s| s.device() == dev);
        let mut dl: Vec<&Tensor> = primary.to_vec();
        if let Some(s) = stats_t {
            dl.push(s);
        }
        let mut host = folo_gpu::download_many(&ctx, &dl)?;
        let stats_raw = stats_t.map(|_| host.pop().expect("aux stats").to_vec::<f32>()).transpose()?;
        return Ok((host, aux.finish_with_stats(stats_raw)?));
    }
    let aux = aux.download()?;
    let host = primary
        .iter()
        .map(|t| {
            if t.device().is_cpu() {
                Ok((*t).clone())
            } else {
                Tensor::from_storage(folo_core::Storage::Cpu(t.to_cpu_storage()?), t.shape().clone())
            }
        })
        .collect::<folo_core::Result<_>>()?;
    Ok((host, aux))
}

struct Post<'a> {
    ev: Evaluator,
    edge_recycler: Option<folo_data::BatchRecycler>,
    samples: Vec<ValSample>,
    kept: Vec<(usize, Vec<Detection>)>,
    index: usize,
    most: &'a AtomicUsize,
    from_pairs: usize,
    views: Option<(ViewSet, &'a NmsConfig)>,
    waiting: Vec<Predicted>,
    selected: Vec<Option<usize>>,
    used: [usize; 3],
}

impl<'a> Post<'a> {
    fn new(ev: Evaluator, most: &'a AtomicUsize) -> Self {
        Post {
            ev,
            edge_recycler: None,
            samples: Vec::new(),
            kept: Vec::new(),
            index: 0,
            most,
            from_pairs: 0,
            views: None,
            waiting: Vec::new(),
            selected: Vec::new(),
            used: [0; 3],
        }
    }

    fn add(&mut self, d: Decoded, ds: &dyn Dataset, cfg: &ValConfig) -> Result<()> {
        let Decoded { images, edge_pixels, aux, nc, mode, truths, meta } = d;
        let run_images = |imgs: Vec<(Vec<Xyxy>, Vec<f32>)>, aux: &DflAux| -> Vec<Vec<Detection>> {
            imgs.into_par_iter()
                .enumerate()
                .map(|(i, (b, s))| {
                    crate::nms::postprocess_with_inputs(&b, &s, aux.inputs(i), nc, &cfg.nms, mode)
                })
                .collect()
        };
        let mut dets: Vec<Vec<Detection>> = match images {
            Outputs::Host(images) => run_images(images, &aux.download()?),
            Outputs::Device(t, a) => {
                let (host, aux) = download_with_aux(&[&t], aux)?;
                host[0].with_f32_slice(|all| {
                    if mode == HeadMode::O2m {
                        all.par_chunks_exact(a * (4 + nc))
                            .enumerate()
                            .map(|(i, rows)| {
                                crate::nms::non_max_suppression_rows_with_inputs(
                                    rows,
                                    aux.inputs(i),
                                    nc,
                                    &cfg.nms,
                                )
                            })
                            .collect()
                    } else {
                        run_images(crate::model::HeadOutput::split_decoded(all, a, nc), &aux)
                    }
                })?
            }
            Outputs::DeviceIou { decoded, iou_raw, anchors: a } => {
                let (host, aux) = download_with_aux(&[&decoded, &iou_raw], aux)?;
                host[0].with_f32_slice(|all| {
                    host[1].with_f32_slice(|iou_vals| {
                        let mut images = crate::model::HeadOutput::split_decoded(all, a, nc);
                        images.par_iter_mut().zip(iou_vals.par_chunks_exact(a)).for_each(
                            |((_, scores), iou_img)| {
                                fuse_cls_iou_scores(scores, iou_img, nc, cfg.iou_alpha);
                            },
                        );
                        run_images(images, &aux)
                    })
                })??
            }
            Outputs::Pairs { pairs, boxes, decoded, cap, anchors: a } => {
                let (host, aux) = download_with_aux(&[&pairs, &boxes], aux)?;
                let words = host[0].to_vec::<u32>()?;
                host[1].with_f32_slice(|boxes_host| {
                    self.pairs_nms_host(&words, boxes_host, &decoded, cap, a, nc, &cfg.nms, &aux)
                })??
            }
        };
        if let Some(([width, height], pixels)) = edge_pixels {
            let stride = 3 * width * height;
            if pixels.len() != dets.len() * stride || meta.len() != dets.len() {
                return Err(Error::Dataset("edge pixels and detections disagree on batch size".into()));
            }
            dets.par_iter_mut()
                .zip(&meta)
                .zip(pixels.par_chunks_exact(stride))
                .for_each(|((ds, m), p)| crate::edges::refine_planar(p, width, m, ds));
            if let Some(pool) = &self.edge_recycler {
                pool.recycle_u8(pixels);
            }
        }
        let mut current = Predicted { dets, meta, truths };
        if let Some((views, nms)) = self.views {
            self.waiting.push(current);
            if self.waiting.len() < views.count() {
                return Ok(());
            }
            let first = self.waiting.remove(0);
            current = first.join(&mut self.waiting, views, nms, &self.selected)?;
            self.waiting.clear();
        }
        let Predicted { dets, meta, truths } = current;
        for (i, dets) in dets.into_iter().enumerate() {
            let meta = &meta[i];
            let clipped = clipped_to_image(&dets, meta);
            if cfg.eval.record_diagnostics {
                let id = ds
                    .image_path(meta.index)
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| format!("image_{}", meta.index));
                self.ev.add_image_with_id(id, &clipped, &truths[i]);
            } else {
                self.ev.add_image(&clipped, &truths[i]);
            }
            let unmap_dets = |min_score: Option<f32>| -> Vec<Detection> {
                dets.iter()
                    .filter(|d| min_score.is_none_or(|c| d.score >= c))
                    .map(|d| Detection { bbox: unmap_box(meta, &d.bbox), ..*d })
                    .collect()
            };
            if self.index < cfg.samples {
                self.samples.push(ValSample {
                    index: meta.index,
                    file: ds.image_path(meta.index).map(|p| p.display().to_string()),
                    width: meta.orig_size[0],
                    height: meta.orig_size[1],
                    truth: truths[i]
                        .iter()
                        .map(|t| Truth { bbox: unmap_box(meta, &t.bbox), class: t.class })
                        .collect(),
                    pred: unmap_dets(Some(cfg.sample_conf)),
                });
            }
            if cfg.keep_detections {
                self.kept.push((meta.index, unmap_dets(None)));
            }
            self.index += 1;
        }
        Ok(())
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn pairs_nms(
        &mut self,
        pairs: &Tensor,
        boxes: &Tensor,
        decoded: &Tensor,
        cap: usize,
        a: usize,
        nc: usize,
        nms: &NmsConfig,
        aux: &DflAux,
    ) -> Result<Vec<Vec<Detection>>> {
        let (host, _) = download_with_aux(&[pairs, boxes], DflAuxOutputs::Host(DflAux::default()))?;
        self.pairs_nms_host(
            &host[0].to_vec::<u32>()?,
            &host[1].to_vec::<f32>()?,
            decoded,
            cap,
            a,
            nc,
            nms,
            aux,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn pairs_nms_host(
        &mut self,
        words: &[u32],
        boxes: &[f32],
        decoded: &Tensor,
        cap: usize,
        a: usize,
        nc: usize,
        nms: &NmsConfig,
        aux: &DflAux,
    ) -> Result<Vec<Vec<Detection>>> {
        let region = folo_gpu::detect::candidate_region_words(cap);
        let b = words.len() / region;
        let counts: Vec<usize> = (0..b).map(|i| words[i * region] as usize).collect();
        self.most.fetch_max(counts.iter().copied().max().unwrap_or(0), Ordering::Relaxed);
        self.from_pairs += counts.iter().filter(|&&n| n <= cap).count();
        let mut full: Vec<Option<Vec<f32>>> = vec![None; b];
        for (i, &n) in counts.iter().enumerate() {
            if n > a * nc {
                return Err(folo_nn::Error::Invalid(format!(
                    "candidates: {n} pairs for {a} anchors x {nc} classes"
                ))
                .into());
            }
            if n > cap {
                full[i] = Some(decoded.narrow(0, i, 1)?.transpose(1, 2)?.to_vec::<f32>()?);
            }
        }
        (0..b)
            .into_par_iter()
            .map(|i| {
                let dfl: DflInputs<'_> = aux.inputs(i);
                if let Some(rows) = &full[i] {
                    return Ok(crate::nms::non_max_suppression_rows_with_inputs(rows, dfl, nc, nms));
                }
                let n = counts[i];
                let recs = &words[i * region + 1..][..folo_gpu::detect::CANDIDATE_RECORD_WORDS * n];
                let mut list = Vec::with_capacity(n);
                for w in recs.as_chunks::<3>().0 {
                    if w[0] as usize >= a || w[1] as usize >= nc {
                        return Err(folo_nn::Error::Invalid(format!(
                            "candidates: pair ({}, {}) out of range",
                            w[0], w[1]
                        ))
                        .into());
                    }
                    list.push((w[0], w[1], f32::from_bits(w[2])));
                }
                let bx = &boxes[i * 4 * a..(i + 1) * 4 * a];
                let bbox = |j: u32| {
                    let j = j as usize;
                    Xyxy::new(bx[j], bx[a + j], bx[2 * a + j], bx[3 * a + j])
                };
                Ok(crate::nms::non_max_suppression_pairs_with_inputs(list, bbox, dfl, nms))
            })
            .collect()
    }
}

/// `docs/API.md`'s `ValMetrics` of a report (`best_f1_conf` is `None` when no class has ground truth).
pub fn val_metrics(r: &EvalReport) -> folo_api::ValMetrics {
    folo_api::ValMetrics {
        best_f1_conf: (!r.per_class.is_empty()).then_some(r.best_conf),
        map50: r.map50,
        map50_95: r.map50_95,
        precision: r.precision,
        recall: r.recall,
        per_class: r
            .per_class
            .iter()
            .map(|c| folo_api::ClassMetrics {
                class: c.class,
                map50: c.map50,
                map50_95: c.map50_95,
                precision: c.precision,
                recall: c.recall,
            })
            .collect(),
    }
}

#[cfg(test)]
mod tests;
