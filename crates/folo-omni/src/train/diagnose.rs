//! Single-pass tiny-object and assignment diagnostics for [`FoloOmniModel`] on world or static
//! vision datasets ([`OmniDiagnoseConfig`], [`OmniDiagnoseReport`], [`diagnose_omni_world_split`],
//! [`diagnose_omni_vision_dataset`]).

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use folo_core::{Device, Tensor, no_grad};
use folo_data::world::{FrameBox, WorldBoxSidecar, WorldDataset};
use folo_data::{BBox, DataLoader, Dataset, ImageMeta, LoaderConfig, Sample, Split};
use folo_vision::assign::TalConfig;
use folo_vision::eval::{
    AssignDiagAccumulator, AssignDiagConfig, AssignDiagReport, TinyEvalConfig, TinyEvalReport, TinyEvaluator,
};
use folo_vision::loss::{ImageTargets, targets_from_normalized};
use folo_vision::metrics::Truth;
use folo_vision::model::HeadMode;
use folo_vision::model::v2::{DEFAULT_IOU_FUSION_ALPHA, HeadOutputV2};
use folo_vision::nms::NmsConfig;
use folo_world::{SpatialCodec, WorldVae};
use serde::{Deserialize, Serialize};

use super::batch::U8_TO_NEG_ONE_LUT as U8_TO_NEG_ONE_ONE;
use super::trainer::step::{validate_dataset_classes, vision_batch_to_neg_one_tensor};
use super::trainer::val::{
    U8_TO_ZERO_ONE, append_image_planar_lut, clip_detections_to_image, fit_frame, val_det_chunk_size,
};
use crate::error::{OmniError, Result, ensure_omni};
use crate::model::FoloOmniModel;
use crate::objective::{OmniObjectiveConfig, frame_boxes_to_image_targets};

/// Configuration for [`diagnose_omni_world_split`] and [`diagnose_omni_vision_dataset`].
#[derive(Clone, Debug, PartialEq)]
pub struct OmniDiagnoseConfig {
    /// Tiny-object evaluation configuration (`conf_thresh`, `center_radius_px`, `nwd_scale_c`, buckets).
    pub tiny: TinyEvalConfig,
    /// Task-aligned assigner settings to diagnose (defaults to [`OmniObjectiveConfig::default`]'s TAL).
    pub tal: TalConfig,
    /// Detection decoding & NMS settings (defaults to low `conf = 0.001` so AP curves cover full recall).
    pub nms: NmsConfig,
    /// Optional override for `iou_head` score fusion exponent (`None` uses `0.5` if `model.config().iou_head` else `0.0`).
    pub iou_alpha: Option<f32>,
    /// Evaluation microbatch size (`>= 1`, default `8`).
    pub batch_size: usize,
    /// Optional cap on evaluated images/frames (`None` evaluates the full split).
    pub max_images: Option<usize>,
    /// Execution device (must match `model.device()`).
    pub device: Device,
}

impl Default for OmniDiagnoseConfig {
    fn default() -> Self {
        Self {
            tiny: TinyEvalConfig::default(),
            tal: OmniObjectiveConfig::default().loss_cfg.tal,
            nms: NmsConfig::val(),
            iou_alpha: None,
            batch_size: 8,
            max_images: None,
            device: Device::Cpu,
        }
    }
}

impl OmniDiagnoseConfig {
    /// Validate configuration parameters against `model`.
    pub fn validate(&self, model: &FoloOmniModel) -> Result<()> {
        self.tiny.validate().map_err(OmniError::Invalid)?;
        ensure_omni!(
            self.batch_size >= 1,
            "OmniDiagnoseConfig: batch_size must be >= 1, got {}",
            self.batch_size
        );
        if let Some(m) = self.max_images {
            ensure_omni!(m >= 1, "OmniDiagnoseConfig: max_images must be >= 1 when set");
        }
        if let Some(a) = self.iou_alpha {
            ensure_omni!(
                a.is_finite() && (0.0..=1.0).contains(&a),
                "OmniDiagnoseConfig: iou_alpha must be in [0, 1], got {a}"
            );
        }
        ensure_omni!(
            self.nms.conf.is_finite() && (0.0..=1.0).contains(&self.nms.conf),
            "OmniDiagnoseConfig: nms.conf must be in [0, 1], got {}",
            self.nms.conf
        );
        ensure_omni!(
            self.nms.iou.is_finite() && (0.0..=1.0).contains(&self.nms.iou),
            "OmniDiagnoseConfig: nms.iou must be in [0, 1], got {}",
            self.nms.iou
        );
        ensure_omni!(self.nms.max_det >= 1, "OmniDiagnoseConfig: nms.max_det must be >= 1");
        let assign_cfg = AssignDiagConfig {
            tal: self.tal,
            reg_max: model.config().reg_max,
            iou_alpha: self.effective_iou_alpha(model),
            conf_thresh: self.tiny.conf_thresh,
            size_edges_px: self.tiny.size_edges_px,
        };
        assign_cfg.validate().map_err(OmniError::Invalid)?;
        ensure_omni!(
            model.device() == self.device,
            "OmniDiagnoseConfig: device {:?} does not match model device {:?}",
            self.device,
            model.device()
        );
        Ok(())
    }

    fn effective_iou_alpha(&self, model: &FoloOmniModel) -> f32 {
        match self.iou_alpha {
            Some(a) => a,
            None => {
                if model.config().iou_head {
                    DEFAULT_IOU_FUSION_ALPHA
                } else {
                    0.0
                }
            }
        }
    }
}

/// Combined tiny-object evaluation and assignment / pre-NMS diagnostic report for [`FoloOmniModel`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OmniDiagnoseReport {
    /// Dataset source kind (`"world"` or `"vision"`).
    pub source: String,
    /// Evaluated dataset split name (`"train"`, `"val"`, `"test"`).
    pub split: String,
    /// Model class names in class-id order.
    pub class_names: Vec<String>,
    /// Model input resolution `[width, height]`.
    pub image_size: [usize; 2],
    /// Detection head feature-map strides in input pixels.
    pub strides: Vec<u32>,
    /// DFL pixel margin configured on the detection head (`0` for standard nonnegative DFL).
    pub dfl_margin: u32,
    /// Whether the model includes an `iou_head` localization-quality branch.
    pub iou_head: bool,
    /// Whether the model includes an `o2o_head` one-to-one inference branch.
    pub o2o_head: bool,
    /// Active evaluation head mode (`"o2o"` or `"o2m"`).
    pub active_head: String,
    /// Effective `iou_head` score fusion exponent applied during detection decoding and pre-NMS diagnostics.
    pub iou_alpha: f32,
    /// Low confidence floor passed to NMS/top-k decoding before evaluation.
    pub nms_conf: f32,
    /// Configured NMS IoU threshold (used in O2M mode; unused by NMS-free O2O top-k decoding).
    pub nms_iou: f32,
    /// Per-image detection cap applied during decoding before evaluation.
    pub max_det: usize,
    /// Total images or frames evaluated.
    pub num_images: u64,
    /// Mean wall-clock inference latency (forward + active head decode/NMS) in milliseconds per image.
    pub latency_ms_per_image: f64,
    /// Tiny-object evaluation metrics (per-class AP50, NWD-AP, center hits/recall/FP, size buckets).
    pub tiny: TinyEvalReport,
    /// One-to-many (`O2m`) assignment, IoU-target, geometry-ceiling, and pre-NMS score diagnostics.
    pub o2m_assign: AssignDiagReport,
    /// One-to-one (`O2o`) assignment, IoU-target, and pre-NMS score diagnostics (present when `o2o_head == true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub o2o_assign: Option<AssignDiagReport>,
}

struct DiagState {
    tiny: TinyEvaluator,
    o2m: AssignDiagAccumulator,
    o2o: Option<AssignDiagAccumulator>,
    iou_alpha: f32,
    nms: NmsConfig,
    active_mode: HeadMode,
    infer_secs: f64,
    images: u64,
    dfl_margin: u32,
}

impl DiagState {
    fn new(model: &FoloOmniModel, cfg: &OmniDiagnoseConfig) -> Self {
        let mcfg = model.config();
        let iou_alpha = cfg.effective_iou_alpha(model);
        let o2m_cfg = AssignDiagConfig {
            tal: cfg.tal,
            reg_max: mcfg.reg_max,
            iou_alpha,
            conf_thresh: cfg.tiny.conf_thresh,
            size_edges_px: cfg.tiny.size_edges_px,
        };
        let has_o2o = model.detect_head.o2o_cls.is_some();
        let o2o = has_o2o.then(|| {
            AssignDiagAccumulator::new(
                mcfg.num_classes,
                AssignDiagConfig { tal: cfg.tal.one_to_one(), ..o2m_cfg.clone() },
            )
        });
        Self {
            tiny: TinyEvaluator::with_config(mcfg.num_classes, cfg.tiny.clone()),
            o2m: AssignDiagAccumulator::new(mcfg.num_classes, o2m_cfg),
            o2o,
            iou_alpha,
            nms: cfg.nms.clone(),
            active_mode: model.detect_head.head_mode(),
            infer_secs: 0.0,
            images: 0,
            dfl_margin: mcfg.dfl_margin,
        }
    }

    fn process_batch(
        &mut self,
        model: &FoloOmniModel,
        model_in: &Tensor,
        targets: &[ImageTargets],
        metas: Option<&[ImageMeta]>,
        pixel_w: u32,
        pixel_h: u32,
    ) -> Result<()> {
        let _ng = no_grad();
        let t0 = Instant::now();
        let head = model.forward_vision_both_heads(model_in)?;
        let eval_head = if self.active_mode == HeadMode::O2o
            && let Some((o2o_box, o2o_cls)) = &head.o2o
        {
            HeadOutputV2 {
                box_raw: o2o_box.clone(),
                cls_raw: o2o_cls.clone(),
                iou_raw: head.iou_raw.clone(),
                aux_box_raw: Vec::new(),
                mode: HeadMode::O2o,
                o2o: None,
                anchors: head.anchors.clone(),
                reg_max: head.reg_max,
                num_classes: head.num_classes,
            }
        } else {
            HeadOutputV2 {
                box_raw: head.box_raw.clone(),
                cls_raw: head.cls_raw.clone(),
                iou_raw: head.iou_raw.clone(),
                aux_box_raw: Vec::new(),
                mode: HeadMode::O2m,
                o2o: None,
                anchors: head.anchors.clone(),
                reg_max: head.reg_max,
                num_classes: head.num_classes,
            }
        };
        let dets_batch = eval_head.detections(&self.nms, self.iou_alpha)?;
        self.infer_secs += t0.elapsed().as_secs_f64();

        self.dfl_margin = head.anchors.dfl_margin;
        self.o2m.add_batch_head(&head, targets)?;
        if let (Some(o2o_acc), Some((o2o_box, o2o_cls))) = (self.o2o.as_mut(), &head.o2o) {
            o2o_acc.add_batch(o2o_box, o2o_cls, head.iou_raw.as_ref(), &head.anchors, targets)?;
        }

        for (i, (preds, tgt)) in dets_batch.iter().zip(targets.iter()).enumerate() {
            let mut clipped =
                clip_detections_to_image(preds, metas.and_then(|ms| ms.get(i)), pixel_w, pixel_h);
            // Drop detections lying wholly in letterbox padding that collapsed to zero area on clip.
            clipped.retain(|d| {
                let b = d.bbox;
                b.x1.is_finite()
                    && b.y1.is_finite()
                    && b.x2.is_finite()
                    && b.y2.is_finite()
                    && b.x2 > b.x1
                    && b.y2 > b.y1
            });
            let truths: Vec<Truth> = tgt
                .boxes
                .iter()
                .zip(tgt.labels.iter())
                .map(|(&bbox, &class)| Truth { bbox, class })
                .collect();
            self.tiny.add_image(&clipped, &truths);
        }
        self.images += targets.len() as u64;
        Ok(())
    }

    fn finish(self, model: &FoloOmniModel, source: &str, split: &str) -> OmniDiagnoseReport {
        let mcfg = model.config();
        let class_names = if mcfg.class_names.len() == mcfg.num_classes {
            mcfg.class_names.clone()
        } else {
            (0..mcfg.num_classes).map(|i| format!("class_{i}")).collect()
        };
        let latency_ms = if self.images > 0 { (self.infer_secs * 1_000.0) / self.images as f64 } else { 0.0 };
        OmniDiagnoseReport {
            source: source.to_string(),
            split: split.to_string(),
            class_names,
            image_size: mcfg.image_size,
            strides: mcfg.detection_strides().to_vec(),
            dfl_margin: self.dfl_margin,
            iou_head: mcfg.iou_head,
            o2o_head: model.detect_head.o2o_cls.is_some(),
            active_head: match self.active_mode {
                HeadMode::O2o => "o2o".to_string(),
                HeadMode::O2m => "o2m".to_string(),
            },
            iou_alpha: self.iou_alpha,
            nms_conf: self.nms.conf,
            nms_iou: self.nms.iou,
            max_det: self.nms.max_det,
            num_images: self.images,
            latency_ms_per_image: latency_ms,
            tiny: self.tiny.compute(),
            o2m_assign: self.o2m.compute(),
            o2o_assign: self.o2o.map(|acc| acc.compute()),
        }
    }
}

/// Run single-pass tiny-object and assignment diagnostics for `model` over a box-annotated
/// [`WorldDataset`] split (`sidecar`).
pub fn diagnose_omni_world_split(
    model: &FoloOmniModel,
    vae: Option<&WorldVae>,
    ds: &dyn WorldDataset,
    sidecar: &WorldBoxSidecar,
    split: &str,
    cfg: &OmniDiagnoseConfig,
) -> Result<OmniDiagnoseReport> {
    cfg.validate(model)?;
    sidecar.validate()?;
    let mcfg = model.config();
    validate_dataset_classes("world box sidecar", &sidecar.classes, mcfg)?;
    let encode_for_vision = if mcfg.latent_space && !mcfg.pixel_perception {
        let Some(v) = vae else {
            return Err(OmniError::Invalid(
                "diagnose_omni_world_split: latent-space model requires a matching WorldVae".into(),
            ));
        };
        Some(v)
    } else {
        None
    };

    let target_w = mcfg.image_size[0] as u32;
    let target_h = mcfg.image_size[1] as u32;
    let mut frames: Vec<(usize, usize, Vec<FrameBox>)> = Vec::new();
    'outer: for ep in 0..ds.len() {
        let ep_id = ds.episode_id(ep);
        let Some(ep_boxes) = sidecar.episodes.get(ep_id) else {
            continue;
        };
        let ep_len = ds.episode_len(ep);
        ensure_omni!(
            ep_boxes.len() == ep_len,
            "world box sidecar for episode {ep_id:?} has {} frames, expected {ep_len}",
            ep_boxes.len()
        );
        for (fi, boxes) in ep_boxes.iter().enumerate() {
            frames.push((ep, fi, boxes.clone()));
            if cfg.max_images.is_some_and(|cap| frames.len() >= cap) {
                break 'outer;
            }
        }
    }
    ensure_omni!(
        !frames.is_empty(),
        "diagnose_omni_world_split: split `{split}` has zero episodes present in the box sidecar"
    );

    let target_size = [target_w, target_h];
    let chunk_size = val_det_chunk_size(cfg.batch_size, encode_for_vision, target_size);
    let mut state = DiagState::new(model, cfg);
    let _ng = no_grad();

    for chunk in frames.chunks(chunk_size) {
        let b_n = chunk.len();
        let mut planar = Vec::with_capacity(b_n * 3 * (target_w as usize) * (target_h as usize));
        let mut box_slices = Vec::with_capacity(b_n);
        for (ep, fi, boxes) in chunk {
            let img = fit_frame(ds.get_frame(*ep, *fi)?, target_size);
            if encode_for_vision.is_some() {
                append_image_planar_lut(&img, &U8_TO_ZERO_ONE, &mut planar)?;
            } else {
                append_image_planar_lut(&img, &U8_TO_NEG_ONE_ONE, &mut planar)?;
            }
            box_slices.push(boxes.clone());
        }
        let mut imgs = Tensor::from_vec(planar, [b_n, 3, target_h as usize, target_w as usize])?;
        if !cfg.device.is_cpu() {
            imgs = imgs.to_device(cfg.device)?;
        }
        let model_in = if let Some(v) = encode_for_vision { v.encode(&imgs)? } else { imgs };
        let targets = frame_boxes_to_image_targets(&box_slices, target_h, target_w, mcfg.num_classes)?;
        state.process_batch(model, &model_in, &targets, None, target_w, target_h)?;
    }

    Ok(state.finish(model, "world", split))
}

/// Run single-pass tiny-object and assignment diagnostics for `model` over a static vision
/// [`Dataset`] split (YOLO, COCO, or Pascal VOC).
pub fn diagnose_omni_vision_dataset(
    model: &FoloOmniModel,
    dataset: Arc<dyn Dataset>,
    split: &str,
    cfg: &OmniDiagnoseConfig,
) -> Result<OmniDiagnoseReport> {
    cfg.validate(model)?;
    let mcfg = model.config();
    ensure_omni!(
        !mcfg.latent_space || mcfg.pixel_perception,
        "diagnose_omni_vision_dataset: requires a pixel-perception model"
    );
    ensure_omni!(!dataset.is_empty(), "diagnose_omni_vision_dataset: split `{split}` has zero images");
    let ds_classes = dataset.class_names();
    if !ds_classes.is_empty() {
        validate_dataset_classes("vision dataset", ds_classes, mcfg)?;
    }

    let pixel_w = mcfg.image_size[0] as u32;
    let pixel_h = mcfg.image_size[1] as u32;
    let imgsz = pixel_w.max(pixel_h);
    let mut lcfg = LoaderConfig::val(cfg.batch_size, imgsz);
    lcfg.u8_images = !cfg.device.is_cpu();
    let effective_ds: Arc<dyn Dataset> = match cfg.max_images {
        Some(cap) if cap < dataset.len() => Arc::new(PrefixDataset { inner: dataset, len: cap }),
        _ => dataset,
    };
    let loader = DataLoader::new_rect(effective_ds, lcfg, [pixel_w, pixel_h])?;

    let mut state = DiagState::new(model, cfg);
    let _ng = no_grad();

    for batch_res in loader.epoch(0) {
        let batch = batch_res?;
        let b_full = batch.len();
        if b_full == 0 {
            continue;
        }
        let imgs = vision_batch_to_neg_one_tensor(&batch, cfg.device)?;
        let img_targets = targets_from_normalized(&batch.targets, b_full, pixel_h, pixel_w)?;
        state.process_batch(model, &imgs, &img_targets, Some(&batch.meta), pixel_w, pixel_h)?;
    }

    let failures = loader.failures();
    ensure_omni!(
        failures.is_empty(),
        "diagnose_omni_vision_dataset: {} unreadable image(s) in split `{split}` (first: {}); refusing to score substituted duplicates",
        failures.len(),
        failures[0].message
    );

    Ok(state.finish(model, "vision", split))
}

/// Prefix view over a [`Dataset`] so `max_images` stops `DataLoader` from decoding or prefetching
/// samples beyond the requested prefix.
struct PrefixDataset {
    inner: Arc<dyn Dataset>,
    len: usize,
}

impl Dataset for PrefixDataset {
    fn len(&self) -> usize {
        self.len
    }

    fn get(&self, index: usize) -> folo_data::Result<Sample> {
        if index >= self.len {
            return Err(folo_data::DataError::OutOfRange { index, len: self.len });
        }
        self.inner.get(index)
    }

    fn boxes(&self, index: usize) -> &[BBox] {
        debug_assert!(index < self.len);
        self.inner.boxes(index)
    }

    fn class_names(&self) -> &[String] {
        self.inner.class_names()
    }

    fn split(&self) -> Split {
        self.inner.split()
    }

    fn image_size(&self, index: usize) -> Option<(u32, u32)> {
        (index < self.len).then(|| self.inner.image_size(index)).flatten()
    }

    fn image_path(&self, index: usize) -> Option<&Path> {
        (index < self.len).then(|| self.inner.image_path(index)).flatten()
    }
}
