//! `POST /api/predict` with models of other tasks than detection: instance segmentation, pose estimation, oriented
//! boxes and image classification.
//!
//! [`TaskModel`] does what the model's own `predict` in `folo-vision` does. It also takes the request's classes and
//! thresholds, pads less when `rect` is on, and limits the memory that masks take.

mod masks;
mod obb;
mod options;

use std::path::Path;
use std::time::Instant;

use axum::http::StatusCode;
use folo_api::{ClassScore, ImageSize, Model, PredictResponse};
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::dataset::{classify::center_crop, image_to_chw};
use folo_data::{Image, Letterbox, LetterboxOptions};
use folo_nn::Module;
use folo_nn::io::{FoloFile, Purpose};
use folo_vision::classify::FoloClassifier;
use folo_vision::nms::{Detection, NmsConfig};
use folo_vision::obb::{FoloObbModel, ObbNmsConfig};
use folo_vision::pose::FoloPoseModel;
use folo_vision::segment::FoloSegmentModel;
use folo_vision::{DetectorOutput, Precision, Prediction, Timing};

use crate::engine::{self, engine_error, nn_error};
use crate::error::{Error, Result};
use crate::models::other_task;
use crate::store::{InferenceSpec, PredictInput, check_per_class_conf};

pub use options::{
    DEFAULT_MASK_SIZE, DEFAULT_TOP_K, MAX_MASK_SIZE, MIN_MASK_SIZE, OutputOptions, parse_classes,
};

/// A task besides detection that the server can predict with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PredictTask {
    Segment,
    Pose,
    Obb,
    Classify,
}

impl PredictTask {
    const ALL: [Self; 4] = [Self::Segment, Self::Pose, Self::Obb, Self::Classify];

    /// The task's name in `folo.task` and [`Model::task`].
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Segment => "segment",
            Self::Pose => "pose",
            Self::Obb => "obb",
            Self::Classify => "classify",
        }
    }

    /// The task of `m`, or `None` for a detector. Fails for a task that the server cannot predict with.
    pub(crate) fn of(m: &Model) -> Result<Option<Self>> {
        let Some(name) = m.task.as_deref() else { return Ok(None) };
        let known = Self::ALL.into_iter().find(|t| t.as_str() == name);
        known.map(Some).ok_or_else(|| {
            other_task(m, name, "the server can predict with detect, segment, pose, obb and classify models")
        })
    }
}

/// Checks a request against the `model` it names: its options apply to the model's task, and its classes exist.
pub fn check_predict_model(model: &Model, input: &PredictInput, spec: &InferenceSpec) -> Result<()> {
    options::check_for_task(PredictTask::of(model)?, input, spec)?;
    input.output.class_ids(&model.classes)?;
    match &input.per_class_conf {
        Some(map) => check_per_class_conf(map, Some(model.classes.len())),
        None => Ok(()),
    }
}

// Each is in a box of its own already (`LoadedModel::Task`).
#[allow(clippy::large_enum_variant)]
enum Net {
    Segment(FoloSegmentModel),
    Pose(FoloPoseModel),
    Obb(FoloObbModel),
    Classify(FoloClassifier),
}

/// A loaded model of a [`PredictTask`].
pub struct TaskModel {
    net: Net,
    device: Device,
    dtype: DType,
}

/// What a network said about one image, on the host in `f32`.
struct Outputs<O> {
    net: O,
    letterbox: Letterbox,
    preprocess_ms: f64,
    inference_ms: f64,
}

impl TaskModel {
    /// Reads the weights of a `task` model for inference on `device` at `precision`.
    pub(crate) fn open(path: &Path, task: PredictTask, device: Device, precision: Precision) -> Result<Self> {
        let file = FoloFile::from_bytes(engine::read_weights(path)?).map_err(nn_error)?;
        let dtype = engine::effective_precision(device, precision).dtype();
        macro_rules! load {
            ($model:ident) => {{
                let mut model = $model::from_file(&file, Purpose::Inference).map_err(engine_err)?;
                if !model.is_fused() {
                    model.fuse().map_err(engine_err)?;
                }
                Module::to_dtype(&mut model, dtype).map_err(nn_error)?;
                Module::to_device(&mut model, device).map_err(nn_error)?;
                model
            }};
        }
        let net = match task {
            PredictTask::Segment => Net::Segment(load!(FoloSegmentModel)),
            PredictTask::Pose => Net::Pose(load!(FoloPoseModel)),
            PredictTask::Obb => Net::Obb(load!(FoloObbModel)),
            PredictTask::Classify => Net::Classify(load!(FoloClassifier)),
        };
        Ok(Self { net, device, dtype })
    }

    /// Class names by id.
    pub(crate) fn classes(&self) -> &[String] {
        match &self.net {
            Net::Segment(m) => m.detector.classes(),
            Net::Pose(m) => m.detector.classes(),
            Net::Obb(m) => m.classes(),
            Net::Classify(m) => m.classes(),
        }
    }

    /// Runs the model on `image` with options that passed [`check_predict_model`]. The caller fills in `model_id` and `cold`,
    /// and adds the time it took to decode the image.
    pub(crate) fn predict(
        &self,
        image: &Image,
        input: &PredictInput,
        spec: &InferenceSpec,
    ) -> Result<PredictResponse> {
        let _g = no_grad();
        let done = PredictResponse {
            image: ImageSize { width: image.width, height: image.height },
            device: self.device.to_string(),
            ..Default::default()
        };
        let rect = spec.rect.unwrap_or(true);
        let nms = NmsConfig {
            conf: spec.conf.unwrap_or_else(folo_api::default_conf),
            iou: spec.iou.unwrap_or_else(folo_api::default_iou),
            max_det: spec.max_det.unwrap_or_else(folo_api::default_max_det) as usize,
            classes: input.output.class_ids(self.classes())?,
            agnostic: input.output.agnostic_nms.unwrap_or(false),
            nms_kind: spec.nms_kind.unwrap_or_default(),
            per_class_conf: input.per_class_conf.clone(),
            conf_inclusive: input.conf_inclusive,
            ..NmsConfig::default()
        };
        match &self.net {
            Net::Segment(m) => {
                let cfg = masks::Config::new([image.width, image.height], &input.output, nms)?;
                let out = self.run(image, m.detector.imgsz(), rect, |x| {
                    let mut out = m.forward(x)?;
                    detector_to_host(&mut out.detect)?;
                    to_host([&mut out.coef_raw, &mut out.protos])?;
                    Ok(out)
                })?;
                let start = Instant::now();
                let (found, masks) = cfg.finish(&out.net, &out.letterbox).map_err(engine_error)?;
                Ok(PredictResponse { masks, ..self.found(done, "segment", found, &out, start) })
            }
            Net::Pose(m) => {
                let out = self.run(image, m.detector.imgsz(), rect, |x| {
                    let mut out = m.forward(x)?;
                    detector_to_host(&mut out.detect)?;
                    to_host([&mut out.kpt_raw])?;
                    Ok(out)
                })?;
                let start = Instant::now();
                let found = folo_vision::pose::postprocess(&out.net, m.layout(), &[out.letterbox], &nms)
                    .map_err(engine_error)?;
                let (found, keypoints) = found
                    .into_iter()
                    .flatten()
                    .map(|d| (d.detection, d.keypoints.iter().map(|k| [k.x, k.y, k.score]).collect()))
                    .unzip();
                Ok(PredictResponse { keypoints, ..self.found(done, "pose", found, &out, start) })
            }
            Net::Obb(m) => {
                let nms = NmsConfig { iou: spec.iou.unwrap_or(ObbNmsConfig::default().iou), ..nms };
                let mut out = self.run(image, m.imgsz(), rect, |x| {
                    let mut out = m.forward(x)?;
                    out.o2o = None;
                    let main = &mut out.main;
                    to_host([&mut main.box_raw, &mut main.cls_raw, &mut main.angle_raw])?;
                    Ok(out)
                })?;
                let start = Instant::now();
                let (found, obb) = obb::finish(&mut out.net, &out.letterbox, &nms).map_err(engine_error)?;
                Ok(PredictResponse { obb, ..self.found(done, "obb", found, &out, start) })
            }
            Net::Classify(m) => {
                let start = Instant::now();
                let side = m.imgsz() as usize;
                let x = Tensor::from_vec(image_to_chw(&center_crop(image, m.imgsz())), [1, 3, side, side])
                    .map_err(engine_err)?;
                let preprocess_ms = ms(start);
                let start = Instant::now();
                let mut logits = self.on_device(&x).and_then(|x| Ok(m.forward(&x)?)).map_err(engine_error)?;
                to_host([&mut logits]).map_err(engine_error)?;
                let inference_ms = ms(start);
                let start = Instant::now();
                let probs = logits.softmax(1).and_then(|p| p.to_vec::<f32>()).map_err(engine_err)?;
                let top_k = input.output.top_k.unwrap_or(DEFAULT_TOP_K);
                let probs = best_classes(&probs, m.classes(), top_k as usize)?;
                let timing = Timing::new(preprocess_ms, inference_ms, ms(start)).to_api();
                Ok(PredictResponse { task: Some("classify".into()), probs, timing, ..done })
            }
        }
    }

    /// Fits `image` into the network's input and runs `forward`, which brings what it returns to the host.
    fn run<O>(
        &self,
        image: &Image,
        imgsz: u32,
        rect: bool,
        forward: impl FnOnce(&Tensor) -> folo_vision::Result<O>,
    ) -> Result<Outputs<O>> {
        let start = Instant::now();
        let fit = LetterboxOptions { stride: rect.then_some(32), ..Default::default() };
        let letterbox = Letterbox::compute(image.width, image.height, imgsz, imgsz, &fit);
        let input = folo_vision::predict::letterbox_on_host(std::slice::from_ref(image), &[letterbox])
            .map_err(engine_error)?;
        let preprocess_ms = ms(start);
        let start = Instant::now();
        let net = self.on_device(&input).and_then(|x| forward(&x)).map_err(engine_error)?;
        Ok(Outputs { net, letterbox, preprocess_ms, inference_ms: ms(start) })
    }

    fn on_device(&self, input: &Tensor) -> folo_vision::Result<Tensor> {
        Ok(input.to_device(self.device)?.to_dtype(self.dtype)?)
    }

    /// `done` with the objects that were `found`. Post-processing began at `start`.
    fn found<O>(
        &self,
        done: PredictResponse,
        task: &str,
        found: Vec<Detection>,
        out: &Outputs<O>,
        start: Instant,
    ) -> PredictResponse {
        let ImageSize { width, height } = done.image;
        let timing = Timing::new(out.preprocess_ms, out.inference_ms, ms(start));
        let found = Prediction { width, height, detections: found, timing };
        PredictResponse {
            task: Some(task.into()),
            boxes: found.scored_boxes(self.classes()),
            timing: timing.to_api(),
            ..done
        }
    }
}

fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1e3
}

fn engine_err(e: impl Into<folo_vision::Error>) -> Error {
    engine_error(e.into())
}

/// Waits for the device and copies the tensors to the host in `f32`.
fn to_host<'a>(tensors: impl IntoIterator<Item = &'a mut Tensor>) -> folo_vision::Result<()> {
    for t in tensors {
        *t = t.to_dtype(DType::F32)?.to_device(Device::Cpu)?;
    }
    Ok(())
}

/// [`to_host`] for what post-processing reads of a detector's output. Drops what only training reads.
fn detector_to_host(out: &mut DetectorOutput) -> folo_vision::Result<()> {
    out.head.o2o = None;
    out.aux_box_raw.clear();
    to_host([&mut out.head.box_raw, &mut out.head.cls_raw].into_iter().chain(&mut out.iou_raw))
}

/// The `k` most likely classes, best first and equal ones in id order. A network that overflows has no answer.
fn best_classes(probs: &[f32], names: &[String], k: usize) -> Result<Vec<ClassScore>> {
    if probs.iter().any(|p| !p.is_finite()) {
        return Err(Error::new(
            StatusCode::UNPROCESSABLE_ENTITY,
            "invalid_weights",
            "the model's scores are not finite numbers",
        ));
    }
    let mut all: Vec<_> = (0u32..).zip(probs).zip(names).collect();
    all.sort_by(|a, b| b.0.1.total_cmp(a.0.1));
    all.truncate(k);
    Ok(all
        .into_iter()
        .map(|((class, &score), name)| ClassScore { class, name: name.clone(), score })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn best_classes_come_first_and_equal_ones_by_id() {
        let names = ["a", "b", "c", "d"].map(String::from);
        let ids = |probs: &[f32], k| -> Vec<u32> {
            best_classes(probs, &names, k).unwrap().iter().map(|c| c.class).collect()
        };
        assert_eq!(ids(&[0.1, 0.4, 0.1, 0.4], 3), [1, 3, 0]);
        assert_eq!(ids(&[0.1, 0.2, 0.3, 0.4], 9), [3, 2, 1, 0]);
        let e = best_classes(&[0.5, f32::NAN, 0.5, 0.0], &names, 1).unwrap_err();
        assert_eq!(e.body.code, "invalid_weights");
    }
}
